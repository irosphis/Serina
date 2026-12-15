#include "ArcMoe.hpp"
#include "ArcCommands.hpp"
#include "ExpertSlots.hpp"

#include <aurex/memory.hpp>
#include <aurex/ops_iq.hpp>
#include <aurex/ops_gsq.hpp>

#include <algorithm>
#include <cstring>
#include <new>

namespace aila::gsq {
namespace {
#include "ggml/iq_tables.inc"

using Model = Qwen4Exp;
using aurex::ze_check;
constexpr int H = Model::Hidden;
constexpr int F = Model::Intermediate;
constexpr int R = Model::Used;
constexpr int G = R + 1;
constexpr size_t RouterBytes = (Model::Experts + 1) * H * sizeof(float);
constexpr size_t MaxRoutedBytes = 3 * H * F / 256 * 144;

using Parameters = aurex::gsq::Route;

size_t matrix_bytes(const Tensor* t) { return t->Dims()[1] * t->Stride(); }

struct LayoutInfo {
    size_t gate, up, down;
    explicit LayoutInfo(const Model::Projections& p)
        : gate(matrix_bytes(p.gate)), up(matrix_bytes(p.up)), down(matrix_bytes(p.down)) {
        if (p.gate->Type() != p.up->Type()) throw std::runtime_error("Mismatched GSQ gate/up encoding");
    }
    size_t Bytes() const { return gate + up + down; }

    void Pack(const Model::Projections& p, size_t id, uint8_t* dst) const {
        std::memcpy(dst, p.gate->Row(id*F), gate);
        std::memcpy(dst + gate, p.up->Row(id*F), up);
        std::memcpy(dst + gate + up, p.down->Row(id*H), down);
    }
};

aurex::IqType gpu_type(Encoding type) {
    switch (type) {
        case Encoding::IQ1_M: return aurex::IqType::IQ1_M;
        case Encoding::IQ2_XXS: return aurex::IqType::IQ2_XXS;
        case Encoding::IQ2_XS: return aurex::IqType::IQ2_XS;
        case Encoding::IQ2_S: return aurex::IqType::IQ2_S;
        case Encoding::IQ3_XXS: return aurex::IqType::IQ3_XXS;
        case Encoding::IQ3_S: return aurex::IqType::IQ3_S;
        case Encoding::Q4_K: return aurex::IqType::Q4_K;
        case Encoding::Q8_0: return aurex::IqType::Q8_0;
        default: throw std::runtime_error("Unsupported Arc expert type");
    }
}

} // namespace

struct ArcMoeWorkspace::Impl {
    aurex::Context& ctx;
    aurex::DeviceArena device;
    aurex::PinnedHostBuffer params, result, staging;
    Parameters* host;
    Parameters* args;
    aurex::IqCodebooks* tables;
    float *gu, *down, *merged;
    float* hidden;

    explicit Impl(aurex::Context& context)
        : ctx(context), device(ctx, 512 * 1024), params(ctx, sizeof(Parameters)), result(ctx, H * sizeof(float)),
          staging(ctx, R * MaxRoutedBytes), host(new (params.data()) Parameters{}),
          args(static_cast<Parameters*>(device.allocate(sizeof(Parameters)))),
          tables(static_cast<aurex::IqCodebooks*>(device.allocate(sizeof(aurex::IqCodebooks)))),
          gu(static_cast<float*>(device.allocate(G * 2 * F * sizeof(float)))),
          down(static_cast<float*>(device.allocate(G * H * sizeof(float)))),
          merged(static_cast<float*>(device.allocate(H * sizeof(float)))),
          hidden(static_cast<float*>(device.allocate(G * F * sizeof(float)))) {
        auto* t = new (staging.data()) aurex::IqCodebooks{};
        std::memcpy(t->iq1, iq1s_grid, sizeof(iq1s_grid));
        std::memcpy(t->iq2xxs, iq2xxs_grid, sizeof(iq2xxs_grid));
        std::memcpy(t->iq2xs, iq2xs_grid, sizeof(iq2xs_grid));
        std::memcpy(t->iq2s, iq2s_grid, sizeof(iq2s_grid));
        std::memcpy(t->iq3xxs, iq3xxs_grid, sizeof(iq3xxs_grid));
        std::memcpy(t->iq3s, iq3s_grid, sizeof(iq3s_grid));
        std::memcpy(t->signs, ksigns_iq2xs, sizeof(ksigns_iq2xs));
        ctx.copy_sync(tables, t, sizeof(*t));
    }
};

struct ArcMoeLayer::Impl {
    ArcMoeWorkspace::Impl& ws;
    Commands routing;
    const Model::Layer& layer;
    ExpertSlots slots;
    LayoutInfo routed, shared;
    size_t sharedOffset;
    aurex::DeviceArena arena;
    Commands commands;
    Stats stats{};
    bool usable = true;

    Impl(ArcMoeWorkspace::Impl& workspace, const Model& m, size_t i, size_t count)
        : ws(workspace), routing(workspace.ctx), layer(m.GetLayer(i)), slots(count),
          routed(layer.routed), shared(layer.shared), sharedOffset(count * routed.Bytes()),
          arena(ws.ctx, ArcMoeLayer::RequiredBytes(layer, count)), commands(ws.ctx) {
        shared.Pack(layer.shared, 0, ws.staging.as<uint8_t>());
        ws.ctx.copy_sync(Base() + sharedOffset, ws.staging.data(), shared.Bytes());
        if (layer.router->Type() != Encoding::F32 || layer.sharedRouter->Type() != Encoding::F32)
            throw std::runtime_error("Expected F32 router");
        auto* staging = ws.staging.as<float>();
        std::memcpy(staging, layer.router->Row(0), matrix_bytes(layer.router));
        std::memcpy(staging + Model::Experts*H, layer.sharedRouter->Row(0), H*sizeof(float));
        auto* router = Base() + sharedOffset + shared.Bytes();
        ws.ctx.copy_sync(router, staging, RouterBytes);
        RecordRouter(router);
        Record();
    }

    uint8_t* Base() const { return static_cast<uint8_t*>(arena.base()); }

    void RecordRouter(uint8_t* router) {
        // Replay is synchronous. Reuse the output buffers before the FFN starts.
        using TV = aurex::TensorView;
        constexpr auto f32 = aurex::DType::F32;
        routing.Copy(ws.merged, ws.result.data(), sizeof(Model::Vector));
        routing.Barrier();
        aurex::detail::append_gemv_f32_l0(ws.ctx, routing.list,
            TV::make_2d(router, Model::Experts+1, H, f32),
            TV::make_1d(ws.merged, H, f32), TV::make_1d(ws.down, Model::Experts+1, f32));
        routing.Barrier();
        routing.Copy(ws.result.data(), ws.down, sizeof(Model::Scores));
        ze_check(zeCommandListClose(routing.list), "GSQ router close");
    }

    void Record() {
        const auto list = commands.list;
        commands.Copy(ws.args, ws.host, sizeof(Parameters));
        commands.Barrier();
        AppendExperts(list, ws.merged);
        commands.Copy(ws.result.data(), ws.merged, H * sizeof(float));
        ze_check(zeCommandListClose(list), "GSQ close");
    }

    void AppendExperts(ze_command_list_handle_t list, float* result) {
        auto barrier = [&] { ze_check(zeCommandListAppendBarrier(list, nullptr, 0, nullptr), "GSQ barrier"); };
        auto gate = [&](const Model::Projections& p, int rank, int count) {
            aurex::append_iq_row_l0(ws.ctx, list,
                                    {Base(), ws.args->gu + rank, ws.tables, ws.args->input, ws.gu + 2 * F * rank,
                                     count, 1, 2 * F, H, 0, gpu_type(p.gate->Type())});
        };
        gate(layer.routed, 0, R);
        gate(layer.shared, R, 1);
        barrier();
        aurex::append_iq_swiglu_l0(ws.ctx, list, ws.gu, ws.hidden, G, F);
        barrier();
        auto down = [&](const Model::Projections& p, int rank, int count) {
            aurex::append_iq_row_l0(ws.ctx, list,
                                    {Base(), ws.args->down + rank, ws.tables, ws.hidden + F * rank,
                                     ws.down + H * rank, count, 1, H, F, F, gpu_type(p.down->Type())});
        };
        down(layer.routed, 0, R);
        down(layer.shared, R, 1);
        barrier();
        aurex::append_iq_merge_l0(ws.ctx, list, ws.down, ws.args->weights, result, G, H);
        barrier();
    }

    void LoadResident() {
        if (sharedOffset != Model::Experts * routed.Bytes())
            throw std::logic_error("Expected full expert residency");
        for (size_t offset = 0; offset < Model::Experts; offset += R) {
            ExpertSlots::Ids ids;
            for (int i = 0; i < R; ++i) {
                ids[i] = offset + i;
                routed.Pack(layer.routed, ids[i], ws.staging.as<uint8_t>() + i * routed.Bytes());
            }
            if (slots.Reserve(ids).slots != ids) throw std::logic_error("Expected identity slots");
            ws.ctx.copy_sync(Base() + offset * routed.Bytes(), ws.staging.data(), R * routed.Bytes());
        }
    }

    void AppendResident(const aurex::gsq::List& l) {
        using TV = aurex::TensorView;
        constexpr auto f32 = aurex::DType::F32;
        aurex::detail::append_gemv_f32_l0(
            ws.ctx, l.cmd, TV::make_2d(Base() + sharedOffset + shared.Bytes(), Model::Experts + 1, H, f32),
            TV::make_1d(l.s->x, H, f32), TV::make_1d(ws.down, Model::Experts + 1, f32));
        ze_check(zeCommandListAppendBarrier(l.cmd, nullptr, 0, nullptr), "GSQ routing barrier");
        l.route(ws.down, ws.args, int(routed.Bytes()), int(routed.gate + routed.up), int(shared.gate + shared.up));
        AppendExperts(l.cmd, l.s->result);
    }

    Model::Result Forward(const Model::Vector& input) {
        if (!usable) throw std::runtime_error("Cannot reuse failed GSQ upload");
        std::memcpy(ws.result.data(), input.data(), sizeof(input));
        ws.ctx.execute_command_list(routing.list, true);
        Model::Scores scores;
        std::memcpy(scores.data(), ws.result.data(), sizeof(scores));
        Model::Result result{Model::SelectExperts(scores), {}};
        const auto plan = slots.Reserve(result.ids);
        auto& p = *ws.host;
        for (int i = 0; i < H; ++i) p.input[i] = input[i];
        size_t misses = 0;
        usable = false;
        try {
            for (int i = 0; i < R; ++i) {
                p.weights[i] = result.weights[i];
                p.gu[i] = plan.slots[i] * routed.Bytes();
                p.down[i] = p.gu[i] + routed.gate + routed.up;
                if (plan.upload[i]) {
                    auto* bytes = ws.staging.as<uint8_t>() + misses*routed.Bytes();
                    routed.Pack(layer.routed, result.ids[i], bytes);
                    ws.ctx.copy_async(Base() + p.gu[i], bytes, routed.Bytes());
                    ++misses;
                }
            }
            p.gu[R] = sharedOffset;
            p.down[R] = sharedOffset + shared.gate + shared.up;
            p.weights[R] = result.sharedGate;
            if (misses) ws.ctx.sync_copy();
            ws.ctx.execute_command_list(commands.list, true);
        } catch (...) {
            ws.ctx.sync_all();
            throw;
        }
        usable = true;
        std::memcpy(result.output.data(), ws.result.data(), H*sizeof(float));
        ++stats.calls;
        stats.misses += misses;
        stats.hits += R - misses;
        stats.evictions += plan.evictions;
        stats.uploadedBytes += misses * routed.Bytes();
        return result;
    }
};

size_t ArcMoeLayer::RequiredBytes(const Model::Layer& layer, size_t slots) {
    const LayoutInfo routed(layer.routed), shared(layer.shared);
    if (slots < Model::Used || slots > Model::Experts || routed.Bytes() > MaxRoutedBytes ||
        shared.Bytes() > R * MaxRoutedBytes) throw std::invalid_argument("Invalid Arc expert geometry");
    return slots * routed.Bytes() + shared.Bytes() + RouterBytes;
}

ArcMoeWorkspace::ArcMoeWorkspace(aurex::Context& ctx) : impl(std::make_unique<Impl>(ctx)) {}
ArcMoeWorkspace::~ArcMoeWorkspace() = default;
ArcMoeLayer::ArcMoeLayer(ArcMoeWorkspace& ws, const Model& model, size_t layer, size_t slots)
    : impl(std::make_unique<Impl>(*ws.impl, model, layer, slots)) {}
ArcMoeLayer::~ArcMoeLayer() = default;
Model::Result ArcMoeLayer::Forward(const Model::Vector& input) { return impl->Forward(input); }
void ArcMoeLayer::LoadResident() { impl->LoadResident(); }
void ArcMoeLayer::AppendResident(const aurex::gsq::List& l, aurex::gsq::ExpertBatch* batch) {
    if (l.rows > 4) {
        auto& m = *impl;
        const auto* router = reinterpret_cast<const float*>(m.Base() + m.sharedOffset + m.shared.Bytes());
        l.experts(m.Base(), router, m.ws.tables, batch, gpu_type(m.layer.routed.gate->Type()),
                  gpu_type(m.layer.routed.down->Type()), int(m.routed.Bytes()), int(m.routed.gate + m.routed.up),
                  int(m.shared.gate + m.shared.up));
        return;
    }
    // Reuse the shared routing and activation buffers after each merge.
    for (int i = 0; i < l.rows; ++i)
        impl->AppendResident({l.ctx, l.cmd, l.s + i, l.in + i});
}
ArcMoeLayer::Stats ArcMoeLayer::GetStats() const { return impl->stats; }
} // namespace aila::gsq
