#include "ArcLinear.hpp"
#include "ArcCommands.hpp"

#include <aurex/memory.hpp>
#include <aurex/ops_gguf.hpp>

#include <algorithm>
#include <cstring>

namespace aila::gsq {
namespace {
constexpr size_t MaxInput = 8192, MaxOutput = 2*248320, StageBytes = 8<<20;
} // namespace

struct ArcLinearWorkspace::Impl {
    aurex::Context& ctx;
    aurex::PinnedHostBuffer hostX, hostY, staging;
    aurex::DeviceArena device;
    float* x;
    float* y;
    explicit Impl(aurex::Context& context)
        : ctx(context), hostX(ctx, MaxInput*sizeof(float)), hostY(ctx, MaxOutput*sizeof(float)),
          staging(ctx, StageBytes), device(ctx, (MaxInput+MaxOutput)*sizeof(float)),
          x(static_cast<float*>(device.allocate(MaxInput*sizeof(float)))),
          y(static_cast<float*>(device.allocate(MaxOutput*sizeof(float)))) {}
};

struct ArcLinear::Impl {
    ArcLinearWorkspace::Impl& ws;
    aurex::DeviceArena weights;
    Commands commands;
    std::unique_ptr<Commands> pair;

    Impl(ArcLinearWorkspace::Impl& workspace, const Tensor& matrix)
        : ws(workspace), weights(ws.ctx, matrix.Rows()*matrix.Stride()), commands(ws.ctx) {
        const auto bytes = matrix.Rows()*matrix.Stride();
        auto* packed = static_cast<uint8_t*>(weights.base());
        for (size_t i = 0; i < bytes; i += StageBytes) {
            const size_t count = std::min(StageBytes, bytes-i);
            std::memcpy(ws.staging.data(), matrix.Row(0)+i, count);
            ws.ctx.copy_sync(packed+i, ws.staging.data(), count);
        }
        const int cols = int(matrix.Dims()[0]), rows = int(matrix.Rows());
        commands.Copy(ws.x, ws.hostX.data(), cols*sizeof(float));
        commands.Barrier();
        aurex::append_gguf_gemv_l0(ws.ctx, commands.list, static_cast<aurex::GgufType>(matrix.Type()),
                                    packed, ws.x, ws.y, rows, cols, matrix.Stride());
        commands.Barrier();
        commands.Copy(ws.hostY.data(), ws.y, rows*sizeof(float));
        aurex::ze_check(zeCommandListClose(commands.list), "GSQ dense close");
        if (matrix.Type() == Encoding::Q6_K && rows == 248320 && cols == 2048) {
            pair = std::make_unique<Commands>(ws.ctx);
            pair->Copy(ws.x, ws.hostX.data(), 2*cols*sizeof(float));
            pair->Barrier();
            aurex::append_gguf_gemv_l0(ws.ctx, pair->list, aurex::GgufType::Q6_K, packed,
                                       ws.x, ws.y, rows, cols, matrix.Stride(), 2);
            pair->Barrier();
            pair->Copy(ws.hostY.data(), ws.y, 2*rows*sizeof(float));
            aurex::ze_check(zeCommandListClose(pair->list), "GSQ paired head close");
        }
    }
};

ArcLinearWorkspace::ArcLinearWorkspace(aurex::Context& ctx) : impl(std::make_unique<Impl>(ctx)) {}
ArcLinearWorkspace::~ArcLinearWorkspace() = default;
ArcLinear::ArcLinear(ArcLinearWorkspace& ws, const Tensor& matrix, size_t in, size_t out)
    : inputs(in), outputs(out) {
    if (in > MaxInput || out > MaxOutput/2 || matrix.Dims() != Tensor::Shape{in,out,1,1})
        throw std::runtime_error("Invalid GSQ projection shape");
    impl = std::make_unique<Impl>(*ws.impl, matrix);
}
ArcLinear::~ArcLinear() = default;

void ArcLinear::Apply(const float* x, float* y) const {
    auto& ws = impl->ws;
    std::memcpy(ws.hostX.data(), x, inputs*sizeof(float));
    ws.ctx.execute_command_list(impl->commands.list, true);
    std::memcpy(y, ws.hostY.data(), outputs*sizeof(float));
}

void ArcLinear::ApplyPair(const float* x0, const float* x1, float* y0, float* y1) const {
    if (!impl->pair) throw std::logic_error("Expected paired GSQ output head");
    auto& ws = impl->ws;
    std::memcpy(ws.hostX.data(), x0, inputs*sizeof(float));
    std::memcpy(ws.hostX.as<float>() + inputs, x1, inputs*sizeof(float));
    ws.ctx.execute_command_list(impl->pair->list, true);
    std::memcpy(y0, ws.hostY.data(), outputs*sizeof(float));
    std::memcpy(y1, ws.hostY.as<float>() + outputs, outputs*sizeof(float));
}
} // namespace aila::gsq
