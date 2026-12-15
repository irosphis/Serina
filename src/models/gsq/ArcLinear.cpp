#include "ArcLinear.hpp"
#include "ArcCommands.hpp"

#include <aurex/memory.hpp>
#include <aurex/ops_gguf.hpp>
#include <aurex/ops_gsq.hpp>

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
    size_t width;
    aurex::DeviceArena weights;
    const Tensor& matrix;
    Commands commands;
    std::unique_ptr<Commands> pair;

    void Append(ze_command_list_handle_t list, const float* x, float* y, int batch = 1, int xs = 0, int ys = 0) const {
        if (width) {
            aurex::append_split_gemv_l0(ws.ctx, list, static_cast<const int8_t*>(weights.base()), x, y,
                                        matrix.Rows(), matrix.Dims()[0], width, batch, xs, ys);
        } else {
            aurex::append_gguf_gemv_l0(ws.ctx, list, static_cast<aurex::GgufType>(matrix.Type()),
                                       static_cast<const uint8_t*>(weights.base()), x, y, matrix.Rows(),
                                       matrix.Dims()[0], matrix.Stride(), batch, xs, ys);
        }
    }

    Impl(ArcLinearWorkspace::Impl& workspace, const Tensor& matrix)
        : ws(workspace),
          width(matrix.Type() == Encoding::Q6_K
                    ? 16
                    : (matrix.Type() == Encoding::Q8_0 || matrix.Type() == Encoding::IQ4_XS ? 32 : 0)),
          weights(ws.ctx,
                  width ? matrix.Rows() * matrix.Dims()[0] * (width + 4) / width : matrix.Rows() * matrix.Stride()),
          matrix(matrix), commands(ws.ctx) {
        const auto bytes = matrix.Rows()*matrix.Stride();
        auto* packed = static_cast<uint8_t*>(weights.base());
        if (width) {
            const auto layout = Layout(matrix.Type());
            const auto n = matrix.Rows() * matrix.Dims()[0];
            for (size_t i = 0; i < n; i += StageBytes / 2) {
                const auto count = std::min(StageBytes / 2, n - i);
                auto* codes = ws.staging.as<int8_t>();
                auto* scales = reinterpret_cast<float*>(codes + count);
                SplitCodes(matrix.Type(), matrix.Row(0) + (i / layout.elements) * layout.bytes, count, codes,
                           scales);
                ws.ctx.copy_sync(packed + i, codes, count);
                ws.ctx.copy_sync(packed + n + i / width * 4, scales, count / width * 4);
            }
        } else
            for (size_t i = 0; i < bytes; i += StageBytes) {
                const size_t count = std::min(StageBytes, bytes - i);
                std::memcpy(ws.staging.data(), matrix.Row(0) + i, count);
                ws.ctx.copy_sync(packed + i, ws.staging.data(), count);
            }
        const int cols = int(matrix.Dims()[0]), rows = int(matrix.Rows());
        commands.Copy(ws.x, ws.hostX.data(), cols*sizeof(float));
        commands.Barrier();
        Append(commands.list, ws.x, ws.y);
        commands.Barrier();
        commands.Copy(ws.hostY.data(), ws.y, rows*sizeof(float));
        aurex::ze_check(zeCommandListClose(commands.list), "GSQ dense close");
        if (matrix.Type() == Encoding::Q6_K && rows == 248320 && cols == 2048) {
            pair = std::make_unique<Commands>(ws.ctx);
            pair->Copy(ws.x, ws.hostX.data(), 2*cols*sizeof(float));
            pair->Barrier();
            Append(pair->list, ws.x, ws.y, 2);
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

void ArcLinear::Append(const aurex::gsq::List& l, const float* x, float* y) const {
    using namespace aurex::gsq;
    if (l.rows == 1) {
        impl->Append(l.cmd, x, y);
    } else {
        // PLE reads host-staged n-grams. Other inputs and all prompt outputs
        // live in the corresponding row of the graph scratch array.
        constexpr int scratchStride = sizeof(Scratch) / sizeof(float);
        const int inputStride = x == l.in->ngram ? sizeof(Input) / sizeof(float) : scratchStride;
        if (l.xmx())
            aurex::append_gguf_prefill_l0(l.ctx, l.cmd, static_cast<aurex::GgufType>(impl->matrix.Type()),
                                          static_cast<const uint8_t*>(impl->weights.base()), x, y, l.rows,
                                          outputs, inputs, inputStride, scratchStride, l.workspace, l.workspaceBytes);
        else
            impl->Append(l.cmd, x, y, l.rows, inputStride, scratchStride);
    }
    aurex::ze_check(zeCommandListAppendBarrier(l.cmd, nullptr, 0, nullptr), "GSQ projection barrier");
}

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
