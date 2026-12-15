#pragma once

#include "Gguf.hpp"

namespace aila::gsq {

// CPU reference for the pinned 35B/A3B MoE. Input is the vector at the FFN
// boundary, after the hyper-connection transform. No residual is added here.
class Qwen4Exp {
public:
    static constexpr size_t Layers = 40, Hidden = 2048, Experts = 256, Used = 8, Intermediate = 512;
    using Vector = std::array<float, Hidden>;
    struct Result {
        std::array<size_t, Used> ids;
        std::array<float, Used> weights;
        float sharedGate;
        Vector output;
    };
    struct Projections {
        const Tensor* gate;
        const Tensor* up;
        const Tensor* down;
    };
    struct Layer {
        const Tensor* router;
        const Tensor* sharedRouter;
        Projections routed;
        Projections shared;
    };

    Qwen4Exp(const std::string& mainPath, const std::string& plePath);
    const Shard& Main() const { return main; }
    const Shard& Ple() const { return ple; }
    const Layer& GetLayer(size_t layer) const { return layers.at(layer); }
    // History is oldest first and includes the current token. Only the last three ids matter.
    Vector LookupNgram(const int* history, size_t count) const;
    Result ForwardMoe(size_t layer, const Vector& input) const;

private:
    Shard main, ple;
    const Tensor* table;
    std::array<int64_t, 3> multipliers;
    std::array<int64_t, 16> offsets, vocab;
    int eos;
    std::array<Layer, Layers> layers;
};

} // namespace aila::gsq
