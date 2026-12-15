#pragma once

#include "Gguf.hpp"

#include <memory>

namespace aurex {
class Context;
namespace gsq {
struct List;
}
} // namespace aurex

namespace aila::gsq {

// Shared staging and activation buffers for synchronous, serialized projections.
class ArcLinearWorkspace {
public:
    explicit ArcLinearWorkspace(aurex::Context& context);
    ~ArcLinearWorkspace();

private:
    friend class ArcLinear;
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class ArcLinear {
public:
    ArcLinear(ArcLinearWorkspace& workspace, const Tensor& matrix, size_t inputs, size_t outputs);
    ~ArcLinear();
    void Append(const aurex::gsq::List& list, const float* x, float* y) const;
    void Apply(const float* x, float* y) const;
    void ApplyPair(const float* x0, const float* x1, float* y0, float* y1) const;
    template<size_t K, size_t N>
    void Apply(const std::array<float,K>& x, std::array<float,N>& y) const {
        if (K != inputs || N != outputs) throw std::invalid_argument("Arc projection dimensions");
        Apply(x.data(), y.data());
    }

private:
    size_t inputs, outputs;
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace aila::gsq
