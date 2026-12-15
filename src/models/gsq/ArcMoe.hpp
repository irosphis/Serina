#pragma once

#include "Qwen4Exp.hpp"

#include <memory>

namespace aurex {
class Context;
namespace gsq {
struct List;
struct ExpertBatch;
}
} // namespace aurex

namespace aila::gsq {

// One workspace is shared by all layers of a serialized decode stream.
// Context, model and workspace must outlive the corresponding layer instances.
class ArcMoeWorkspace {
public:
    explicit ArcMoeWorkspace(aurex::Context& context);
    ~ArcMoeWorkspace();

private:
    friend class ArcMoeLayer;
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class ArcMoeLayer {
public:
    struct Stats {
        uint64_t calls = 0, hits = 0, misses = 0, evictions = 0, uploadedBytes = 0;
    };

    static size_t RequiredBytes(const Qwen4Exp::Layer& layer, size_t slots);
    ArcMoeLayer(ArcMoeWorkspace& workspace, const Qwen4Exp& model, size_t layer, size_t slots);
    ~ArcMoeLayer();
    Qwen4Exp::Result Forward(const Qwen4Exp::Vector& input);
    void LoadResident();
    void AppendResident(const aurex::gsq::List& list, aurex::gsq::ExpertBatch* batch);
    Stats GetStats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace aila::gsq
