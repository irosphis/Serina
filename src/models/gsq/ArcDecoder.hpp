#pragma once

#include "ArcMoe.hpp"
#include "SparseAttention.hpp"
#include <vector>

namespace aila::gsq {

class ArcDecoder {
public:
    static constexpr size_t Vocab = 248320;
    using Logits = std::vector<float>;
    struct Options {
        size_t context = 262144;
        size_t slots = 192;
        bool mtp = false;
        bool resident = false;
        bool xmx = false;
    };

    // All GPU resources are destroyed before the caller-owned context and model.
    ArcDecoder(aurex::Context& context, const Qwen4Exp& model, Options options);
    ~ArcDecoder();
    void Reset();
    size_t Position() const;
    // Start a serialized request. Return only a verified, already-consumed
    // prefix, leaving at least the final input token for fresh logits.
    size_t BeginPrompt(const std::vector<int>& ids);
    size_t Capacity() const;
    size_t KvBytes() const;
    ArcMoeLayer::Stats CacheStats() const;

    // Consume one input token. Logits are optional during prompt processing.
    void Step(int token, Logits* logits);
    // Consume an aligned prompt block without producing logits. Leave the final
    // prompt ID to Step or StepGreedy. Returns the number of IDs consumed.
    size_t Prefill(const int* tokens, size_t count);
    int StepGreedy(int token, Logits& scratch);
    // Consume token, plus an optional verified greedy successor. On rejection
    // return -1 and leave the state and next logits exactly as after Step.
    int VerifyGreedy(int token, Logits& next);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace aila::gsq
