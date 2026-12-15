#pragma once

#include <cstdint>

namespace aila {

// Shared PLE hash for the 16 bigram/trigram heads. Only the preceding EOS
// resets context. The current EOS still gets its own context-dependent row.
inline void ComputeQwen4ExpNgramIds(
    const int* token_history,
    int total_tokens,
    int num_tokens,
    const int64_t* layer_multipliers,
    const int64_t* vocab_sizes,
    const int64_t* offsets,
    int64_t* out_ids,
    int eos_token_id) {

    constexpr int HEADS_PER_NGRAM = 8;
    constexpr int NUM_HEADS = 2 * HEADS_PER_NGRAM;
    if (total_tokens <= 0 || num_tokens <= 0) return;

    int last_eos = -1;
    const int start_t = total_tokens - num_tokens;

    for (int i = 0; i < total_tokens; ++i) {
        const int prev_eos = last_eos;
        if (token_history[i] == eos_token_id) {
            last_eos = i;
        }
        if (i < start_t) continue;

        const int t = i - start_t;
        const int segment_start = prev_eos + 1;
        const int pos_in_segment = i - segment_start;

        const int64_t s0 = token_history[i];
        const int64_t s1 = (pos_in_segment >= 1 && i >= 1) ? token_history[i - 1] : eos_token_id;
        const int64_t s2 = (pos_in_segment >= 2 && i >= 2) ? token_history[i - 2] : eos_token_id;

        const uint64_t m0_u = static_cast<uint64_t>(s0) * static_cast<uint64_t>(layer_multipliers[0]);
        const uint64_t m1_u = static_cast<uint64_t>(s1) * static_cast<uint64_t>(layer_multipliers[1]);
        const uint64_t m2_u = static_cast<uint64_t>(s2) * static_cast<uint64_t>(layer_multipliers[2]);

        const int64_t m0 = static_cast<int64_t>(m0_u);
        const int64_t m1 = static_cast<int64_t>(m1_u);
        const int64_t m2 = static_cast<int64_t>(m2_u);

        const int64_t mixed2 = m0 ^ m1;
        const int64_t mixed3 = m0 ^ m1 ^ m2;

        int64_t* row = out_ids + t * NUM_HEADS;

        for (int h = 0; h < HEADS_PER_NGRAM; ++h) {
            int64_t rem = mixed2 % vocab_sizes[h];
            if (rem < 0) rem += vocab_sizes[h];
            row[h] = rem + offsets[h];
        }
        for (int h = HEADS_PER_NGRAM; h < NUM_HEADS; ++h) {
            int64_t rem = mixed3 % vocab_sizes[h];
            if (rem < 0) rem += vocab_sizes[h];
            row[h] = rem + offsets[h];
        }
    }
}

} // namespace aila
