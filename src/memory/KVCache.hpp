#pragma once

#include "../core/Context.hpp"
#include "../core/Tensor.hpp"
#include "engine/Types.hpp"
#include <vector>

// ============================================================
// Key and value caches for all layers
// Each tensor has shape [num_kv_heads, max_seq_len, head_dim].
// ============================================================
class KVCache {
public:
    KVCache() = default;

    // Preallocate GPU storage for all layers.
    void init(Context& ctx,
              const Qwen3Config& config,
              int max_seq_len,
              const char* kv_quant_env = nullptr);

    // Use the KV quantization setting from the resolved ExecutionPolicy.
    void init_with_quantized(Context& ctx,
                             const Qwen3Config& config,
                             int max_seq_len,
                             bool quantized);

    // Access a layer's K/V tensors.
    Tensor& k_cache(int layer_idx) { return layers_[layer_idx].k; }
    Tensor& v_cache(int layer_idx) { return layers_[layer_idx].v; }

    // Current cache length.
    int current_length() const { return current_len_; }

    // Advance the length after appending tokens.
    void advance(int seq_len) { current_len_ += seq_len; }

    // Reset for a new conversation.
    void reset() { current_len_ = 0; }

    // Truncate the cache when removing reasoning from prior turns.
    void truncate(int new_len) {
        if (new_len < current_len_) {
            current_len_ = new_len;
        }
    }

    int max_length() const { return max_len_; }
    bool quantized() const { return quantized_; }

private:
    struct LayerCache {
        Tensor k;  // [num_kv_heads, max_seq_len, head_dim]
        Tensor v;  // [num_kv_heads, max_seq_len, head_dim]
    };

    std::vector<LayerCache> layers_;
    int current_len_ = 0;
    int max_len_ = 0;
    int num_kv_heads_ = 0;
    int head_dim_ = 0;
    bool quantized_ = false;
};
