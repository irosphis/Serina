#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace aila::gsq {

// Text positions use equal M-RoPE section coordinates. Rotate only the first
// 64 entries, with split halves as stored by the Qwen4 GGUF converter.
void RotateText(float* head, size_t position);

// One causal full-attention layer, one sequence. The caller supplies normalized
// Q and K (before RoPE), V, raw pooled-key inputs and normalized index queries.
class SparseAttention {
public:
    static constexpr size_t MaxContext = 1048576;
    static constexpr size_t Pool = 4, Top = 512, Head = 256, Index = 128;
    static constexpr size_t QHeads = 16, KvHeads = 2, IndexHeads = 4;
    static constexpr size_t MaxRows = Pool*Top + Pool-1;
    using Queries = std::array<float, QHeads*Head>;
    using Kv = std::array<float, KvHeads*Head>;
    using IndexKey = std::array<float, Index>;
    using IndexQueries = std::array<float, IndexHeads*Index>;
    struct Mark {
        size_t length;
        IndexKey pending;
    };

    explicit SparseAttention(size_t capacity);
    ~SparseAttention();
    size_t Size() const { return length; }
    size_t AllocatedBytes() const;
    static size_t PayloadBytes(size_t tokens);
    Mark Save() const { return {length, pending}; }
    // The mark must refer to the current prefix of this sequence. Rows past
    // the mark are ignored and overwritten by the next append.
    void Restore(const Mark& mark);
    void Reset();
    void Append(Kv key, const Kv& value, const IndexKey& rawIndex, const IndexKey& indexNorm);
    // Import a complete pool at a time. Index data is consumed on its fourth row.
    void AppendEncoded(const int8_t* k, const int8_t* v, const float* ks, const float* vs, const int8_t* index,
                       float indexScale);
    void Attend(Queries query, IndexQueries indexQuery, Queries& output);
    size_t SelectedCount() const { return selectedCount; }
    size_t SelectedRow(size_t rank) const;

private:
    struct Page;
    struct Score { float value; uint32_t block; };
    static constexpr size_t PageSize = 1024;
    Page& CurrentPage();
    void Select(IndexQueries& queries);
    const size_t capacity;
    size_t length = 0, selectedCount = 0;
    IndexKey pending{};
    std::vector<std::unique_ptr<Page>> pages;
    std::vector<Score> scores;
    std::array<uint32_t, MaxRows> selected{};
};
} // namespace aila::gsq
