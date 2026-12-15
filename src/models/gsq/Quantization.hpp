#pragma once

#include <cstddef>
#include <cstdint>

namespace aila::gsq {

// GGML type ids on disk. Keep the per-tensor encoding through expert staging.
enum class Encoding : uint32_t {
    F32 = 0, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ3_S = 21,
    IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, BF16 = 30
};

struct BlockLayout {
    const char* name;
    size_t elements;
    size_t bytes;
};

void SplitCodes(Encoding type, const uint8_t* src, size_t count, int8_t* codes, float* scales);
BlockLayout Layout(Encoding type);
size_t RowBytes(Encoding type, size_t width);
void DecodeRow(Encoding type, const uint8_t* src, size_t bytes, float* dst, size_t width);

} // namespace aila::gsq
