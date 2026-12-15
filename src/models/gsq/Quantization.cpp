// Block layouts and decoding adapted from ggml-org/llama.cpp b13304,
// ggml/src/ggml-quants.c (MIT, see third_party/ggml/LICENSE).
#include "Quantization.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace aila::gsq {
namespace {
#include "ggml/iq_tables.inc"

// Unaligned loads are common in GGUF blocks, including within IQ1_M.
template<typename T>
T load(const uint8_t* ptr) {
    T value;
    std::memcpy(&value, ptr, sizeof(T));
    return value;
}

float as_float(uint32_t bits) {
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float half(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 31;
    const uint32_t frac = h & 1023;
    if (!exp) return (sign ? -0x1p-24f : 0x1p-24f) * frac;
    return as_float(sign | ((exp == 31 ? 255 : exp + 112) << 23) | (frac << 13));
}

int nibble(uint8_t value, int index) {
    return (value >> (4 * (index & 1))) & 15;
}

void decode_k45(const uint8_t* p, float* dst, bool five) {
    const float d = half(load<uint16_t>(p));
    const float minimum = half(load<uint16_t>(p + 2));
    const auto* s = p + 4;
    const auto* low = p + (five ? 48 : 16);
    for (int g = 0; g < 8; ++g) {
        const int scale = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
        const int bias = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
        for (int j = 0; j < 32; ++j) {
            const int high = five ? ((p[16+j] >> g) & 1) << 4 : 0;
            const int q = high | nibble(low[32*(g/2)+j], g);
            dst[32*g+j] = (d * scale) * q - minimum * bias;
        }
    }
}

void decode_k6(const uint8_t* p, float* dst) {
    const float d = half(load<uint16_t>(p + 208));
    for (int i = 0; i < 256; ++i) {
        const int group = (i / 32) & 3;
        const int low = nibble(p[64*(i/128) + i%64], group / 2);
        const int high = (p[128 + 32*(i/128) + i%32] >> (group*2)) & 3;
        const int scale = load<int8_t>(p + 192 + i/16);
        dst[i] = d * scale * ((low | high << 4) - 32);
    }
}

void decode_iq1_m(const uint8_t* p, float* dst) {
    // The four top nibbles of the scale words form one FP16 multiplier.
    uint16_t words[4], bits = 0;
    for (int i = 0; i < 4; ++i) {
        words[i] = load<uint16_t>(p + 48 + 2*i);
        bits |= (words[i] >> 12) << (4*i);
    }
    const float d = half(bits);
    for (int g = 0; g < 32; ++g) {
        const int scale = (words[g / 8] >> (3*((g/2)%4))) & 7;
        const int hi = nibble(p[32 + g/2], g);
        const uint64_t grid = iq1s_grid[p[g] | (hi & 7) << 8];
        const float delta = hi & 8 ? -0.125f : 0.125f;
        for (int j = 0; j < 8; ++j) {
            const int q = static_cast<int8_t>(grid >> (8*j));
            dst[8*g+j] = d * (2*scale+1) * (q + delta);
        }
    }
}

// Each IQ2/IQ3 codebook entry supplies eight magnitudes, or two groups of four.
// The formats differ in where they store the upper index bits, signs and scales.
template<Encoding type>
void decode_iq23(const uint8_t* p, float* dst) {
    const float d = half(load<uint16_t>(p));
    const auto* q = p + 2;
    for (int g = 0; g < 32; ++g) {
        const int b = g / 4, lane = g % 4;
        uint64_t grid;
        unsigned signs;
        float scale;
        if constexpr (type == Encoding::IQ2_XXS || type == Encoding::IQ3_XXS) {
            const auto* flags = q + (type == Encoding::IQ2_XXS ? 8*b + 4 : 64 + 4*b);
            const uint32_t packed = load<uint32_t>(flags);
            signs = ksigns_iq2xs[(packed >> (7*lane)) & 127];
            scale = d * (0.5f + (packed >> 28)) * (type == Encoding::IQ2_XXS ? 0.25f : 0.5f);
            if constexpr (type == Encoding::IQ2_XXS) {
                grid = iq2xxs_grid[q[8*b + lane]];
            } else {
                grid = iq3xxs_grid[q[2*g]] | (uint64_t(iq3xxs_grid[q[2*g+1]]) << 32);
            }
        } else if constexpr (type == Encoding::IQ2_XS) {
            const auto code = load<uint16_t>(q + 2*g);
            grid = iq2xs_grid[code & 511];
            signs = ksigns_iq2xs[code >> 9];
            scale = d * (0.5f + nibble(q[64+b], lane/2)) * 0.25f;
        } else if constexpr (type == Encoding::IQ2_S) {
            grid = iq2s_grid[q[g] | (((q[64+b] >> (2*lane)) & 3) << 8)];
            signs = q[32+g];
            scale = d * (0.5f + nibble(q[72+b], lane/2)) * 0.25f;
        } else {
            static_assert(type == Encoding::IQ3_S);
            const int hi = q[64+b] >> (2*lane);
            grid = iq3s_grid[q[2*g] | ((hi & 1) << 8)]
                 | (uint64_t(iq3s_grid[q[2*g+1] | ((hi & 2) << 7)]) << 32);
            signs = q[72+g];
            scale = d * (1 + 2*nibble(q[104+b/2], b));
        }
        for (int j = 0; j < 8; ++j) {
            const int magnitude = (grid >> (8*j)) & 255;
            dst[8*g+j] = scale * (signs & (1u << j) ? -magnitude : magnitude);
        }
    }
}

void decode_iq4_xs(const uint8_t* p, float* dst) {
    const float d = half(load<uint16_t>(p));
    const auto high = load<uint16_t>(p + 2);
    for (int g = 0; g < 8; ++g) {
        const int scale = nibble(p[4+g/2], g) | (((high >> (2*g)) & 3) << 4);
        for (int i = 0; i < 32; ++i) {
            const int code = nibble(p[8 + 16*g + i%16], i/16);
            dst[32*g+i] = d * (scale - 32) * kvalues_iq4nl[code];
        }
    }
}
} // namespace

// Separate codes from scales without rounding or requantizing any weights.
void SplitCodes(Encoding type, const uint8_t* src, size_t count, int8_t* codes, float* scales) {
    const auto layout = Layout(type);
    if (count % layout.elements) throw std::invalid_argument("Partial projection block");
    for (size_t off = 0; off < count; off += layout.elements, src += layout.bytes) {
        if (type == Encoding::Q8_0) {
            *scales++ = half(load<uint16_t>(src));
            std::memcpy(codes + off, src + 2, 32);
        } else if (type == Encoding::Q6_K) {
            const float d = half(load<uint16_t>(src + 208));
            for (int g = 0; g < 16; ++g) *scales++ = d * load<int8_t>(src + 192 + g);
            for (int g = 0; g < 8; ++g) {
                for (int j = 0; j < 32; ++j) {
                    const int lo = nibble(src[32 * ((g / 4) * 2 + g % 2) + j], g / 2);
                    const int hi = (src[128 + 32 * (g / 4) + j] >> (2 * (g % 4))) & 3;
                    codes[off + 32 * g + j] = (lo | (hi << 4)) - 32;
                }
            }
        } else if (type == Encoding::IQ4_XS) {
            const float d = half(load<uint16_t>(src));
            const int high = load<uint16_t>(src + 2);
            for (int g = 0; g < 8; ++g) {
                const int scale = nibble(src[4 + g / 2], g) | (((high >> (2 * g)) & 3) << 4);
                *scales++ = d * (scale - 32);
                for (int j = 0; j < 32; ++j)
                    codes[off + 32 * g + j] = kvalues_iq4nl[nibble(src[8 + 16 * g + j % 16], j / 16)];
            }
        } else
            throw std::invalid_argument("Unsupported split projection");
    }
}

BlockLayout Layout(Encoding type) {
    switch (type) {
        case Encoding::F32:     return {"F32", 1, 4};
        case Encoding::BF16:    return {"BF16", 1, 2};
        case Encoding::Q8_0:    return {"Q8_0", 32, 34};
        case Encoding::Q4_K:    return {"Q4_K", 256, 144};
        case Encoding::Q5_K:    return {"Q5_K", 256, 176};
        case Encoding::Q6_K:    return {"Q6_K", 256, 210};
        case Encoding::IQ1_M:   return {"IQ1_M", 256, 56};
        case Encoding::IQ2_XXS: return {"IQ2_XXS", 256, 66};
        case Encoding::IQ2_XS:  return {"IQ2_XS", 256, 74};
        case Encoding::IQ2_S:   return {"IQ2_S", 256, 82};
        case Encoding::IQ3_XXS: return {"IQ3_XXS", 256, 98};
        case Encoding::IQ3_S:   return {"IQ3_S", 256, 110};
        case Encoding::IQ4_XS:  return {"IQ4_XS", 256, 136};
    }
    throw std::runtime_error("Unsupported GGML type " + std::to_string(uint32_t(type)));
}

size_t RowBytes(Encoding type, size_t width) {
    const auto block = Layout(type);
    if (!width || width % block.elements ||
        width / block.elements > std::numeric_limits<size_t>::max() / block.bytes) {
        throw std::runtime_error(std::string("Invalid row width for ") + block.name);
    }
    return width / block.elements * block.bytes;
}

void DecodeRow(Encoding type, const uint8_t* src, size_t bytes, float* dst, size_t width) {
    if (!src || !dst || bytes != RowBytes(type, width)) throw std::runtime_error("Bad GSQ row buffer");
    if (type == Encoding::F32) {
        std::memcpy(dst, src, bytes);
        return;
    }
    if (type == Encoding::BF16) {
        for (size_t i = 0; i < width; ++i) dst[i] = as_float(uint32_t(load<uint16_t>(src + 2*i)) << 16);
        return;
    }
    const auto block = Layout(type);
    for (size_t i = 0; i < width; i += block.elements, src += block.bytes, dst += block.elements) {
        switch (type) {
            case Encoding::Q8_0: {
                const float d = half(load<uint16_t>(src));
                for (int j = 0; j < 32; ++j) dst[j] = d * load<int8_t>(src + 2 + j);
                break;
            }
            case Encoding::Q4_K: decode_k45(src, dst, false); break;
            case Encoding::Q5_K: decode_k45(src, dst, true); break;
            case Encoding::Q6_K: decode_k6(src, dst); break;
            case Encoding::IQ1_M: decode_iq1_m(src, dst); break;
            case Encoding::IQ2_XXS: decode_iq23<Encoding::IQ2_XXS>(src, dst); break;
            case Encoding::IQ2_XS: decode_iq23<Encoding::IQ2_XS>(src, dst); break;
            case Encoding::IQ2_S: decode_iq23<Encoding::IQ2_S>(src, dst); break;
            case Encoding::IQ3_XXS: decode_iq23<Encoding::IQ3_XXS>(src, dst); break;
            case Encoding::IQ3_S: decode_iq23<Encoding::IQ3_S>(src, dst); break;
            case Encoding::IQ4_XS: decode_iq4_xs(src, dst); break;
            default: throw std::logic_error("Unhandled GSQ encoding");
        }
    }
}
} // namespace aila::gsq
