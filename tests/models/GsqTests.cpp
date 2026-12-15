#include "models/gsq/Gguf.hpp"
#include "models/gsq/ExpertSlots.hpp"
#include "models/Qwen4ExpNgram.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace aila::gsq;
using Bytes = std::vector<uint8_t>;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template<class F> void rejects(F fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Expected rejection");
}

void test_blocks() {
    // Sums from ggml b13304 dequantize_row_* for the byte sequence below.
    // The second checksum detects permutations across lanes and scale groups.
    struct Case { Encoding type; size_t bytes; double sum, weighted; };
    constexpr Case cases[] = {
        {Encoding::Q8_0, 34, 160, 8192},
        {Encoding::Q4_K, 144, 61600, 7715824},
        {Encoding::Q5_K, 176, 139040, 15945008},
        {Encoding::Q6_K, 210, -26680, -1262912},
        {Encoding::IQ1_M, 56, 251, 20015},
        {Encoding::IQ2_XXS, 66, -713.875, -44323.375},
        {Encoding::IQ2_XS, 74, 2019.25, 174848.375},
        {Encoding::IQ2_S, 82, -1388.75, -134907.5},
        {Encoding::IQ3_XXS, 98, -2590, -402225.5},
        {Encoding::IQ3_S, 110, -3500, -430194},
        {Encoding::IQ4_XS, 136, -20193, -4269113},
    };
    for (const auto& item : cases) {
        const auto type = item.type;
        const auto bytes = item.bytes;
        const size_t width = type == Encoding::Q8_0 ? 32 : 256;
        check(RowBytes(type, width) == bytes, "Block size");
        Bytes raw(1 + 2*bytes);
        auto* p = raw.data() + 1; // deliberately unaligned
        for (size_t i = 0; i < bytes; ++i) p[i] = uint8_t(i*73 + 19 + i*i*7);
        if (type == Encoding::IQ1_M) {
            for (int i = 0; i < 4; ++i) p[49+2*i] = (p[49+2*i] & 15) | (((0x3c00 >> (4*i)) & 15) << 4);
        } else {
            const size_t off = type == Encoding::Q6_K ? 208 : 0;
            p[off] = 0;
            p[off+1] = 0x3c;
        }
        if (type == Encoding::Q4_K || type == Encoding::Q5_K) {
            p[2] = 0;
            p[3] = 0x38;
        }
        std::copy_n(p, bytes, p + bytes);
        std::vector<float> out(width * 2);
        DecodeRow(type, p, bytes*2, out.data(), out.size());
        for (size_t offset : {size_t{0}, width}) {
            double total = 0, ordered = 0;
            for (size_t i = 0; i < width; ++i) {
                total += out[offset+i];
                ordered += (i+1) * double(out[offset+i]);
            }
            check(total == item.sum && ordered == item.weighted, Layout(type).name);
        }
        rejects([&] { DecodeRow(type, p, bytes-1, out.data(), width); });
        rejects([&] { RowBytes(type, width-1); });
    }

    float out[32];
    const uint8_t f32[]{0,0,128,63,0,0,0,192};
    DecodeRow(Encoding::F32, f32, sizeof(f32), out, 2);
    check(out[0] == 1 && out[1] == -2, "F32");
    const uint8_t bf16[]{128,63,0,192};
    DecodeRow(Encoding::BF16, bf16, sizeof(bf16), out, 2);
    check(out[0] == 1 && out[1] == -2, "BF16");
    uint8_t q8[34]{1,0,255};
    DecodeRow(Encoding::Q8_0, q8, sizeof(q8), out, 32);
    check(out[0] == -0x1p-24f, "Subnormal FP16 scale");
    q8[1] = 0x7c;
    DecodeRow(Encoding::Q8_0, q8, sizeof(q8), out, 32);
    check(std::isnan(out[0]), "NaN FP16 scale");
    rejects([] { RowBytes(Encoding::F32, SIZE_MAX); });
    rejects([] { Layout(static_cast<Encoding>(31)); });
}

template<typename T> void put(Bytes& data, T value) {
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    data.insert(data.end(), p, p + sizeof(T));
}

void name(Bytes& data, const std::string& text) {
    put<uint64_t>(data, text.size());
    data.insert(data.end(), text.begin(), text.end());
}

Bytes fixture(uint64_t offset = 64, const std::string& second = "b", uint64_t rows = 2) {
    Bytes data{'G','G','U','F'};
    put<uint32_t>(data, 3);
    put<uint64_t>(data, 2);
    put<uint64_t>(data, 4);
    name(data, "general.architecture"); put<uint32_t>(data, 8); name(data, "qwen4exp");
    name(data, "general.alignment"); put<uint32_t>(data, 4); put<uint32_t>(data, 64);
    name(data, "split.no"); put<uint32_t>(data, 2); put<uint16_t>(data, 0);
    name(data, "tokens"); put<uint32_t>(data, 9); put<uint32_t>(data, 8);
    put<uint64_t>(data, 2); name(data, "abc"); name(data, "");
    auto tensor = [&](const std::string& key, uint64_t start) {
        name(data, key); put<uint32_t>(data, 3);
        put<uint64_t>(data, 2); put<uint64_t>(data, rows); put<uint64_t>(data, 2);
        put<uint32_t>(data, 0); put<uint64_t>(data, start);
    };
    tensor(second, offset);
    tensor("a", 0); // directory order differs from storage order
    while (data.size() % 64) data.push_back(0);
    for (int i = 0; i < 24; ++i) put<float>(data, float(i));
    return data;
}

struct Temp {
    std::filesystem::path dir = std::filesystem::temp_directory_path() /
        ("serina-gguf-" + std::to_string(std::random_device{}()));
    std::string path = (dir / "test.gguf").string();
    Temp() { check(std::filesystem::create_directory(dir), "Temporary directory"); }
    ~Temp() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        std::filesystem::remove(dir, ec);
    }
    void Write(const Bytes& data) const {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), data.size());
        check(bool(file), "Writing GGUF fixture");
    }
};

void test_reader() {
    Temp file;
    auto data = fixture();
    file.Write(data);
    {
        Shard shard(file.path);
        check(shard.Architecture() == "qwen4exp" && shard.Number("split.no") == 0, "Metadata");
        const auto& b = shard.Get("b");
        float row[2];
        b.Decode(3, row, 2);
        check(row[0] == 22 && row[1] == 23 && b.Rows() == 4, "3D tensor row order");
        rejects([&] { b.Decode(4, row, 2); });
        rejects([&] { b.Decode(0, row, 1); });
        rejects([&] { shard.Get("missing"); });
        rejects([&] { shard.Numbers("missing"); });
    }
    auto bad = [&](const Bytes& bytes) {
        file.Write(bytes);
        rejects([&] { Shard invalid(file.path); });
    };
    bad(fixture(0)); // overlap
    bad(fixture(63)); // alignment
    bad(fixture(64, "a")); // duplicate
    bad(fixture(64, "b", SIZE_MAX)); // shape overflow
    bad(fixture(64, "b", 0));
    bad(fixture(UINT64_MAX-63));
    data.pop_back();
    bad(data);
    data.resize(31);
    bad(data);
    bad({});
}

void test_slots() {
    rejects([] { ExpertSlots tooFew(7); });
    rejects([] { ExpertSlots tooMany(257); });
    ExpertSlots cache(9);
    auto initial = cache.Reserve({0,1,2,3,4,5,6,7});
    check(initial.evictions == 0 && std::count(initial.upload.begin(), initial.upload.end(), true) == 8, "Empty slots");
    auto next = cache.Reserve({8,1,2,3,4,5,6,7});
    check(next.upload[0] && next.evictions == 0, "Free slot");
    // 0 is oldest, but it is required by the last rank. Evict 7 instead.
    auto update = cache.Reserve({9,1,2,3,4,5,6,0});
    check(update.evictions == 1 && update.upload[0] && !update.upload[7]
          && update.slots[7] == initial.slots[0] && update.slots[0] == initial.slots[7], "Route protection");
    rejects([&] { cache.Reserve({0,1,2,3,4,5,6,6}); });
    rejects([&] { cache.Reserve({256,1,2,3,4,5,6,7}); });
    auto warm = cache.Reserve({0,6,5,4,3,2,1,9});
    check(!warm.evictions && std::count(warm.upload.begin(), warm.upload.end(), true) == 0, "Reordered hot route");
}

void test_ngram() {
    const int tokens[] = {5, 7, 9, 1};
    const int64_t mul[] = {1, 2, 4};
    std::array<int64_t, 16> sizes, offsets;
    sizes.fill(101);
    for (int i = 0; i < 16; ++i) offsets[i] = 101*i;
    int64_t ids[64], tail[16];
    aila::ComputeQwen4ExpNgramIds(tokens, 4, 4, mul, sizes.data(), offsets.data(), ids, 9);
    aila::ComputeQwen4ExpNgramIds(tokens, 4, 1, mul, sizes.data(), offsets.data(), tail, 9);
    check(ids[0] == (5^18) && ids[8] == 808 + (5^18^36), "PLE initial padding");
    check(ids[40] == 808 + (9^14^20), "Current EOS retains predecessors");
    check(ids[56] == 808 + (1^18^36) && std::equal(tail, tail+16, ids+48), "Previous EOS resets history");
}
} // namespace

int main() try {
    test_blocks();
    test_reader();
    test_ngram();
    test_slots();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
