#include "Gguf.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace aila::gsq {
namespace {
static_assert(sizeof(size_t) == 8 && sizeof(float) == 4, "GSQ requires a 64-bit host");

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

size_t product(size_t a, size_t b) {
    require(!b || a <= std::numeric_limits<size_t>::max() / b, "GGUF size overflow");
    return a * b;
}

// Skip tokenizer data in-place. The pinned directory is 11 MB. Bound both
// metadata size and counts before any allocations, even on multi-GB mappings.
class Cursor {
public:
    explicit Cursor(const MemoryMappedFile& file)
        : data(file.data()), limit(std::min<size_t>(file.size(), 64u << 20)) {}

    size_t Position() const { return pos; }

    const uint8_t* Take(size_t count) {
        require(count <= limit - pos, "Truncated or oversized GGUF directory");
        const auto* ptr = data + pos;
        pos += count;
        return ptr;
    }

    template<typename T> T Read() {
        T value;
        std::memcpy(&value, Take(sizeof(T)), sizeof(T));
        return value;
    }

    std::string Name() {
        const auto len = Read<uint64_t>();
        require(len && len <= 1024, "Invalid GGUF name length");
        const auto* p = Take(len);
        require(!std::memchr(p, 0, len), "Embedded NUL in GGUF name");
        return std::string(reinterpret_cast<const char*>(p), len);
    }

    void Skip(uint32_t type) {
        size_t count = 1;
        if (type == 9) { // array of fixed-size scalars or length-prefixed strings
            type = Read<uint32_t>();
            count = Read<uint64_t>();
            require(count <= (1u << 24), "Oversized GGUF array");
        }
        if (type == 8) {
            for (size_t i = 0; i < count; ++i) Take(Read<uint64_t>());
        } else {
            constexpr size_t sizes[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            require(type < 13 && sizes[type], "Unsupported GGUF metadata type");
            Take(product(count, sizes[type]));
        }
    }

private:
    const uint8_t* data;
    size_t limit;
    size_t pos = 0;
};
} // namespace

Tensor::Tensor(Shape shape, Encoding encoding)
    : dims(shape), type(encoding), stride(RowBytes(type, dims[0])),
      rows(product(product(dims[1], dims[2]), dims[3])) {
    require(rows > 0, "Empty GGUF tensor");
    product(rows, stride);
}

const uint8_t* Tensor::Row(size_t index) const {
    if (index >= rows) throw std::out_of_range("GGUF row out of bounds");
    return data + index * stride;
}

void Tensor::Decode(size_t index, float* out, size_t width) const {
    require(width == dims[0], "GGUF row width mismatch");
    DecodeRow(type, Row(index), stride, out, width);
}

Shard::Shard(const std::string& path) : file(path) {
    Cursor in(file);
    require(in.Read<uint32_t>() == 0x46554747 && in.Read<uint32_t>() == 3, "Expected little-endian GGUF v3");
    const auto count = in.Read<uint64_t>();
    const auto keys = in.Read<uint64_t>();
    require(count && count <= 65536 && keys <= 65536, "Invalid GGUF directory counts");

    std::set<std::string> seen;
    size_t alignment = 32;
    for (size_t i = 0; i < keys; ++i) {
        const auto key = in.Name();
        require(seen.insert(key).second, "Duplicate GGUF metadata");
        const auto type = in.Read<uint32_t>();
        if (key == "general.architecture") {
            require(type == 8, "Invalid GGUF architecture");
            architecture = in.Name();
        } else if (key == "general.alignment") {
            require(type == 4, "Invalid GGUF alignment type");
            alignment = in.Read<uint32_t>();
            require(alignment && alignment <= 65536 && !(alignment & (alignment - 1)), "Invalid GGUF alignment");
        } else if (key == "qwen4exp.ple.layer_multipliers" || key == "qwen4exp.ple.head_offsets"
                   || key == "qwen4exp.ple.head_vocab_sizes") {
            require(type == 9 && in.Read<uint32_t>() == 10, "Expected uint64 PLE array");
            const auto length = in.Read<uint64_t>();
            require(length == (key == "qwen4exp.ple.layer_multipliers" ? 3 : 16), "Bad PLE array length");
            auto& values = arrays[key];
            for (size_t j = 0; j < length; ++j) {
                const auto value = in.Read<uint64_t>();
                require(value <= INT64_MAX, "Invalid PLE parameter");
                values.push_back(static_cast<int64_t>(value));
            }
        } else if (type == 2 || type == 4 || type == 5) {
            numbers.emplace(key, type == 2 ? in.Read<uint16_t>() : in.Read<uint32_t>());
        } else {
            in.Skip(type);
        }
    }

    std::vector<std::pair<size_t, Tensor*>> offsets;
    offsets.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto name = in.Name();
        const auto rank = in.Read<uint32_t>();
        Tensor::Shape shape{1,1,1,1};
        require(rank >= 1 && rank <= shape.size(), "Invalid GGUF rank");
        for (size_t j = 0; j < rank; ++j) shape[j] = in.Read<uint64_t>();
        const auto type = static_cast<Encoding>(in.Read<uint32_t>());
        const auto offset = in.Read<uint64_t>();
        require(offset % alignment == 0, "Unaligned GGUF tensor");
        auto entry = tensors.emplace(name, Tensor(shape, type));
        require(entry.second, "Duplicate GGUF tensor");
        offsets.emplace_back(offset, &entry.first->second);
    }

    const size_t start = (in.Position() + alignment - 1) & ~(alignment - 1);
    require(start <= file.size(), "Missing GGUF data");
    const size_t available = file.size() - start;
    std::sort(offsets.begin(), offsets.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t end = 0;
    for (const auto& [offset, t] : offsets) {
        const size_t bytes = t->rows * t->stride;
        require(offset >= end && offset <= available && bytes <= available - offset,
                "Overlapping or truncated GGUF tensor");
        t->data = file.data() + start + offset;
        end = offset + bytes;
    }
}

const Tensor& Shard::Get(const std::string& name) const {
    const auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("Missing GGUF tensor " + name);
    return it->second;
}

uint32_t Shard::Number(const std::string& key) const {
    const auto it = numbers.find(key);
    if (it == numbers.end()) throw std::runtime_error("Missing GGUF number " + key);
    return it->second;
}

const std::vector<int64_t>& Shard::Numbers(const std::string& key) const {
    const auto it = arrays.find(key);
    if (it == arrays.end()) throw std::runtime_error("Missing GGUF array " + key);
    return it->second;
}
} // namespace aila::gsq
