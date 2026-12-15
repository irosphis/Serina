#pragma once

#include "Quantization.hpp"
#include "utils/MemoryMappedFile.hpp"

#include <array>
#include <map>
#include <string>
#include <vector>

namespace aila::gsq {

// Non-owning, read-only view. Row indices flatten dimensions 1..3 in GGML order.
class Tensor {
public:
    using Shape = std::array<size_t, 4>;
    const Shape& Dims() const { return dims; }
    Encoding Type() const { return type; }
    size_t Rows() const { return rows; }
    size_t Stride() const { return stride; }
    const uint8_t* Row(size_t index) const;
    void Decode(size_t index, float* out, size_t width) const;

private:
    friend class Shard;
    Tensor(Shape shape, Encoding encoding);
    Shape dims;
    Encoding type;
    size_t stride;
    size_t rows;
    const uint8_t* data = nullptr;
};

// GGUF v3 subset for the pinned two-shard GSQ checkpoint. Views expire with the mapping.
class Shard {
public:
    explicit Shard(const std::string& path);
    const std::map<std::string, Tensor>& Tensors() const { return tensors; }
    const Tensor& Get(const std::string& name) const;
    const std::string& Architecture() const { return architecture; }
    uint32_t Number(const std::string& key) const;
    const std::vector<int64_t>& Numbers(const std::string& key) const;

private:
    MemoryMappedFile file;
    std::map<std::string, Tensor> tensors;
    std::map<std::string, uint32_t> numbers;
    std::map<std::string, std::vector<int64_t>> arrays;
    std::string architecture;
};

} // namespace aila::gsq
