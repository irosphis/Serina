// Optional CPU oracle. Uses the pinned GGML library only in this test target.
#include "models/gsq/Qwen4Exp.hpp"
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

namespace {
using namespace aila::gsq;
using Model = Qwen4Exp;

void check(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Read a second, independent GGUF directory. Always use the oracle's offset,
// block size, row pitch and decoder, including for flattening expert indices.
struct Reference {
    MemoryMappedFile mapping;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf;

    explicit Reference(const char* path)
        : mapping(path), gguf(gguf_init_from_file(path, {true, nullptr}), gguf_free) {
        check(bool(gguf), "GGML failed opening GGUF");
    }

    struct Matrix {
        const uint8_t* data;
        size_t width, rows, planes, stride;
        ggml_type type;
        ggml_to_float_t decode;

        void Read(size_t index, float* out) const {
            if (index >= rows * planes) throw std::out_of_range("Reference row");
            if (type == GGML_TYPE_F32) std::memcpy(out, data + index * stride, stride);
            else decode(data + index * stride, out, width);
        }

        template<class T>
        std::vector<double> Multiply(const T& x, size_t plane = 0) const {
            check(width == x.size() && plane < planes, "Reference shape");
            std::vector<double> y(rows);
            std::vector<float> row(width);
            for (size_t i = 0; i < rows; ++i) {
                Read(plane * rows + i, row.data());
                for (size_t j = 0; j < width; ++j) y[i] += double(row[j]) * x[j];
            }
            return y;
        }
    };

    Matrix Get(const std::string& name) const {
        const auto* ctx = gguf.get();
        const auto id = gguf_find_tensor(ctx, name.c_str());
        check(id >= 0, name);
        const auto* shape = gguf_get_tensor_ne(ctx, id);
        const auto type = gguf_get_tensor_type(ctx, id);
        const auto offset = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, id);
        const auto decode = ggml_get_type_traits(type)->to_float;
        check((type == GGML_TYPE_F32 || decode) && shape[3] == 1, name);
        check(offset <= mapping.size() && gguf_get_tensor_size(ctx, id) <= mapping.size() - offset, name);
        return {mapping.data()+offset, size_t(shape[0]), size_t(shape[1]), size_t(shape[2]),
                ggml_row_size(type, shape[0]), type, decode};
    }

    size_t Compare(const Shard& shard) const {
        check(size_t(gguf_get_n_tensors(gguf.get())) == shard.Tensors().size(), "Tensor count");
        size_t compared = 0;
        for (const auto& [name, tensor] : shard.Tensors()) {
            const auto m = Get(name);
            check(tensor.Dims() == Tensor::Shape{m.width, m.rows, m.planes, 1}
                  && tensor.Stride() == m.stride && uint32_t(tensor.Type()) == uint32_t(m.type), name);
            std::vector<float> expected(m.width), actual(m.width);
            for (const size_t index : {size_t{0}, tensor.Rows()/2, tensor.Rows()-1}) {
                m.Read(index, expected.data());
                tensor.Decode(index, actual.data(), actual.size());
                check(expected == actual, "Different row in " + name + " at " + std::to_string(index));
                compared += m.width;
                if (tensor.Rows() == 1) break;
            }
        }
        return compared;
    }

    void CompareNgram(const Model& model, const Reference& ple) const {
        auto array = [&](const char* key) {
            const auto id = gguf_find_key(gguf.get(), key);
            check(id >= 0 && gguf_get_arr_type(gguf.get(), id) == GGUF_TYPE_UINT64, key);
            return static_cast<const uint64_t*>(gguf_get_arr_data(gguf.get(), id));
        };
        const auto* mul = array("qwen4exp.ple.layer_multipliers");
        const auto* sizes = array("qwen4exp.ple.head_vocab_sizes");
        const auto* offsets = array("qwen4exp.ple.head_offsets");
        const auto table = ple.Get("per_layer_token_embd.weight");
        constexpr int eos = 248044;
        constexpr int history[] = {123, 0, 248319, eos, 42, 45, eos, eos, 124};
        int prev = eos, older = eos;
        for (size_t i = 0; i < std::size(history); ++i) {
            const int token = history[i];
            const auto actual = model.LookupNgram(history, i+1);
            Model::Vector expected;
            const uint64_t bigram = token * mul[0] ^ prev * mul[1];
            for (size_t h = 0; h < 16; ++h) {
                const auto hash = h < 8 ? bigram : (bigram ^ older * mul[2]);
                table.Read(offsets[h] + hash % sizes[h], expected.data() + 128*h);
            }
            check(expected == actual, "PLE vector mismatch");
            older = token == eos ? eos : prev;
            prev = token;
        }
        std::cout << "Exact PLE lookup comparison passed for " << std::size(history) << " tokens\n";
    }

    // FP64 oracle, using whole-matrix multiplies and a full sort.
    double CompareMoe(const Model& model, size_t layer, const Model::Vector& x) const {
        const auto actual = model.ForwardMoe(layer, x);
        const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
        auto scores = Get(prefix + "gate_inp.weight").Multiply(x);
        std::vector<size_t> order(scores.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
        double sum = 0;
        const double peak = scores[order.front()];
        for (auto& score : scores) score = std::exp(score - peak);
        for (size_t i = 0; i < Model::Used; ++i) sum += scores[order[i]];

        auto expert = [&](const std::string& suffix, size_t plane) {
            const auto up = Get(prefix + "up" + suffix).Multiply(x, plane);
            auto gate = Get(prefix + "gate" + suffix).Multiply(x, plane);
            for (size_t i = 0; i < gate.size(); ++i) gate[i] *= up[i] / (1 + std::exp(-gate[i]));
            return Get(prefix + "down" + suffix).Multiply(gate, plane);
        };
        const auto shared = Get(prefix + "gate_inp_shexp.weight").Multiply(x);
        const double gain = 1 / (1 + std::exp(-shared.front()));
        check(std::abs(actual.sharedGate - gain) < 1e-6, prefix + "shared gate");
        auto expected = expert("_shexp.weight", 0);
        for (double& v : expected) v *= gain;
        for (size_t i = 0; i < Model::Used; ++i) {
            const auto id = order[i];
            const double weight = scores[id] / sum;
            check(id == actual.ids[i] && std::abs(actual.weights[i] - weight) < 1e-6, prefix + "router");
            const auto y = expert("_exps.weight", id);
            for (size_t j = 0; j < y.size(); ++j) expected[j] += weight * y[j];
        }
        double maxError = 0;
        for (size_t j = 0; j < expected.size(); ++j) {
            const double error = std::abs(expected[j] - actual.output[j]);
            check(error <= 1e-5 + 1e-5 * std::abs(expected[j]), prefix + "output " + std::to_string(j));
            maxError = std::max(maxError, error);
        }
        return maxError;
    }
};
} // namespace

int main(int argc, char** argv) try {
    check(argc == 3, "Usage: AilaGsqReferenceTests MAIN.gguf NGRAM.gguf");
    Model model(argv[1], argv[2]);
    Reference mainRef(argv[1]), pleRef(argv[2]);
    const auto count = mainRef.Compare(model.Main()) + pleRef.Compare(model.Ple());
    std::cout << "Exact GGML row comparison passed for " << count << " elements" << std::endl;
    mainRef.CompareNgram(model, pleRef);
    double maxError = 0;
    Model::Vector x;
    for (size_t i = 0; i < x.size(); ++i) x[i] = (int((i*37 + 11) % 257) - 128) / 128.0f;
    for (size_t i = 0; i < Model::Layers; ++i) maxError = std::max(maxError, mainRef.CompareMoe(model, i, x));
    std::cout << "MoE comparison passed for " << Model::Layers << " layers, max absolute error " << maxError << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
