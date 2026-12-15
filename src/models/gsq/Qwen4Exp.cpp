#include "Qwen4Exp.hpp"
#include "models/Qwen4ExpNgram.hpp"

#include <algorithm>
#include <cmath>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <numeric>
#include <stdexcept>

namespace aila::gsq {
namespace {
using Model = Qwen4Exp;
#ifdef __linux__
// Limit speculative I/O to the requested pages in the random-access PLE table.
void advise(const Tensor& t, size_t row, size_t count, int advice) {
    static const size_t pagesize = sysconf(_SC_PAGESIZE);
    const auto addr = reinterpret_cast<uintptr_t>(t.Row(row));
    const auto offset = addr % pagesize;
    madvise(reinterpret_cast<void*>(addr - offset), offset + count * t.Stride(), advice);
}
#endif

const Tensor* projection(const Shard& shard, const std::string& name, size_t width,
                         size_t rows, size_t experts = 1) {
    const auto& tensor = shard.Get(name);
    if (tensor.Dims() != Tensor::Shape{width, rows, experts, 1}) {
        throw std::runtime_error("Incorrect GSQ shape for " + name);
    }
    return &tensor;
}

void check_number(const Shard& shard, const std::string& key, uint32_t expected) {
    if (shard.Number(key) != expected) throw std::runtime_error("GSQ mismatch for " + key);
}

template<size_t N>
float dot(const Tensor& t, size_t row, const std::array<float, N>& x, Model::Vector& scratch) {
    t.Decode(row, scratch.data(), N);
    double sum = 0;
    for (size_t i = 0; i < N; ++i) sum += double(scratch[i]) * x[i];
    return static_cast<float>(sum);
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void add_expert(const Model::Projections& w, size_t id, float weight, const Model::Vector& x,
                Model::Vector& out, Model::Vector& scratch) {
    std::array<float, Model::Intermediate> hidden;
    for (size_t i = 0; i < hidden.size(); ++i) {
        const size_t row = id * hidden.size() + i;
        const float gate = dot(*w.gate, row, x, scratch);
        const float up = dot(*w.up, row, x, scratch);
        hidden[i] = gate * sigmoid(gate) * up;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] += weight * dot(*w.down, id * out.size() + i, hidden, scratch);
    }
}
} // namespace

Qwen4Exp::Qwen4Exp(const std::string& mainPath, const std::string& plePath)
    : main(mainPath), ple(plePath) {
    if (main.Architecture() != "qwen4exp" || main.Tensors().size() != 911 || ple.Tensors().size() != 1) {
        throw std::runtime_error("Expected Qwen4Exp 35B GSQ-RCO main and n-gram shards");
    }
    check_number(main, "split.no", 0);
    check_number(ple, "split.no", 1);
    for (const auto* shard : {&main, &ple}) {
        check_number(*shard, "split.count", 2);
        check_number(*shard, "split.tensors.count", 912);
    }
    check_number(main, "qwen4exp.embedding_length", Hidden);
    check_number(main, "qwen4exp.block_count", Layers + 1);
    check_number(main, "qwen4exp.nextn_predict_layers", 1);
    check_number(main, "qwen4exp.expert_count", Experts);
    check_number(main, "qwen4exp.expert_used_count", Used);
    check_number(main, "qwen4exp.expert_feed_forward_length", Intermediate);
    check_number(main, "qwen4exp.expert_shared_feed_forward_length", Intermediate);
    check_number(main, "qwen4exp.ple.ngram_size", 3);
    check_number(main, "qwen4exp.ple.heads_per_ngram", 8);
    check_number(main, "qwen4exp.embedding_length_per_layer_input", 128);
    const char* name = "per_layer_token_embd.weight";
    table = projection(ple, name, 128, 160003584);
    if (main.Tensors().count(name) || table->Type() != Encoding::Q8_0) {
        throw std::runtime_error("Expected separate Q8_0 n-gram table");
    }
#ifdef __linux__
    advise(*table, 0, table->Rows(), MADV_RANDOM);
#endif
    const auto eosId = main.Number("qwen4exp.ple.eos_token_id");
    if (eosId >= 248320) throw std::runtime_error("Bad PLE EOS");
    eos = static_cast<int>(eosId);
    std::copy_n(main.Numbers("qwen4exp.ple.layer_multipliers").begin(), 3, multipliers.begin());
    std::copy_n(main.Numbers("qwen4exp.ple.head_offsets").begin(), 16, offsets.begin());
    std::copy_n(main.Numbers("qwen4exp.ple.head_vocab_sizes").begin(), 16, vocab.begin());
    for (auto m : multipliers) {
        // The shared signed remainder is equivalent to GGUF's unsigned remainder in this range.
        if (!m || m > INT64_MAX / 248319) throw std::runtime_error("Invalid PLE multiplier");
    }
    for (size_t h = 0; h < vocab.size(); ++h) {
        if (!vocab[h] || offsets[h] > int64_t(table->Rows()) - vocab[h])
            throw std::runtime_error("PLE head out of bounds");
    }
    projection(main, "token_embd.weight", Hidden, 248320);
    projection(main, "output.weight", Hidden, 248320);
    for (size_t i = 0; i < layers.size(); ++i) {
        const std::string prefix = "blk." + std::to_string(i) + ".ffn_";
        auto group = [&](const std::string& suffix, size_t count) {
            return Projections{
                projection(main, prefix + "gate" + suffix, Hidden, Intermediate, count),
                projection(main, prefix + "up" + suffix, Hidden, Intermediate, count),
                projection(main, prefix + "down" + suffix, Intermediate, Hidden, count)};
        };
        layers[i] = {projection(main, prefix + "gate_inp.weight", Hidden, Experts),
                     projection(main, prefix + "gate_inp_shexp.weight", Hidden, 1),
                     group("_exps.weight", Experts), group("_shexp.weight", 1)};
    }
}

Qwen4Exp::Vector Qwen4Exp::LookupNgram(const int* history, size_t count) const {
    if (!history || !count) throw std::invalid_argument("Empty GSQ history");
    const int length = int(std::min<size_t>(count, 3));
    const int* tail = history + (count - length);
    for (int i = 0; i < length; ++i) {
        if (tail[i] < 0 || tail[i] >= 248320) throw std::out_of_range("Invalid GSQ token");
    }
    int64_t ids[16];
    ComputeQwen4ExpNgramIds(tail, length, 1, multipliers.data(), vocab.data(), offsets.data(), ids, eos);
#ifdef __linux__
    for (size_t h = 0; h < 16; ++h) advise(*table, ids[h], 1, MADV_WILLNEED);
#endif
    Vector result;
    for (size_t h = 0; h < 16; ++h) table->Decode(ids[h], result.data() + 128*h, 128);
    return result;
}

Qwen4Exp::Route Qwen4Exp::SelectExperts(size_t layer, const Vector& input) const {
    const auto& w = GetLayer(layer);
    Vector scratch;
    Scores scores;
    for (size_t i = 0; i < Experts; ++i) scores[i] = dot(*w.router, i, input, scratch);
    scores.back() = dot(*w.sharedRouter, 0, input, scratch);
    return SelectExperts(scores);
}

Qwen4Exp::Route Qwen4Exp::SelectExperts(const Scores& scores) {
    std::array<size_t, Experts> order;
    std::iota(order.begin(), order.end(), size_t{0});
    for (size_t i = 0; i < Experts; ++i) {
        if (!std::isfinite(scores[i])) throw std::runtime_error("Non-finite GSQ router score");
    }
    std::partial_sort(order.begin(), order.begin() + Used, order.end(), [&](size_t a, size_t b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    // Top-k followed by renormalization is softmax over just the selected logits.
    Route result{};
    float total = 0;
    for (size_t i = 0; i < Used; ++i) {
        result.ids[i] = order[i];
        result.weights[i] = std::exp(scores[order[i]] - scores[order[0]]);
        total += result.weights[i];
    }
    for (float& weight : result.weights) weight /= total;
    if (!std::isfinite(scores.back())) throw std::runtime_error("Non-finite GSQ shared gate");
    result.sharedGate = sigmoid(scores.back());
    return result;
}

Qwen4Exp::Result Qwen4Exp::ForwardMoe(size_t layer, const Vector& input) const {
    const auto& w = GetLayer(layer);
    Vector scratch;
    Result result{SelectExperts(layer, input), {}};
    for (size_t i = 0; i < Used; ++i) {
        add_expert(w.routed, result.ids[i], result.weights[i], input, result.output, scratch);
    }
    add_expert(w.shared, 0, result.sharedGate, input, result.output, scratch);
    return result;
}
} // namespace aila::gsq
