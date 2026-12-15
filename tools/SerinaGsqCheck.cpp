#include "models/gsq/Qwen4Exp.hpp"

#include <cstring>
#include <charconv>
#include <cmath>
#include <iostream>
#include <string_view>
#include <vector>

using namespace aila::gsq;

int main(int argc, char** argv) try {
    size_t layer = 0;
    if (argc == 5 && std::string_view(argv[3]) == "--layer") {
        const auto end = argv[4] + std::strlen(argv[4]);
        const auto parsed = std::from_chars(argv[4], end, layer);
        if (parsed.ec != std::errc{} || parsed.ptr != end || layer >= Qwen4Exp::Layers)
            throw std::runtime_error("Expected --layer 0..39");
    } else if (argc != 3) {
        throw std::runtime_error("Usage: SerinaGsqCheck MAIN.gguf NGRAM.gguf [--layer 0..39]");
    }
    Qwen4Exp model(argv[1], argv[2]);
    std::map<Encoding, size_t> types;
    size_t rows = 0, elements = 0;
    std::vector<float> buffer;
    for (const Shard* shard : {&model.Main(), &model.Ple()}) {
        for (const auto& [name, tensor] : shard->Tensors()) {
            ++types[tensor.Type()];
            const size_t width = tensor.Dims()[0];
            if (width > 65536) throw std::runtime_error("Unexpected row width for " + name);
            buffer.resize(width);
            for (const size_t row : {size_t{0}, tensor.Rows()/2, tensor.Rows()-1}) {
                tensor.Decode(row, buffer.data(), width);
                for (float x : buffer) {
                    if (!std::isfinite(x)) throw std::runtime_error("Non-finite sample in " + name);
                }
                ++rows;
                elements += width;
                if (tensor.Rows() == 1) break;
            }
        }
    }
    std::cout << "GSQ-RCO CPU | tensors=" << model.Main().Tensors().size() + model.Ple().Tensors().size()
              << " sampled_rows=" << rows << " elements=" << elements << '\n';
    for (auto [type, count] : types) std::cout << Layout(type).name << '=' << count << ' ';
    std::cout << '\n';
    constexpr int history[] = {123, 0, 248319};
    const auto ngram = model.LookupNgram(history, 3);
    double pleNorm = 0;
    for (float x : ngram) pleNorm += double(x)*x;
    if (!std::isfinite(pleNorm) || pleNorm == 0) throw std::runtime_error("Invalid GSQ n-gram vector");
    std::cout << "PLE vector_l2=" << std::sqrt(pleNorm) << '\n';
    // Deterministic FFN input, independent of the tokenizer and upstream layers.
    Qwen4Exp::Vector input;
    for (size_t i = 0; i < input.size(); ++i) input[i] = (int((i*37 + 11) % 257) - 128) / 128.0f;
    const auto result = model.ForwardMoe(layer, input);
    double norm = 0;
    for (float x : result.output) norm += double(x)*x;
    if (!std::isfinite(norm) || norm == 0) throw std::runtime_error("Invalid GSQ MoE output");
    std::cout << "MoE layer=" << layer << " experts=";
    for (size_t id : result.ids) std::cout << id << ' ';
    std::cout << "shared_gate=" << result.sharedGate << " output_l2=" << std::sqrt(norm) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "GSQ check failed: " << e.what() << '\n';
    return 1;
}
