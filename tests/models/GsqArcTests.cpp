#include "models/gsq/ArcMoe.hpp"
#include "models/gsq/ArcLinear.hpp"
#include <set>
#include <vector>

#include <aurex/context.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

namespace {
using namespace aila::gsq;
using Model = Qwen4Exp;
using Clock = std::chrono::steady_clock;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

float cast(float v) { return float(aurex::bf16(v)); }

// Mirror only the BF16 rounding boundaries. Weights, lookup tables, projections
// and accumulation use the independent host decoder and scalar FP32 arithmetic.
template<size_t N>
float dot(const Tensor& w, size_t row, const std::array<float,N>& input) {
    std::array<float,N> decoded;
    w.Decode(row, decoded.data(), N);
    float sum = 0;
    for (size_t j = 0; j < N; ++j) sum += cast(decoded[j]) * input[j];
    return sum;
}

Model::Vector reference(const Model& model, size_t layer, const Model::Vector& input, const Model::Route& route) {
    Model::Vector x{}, sum{};
    std::transform(input.begin(), input.end(), x.begin(), cast);
    for (size_t rank = 0; rank <= Model::Used; ++rank) {
        const bool shared = rank == Model::Used;
        const auto& w = shared ? model.GetLayer(layer).shared : model.GetLayer(layer).routed;
        const size_t id = shared ? 0 : route.ids[rank];
        const float weight = shared ? route.sharedGate : route.weights[rank];
        std::array<float, Model::Intermediate> mid;
        for (size_t i = 0; i < mid.size(); ++i) {
            const float gate = dot(*w.gate, id*mid.size()+i, x);
            const float up = dot(*w.up, id*mid.size()+i, x);
            mid[i] = cast(gate * up / (1 + std::exp(-gate)));
        }
        for (size_t i = 0; i < sum.size(); ++i) sum[i] += weight * dot(*w.down, id*sum.size()+i, mid);
    }
    return sum;
}

struct Metrics {
    double squared = 0, energy = 0;
    double maxError = 0;
    size_t count = 0;

    void Compare(const Model::Vector& a, const Model::Vector& b) {
        for (size_t i = 0; i < a.size(); ++i) {
            const double error = std::abs(double(a[i]) - b[i]);
            check(std::isfinite(error), "Non-finite Arc output");
            maxError = std::max(maxError, error);
            squared += error*error;
            energy += double(b[i])*b[i];
            ++count;
        }
    }
    double Relative() const { return std::sqrt(squared / energy); }
};

void check_projections(aurex::Context& ctx, const Model& model) {
    ArcLinearWorkspace workspace(ctx);
    std::set<Encoding> tested;
    size_t values = 0;
    double maxError = 0;
    for (const auto& [name, tensor] : model.Main().Tensors()) {
        const auto k = tensor.Dims()[0], n = tensor.Rows();
        if (k < 256 || n == 1 || tensor.Dims()[2] != 1 || tensor.Type() == Encoding::F32 ||
            name == "token_embd.weight" || name.find("blk.40.") == 0) continue;
        if (!tested.insert(tensor.Type()).second && name != "output.weight") continue;
        ArcLinear matrix(workspace, tensor, k, n);
        std::vector<float> x(k), row(k), y(n);
        for (size_t i = 0; i < k; ++i) x[i] = (int((i*37+11)%257)-128)/139.f;
        matrix.Apply(x.data(), y.data());
        if (name == "output.weight") {
            std::vector<float> x2(x.rbegin(),x.rend()), y2(n), a(n), b(n);
            matrix.Apply(x2.data(),y2.data());
            matrix.ApplyPair(x.data(),x2.data(),a.data(),b.data());
            check(a == y && b == y2, "Two-position verification must match single projections");
        }
        for (size_t r = 0; r < n; ++r) {
            tensor.Decode(r, row.data(), k);
            double ref = 0;
            for (size_t c = 0; c < k; ++c) ref += double(x[c])*row[c];
            const double diff = std::abs(y[r]-ref);
            check(diff < 1e-4 + std::abs(ref)*1e-5, "Dense projection mismatch: " + name);
            maxError = std::max(maxError, diff);
        }
        values += n;
    }
    check(tested.size() == 6, "Missing dense GSQ format");
    std::cout << "Dense formats=" << tested.size() << " outputs=" << values
              << " max_abs=" << maxError << std::endl;
}

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
} // namespace

int main(int argc, char** argv) try {
    const bool bench = argc > 3 && std::string(argv[argc-1]) == "--bench";
    if (bench) --argc;
    check(argc == 3 || (argc == 5 && std::string(argv[3]) == "--layer"),
          "Usage: AilaGsqArcTests MAIN.gguf NGRAM.gguf [--layer 0..40] [--bench]");
    size_t first = 0, end = Model::Layers+1;
    if (argc == 5) {
        size_t consumed;
        first = std::stoul(argv[4], &consumed);
        check(consumed == std::string(argv[4]).size() && first < end, "Layer must be 0..40");
        end = first + 1;
    }
    Model model(argv[1], argv[2]);
    aurex::Context context;
    const auto& info = context.device_info();
    std::cout << "GPU " << info.name << " device=" << std::hex << info.device_id << std::dec << std::endl;
    check(info.vendor_id == 0x8086 && info.device_id == 0x56a0, "Expected Intel Arc A770");
    if (end-first == Model::Layers+1) check_projections(context, model);
    ArcMoeWorkspace workspace(context);
    Model::Vector a, b;
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = (int((i*37+11)%257)-128)/128.f;
        b[i] = (int((i*67+7)%293)-146)/139.f;
    }

    Metrics bf, fp;
    double hotMs = 0, refillMs = 0;
    size_t hits = 0, misses = 0, evictions = 0, bytes = 0;
    const size_t iterations = bench ? 256 : 12;
    for (size_t l = first; l < end; ++l) {
        ArcMoeLayer gpu(workspace, model, l, 8);
        const auto cpu = model.ForwardMoe(l, a);
        const auto rounded = reference(model, l, a, cpu);
        const auto initial = gpu.Forward(a); // warmup
        check(initial.ids == cpu.ids, "Routing mismatch");
        for (size_t i = 0; i < Model::Used; ++i)
            check(std::abs(initial.weights[i] - cpu.weights[i]) < 1e-5, "Routing weight mismatch");
        check(std::abs(initial.sharedGate - cpu.sharedGate) < 1e-5, "Shared gate mismatch");
        Metrics local;
        local.Compare(initial.output, rounded);
        bf.Compare(initial.output, rounded);
        fp.Compare(initial.output, cpu.output);
        std::cout << "layer=" << l << " max_abs=" << local.maxError << " rel_l2=" << local.Relative() << std::endl;
        check(local.Relative() < 0.001 && local.maxError < 0.001, "BF16 tolerance exceeded");

        auto start = Clock::now();
        for (size_t i = 0; i < iterations; ++i) {
            const auto warm = gpu.Forward(a);
            check(warm.output == initial.output, "Nondeterministic hot route");
        }
        hotMs += ms(start);
        const auto hot = gpu.GetStats();
        check(hot.hits == iterations*Model::Used && hot.misses == Model::Used && !hot.evictions, "Hot cache");
        const auto cpuB = model.SelectExperts(l, b);
        const auto roundedB = reference(model, l, b, cpuB);
        start = Clock::now();
        const auto other = gpu.Forward(b);
        const auto replay = gpu.Forward(a);
        refillMs += ms(start);
        check(other.ids == cpuB.ids, "Changed route mismatch");
        local = {};
        local.Compare(other.output, roundedB);
        bf.Compare(other.output, roundedB);
        check(local.Relative() < 0.001 && local.maxError < 0.001, "Cold BF16 tolerance exceeded");
        check(replay.output == initial.output, "Cache eviction changed output");
        const auto stats = gpu.GetStats();
        check(stats.evictions > 0 && stats.evictions + Model::Used == stats.misses, "Eviction accounting");
        hits += stats.hits;
        misses += stats.misses;
        evictions += stats.evictions;
        bytes += stats.uploadedBytes;
    }
    context.dump_kernel_diagnostics();
    std::cout << "Compared " << bf.count << " outputs | BF16 max_abs=" << bf.maxError
              << " rel_l2=" << bf.Relative() << " FP32 rel_l2(first input)=" << fp.Relative()
              << "\ncache hits=" << hits << " misses=" << misses << " evictions=" << evictions
              << " uploaded_MiB=" << double(bytes)/(1<<20)
              << "\nmean single FFN ms hot=" << hotMs/(iterations*(end-first))
              << " refill=" << refillMs/(2*(end-first)) << '\n';
    check(fp.Relative() < 0.02, "FP32 tolerance exceeded");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Arc GSQ: " << e.what() << '\n';
    return 1;
}
