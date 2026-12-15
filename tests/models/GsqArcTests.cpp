#include "models/gsq/ArcMoe.hpp"
#include "models/gsq/ArcLinear.hpp"
#include <set>
#include <cstring>
#include <vector>

#include <aurex/context.hpp>
#include <aurex/ops_gsq.hpp>
#include <aurex/memory.hpp>
#include "models/gsq/ArcCommands.hpp"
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
        if (tensor.Type() == Encoding::Q8_0 || tensor.Type() == Encoding::Q6_K ||
            tensor.Type() == Encoding::IQ4_XS) {
            const size_t group = tensor.Type() == Encoding::Q6_K ? 16 : 32;
            std::vector<int8_t> codes(k);
            std::vector<float> scales(k / group);
            for (size_t r : {size_t(0), size_t(n / 2), size_t(n - 1)}) {
                tensor.Decode(r, row.data(), k);
                SplitCodes(tensor.Type(), tensor.Row(r), k, codes.data(), scales.data());
                for (size_t i = 0; i < k; ++i)
                    check(row[i] == codes[i] * scales[i / group], "Split projection changed the decoded weight");
            }
        }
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

void check_graph(aurex::Context& ctx) {
    using namespace aurex::gsq;
    aurex::DeviceArena arena(ctx, sizeof(KV) + sizeof(History) + sizeof(Attention) + sizeof(Scratch) + (2u << 20));
    Commands c(ctx);
    auto* s = static_cast<Scratch*>(arena.allocate(sizeof(Scratch)));
    auto* input = static_cast<Input*>(arena.allocate(sizeof(Input)));
    auto* kv = static_cast<KV*>(arena.allocate(sizeof(KV)));
    auto* work = static_cast<Attention*>(arena.allocate(sizeof(Attention)));
    auto* h = static_cast<History*>(arena.allocate(sizeof(History)));
    auto* r = static_cast<Route*>(arena.allocate(sizeof(Route)));
    auto* weights = static_cast<float*>(arena.allocate(1 << 20));
    auto* conv = static_cast<float*>(arena.allocate(9 * 8192 * sizeof(float)));
    auto* scores = static_cast<float*>(arena.allocate(257 * sizeof(float)));
    const List list{ctx, c.list, s, input};
    list.embed();
    list.norm(weights);
    list.activate();
    list.mix();
    list.add();
    list.ple(weights, weights, weights, weights, conv);
    list.delta(weights, weights, weights, weights, h);
    list.attention(weights, weights, weights, weights, kv, work);
    list.route(scores, r, 8192, 6144, 4096);
    list.greedy(weights, s->x, reinterpret_cast<int*>(s->result));
    aurex::ze_check(zeCommandListClose(c.list), "GSQ graph test close");
    aurex::PinnedHostBuffer host(ctx, arena.capacity());
    std::memset(host.data(), 0, host.size());
    ctx.copy_sync(arena.base(), host.data(), host.size());
    auto* values = host.as<float>();
    values[1456] = values[37] = 1.f;
    ctx.copy_sync(weights, values, 1 << 20);
    ctx.execute_command_list(c.list, true);
    ctx.copy_sync(host.data(), s->result, sizeof(int));
    check(*host.as<int>() == 37, "Greedy ties must favor the smaller ID");
    ctx.copy_sync(host.data(), r, sizeof(Route));
    const auto* route = host.as<Route>();
    for (int i = 0; i < 8; ++i)
        check(route->gu[i] == size_t(i) * 8192 && route->weights[i] == 0.125f, "Router tie or weight mismatch");

    Commands att(ctx);
    List{ctx, att.list, s, input}.attention(weights, weights, weights, weights, kv, work);
    aurex::ze_check(zeCommandListClose(att.list), "GSQ attention close");
    std::fill_n(values, 8192, 1.f);
    ctx.copy_sync(weights, values, 8192 * sizeof(float));
    auto* rows = host.as<KV>();
    std::memset(rows, 0, sizeof(*rows));
    for (auto& row : rows->rows) {
        std::fill_n(row.v, 512, 1);
        row.vs[0] = row.vs[1] = 1.f;
    }
    // Only pool 512 is positive. The rest tie, so pool 511 must be skipped.
    rows->index[512].code[100] = 1;
    rows->index[512].scale = 1.f;
    for (int i = 2044; i < 2048; ++i) std::fill_n(rows->rows[i].v, 512, 100);
    ctx.copy_sync(kv, rows, sizeof(*kv));
    for (int pos : {Capacity - 1, 2054, 0}) {
        auto* ctl = host.as<Input>();
        *ctl = Input{};
        ctl->position = pos;
        std::fill_n(ctl->cosine, 32, 1.f);
        std::fill_n(ctl->poolCosine, 32, 1.f);
        ctx.copy_sync(input, ctl, sizeof(Input));
        auto* scratch = host.as<Scratch>();
        *scratch = Scratch{};
        scratch->iq[100] = 1;
        std::fill_n(scratch->values, 512, 2.f);
        ctx.copy_sync(s, scratch, sizeof(Scratch));
        ctx.execute_command_list(att.list, true);
        ctx.copy_sync(scratch, s, sizeof(Scratch));
        if (pos >= DenseRows) {
            for (int i = 0; i < 511; ++i) check(scratch->selected[i] == i, "Sparse pool order mismatch");
            check(scratch->selected[511] == 512, "Sparse top-k mismatch");
        }
        // Uniform attention, sigmoid gate 0.5. The current value is twice the
        // others and remains visible for an incomplete pool.
        const float expected = pos == 0 ? 1.f : (pos == 2054 ? 0.5f * (1.f + 1.f / 2051) : 0.5f);
        for (float v : scratch->intermediate)
            check(std::abs(v - expected) < 2.e-6f,
                  "Attention output mismatch at " + std::to_string(pos) + " got " + std::to_string(v));
    }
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
    check_graph(context);
    if (end-first == Model::Layers+1) check_projections(context, model);
    ArcMoeWorkspace workspace(context);
    Model::Vector a, b;
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = (int((i*37+11)%257)-128)/128.f;
        b[i] = (int((i*67+7)%293)-146)/139.f;
    }

    Metrics fp;
    double hotMs = 0, refillMs = 0;
    size_t hits = 0, misses = 0, evictions = 0, bytes = 0;
    const size_t iterations = bench ? 256 : 12;
    for (size_t l = first; l < end; ++l) {
        ArcMoeLayer gpu(workspace, model, l, 8);
        const auto cpu = model.ForwardMoe(l, a);
        const auto initial = gpu.Forward(a); // warmup
        check(initial.ids == cpu.ids, "Routing mismatch");
        for (size_t i = 0; i < Model::Used; ++i)
            check(std::abs(initial.weights[i] - cpu.weights[i]) < 1e-5, "Routing weight mismatch");
        check(std::abs(initial.sharedGate - cpu.sharedGate) < 1e-5, "Shared gate mismatch");
        Metrics local;
        local.Compare(initial.output, cpu.output);
        fp.Compare(initial.output, cpu.output);
        std::cout << "layer=" << l << " max_abs=" << local.maxError << " rel_l2=" << local.Relative() << std::endl;
        check(local.Relative() < 1.e-4 && local.maxError < 1.e-4, "FP32 tolerance exceeded");

        auto start = Clock::now();
        for (size_t i = 0; i < iterations; ++i) {
            const auto warm = gpu.Forward(a);
            check(warm.output == initial.output, "Nondeterministic hot route");
        }
        hotMs += ms(start);
        const auto hot = gpu.GetStats();
        check(hot.hits == iterations*Model::Used && hot.misses == Model::Used && !hot.evictions, "Hot cache");
        const auto cpuB = model.ForwardMoe(l, b);
        start = Clock::now();
        const auto other = gpu.Forward(b);
        const auto replay = gpu.Forward(a);
        refillMs += ms(start);
        check(other.ids == cpuB.ids, "Changed route mismatch");
        local = {};
        local.Compare(other.output, cpuB.output);
        fp.Compare(other.output, cpuB.output);
        check(local.Relative() < 1.e-4 && local.maxError < 1.e-4, "Cold FP32 tolerance exceeded");
        check(replay.output == initial.output, "Cache eviction changed output");
        const auto stats = gpu.GetStats();
        check(stats.evictions > 0 && stats.evictions + Model::Used == stats.misses, "Eviction accounting");
        hits += stats.hits;
        misses += stats.misses;
        evictions += stats.evictions;
        bytes += stats.uploadedBytes;
    }
    context.dump_kernel_diagnostics();
    std::cout << "Compared " << fp.count << " outputs | FP32 max_abs=" << fp.maxError << " rel_l2=" << fp.Relative()
              << "\ncache hits=" << hits << " misses=" << misses << " evictions=" << evictions
              << " uploaded_MiB=" << double(bytes) / (1 << 20)
              << "\nmean single FFN ms hot=" << hotMs / (iterations * (end - first))
              << " refill=" << refillMs / (2 * (end - first)) << '\n';
    check(fp.Relative() < 1.e-4, "FP32 tolerance exceeded");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Arc GSQ: " << e.what() << '\n';
    return 1;
}
