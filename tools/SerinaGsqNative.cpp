#include "models/gsq/ArcDecoder.hpp"
#include "generation/TokenPacer.hpp"
#include "utils/Tokenizer.hpp"
#include <aurex/context.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#ifdef __linux__
#include <poll.h>
#endif
#include <string_view>

namespace {
using namespace aila::gsq;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }

size_t number(std::string_view s) {
    size_t value = 0;
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(),end,value);
    if (result.ec != std::errc{} || result.ptr != end || !value) throw std::invalid_argument("Expected positive integer");
    return value;
}

std::vector<int> chat(const Tokenizer& t, const std::string& message, bool thinking) {
    const std::string effort = thinking ? "high" : "off";
    return t.encode("<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n"
                    "<|im_start|>user\n" + message + "<|im_end|>\n<|im_start|>assistant\n<think>" +
                    (thinking ? "" : "</think>"));
}

// Compare the same teacher-forced prefix with the host-managed layer loop.
// An independent warmup is required because this decoder owns its own state.
using Checkpoints = std::vector<ArcDecoder::Logits>;
Checkpoints checkpoints(ArcDecoder& decoder, const Tokenizer& tokenizer, bool batched = false) {
    const auto ids = chat(tokenizer, "Reply with just the number 42.", false);
    decoder.Reset();
    Checkpoints result;
    size_t pos = 0;
    while (pos < ids.size()) {
        const size_t target = std::min(result.size() * 8, ids.size() - 1);
        while (pos < target) {
            if (batched)
                pos += decoder.Prefill(ids.data() + pos, target - pos);
            else
                decoder.Step(ids[pos++], nullptr);
        }
        result.emplace_back();
        decoder.Step(ids[pos++], &result.back());
    }
    return result;
}

void compare(const Checkpoints& expected, const Checkpoints& actual) {
    if (expected.empty() || expected.size() != actual.size()) throw std::runtime_error("Missing logit checkpoints");
    auto top = [](const auto& logits) {
        std::vector<int> ids(logits.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(),
                          [&](int a, int b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
        ids.resize(5);
        return ids;
    };
    bool passed = true;
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto& a = expected[i];
        const auto& b = actual[i];
        double dot = 0, aa = 0, bb = 0;
        for (size_t j = 0; j < a.size(); ++j) {
            dot += double(a[j]) * b[j];
            aa += double(a[j]) * a[j];
            bb += double(b[j]) * b[j];
        }
        const double cosine = dot / std::sqrt(aa * bb);
        const auto first = top(a), second = top(b);
        const auto common = std::count_if(first.begin(), first.end(), [&](int id) {
            return std::find(second.begin(), second.end(), id) != second.end();
        });
        std::cerr << "Logit checkpoint " << i << " cosine=" << cosine << " top1=" << first[0] << "/" << second[0]
                  << " overlap=" << common << "/5\n";
        // Require the real-model top-1 and top-5 overlap plus a tighter cosine bound.
        passed &= cosine >= 0.999 && first[0] == second[0] && common >= 4;
    }
    if (!passed) throw std::runtime_error("Resident decoder checkpoint mismatch");
}

// Compare every vocabulary entry across the wide block, small tail and
// unaligned continuation. Exercise the partial pool after each sampled row.
void check_prompt_blocks(ArcDecoder& decoder, const Tokenizer& tokenizer) {
    const auto pattern = chat(tokenizer, "Remember record KJ-7826 and return its identifier.", false);
    std::vector<int> ids;
    for (size_t i = 0; i < 598; ++i) ids.push_back(pattern[i % pattern.size()]);
    auto run = [&](bool grouped) {
        decoder.Reset();
        Checkpoints points;
        size_t pos = 0;
        for (const size_t target : {256, 588, 597}) {
            while (pos < target) {
                if (grouped)
                    pos += decoder.Prefill(ids.data() + pos, target - pos);
                else
                    decoder.Step(ids[pos++], nullptr);
            }
            decoder.Step(ids[pos++], &points.emplace_back());
        }
        return points;
    };
    const auto serial = run(false);
    const auto grouped = run(true);
    for (size_t i = 0; i < serial.size(); ++i) {
        if (serial[i] != grouped[i])
            throw std::runtime_error("GSQ grouped prefill changed logits at checkpoint " + std::to_string(i));
    }
    std::cerr << "Grouped prompt exact at " << serial.size() << " checkpoints\n";
}


// Verify partition invariance at the same precision. Switching to FP16
// operands is not bit-identical to serial FP32, even with FP32 accumulation.
void check_xmx_blocks(ArcDecoder& decoder, const Tokenizer& tokenizer) {
    std::string text;
    for (int i = 0; i < 512; ++i)
        text += "Record " + std::to_string(i) + " is part of the inventory. Remember its number.\n";
    const auto ids = chat(tokenizer, text, false);
    constexpr size_t prefix = 2048;
    if (ids.size() < prefix + 2048) throw std::runtime_error("Incomplete XMX test input");
    auto run = [&](size_t chunk) {
        decoder.Reset();
        Checkpoints points;
        size_t pos = 0;
        for (const size_t target : {prefix, prefix + 1024, prefix + 1920, prefix + 2047}) {
            while (pos < target) {
                const size_t count = pos < prefix ? target - pos : std::min(chunk, target - pos);
                const size_t taken = decoder.Prefill(ids.data() + pos, count);
                if ((pos == 0 && taken != 1024) || (pos >= prefix && pos % 4 == 0 && count >= 128 &&
                    taken != count / 128 * 128))
                    throw std::runtime_error("Unexpected XMX prompt block");
                pos += taken;
            }
            decoder.Step(ids[pos++], &points.emplace_back());
        }
        return points;
    };
    const auto wide = run(1024);
    if (wide != run(128)) throw std::runtime_error("XMX prompt partition changed logits");
    std::cerr << "XMX partitions exact at " << wide.size() << " checkpoints\n";
}

void check_prefix_reuse(ArcDecoder& decoder, const Tokenizer& tokenizer) {
    auto first = chat(tokenizer, "Remember the code KJ-7826.", true);
    const auto suffix = tokenizer.encode("</think>Understood.<|im_end|>\n<|im_start|>user\nWhat was the code?<|im_end|>\n");
    auto follow = first;
    follow.insert(follow.end(), suffix.begin(), suffix.end());
    auto edited = follow;
    edited[0] = edited[1];
    auto run = [&](const std::vector<int>& ids, size_t expected) {
        size_t pos = decoder.BeginPrompt(ids);
        if (pos != expected) throw std::runtime_error("Unexpected GSQ prefix length");
        while (pos + 1 < ids.size())
            pos += decoder.Prefill(ids.data() + pos, ids.size() - pos - 1);
        ArcDecoder::Logits scores;
        decoder.Step(ids.back(), &scores);
        return scores;
    };
    decoder.Reset();
    const auto reference = run(follow, 0);
    const auto changed = run(edited, 0);
    const auto initial = run(first, 0);
    // Overwrite the raw key ring and recurrence with a different answer.
    for (int i = 0; i < 9; ++i) decoder.Step(first.front(), nullptr);
    const auto anchor = (first.size() - 1) / 4 * 4;
    if (run(follow, anchor) != reference || run(edited, 0) != changed)
        throw std::runtime_error("GSQ restored prompt changed logits");
    if (run(first, 0) != initial || run(first, anchor) != initial)
        throw std::runtime_error("GSQ repeated prompt changed logits");
    decoder.Step(suffix[0], nullptr);
    if (run(follow, first.size() + 1) != reference)
        throw std::runtime_error("GSQ extended prompt changed logits");
    decoder.Reset();
    if (run(follow, 0) != reference) throw std::runtime_error("GSQ prefix survived reset");
    std::cerr << "Prefix exact for edits, repeats, rollback, continuation and reset\n";
}

struct Sampling {
    double temperature = 0, topP = 1;
    size_t budget = 0;
    std::mt19937 generator;
    std::vector<std::pair<double,int>> weights;

    int Pick(const ArcDecoder::Logits& logits) {
        const auto best = std::max_element(logits.begin(),logits.end());
        if (!temperature) return int(best-logits.begin());
        weights.clear();
        weights.reserve(logits.size());
        double sum = 0;
        for (size_t i = 0; i < logits.size(); ++i) {
            double weight = std::exp((double(logits[i])-*best)/temperature);
            weights.emplace_back(weight,int(i));
            sum += weight;
        }
        size_t count = weights.size();
        if (topP < 1) {
            const double target = topP*sum;
            sum = 0;
            count = 0;
            // Usually only a small fraction of the vocabulary is in the
            // nucleus. Partition before sorting, keeping all of the mass in
            // the target. Sort the tail too if the requested p needs it.
            const auto tail = std::partition(weights.begin(), weights.end(),
                                             [](const auto& w) { return w.first >= 1.e-4; });
            std::sort(weights.begin(), tail, std::greater<>{});
            const auto prefix = size_t(tail - weights.begin());
            do { sum += weights[count++].first; } while (sum < target && count < prefix);
            if (sum < target) {
                std::sort(tail, weights.end(), std::greater<>{});
                while (count < weights.size() && sum < target) sum += weights[count++].first;
            }
        }
        double sample = std::generate_canonical<double,53>(generator)*sum;
        for (size_t i = 0; i < count; ++i) if ((sample -= weights[i].first) < 0) return weights[i].second;
        return weights.front().second;
    }
};

bool cancelled() {
#ifdef __linux__
    // The gateway serializes requests. Any pending input during generation
    // is a reset frame, including when the peer has closed its pipe.
    pollfd fd{0,POLLIN,0};
    return poll(&fd,1,0) > 0;
#else
    return false;
#endif
}

void frame(const std::string& piece) {
    static constexpr char hex[] = "0123456789abcdef";
    std::cout << "token ";
    for (unsigned char c : piece) std::cout << hex[c>>4] << hex[c&15];
    std::cout << std::endl;
}

std::string generate(ArcDecoder& decoder, const Tokenizer& tokenizer, const std::vector<int>& ids,
                     size_t limit, bool verify = false, std::vector<int>* trace = nullptr,
                     Sampling* sampling = nullptr, bool* paused = nullptr) {
    if (ids.empty() || ids.size() >= decoder.Capacity()) throw std::runtime_error("Invalid GSQ prompt length");
    limit = std::min(limit,decoder.Capacity()-ids.size());
    const size_t cached = sampling ? decoder.BeginPrompt(ids) : 0;
    if (sampling) std::cout << "prompt " << ids.size() << " " << cached << std::endl;
    else decoder.Reset();
    auto before = decoder.CacheStats();
    ArcDecoder::Logits logits;
    auto start = Clock::now();
    const bool greedy = !verify && (!sampling || !sampling->temperature);
    int winner = -1;
    for (size_t i = cached; i + 1 < ids.size();) {
        if (sampling && cancelled()) {
            // The last block is complete, including its token history. No
            // generated text has entered the cache. BeginPrompt will check
            // all these IDs before resuming even when the client retries.
            if (paused) *paused = true;
            return {};
        }
        const size_t previous = i;
        i += decoder.Prefill(ids.data() + i, ids.size() - 1 - i);
        if (sampling && previous / 64 != i / 64) std::cout << "prefill" << std::endl;
    }
    if (sampling && cancelled()) return {};
    if (greedy) winner = decoder.StepGreedy(ids.back(), logits);
    else decoder.Step(ids.back(), &logits);
    if (sampling && ids.size() % 64 == 0) std::cout << "prefill" << std::endl;
    const auto promptTime = seconds(start);
    start = Clock::now();
    size_t generated = 0;
    std::string response;
    size_t proposals = 0, accepted = 0;
    // Pace accepted tokens inside the worker, including reasoning and
    // non-streamed replies. The first token and prompt ingestion never wait.
    aila::generation::TokenPacer pacer;
    // The general text decoder hides special tokens. Preserve the two Qwen
    // function delimiters on the worker pipe so the gateway can validate calls.
    const int toolOpen = tokenizer.special_token_id("<tool_call>");
    const int toolClose = tokenizer.special_token_id("</tool_call>");
    auto emit = [&](int id) {
        pacer.Wait();
        if (sampling && id == toolOpen) frame("<tool_call>");
        else if (sampling && id == toolClose) frame("</tool_call>");
        else if (sampling) frame(tokenizer.decode(id));
        else {
            const auto piece = tokenizer.decode(id);
            std::cout << piece << std::flush;
            response += piece;
        }
        if (trace) trace->push_back(id);
        ++generated;
    };
    while (generated < limit) {
        if (sampling && cancelled()) return {};
        int next = greedy     ? winner
                   : sampling ? sampling->Pick(logits)
                              : int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (sampling && sampling->budget) {
            const int end = tokenizer.special_token_id("</think>");
            if (generated >= sampling->budget) next = end;
            if (next == end) sampling->budget = 0;
        }
        if (tokenizer.is_eos(next)) break;
        emit(next);
        if (generated == limit) break;
        if (verify && generated+1 < limit) {
            ++proposals;
            const int bonus = decoder.VerifyGreedy(next,logits);
            if (bonus >= 0) {
                ++accepted;
                emit(bonus);
            }
        } else if (greedy)
            winner = decoder.StepGreedy(next, logits);
        else
            decoder.Step(next, &logits);
    }
    if (sampling) std::cout << "done " << generated << " " << (generated == limit ? "length" : "stop");
    std::cout << std::endl;
    const double decodeTime = seconds(start);
    const auto after = decoder.CacheStats();
    const auto misses = after.misses-before.misses;
    const auto hits = after.hits-before.hits;
    std::cerr << "prompt=" << ids.size() << " cached=" << cached << " ttft_s=" << promptTime << " output=" << generated
              << " decode_tps=" << (generated == 0 ? 0 : (generated - size_t(generated == limit))/decodeTime)
              << " accepted=" << accepted << "/" << proposals
              << " expert_hit_pct=" << 100.0*hits/(hits+misses)
              << " uploaded_MiB=" << (after.uploadedBytes-before.uploadedBytes)/1048576.
              << " kv_MiB=" << decoder.KvBytes()/1048576. << '\n';
    return response;
}

// Private stdin protocol: one ASCII header, followed by exactly N UTF-8 bytes.
// Token frames carry hex so newlines and partial UTF-8 survive pipe transport.
void worker(ArcDecoder& decoder, const Tokenizer& tokenizer, bool resident) {
    std::setvbuf(stdin,nullptr,_IONBF,0);
    std::cout << "ready " << decoder.Capacity() << std::endl;
    std::string header;
    bool paused = false;
    while (std::getline(std::cin,header)) {
        if (header == "reset" || header == "cancel") {
            if (header == "reset" || !paused) decoder.Reset();
            else std::cerr << "Paused prompt at " << decoder.Position() << " tokens\n";
            paused = false;
            std::cout << header << std::endl;
            continue;
        }
        std::istringstream in(header);
        size_t bytes, limit;
        uint32_t seed;
        Sampling s;
        if (!(in >> bytes >> limit >> s.temperature >> s.topP >> seed >> s.budget)
            || !bytes || bytes > 16*1024*1024 || !limit || limit > decoder.Capacity()
            || !(s.temperature >= 0 && s.temperature <= 2 && s.topP > 0 && s.topP <= 1))
            throw std::runtime_error("Malformed native request");
        s.generator.seed(seed);
        std::string prompt(bytes,'\0');
        if (!std::cin.read(prompt.data(),bytes)) break;
        auto ids = tokenizer.encode(prompt);
        if (ids.empty() || ids.size() >= decoder.Capacity()) {
            std::cout << "length" << std::endl;
            continue;
        }
        generate(decoder,tokenizer,ids,limit,false,nullptr,&s,resident ? &paused : nullptr);
        // The 192-slot backend cannot resume a request. Release its host KV
        // pages immediately instead of retaining them until the next chat.
        if (!resident) decoder.Reset();
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 4) throw std::invalid_argument("Usage: SerinaGsqNative MAIN.gguf NGRAM.gguf TOKENIZER [options]");
    ArcDecoder::Options opts;
    size_t maxTokens = SparseAttention::MaxContext;
    bool thinking = true, selfTest = false, serve = false;
    std::string prompt;
    for (int i = 4; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--no-think") thinking = false;
        else if (arg == "--xmx-prefill") opts.xmx = true;
        else if (arg == "--resident") {
            opts.resident = true;
            opts.slots = 256;
        } else if (arg == "--worker")
            serve = true;
        else if (arg == "--verify-mtp") opts.mtp = true;
        else if (arg == "--self-test") selfTest = true;
        else if (arg == "--context" && i+1 < argc) opts.context = number(argv[++i]);
        else if (arg == "--slots" && i+1 < argc) opts.slots = number(argv[++i]);
        else if (arg == "--max-tokens" && i+1 < argc) maxTokens = number(argv[++i]);
        else if (arg == "--prompt" && i+1 < argc) prompt = argv[++i];
        else throw std::invalid_argument("Unknown or incomplete GSQ argument " + std::string(arg));
    }
    if (opts.xmx && !opts.resident) throw std::invalid_argument("--xmx-prefill requires --resident");
    if (opts.resident && (opts.mtp || opts.slots != 256))
        throw std::invalid_argument("Resident mode requires all 256 experts and disables MTP");
    if (serve && (selfTest || opts.mtp || !prompt.empty())) throw std::invalid_argument("Worker mode is exclusive");
    if (!serve && !selfTest && prompt.empty()) throw std::invalid_argument("Pass --prompt TEXT or --self-test");
    if (opts.context > SparseAttention::MaxContext || opts.slots < 8 || opts.slots > 256)
        throw std::invalid_argument("Expected context <= 1048576 and 8..256 slots");
    Qwen4Exp model(argv[1],argv[2]);
    Tokenizer tokenizer;
    if (!tokenizer.load(argv[3]) || tokenizer.im_end_id() != int(model.Main().Number("tokenizer.ggml.eos_token_id")) ||
        tokenizer.im_start_id() != 248045 || tokenizer.special_token_id("</think>") < 0 ||
        tokenizer.special_token_id("<|endoftext|>") != 248044)
        throw std::runtime_error("Qwen4 tokenizer required");
    aurex::Context ctx;
    if (ctx.device_info().device_id != 0x56a0) throw std::runtime_error("Expected Arc A770");
    std::vector<int> expected;
    if (opts.mtp) {
        if (selfTest || maxTokens > 1024) throw std::invalid_argument("MTP check needs --prompt and --max-tokens 1..1024");
        auto base = opts;
        base.mtp = false;
        ArcDecoder plain(ctx,model,base);
        ArcDecoder::Logits warm;
        plain.Step(tokenizer.im_start_id(), &warm);
        generate(plain,tokenizer,chat(tokenizer,prompt,thinking),maxTokens,false,&expected);
    }
    Checkpoints reference;
    if (opts.resident && selfTest) {
        auto base = opts;
        base.resident = base.xmx = false;
        ArcDecoder plain(ctx, model, base);
        ArcDecoder::Logits scores;
        plain.Step(tokenizer.im_start_id(), &scores);
        reference = checkpoints(plain, tokenizer);
    }
    const auto started = Clock::now();
    ArcDecoder decoder(ctx,model,opts);
    std::cerr << "Arc GSQ loaded_s=" << seconds(started) << " slots=" << opts.slots
              << " context=" << opts.context << '\n';
    ArcDecoder::Logits warm;
    decoder.Step(tokenizer.im_start_id(), &warm);
    std::cerr << "Warmup complete\n";
    if (serve) worker(decoder,tokenizer,opts.resident);
    else if (selfTest) {
        if (opts.resident) {
            const auto scalar = checkpoints(decoder, tokenizer);
            compare(reference, scalar);
            if (scalar != checkpoints(decoder, tokenizer, true))
                throw std::runtime_error("Four-row prefill changed resident logits");
            std::cerr << "Prefill exact at " << scalar.size() << " checkpoints\n";
            check_prompt_blocks(decoder, tokenizer);
            check_prefix_reuse(decoder, tokenizer);
            if (opts.xmx) check_xmx_blocks(decoder, tokenizer);
        }
        const auto sum = generate(decoder,tokenizer,chat(tokenizer,"What is 17 plus 25? Reply with digits only.",false),16);
        const auto city = generate(decoder,tokenizer,chat(tokenizer,"What is the capital of France? Reply with the city name only.",false),16);
        if (sum.find("42") == std::string::npos || city.find("Paris") == std::string::npos)
            throw std::runtime_error("Generation sanity check failed");
        ctx.dump_kernel_diagnostics();
    } else if (opts.mtp) {
        std::vector<int> actual;
        generate(decoder,tokenizer,chat(tokenizer,prompt,thinking),maxTokens,true,&actual);
        if (actual != expected || actual.empty()) throw std::runtime_error("MTP token mismatch");
        std::cerr << "Verified " << actual.size() << " greedy token IDs\n";
    } else {
        generate(decoder,tokenizer,chat(tokenizer,prompt,thinking),maxTokens);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "GSQ decode: " << e.what() << '\n';
    return 1;
}
