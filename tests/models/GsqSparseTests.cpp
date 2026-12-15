#include "models/gsq/SparseAttention.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using Cache = aila::gsq::SparseAttention;

void check(bool ok, const char* text) {
    if (!ok) throw std::runtime_error(text);
}

template<class F> void rejects(F fn) {
    try { fn(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("Expected KV rejection");
}

void simple_attention() {
    rejects([] { Cache bad(0); });
    rejects([] { Cache bad(Cache::MaxContext + 1); });
    Cache cache(2);
    Cache::Kv k{}, v{};
    Cache::Queries q{}, y{};
    Cache::IndexKey raw{}, norm{};
    Cache::IndexQueries iq{};
    rejects([&] { cache.Attend(q, iq, y); });
    for (size_t h = 0; h < Cache::QHeads; ++h) q[h*Cache::Head+80] = 16.f;
    v[0] = 1.f;
    v[256] = -2.f;
    cache.Append(k,v,raw,norm);
    const auto first = cache.Save();
    k[80] = 1.f;
    k[336] = -1.f;
    v[0] = 3.f;
    v[256] = 4.f;
    cache.Append(k,v,raw,norm);
    cache.Attend(q,iq,y);
    for (size_t h = 0; h < Cache::QHeads; ++h) {
        const double e = std::exp(h < 8 ? 1.0 : -1.0);
        const double expected = (h < 8 ? 1+3*e : -2+4*e)/(1+e);
        check(std::abs(y[h*256] - expected) < 1e-5, "GQA head mapping or softmax");
        for (size_t d = 1; d < 256; ++d) check(y[h*256+d] == 0, "Unexpected value");
    }
    rejects([&] { cache.Append(k,v,raw,norm); });
    const auto second = cache.Save();
    cache.Restore(first);
    rejects([&] { cache.Restore(second); });
    cache.Attend(q,iq,y);
    check(y[0] == 1.f && y[2048] == -2.f, "Removed KV remained visible");
    cache.Reset();
    check(cache.Size() == 0 && cache.AllocatedBytes() < 1024, "Reset retained pages");
    float rotated[128]{};
    rotated[0] = 1;
    rotated[64] = 42;
    aila::gsq::RotateText(rotated, 1);
    check(std::abs(rotated[0] - std::cos(1.f)) < 1e-6 &&
          std::abs(rotated[32] - std::sin(1.f)) < 1e-6 && rotated[64] == 42, "Partial RoPE");
}

void encoded_handoff() {
    constexpr size_t prefix = (Cache::Top+1)*Cache::Pool;
    Cache cache(prefix+1);
    std::array<int8_t, Cache::Head*Cache::KvHeads> k{}, v{};
    std::array<int8_t, Cache::Index> index{};
    const float ks[] = {0.5f, 0.25f}, vs[] = {0.25f, 0.5f};
    for (size_t i = 0; i < prefix; ++i) {
        if (i == prefix-Cache::Pool) {
            // The last complete pool wins the index search. Each KV head
            // has its own scale and opposite sign in the attention logits.
            index[80] = 3;
            k[80] = 2;
            k[Cache::Head+80] = -4;
            v[0] = 8;
            v[Cache::Head] = -6;
        }
        cache.AppendEncoded(k.data(), v.data(), ks, vs, index.data(), 0.5f);
    }
    cache.Append({}, {}, {}, {});
    Cache::Queries q{}, y{};
    Cache::IndexQueries iq{};
    iq[80] = 1;
    for (size_t h = 0; h < Cache::QHeads; ++h) q[h*Cache::Head+80] = 16.f;
    cache.Attend(q, iq, y);
    check(cache.SelectedRow(2044) == prefix-4 && cache.SelectedRow(2048) == prefix, "KV handoff selection");
    for (size_t h = 0; h < Cache::QHeads; ++h) {
        const double mass = 4*std::exp(h < 8 ? 1.0 : -1.0);
        const double expected = (h < 8 ? 2.0 : -3.0)*mass/(2045+mass);
        check(std::abs(y[h*Cache::Head]-expected) < 1.e-6, "KV handoff scale or value");
    }
}

void long_attention(bool full) {
    // The target block falls outside the first 512 tied scores. Only an
    // actual index lookup can retain it. The query is outside the RoPE slice.
    constexpr size_t anchor = 2604;
    const size_t limit = full ? Cache::MaxContext : 4096;
    Cache cache(limit);
    check(cache.AllocatedBytes() < 16384, "Allocated full KV context on startup");
    Cache::Kv k{}, v{};
    Cache::IndexKey key{}, norm{};
    norm.fill(1.f);
    Cache::Queries q{}, y{};
    Cache::IndexQueries iq{};
    iq[80] = 1;
    auto append = [&](size_t i) {
        const bool hit = i >= anchor && i < anchor+4;
        key[80] = hit ? 1.f : -1.f;
        v[0] = hit ? 1.f : 0.f;
        cache.Append(k, v, key, norm);
    };
    for (size_t i = 0; i < limit; ++i) {
        if (i == anchor+3) {
            auto mark = cache.Save();
            key[80] = -100;
            cache.Append(k, v, key, norm);
            cache.Restore(mark);
        }
        append(i);
        const auto n = cache.Size();
        if (n == 1024 || n == 2048 || n == 2051 || n == 2052 || n == 2055 ||
            n == 2608 || n == 2611 || n == 262144 || n == limit) {
            const auto start = std::chrono::steady_clock::now();
            cache.Attend(q,iq,y);
            const auto elapsed = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start);
            const size_t rows = std::min(n/4, size_t{512})*4 + n%4;
            check(cache.SelectedCount() == rows, "Incorrect selection size");
            for (size_t j = 0; j < rows; ++j) {
                check(cache.SelectedRow(j) < n && (!j || cache.SelectedRow(j-1) < cache.SelectedRow(j)),
                      "Non-causal, unsorted or duplicate selection");
            }
            for (size_t j = 0; j < n%4; ++j) check(cache.SelectedRow(rows-j-1) == n-j-1, "Missing tail");
            rejects([&] { cache.SelectedRow(rows); });
            if (n >= anchor+4) {
                check(cache.SelectedRow(2044) == anchor, "Missed high-scoring distant pool");
                check(std::abs(y[0] - 4.f/rows) < 1e-7, "Incorrect distant-pool value");
            }
            if (n == limit || n == 262144) {
                std::cout << "tokens=" << n << " layers=1 selected=" << rows
                          << " allocated_MiB=" << cache.AllocatedBytes()/1048576.0
                          << " ten_layer_payload_MiB=" << Cache::PayloadBytes(n)*10/1048576.0
                          << " attend_ms=" << elapsed.count() << " retrieval=pass\n";
            }
        }
    }
    rejects([&] { append(limit); });
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 1 || (argc == 2 && std::string(argv[1]) == "--long"), "Expected optional --long");
    simple_attention();
    encoded_handoff();
    long_attention(argc == 2);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
