#include "SparseAttention.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace aila::gsq {
namespace {
using Attention = SparseAttention;

template<size_t N> struct Int8Vector {
    std::array<int8_t,N> bytes;
    float scale;

    void Encode(const float* x) {
        float peak = 0;
        for (size_t i = 0; i < N; ++i) {
            if (!std::isfinite(x[i])) throw std::runtime_error("Non-finite KV value");
            peak = std::max(peak, std::abs(x[i]));
        }
        scale = peak/127.f;
        const float factor = peak > 1e-30f ? 127.f/peak : 0;
        for (size_t i = 0; i < N; ++i) bytes[i] = int8_t(std::nearbyint(x[i]*factor));
    }

    float Dot(const float* x) const {
        std::array<float, 16> sum{};
        for (size_t i = 0; i < N; i += sum.size()) {
            for (size_t j = 0; j < sum.size(); ++j) sum[j] += x[i+j] * float(bytes[i+j]);
        }
        return std::accumulate(sum.begin(), sum.end(), 0.f) * scale;
    }
};

struct Row {
    Int8Vector<Attention::Head> key[Attention::KvHeads], value[Attention::KvHeads];
};
static_assert(sizeof(Row) == 1040 && sizeof(Int8Vector<Attention::Index>) == 132);

struct RoPE {
    std::array<double,32> frequency;
    RoPE() {
        for (size_t i = 0; i < frequency.size(); ++i)
            frequency[i] = std::pow(10000000.0, -double(i)/frequency.size());
    }
};

struct Rotation {
    std::array<float,32> c, s;
    explicit Rotation(size_t pos) {
        static const RoPE rope;
        for (size_t i = 0; i < c.size(); ++i) {
            const double angle = pos * rope.frequency[i];
            c[i] = float(std::cos(angle));
            s[i] = float(std::sin(angle));
        }
    }
    void Apply(float* x) const {
        for (size_t i = 0; i < c.size(); ++i) {
            const float a = x[i], b = x[i+32];
            x[i] = a*c[i] - b*s[i];
            x[i+32] = a*s[i] + b*c[i];
        }
    }
};
} // namespace

void RotateText(float* head, size_t position) { Rotation(position).Apply(head); }

struct SparseAttention::Page {
    std::array<Row,PageSize> kv;
    std::array<Int8Vector<Index>,PageSize/Pool> index;
};

SparseAttention::SparseAttention(size_t limit) : capacity(limit) {
    if (!limit || limit > MaxContext) throw std::invalid_argument("GSQ context must be 1..1048576");
    pages.reserve((capacity+PageSize-1)/PageSize);
}

SparseAttention::~SparseAttention() = default;

size_t SparseAttention::AllocatedBytes() const {
    return pages.size()*sizeof(Page) + scores.capacity()*sizeof(Score) + pages.capacity()*sizeof(pages[0]);
}

size_t SparseAttention::PayloadBytes(size_t tokens) {
    if (tokens > MaxContext) throw std::out_of_range("GSQ context exceeds 1M");
    return tokens*sizeof(Row) + tokens/Pool*sizeof(Int8Vector<Index>);
}

void SparseAttention::Restore(const Mark& mark) {
    if (mark.length > length) throw std::out_of_range("Cannot restore a future KV position");
    length = mark.length;
    pending = mark.pending;
    selectedCount = 0;
}

void SparseAttention::Reset() {
    Restore({0, {}});
    pages.clear();
    std::vector<Score>().swap(scores);
}

SparseAttention::Page& SparseAttention::CurrentPage() {
    if (length == capacity) throw std::length_error("GSQ context exhausted");
    if (length/PageSize == pages.size()) {
        // Only allocate a page when entering it, including at the 1M setting.
        const size_t target = (pages.size()+1)*(PageSize/Pool);
        if (scores.capacity() < target) scores.reserve(std::max(target, scores.capacity()*2));
        pages.emplace_back(std::make_unique<Page>());
    }
    return *pages[length / PageSize];
}

void SparseAttention::AppendEncoded(const int8_t* k, const int8_t* v, const float* ks, const float* vs,
                                    const int8_t* index, float indexScale) {
    auto& page = CurrentPage();
    auto& row = page.kv[length % PageSize];
    for (size_t h = 0; h < KvHeads; ++h) {
        std::copy_n(k + h * Head, Head, row.key[h].bytes.data());
        std::copy_n(v + h * Head, Head, row.value[h].bytes.data());
        row.key[h].scale = ks[h];
        row.value[h].scale = vs[h];
    }
    if (length % Pool == Pool - 1) {
        auto& key = page.index[(length % PageSize) / Pool];
        std::copy_n(index, Index, key.bytes.data());
        key.scale = indexScale;
        pending.fill(0);
    }
    ++length;
    selectedCount = 0;
}

void SparseAttention::Append(Kv key, const Kv& value, const IndexKey& raw, const IndexKey& norm) {
    auto& page = CurrentPage();
    auto& row = page.kv[length%PageSize];
    Rotation position(length);
    for (size_t h = 0; h < KvHeads; ++h) {
        position.Apply(key.data()+h*Head);
        row.key[h].Encode(key.data()+h*Head);
        row.value[h].Encode(value.data()+h*Head);
    }
    IndexKey next;
    for (size_t j = 0; j < Index; ++j) {
        next[j] = pending[j] + raw[j];
        if (!std::isfinite(next[j])) throw std::runtime_error("Non-finite GSQ index key");
    }
    if (length%Pool == Pool-1) {
        // Pool before the RMS normalization. The pool's rotary position is
        // the first token in the group, never the last token or the pool id.
        double squares = 0;
        for (float& x : next) { x /= Pool; squares += double(x)*x; }
        const float inverse = float(1 / std::sqrt(squares/Index + 1.e-6));
        for (size_t j = 0; j < Index; ++j) next[j] *= inverse * norm[j];
        RotateText(next.data(), length+1-Pool);
        page.index[(length%PageSize)/Pool].Encode(next.data());
        next.fill(0);
    }
    pending = next;
    ++length;
    selectedCount = 0;
}

void SparseAttention::Select(IndexQueries& queries) {
    const size_t complete = length/Pool;
    selectedCount = 0;
    if (complete <= Top) {
        selectedCount = length;
        std::iota(selected.begin(), selected.begin()+length, uint32_t{0});
        return;
    }
    Rotation position(length-1);
    for (size_t h = 0; h < IndexHeads; ++h) position.Apply(queries.data()+h*Index);
    scores.resize(complete);
    for (size_t i = 0; i < complete; ++i) {
        const auto& k = pages[i/(PageSize/Pool)]->index[i%(PageSize/Pool)];
        float score = 0;
        // The common factor 1/sqrt(128) does not affect top-k ordering.
        for (size_t h = 0; h < IndexHeads; ++h)
            score += std::max(0.f, k.Dot(queries.data()+h*Index));
        scores[i] = {score, uint32_t(i)};
    }
    std::nth_element(scores.begin(), scores.begin()+Top, scores.end(), [](Score a, Score b) {
        return a.value == b.value ? a.block < b.block : a.value > b.value;
    });
    std::sort(scores.begin(), scores.begin()+Top, [](Score a, Score b) { return a.block < b.block; });
    for (size_t i = 0; i < Top; ++i) {
        for (size_t j = 0; j < Pool; ++j) selected[selectedCount++] = scores[i].block*Pool + j;
    }
    // Incomplete pools must remain visible to the current token.
    for (size_t i = complete*Pool; i < length; ++i) selected[selectedCount++] = uint32_t(i);
}

size_t SparseAttention::SelectedRow(size_t rank) const {
    if (rank >= selectedCount) throw std::out_of_range("Invalid sparse row rank");
    return selected[rank];
}

void SparseAttention::Attend(Queries query, IndexQueries indexQuery, Queries& output) {
    if (!length) throw std::logic_error("Empty GSQ attention");
    Select(indexQuery);
    Rotation position(length-1);
    output.fill(0);
    std::array<float, MaxRows> logits;
    for (size_t h = 0; h < QHeads; ++h) {
        const size_t group = h/(QHeads/KvHeads);
        auto* q = query.data() + h*Head;
        position.Apply(q);
        float peak = -INFINITY;
        for (size_t i = 0; i < selectedCount; ++i) {
            const auto id = selected[i];
            const auto& item = pages[id/PageSize]->kv[id%PageSize];
            logits[i] = item.key[group].Dot(q) / 16.f;
            peak = std::max(peak, logits[i]);
        }
        float total = 0;
        for (size_t i = 0; i < selectedCount; ++i) {
            logits[i] = std::exp(logits[i] - peak);
            total += logits[i];
        }
        if (!std::isfinite(total) || total <= 0) throw std::runtime_error("Invalid GSQ softmax");
        auto* out = output.data() + h*Head;
        for (size_t i = 0; i < selectedCount; ++i) {
            const auto id = selected[i];
            const auto& v = pages[id/PageSize]->kv[id%PageSize].value[group];
            const float w = (logits[i]/total)*v.scale;
            for (size_t j = 0; j < Head; ++j) out[j] += w*float(v.bytes[j]);
        }
    }
}
} // namespace aila::gsq
