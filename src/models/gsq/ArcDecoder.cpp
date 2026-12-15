#include "ArcDecoder.hpp"
#include "ArcLinear.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace aila::gsq {
namespace {
using Model = Qwen4Exp;
using Vec = Model::Vector;
using Wide = std::array<float,8192>;
using Low = std::array<float,256>;
constexpr size_t Hidden = Model::Hidden;
constexpr size_t Streams = 4;
constexpr float Eps = 1.e-6f;

float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
float silu(float x) { return x*sigmoid(x); }
float softplus(float x) { return x > 20 ? x : std::log1p(std::exp(x)); }

template<size_t N>
std::array<float,N> decode(const Shard& src, const std::string& key, size_t cols = N) {
    const auto& t = src.Get(key);
    if (t.Dims() != Tensor::Shape{cols,N/cols,1,1})
        throw std::runtime_error("Invalid dense weight " + key);
    std::array<float,N> result;
    for (size_t r = 0; r < t.Rows(); ++r) t.Decode(r,result.data()+r*cols,cols);
    return result;
}

template<size_t N> float dot(const float* x, const float* y) {
    static_assert(N%16 == 0);
    std::array<float,16> accum{};
    for (size_t i = 0; i < N; i += 16)
        for (size_t j = 0; j < 16; ++j) accum[j] += x[i+j]*y[i+j];
    return std::accumulate(accum.begin(),accum.end(),0.f);
}

template<size_t N> void norm(float* x, const float* gamma) {
    const float weight = 1.f / std::sqrt(dot<N>(x,x)/N + Eps);
    for (size_t i = 0; i < N; ++i) x[i] *= weight*gamma[i];
}

void stream_norm(Wide& wide, const Wide& gamma) {
    for (size_t i = 0; i < wide.size(); i += Hidden) norm<Hidden>(wide.data()+i,gamma.data()+i);
}

// Both attention and FFN mix four parallel residual streams. The output mixer
// has the same reduction and omits just the four residual injection rows.
struct Mixer {
    struct Mix { Vec x; std::array<float,Streams> inject; };
    Wide gamma;
    ArcLinear down, up;

    Mixer(ArcLinearWorkspace& ws, const Shard& src, const std::string& prefix, bool head = false)
        : gamma(decode<8192>(src,prefix+"norm.weight")),
          down(ws,src.Get(prefix+(head ? "down.weight" : "down_inject.weight")),8192,head ? 256 : 260),
          up(ws,src.Get(prefix+"up.weight"),256,8192) {}

    Mix Reduce(Wide x) const {
        stream_norm(x, gamma);
        std::array<float,260> lo{};
        down.Apply(x.data(),lo.data());
        for (size_t i = 0; i < 256; ++i) lo[i] = silu(0.25f * lo[i]);
        Wide gates;
        up.Apply(lo.data(),gates.data());
        Mix result{};
        for (size_t s = 0; s < Streams; ++s) {
            result.inject[s] = 2*sigmoid(0.25f*lo[256+s]);
            for (size_t j = 0; j < Hidden; ++j) {
                const size_t i = s*Hidden+j;
                result.x[j] += 0.25f*x[i]*sigmoid(gates[i]);
            }
        }
        return result;
    }

    static void Add(Wide& x, const Vec& y, const Mix& mix) {
        for (size_t s = 0; s < Streams; ++s)
            for (size_t i = 0; i < Hidden; ++i) x[s*Hidden+i] += mix.inject[s]*y[i];
    }
};

template<size_t Dilation> struct Depthwise {
    std::array<float,4*8192> weights;
    std::array<Wide,3*Dilation> history{};
    explicit Depthwise(const Shard& src, const std::string& name)
        : weights(decode<4*8192>(src,name,4)) {}
    void Apply(size_t pos, const float* input, float* out) {
        auto& first = history[pos%history.size()];
        const auto& second = history[(pos+Dilation)%history.size()];
        const auto& third = history[(pos+2*Dilation)%history.size()];
        for (size_t j = 0; j < first.size(); ++j) {
            const float* w = weights.data()+4*j;
            const float v = w[0]*first[j] + w[1]*second[j] + w[2]*third[j] + w[3]*input[j];
            first[j] = input[j];
            out[j] = silu(v);
        }
    }
};

struct Ple {
    ArcLinear key, value;
    Wide keyNorm, queryNorm, convNorm;
    Depthwise<3> conv;

    Ple(ArcLinearWorkspace& ws, const Shard& src)
        : key(ws,src.Get("blk.1.ple_key.weight"),Hidden,8192),
          value(ws,src.Get("blk.1.ple_value.weight"),Hidden,Hidden),
          keyNorm(decode<8192>(src,"blk.1.ple_norm_key.weight")),
          queryNorm(decode<8192>(src,"blk.1.ple_norm_query.weight")),
          convNorm(decode<8192>(src,"blk.1.ple_norm_conv.weight")),
          conv(src,"blk.1.ple_conv1d.weight") {}

    void Apply(size_t pos, const Vec& embedding, Wide& x) {
        Wide keys, query=x, gated, activated;
        Vec v;
        key.Apply(embedding,keys);
        value.Apply(embedding,v);
        stream_norm(keys,keyNorm);
        stream_norm(query,queryNorm);
        for (size_t j = 0; j < x.size(); j += Hidden) {
            const float score = dot<Hidden>(keys.data()+j,query.data()+j)/std::sqrt(float(Hidden));
            const float mag = std::sqrt(std::max(std::abs(score), Eps));
            const float gate = sigmoid(score == 0 ? 0.f : std::copysign(mag, score));
            for (size_t i = 0; i < Hidden; ++i) gated[j+i] = gate*v[i];
        }
        Wide normalized = gated;
        stream_norm(normalized,convNorm);
        conv.Apply(pos,normalized.data(),activated.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += gated[i]+activated[i];
    }
};

// GGUF tiles V heads instead of storing adjacent V heads per Q/K head.
// The recurrence is kept in FP32, with value as the outer matrix dimension.
struct DeltaNet {
    ArcLinear qkvz, betaAlpha, output;
    Depthwise<1> conv;
    std::array<float,32> a, dt;
    std::array<float,128> gamma;
    std::array<float,32*128*128> state{};

    DeltaNet(ArcLinearWorkspace& ws, const Shard& src, const std::string& p)
        : qkvz(ws,src.Get(p+"attn_qkv_gate.weight"),Hidden,12288),
          betaAlpha(ws,src.Get(p+"ssm_beta_alpha.weight"),Hidden,64),
          output(ws,src.Get(p+"ssm_out.weight"),4096,Hidden),
          conv(src,p+"ssm_conv1d.weight"), a(decode<32>(src,p+"ssm_a")),
          dt(decode<32>(src,p+"ssm_dt.bias")), gamma(decode<128>(src,p+"ssm_norm.weight")) {}

    void Apply(size_t pos, const Vec& x, Vec& y) {
        std::array<float,12288> proj;
        std::array<float,64> ba;
        Wide qkv;
        std::array<float,4096> result;
        qkvz.Apply(x,proj);
        betaAlpha.Apply(x,ba);
        conv.Apply(pos,proj.data(),qkv.data());
        for (size_t i = 0; i < 4096; i += 128) {
            float* v = qkv.data()+i;
            const float inverse = 1.f/std::sqrt(dot<128>(v,v)+Eps);
            for (size_t j = 0; j < 128; ++j) v[j] *= inverse;
        }
        for (size_t h = 0; h < 32; ++h) {
            const float* q = qkv.data()+128*(h%16);
            const float* k = q+2048;
            const float* v = qkv.data()+4096+h*128;
            const float* z = proj.data()+8192+h*128;
            const float beta = sigmoid(ba[h]);
            const float decay = std::exp(a[h]*softplus(ba[h+32]+dt[h]));
            auto* out = result.data()+128*h;
            for (size_t j = 0; j < 128; ++j) {
                auto* row = state.data()+(h*128+j)*128;
                const float delta = (v[j]-decay*dot<128>(row,k))*beta;
                for (size_t i = 0; i < 128; ++i) row[i] = decay*row[i]+delta*k[i];
                out[j] = dot<128>(row,q) / std::sqrt(128.f);
            }
            norm<128>(out,gamma.data());
            for (size_t i = 0; i < 128; ++i) out[i] *= sigmoid(z[i]);
        }
        output.Apply(result,y);
    }

    void Reset() {
        state.fill(0);
        conv.history.fill({});
    }
};

struct FullAttention {
    ArcLinear q, k, v, indexQ, indexK, output;
    Low qNorm, kNorm;
    SparseAttention::IndexKey iqNorm, ikNorm;
    SparseAttention cache;

    FullAttention(ArcLinearWorkspace& ws, const Shard& src, const std::string& p, size_t context)
        : q(ws,src.Get(p+"attn_q.weight"),Hidden,8192),
          k(ws,src.Get(p+"attn_k.weight"),Hidden,512),
          v(ws,src.Get(p+"attn_v.weight"),Hidden,512),
          indexQ(ws,src.Get(p+"indexer.q_proj.weight"),Hidden,512),
          indexK(ws,src.Get(p+"indexer.k_proj.weight"),Hidden,128),
          output(ws,src.Get(p+"attn_output.weight"),4096,Hidden),
          qNorm(decode<256>(src,p+"attn_q_norm.weight")), kNorm(decode<256>(src,p+"attn_k_norm.weight")),
          iqNorm(decode<128>(src,p+"indexer.q_norm.weight")), ikNorm(decode<128>(src,p+"indexer.k_norm.weight")),
          cache(context) {}

    void Apply(const Vec& input, Vec& y) {
        Wide qg;
        SparseAttention::Kv keys, values;
        SparseAttention::Queries queries, out;
        SparseAttention::IndexKey index;
        SparseAttention::IndexQueries iq{};
        q.Apply(input,qg);
        k.Apply(input,keys);
        v.Apply(input,values);
        indexK.Apply(input,index);
        if ((cache.Size()+1)/4 > SparseAttention::Top) {
            indexQ.Apply(input,iq);
            for (size_t i = 0; i < iq.size(); i += 128) norm<128>(iq.data()+i,iqNorm.data());
        }
        for (size_t h = 0; h < 16; ++h) {
            auto* dst = queries.data()+256*h;
            std::copy_n(qg.data()+512*h,256,dst);
            norm<256>(dst,qNorm.data());
        }
        for (size_t h = 0; h < 2; ++h) norm<256>(keys.data()+256*h,kNorm.data());
        cache.Append(keys,values,index,ikNorm);
        cache.Attend(queries,iq,out);
        for (size_t h = 0; h < 16; ++h) {
            for (size_t i = 0; i < 256; ++i) out[256*h+i] *= sigmoid(qg[512*h+256+i]);
        }
        output.Apply(out,y);
    }
};

struct Layer {
    Mixer attentionMix, ffnMix;
    std::unique_ptr<DeltaNet> recurrent;
    std::unique_ptr<FullAttention> full;
    ArcMoeLayer moe;

    Layer(ArcLinearWorkspace& ws, ArcMoeWorkspace& ms, const Model& model, size_t i,
          const std::string& p, const ArcDecoder::Options& opts)
        : attentionMix(ws,model.Main(),p+"hc_attn_"), ffnMix(ws,model.Main(),p+"hc_ffn_"),
          moe(ms,model,i,opts.slots) {
        if (i == Model::Layers || i%4 == 3) full = std::make_unique<FullAttention>(ws,model.Main(),p,opts.context);
        else recurrent = std::make_unique<DeltaNet>(ws,model.Main(),p);
    }

    void Apply(size_t pos, Wide& x) {
        const auto attention = attentionMix.Reduce(x);
        Vec y;
        if (full) full->Apply(attention.x,y);
        else recurrent->Apply(pos,attention.x,y);
        Mixer::Add(x,y,attention);
        const auto ffn = ffnMix.Reduce(x);
        const auto result = moe.Forward(ffn.x);
        Mixer::Add(x,result.output,ffn);
    }
};
// Only mutable sequence state belongs in the checkpoint. Device weights and
// their LRU order can survive a rejected draft without affecting later logits.
struct Checkpoint {
    struct Recurrent {
        decltype(DeltaNet::state) state;
        decltype(Depthwise<1>::history) conv;
    };
    std::array<Recurrent,30> recurrent;
    std::array<SparseAttention::Mark,10> full;
    SparseAttention::Mark draft;
    decltype(Depthwise<3>::history) ple;
    Wide last;
    std::array<int,3> history;
    size_t pos;
};

void validate(const ArcDecoder::Logits& v) {
    for (float f : v) if (!std::isfinite(f)) throw std::runtime_error("Invalid GSQ logit");
}

struct Draft {
    Wide hNorm;
    Vec eNorm;
    ArcLinear projection;
    Layer layer;
    Mixer head;
    ArcDecoder::Logits scratch;
    Checkpoint saved;

    Draft(ArcLinearWorkspace& ws, ArcMoeWorkspace& ms, const Model& model, ArcDecoder::Options options)
        : hNorm(decode<8192>(model.Main(),"blk.40.nextn.hnorm.weight")),
          eNorm(decode<2048>(model.Main(),"blk.40.nextn.enorm.weight")),
          projection(ws,model.Main().Get("blk.40.nextn.eh_proj.weight"),4096,Hidden),
          layer(ws,ms,model,Model::Layers,"blk.40.",options),
          head(ws,model.Main(),"blk.40.nextn.hc_head_",true), scratch(ArcDecoder::Vocab) {}

    void Advance(Wide previous, Vec embedding, const ArcLinear& lm, int* proposal) {
        norm<8192>(previous.data(),hNorm.data());
        norm<Hidden>(embedding.data(),eNorm.data());
        std::array<float,2*Hidden> input;
        std::copy(embedding.begin(),embedding.end(),input.begin());
        Wide x;
        for (size_t offset = 0; offset < x.size(); offset += Hidden) {
            std::copy_n(previous.data()+offset,Hidden,input.data()+Hidden);
            projection.Apply(input.data(),x.data()+offset);
        }
        if (!proposal) {
            // During prompt processing only the draft KV prefix is needed.
            Vec unused;
            layer.full->Apply(layer.attentionMix.Reduce(x).x,unused);
            return;
        }
        layer.Apply(layer.full->cache.Size(),x);
        lm.Apply(head.Reduce(x).x.data(),scratch.data());
        validate(scratch);
        *proposal = int(std::max_element(scratch.begin(),scratch.end())-scratch.begin());
    }
};
} // namespace

struct ArcDecoder::Impl {
    const Model& model;
    Options options;
    ArcLinearWorkspace ws;
    ArcMoeWorkspace ms;
    Ple ple;
    Mixer head;
    ArcLinear lm;
    std::array<std::unique_ptr<Layer>,Model::Layers> layers;
    std::unique_ptr<Draft> draft;
    Wide last{};
    const Tensor& tokens;
    std::array<int,3> history{};
    size_t pos = 0;
    bool valid = true;

    Impl(aurex::Context& ctx, const Model& m, Options opts)
        : model(m), options(opts), ws(ctx), ms(ctx), ple(ws,m.Main()),
          head(ws,m.Main(),"output_hc_",true), lm(ws,m.Main().Get("output.weight"),Hidden,Vocab),
          tokens(m.Main().Get("token_embd.weight")) {
        if (!opts.context || opts.context > SparseAttention::MaxContext)
            throw std::invalid_argument("Context exceeds the native 1M limit");
        for (size_t i = 0; i < layers.size(); ++i)
            layers[i] = std::make_unique<Layer>(ws,ms,m,i,"blk."+std::to_string(i)+".",options);
        if (opts.mtp) draft = std::make_unique<Draft>(ws,ms,m,opts);
    }

    void CheckpointState(bool restore) {
        auto& c = draft->saved;
        auto transfer = [restore](auto& live, auto& saved) {
            if (restore) live = saved;
            else saved = live;
        };
        auto cache = [restore](SparseAttention& kv, SparseAttention::Mark& mark) {
            if (restore) kv.Restore(mark);
            else mark = kv.Save();
        };
        transfer(last,c.last);
        transfer(history,c.history);
        transfer(pos,c.pos);
        transfer(ple.conv.history,c.ple);
        cache(draft->layer.full->cache,c.draft);
        size_t f = 0, r = 0;
        for (auto& layer : layers) {
            if (layer->full) cache(layer->full->cache,c.full.at(f++));
            else {
                auto& target = c.recurrent.at(r++);
                transfer(layer->recurrent->state,target.state);
                transfer(layer->recurrent->conv.history,target.conv);
            }
        }
    }

    void Step(int token, Logits* logits, int* proposal = nullptr) {
        if (!valid) throw std::runtime_error("Reset decoder after failed step");
        if (pos >= options.context) throw std::length_error("GSQ context exhausted");
        if (token < 0 || size_t(token) >= Vocab) throw std::out_of_range("GSQ token id");
        if (logits) logits->resize(Vocab);
        valid = false;
        Vec embedding;
        tokens.Decode(token,embedding.data(),Hidden);
        if (draft && pos) draft->Advance(last,embedding,lm,proposal);
        Wide x;
        for (size_t i = 0; i < Streams; ++i) std::copy(embedding.begin(),embedding.end(),x.begin()+i*Hidden);
        history[0] = history[1];
        history[1] = history[2];
        history[2] = token;
        const auto count = std::min<size_t>(pos+1,history.size());
        const auto ngram = model.LookupNgram(history.data()+history.size()-count,count);
        for (size_t i = 0; i < layers.size(); ++i) {
            if (i == 1) ple.Apply(pos,ngram,x);
            layers[i]->Apply(pos,x);
        }
        if (draft) last = x;
        if (logits) {
            const auto mixed = head.Reduce(x);
            lm.Apply(mixed.x.data(),logits->data());
            validate(*logits);
        }
        ++pos;
        valid = true;
    }

    int VerifyGreedy(int token, Logits& next) {
        if (!draft) throw std::logic_error("Enable MTP before verification");
        if (!pos || pos+2 > options.context) {
            Step(token,&next);
            return -1;
        }
        next.resize(Vocab);
        int proposal = -1;
        Step(token,nullptr,&proposal);
        const auto first = head.Reduce(last);
        // Never consume a speculative end marker.
        if (proposal == 248044 || proposal == 248046) {
            lm.Apply(first.x.data(),next.data());
            validate(next);
            return -1;
        }
        CheckpointState(false);
        Step(proposal,nullptr);
        valid = false;
        const auto second = head.Reduce(last);
        lm.ApplyPair(first.x.data(),second.x.data(),next.data(),draft->scratch.data());
        validate(next);
        validate(draft->scratch);
        const int verified = int(std::max_element(next.begin(),next.end())-next.begin());
        if (proposal == verified) next.swap(draft->scratch);
        else CheckpointState(true);
        valid = true;
        return proposal == verified ? proposal : -1;
    }
};

ArcDecoder::ArcDecoder(aurex::Context& ctx, const Model& m, Options opts)
    : impl(std::make_unique<Impl>(ctx,m,opts)) {}
ArcDecoder::~ArcDecoder() = default;
size_t ArcDecoder::Position() const { return impl->pos; }
size_t ArcDecoder::Capacity() const { return impl->options.context; }
void ArcDecoder::Step(int token, Logits* logits) { impl->Step(token,logits); }
int ArcDecoder::VerifyGreedy(int token, Logits& next) { return impl->VerifyGreedy(token,next); }
void ArcDecoder::Reset() {
    if (impl->draft) impl->draft->layer.full->cache.Reset();
    for (auto& layer : impl->layers) {
        if (layer->full) layer->full->cache.Reset();
        else layer->recurrent->Reset();
    }
    impl->ple.conv.history.fill({});
    impl->history.fill(0);
    impl->pos = 0;
    impl->valid = true;
}
size_t ArcDecoder::KvBytes() const {
    size_t bytes = impl->draft ? impl->draft->layer.full->cache.AllocatedBytes() : 0;
    for (const auto& layer : impl->layers) if (layer->full) bytes += layer->full->cache.AllocatedBytes();
    return bytes;
}
ArcMoeLayer::Stats ArcDecoder::CacheStats() const {
    ArcMoeLayer::Stats result;
    for (const auto& layer : impl->layers) {
        const auto stats = layer->moe.GetStats();
        result.calls += stats.calls;
        result.hits += stats.hits;
        result.misses += stats.misses;
        result.evictions += stats.evictions;
        result.uploadedBytes += stats.uploadedBytes;
    }
    return result;
}
} // namespace aila::gsq
