// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling
//
// cuDNN 9 SDPA prefill-attention wrapper — see CudnnSdpaPrefill.hpp.

#include "compute/cuda/CudnnSdpaPrefill.hpp"

#include <cudnn_frontend.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <unordered_map>

namespace fe = cudnn_frontend;

namespace mimirmind::compute::cuda {

namespace {

__global__ void castF32ToBf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out,
                              std::size_t n) {
    std::size_t i = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(in[i]);
}
// Write the two actual seqlens on-device (values marshaled as launch args, so no
// host buffer + no per-call cudaStreamSynchronize — the old sync serialized every
// call, which dominated the per-seq serving prefill loop).
__global__ void setSeqLens(int* __restrict__ seqQ, int* __restrict__ seqKV,
                           int tq, int tkv) {
    *seqQ  = tq;
    *seqKV = tkv;
}
__global__ void castBf16ToF32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                              std::size_t n) {
    std::size_t i = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

struct CachedGraph {
    std::shared_ptr<fe::graph::Graph> graph;
    std::shared_ptr<fe::graph::Tensor_attributes> Q, K, V, O, seqQ, seqKV;
    int64_t workspaceBytes{0};
};

// Default max prefill seqlen the cuDNN graphs are built for; overridden at
// runtime via CudnnSdpaPrefill::setMaxSeqLen (tracks runtime.maxContextTokens).
// T_kv/T_q beyond the active cap fall back to the (slow, O(n^2)) hand kernel —
// the head_dim=256 "cliff" (below the cap cuDNN is ~16ms@8k; above it the
// fallback is 6000ms+@16k). Bucketed per power-of-2 (bucketS), so a higher cap
// only adds a few cached graphs; the bf16 scratch is sized to the cap once.
static constexpr int kSmaxDefault = 32768;

}  // namespace

struct CudnnSdpaPrefill::Impl {
    cudnnHandle_t handle{nullptr};
    bool handleOk{false};
    int  smax{kSmaxDefault};   // active max prefill seqlen (setMaxSeqLen)
    std::unordered_map<uint64_t, CachedGraph> cache;

    // bf16 + workspace device scratch (grown on demand).
    __nv_bfloat16 *dQ{nullptr}, *dK{nullptr}, *dV{nullptr}, *dO{nullptr};
    std::size_t qCap{0}, kCap{0}, vCap{0}, oCap{0};   // K and V need SEPARATE caps
    int32_t     *dSeqQ{nullptr}, *dSeqKV{nullptr};    // per-call actual seqlens (device)
    void*       dWs{nullptr};
    std::size_t wsCap{0};

    Impl() {
        if (cudnnCreate(&handle) == CUDNN_STATUS_SUCCESS) handleOk = true;
    }
    ~Impl() {
        if (dQ) cudaFree(dQ);
        if (dK) cudaFree(dK);
        if (dV) cudaFree(dV);
        if (dO) cudaFree(dO);
        if (dSeqQ) cudaFree(dSeqQ);
        if (dSeqKV) cudaFree(dSeqKV);
        if (dWs) cudaFree(dWs);
        if (handle) cudnnDestroy(handle);
    }

    // One ragged graph per attention shape (nHeads,nKvHeads,headDim) and per
    // (Q bucket, KV bucket); the actual T_q/T_kv are passed at execute via
    // seq_len tensors, so lengths inside a bucket pair share a graph.
    static int log2i(int v) {
        int l = 0;
        while ((1 << l) < v) ++l;
        return l;
    }
    static uint64_t key(int nHeads, int nKvHeads, int headDim, int sQ, int sKv) {
        return ((uint64_t)(uint32_t)log2i(sQ)  << 40) |
               ((uint64_t)(uint32_t)log2i(sKv) << 32) |
               ((uint64_t)(uint32_t)nHeads  << 20) |
               ((uint64_t)(uint32_t)nKvHeads << 12) |
                (uint64_t)(uint32_t)headDim;
    }

    // Round a length up to a power-of-2 bucket in [lo, smax]. A graph built for a
    // tight bucket picks a far better plan than the fixed-8192 one (~5-15x on the
    // attention term, measured), while keeping the cache to a handful of graphs.
    static int bucketS(int T, int smax, int lo) {
        int s = lo;
        while (s < T && s < smax) s <<= 1;
        return s;
    }
    // KV bucket floor (unchanged) and Q bucket floor. 5.21.22: Q gets its OWN
    // bucket. With one shared S the graph padded Q to the KV bucket, and cuDNN
    // paid for the padded query rows: a 7-token chunk at position 16k cost as
    // much as a 32768 x 32768 attention (~1.9 s on GB10, ~7 s of a 16k TTFT).
    static constexpr int kKvBucketMin = 1024;
    static constexpr int kQBucketMin  = 128;

    template <typename T>
    static bool grow(T*& ptr, std::size_t& cap, std::size_t need) {
        if (need <= cap) return true;
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        if (cudaMalloc(&ptr, need * sizeof(T)) != cudaSuccess) { cap = 0; return false; }
        cap = need;
        return true;
    }

    CachedGraph* getOrBuild(int nHeads, int nKvHeads, int headDim, float scale,
                            int sQ, int sKv) {
        uint64_t k = key(nHeads, nKvHeads, headDim, sQ, sKv);
        auto it = cache.find(k);
        if (it != cache.end()) return &it->second;

        CachedGraph cg;
        cg.graph = std::make_shared<fe::graph::Graph>();
        auto& g  = *cg.graph;
        g.set_io_data_type(fe::DataType_t::BFLOAT16)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);
        const int64_t b = 1, SQ = sQ, SKV = sKv;
        const int64_t D = headDim;
        // ONE ragged graph per (Q bucket, KV bucket). Actual per-call T_q/T_kv
        // come via seq_len tensors + padding mask, so there is no per-length
        // rebuild. POSITION-major physical layout ([pos,head,dim]): head
        // stride = D, seq stride = heads*D. Only rows [0,T_q)/[0,T_kv) hold
        // valid data; the padding mask + bottom-right causal exclude the rest.
        cg.Q = g.tensor(fe::graph::Tensor_attributes().set_name("Q")
                    .set_dim({b, nHeads, SQ, D})
                    .set_stride({(int64_t)nHeads*SQ*D, D, (int64_t)nHeads*D, 1}));
        cg.K = g.tensor(fe::graph::Tensor_attributes().set_name("K")
                    .set_dim({b, nKvHeads, SKV, D})
                    .set_stride({(int64_t)nKvHeads*SKV*D, D, (int64_t)nKvHeads*D, 1}));
        cg.V = g.tensor(fe::graph::Tensor_attributes().set_name("V")
                    .set_dim({b, nKvHeads, SKV, D})
                    .set_stride({(int64_t)nKvHeads*SKV*D, D, (int64_t)nKvHeads*D, 1}));
        cg.seqQ = g.tensor(fe::graph::Tensor_attributes().set_name("seq_q")
                    .set_dim({b,1,1,1}).set_stride({1,1,1,1})
                    .set_data_type(fe::DataType_t::INT32));
        cg.seqKV = g.tensor(fe::graph::Tensor_attributes().set_name("seq_kv")
                    .set_dim({b,1,1,1}).set_stride({1,1,1,1})
                    .set_data_type(fe::DataType_t::INT32));
        // Bottom-right causal + padding: query i (i<T_q) attends keys
        // [0, T_kv-T_q+i]; rows >= seq_len are padding. Covers a first chunk
        // (T_kv==T_q, plain causal) and continuation chunks (T_kv>T_q).
        auto attrs = fe::graph::SDPA_attributes().set_name("sdpa")
                        .set_is_inference(true).set_causal_mask_bottom_right(true)
                        .set_padding_mask(true)
                        .set_seq_len_q(cg.seqQ).set_seq_len_kv(cg.seqKV)
                        .set_attn_scale(scale);
        auto outs = g.sdpa(cg.Q, cg.K, cg.V, attrs);
        cg.O = outs[0];
        cg.O->set_output(true).set_dim({b, nHeads, SQ, D})
             .set_stride({(int64_t)nHeads*SQ*D, D, (int64_t)nHeads*D, 1});

        if (g.validate().is_bad())               return nullptr;
        if (g.build_operation_graph(handle).is_bad()) return nullptr;
        if (g.create_execution_plans({fe::HeurMode_t::A}).is_bad()) return nullptr;
        if (g.check_support(handle).is_bad())     return nullptr;
        if (g.build_plans(handle).is_bad())       return nullptr;
        if (g.get_workspace_size(cg.workspaceBytes).is_bad()) return nullptr;

        auto res = cache.emplace(k, std::move(cg));
        return &res.first->second;
    }
};

CudnnSdpaPrefill::CudnnSdpaPrefill()  : _impl(new Impl()) {}
CudnnSdpaPrefill::~CudnnSdpaPrefill() { delete _impl; }

void CudnnSdpaPrefill::setMaxSeqLen(int smax) {
    // Grow-only: never shrink the cap (would strand already-built graphs /
    // over-tight scratch). Rounds nothing — bucketS handles the power-of-2.
    if (smax > _impl->smax) { _impl->smax = smax; }
}

bool CudnnSdpaPrefill::runF32Causal(void* stream,
                                    const float* q, const float* k, const float* v, float* out,
                                    int T_q, int T_kv, int nHeads, int nKvHeads, int headDim,
                                    float scale) {
    Impl& I = *_impl;
    if (!I.handleOk) return false;
    if (T_kv < T_q || T_kv > I.smax || T_q > I.smax) return false;  // K/V covers Q, within Smax
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    const std::size_t nQ  = (std::size_t)T_q  * nHeads   * headDim;   // valid Q / O rows
    const std::size_t nKV = (std::size_t)T_kv * nKvHeads * headDim;   // valid K / V rows
    // The ragged graph reads Smax rows -> scratch is Smax-sized (fixed, grown once).
    const std::size_t capQ  = (std::size_t)I.smax * nHeads   * headDim;
    const std::size_t capKV = (std::size_t)I.smax * nKvHeads * headDim;
    if (!Impl::grow(I.dQ, I.qCap, capQ) || !Impl::grow(I.dK, I.kCap, capKV) ||
        !Impl::grow(I.dV, I.vCap, capKV) || !Impl::grow(I.dO, I.oCap, capQ))
        return false;
    if (!I.dSeqQ  && cudaMalloc(&I.dSeqQ,  sizeof(int32_t)) != cudaSuccess) return false;
    if (!I.dSeqKV && cudaMalloc(&I.dSeqKV, sizeof(int32_t)) != cudaSuccess) return false;

    auto launchCastTo = [&](const float* in, __nv_bfloat16* o, std::size_t n) {
        const int tpb = 256; const std::size_t blocks = (n + tpb - 1) / tpb;
        castF32ToBf16<<<(unsigned)blocks, tpb, 0, s>>>(in, o, n);
    };
    prof("attn.cast");
    launchCastTo(q, I.dQ, nQ);      // only the valid rows; rest is stale-but-finite (masked)
    launchCastTo(k, I.dK, nKV);
    launchCastTo(v, I.dV, nKV);

    // Actual seqlens (bottom-right causal + padding uses these). Set on-device via
    // a 1-thread kernel — no host buffer, no per-call stream sync.
    setSeqLens<<<1, 1, 0, s>>>(I.dSeqQ, I.dSeqKV, T_q, T_kv);

    const int sKv = Impl::bucketS(T_kv, I.smax, Impl::kKvBucketMin);
    const int sQ  = std::min(Impl::bucketS(T_q, I.smax, Impl::kQBucketMin), sKv);
    CachedGraph* cg = I.getOrBuild(nHeads, nKvHeads, headDim, scale, sQ, sKv);
    if (!cg) return false;
    if (cg->workspaceBytes > 0 &&
        !Impl::grow(reinterpret_cast<char*&>(I.dWs), I.wsCap, (std::size_t)cg->workspaceBytes))
        return false;

    prof("attn.cudnn");
    if (cudnnSetStream(I.handle, s) != CUDNN_STATUS_SUCCESS) return false;
    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void*> pack = {
        {cg->Q, I.dQ}, {cg->K, I.dK}, {cg->V, I.dV}, {cg->O, I.dO},
        {cg->seqQ, I.dSeqQ}, {cg->seqKV, I.dSeqKV}};
    if (cg->graph->execute(I.handle, pack, I.dWs).is_bad()) return false;

    prof("attn.cast");
    const int tpb = 256; const std::size_t blocks = (nQ + tpb - 1) / tpb;
    castBf16ToF32<<<(unsigned)blocks, tpb, 0, s>>>(I.dO, out, nQ);   // valid O rows only
    return true;
}

}  // namespace mimirmind::compute::cuda
