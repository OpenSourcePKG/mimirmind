// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling
//
// Bienenelfe-1.1 (`kolibri1_1`) sparse attention, roadmap 5.40.5.
//
// Reference: Aleph Alpha "sparse attention in Bienenelfe 1.1" + llama.cpp
// PR 32891 (build_attn_sparse). Per query token p (absolute position):
//   - always attended: sinks [0, nSink) and the recent window
//     [p - nLocal + 1, p] (includes p itself);
//   - candidates j in [nSink, p - nLocal] are scored with the routing heads
//     (the query heads of KV group 0) against the key of KV head 0:
//       s_j = sum_h ReLU(q_h . k_j)      (q_h NVFP4-rounded, k_j from the cache,
//                                         already NVFP4-rounded on write)
//     The reference's mean over heads and 1/sqrt(d) are positive constants and
//     do not change the ranking, so they are dropped here;
//   - the top-`topK` candidates by s_j join the sinks and the recent window;
//     attention is a plain softmax over those <= nSink + topK + nLocal keys.
// A row with p + 1 <= nSink + topK + nLocal attends to every key [0, p] —
// that is exactly dense causal attention (the reference keeps all of them).
// The coarse 16-token block step of the reference only runs above 16384 keys
// (its pool then covers less than the whole context); it is not implemented
// here and the host refuses contexts that would need it.
//
// Kernels:
//   nvfp4_round_rows       x <- NVFP4 round-trip, groups of 16 contiguous values
//   sparse_index_score_*   scores[row, j] for every candidate j of every sparse row
//   sparse_index_topk      per sparse row: indices of the top-k scores (radix select)
//   attention_sparse_*     softmax attention over sinks + selected + recent keys
// `_f32` / `_fp16` suffixes take an F32 or FP16 KV cache.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <math.h>
#include <stdint.h>

#ifndef SPARSE_MAX_KEYS
#define SPARSE_MAX_KEYS 4096   // >= nSink + topK + nLocal (Bienenelfe-1.1: 2184)
#endif
#ifndef SPARSE_MAX_ROUTE
#define SPARSE_MAX_ROUTE 16    // routing heads per KV group (Bienenelfe-1.1: 12)
#endif
#ifndef SPARSE_MAX_DIM_PER_LANE
#define SPARSE_MAX_DIM_PER_LANE 8   // headDim <= 256
#endif

namespace {

__device__ __forceinline__ float loadKv(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float loadKv(const __half* p, size_t i) { return __half2float(p[i]); }

// E2M1 round-to-nearest-even of |v| <= 6 (saturating), returns the value.
__device__ __forceinline__ float e2m1Round(float v) {
    const float a = fabsf(v);
    float r;
    if      (a <= 0.25f) r = 0.0f;
    else if (a <  0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a <  1.75f) r = 1.5f;
    else if (a <= 2.5f)  r = 2.0f;
    else if (a <  3.5f)  r = 3.0f;
    else if (a <= 5.0f)  r = 4.0f;
    else                 r = 6.0f;
    return v < 0.0f ? -r : r;
}

// NVFP4 group scale: e4m3(max(amax / 6, 2^-9)), round-trip through E4M3.
__device__ __forceinline__ float nvfp4Scale(float amax) {
    const float s = fmaxf(amax / 6.0f, 1.0f / 512.0f);
    return static_cast<float>(__nv_fp8_e4m3(s));
}

__device__ __forceinline__ float warpSum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warpMax(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Is query row `p` (absolute) sparse, i.e. has more keys than it attends?
__device__ __forceinline__ bool isSparseRow(int p, int nSink, int nLocal, int topK) {
    return p + 1 > nSink + topK + nLocal;
}

} // namespace

// ---------------------------------------------------------------------------
// x[g*16 .. g*16+15] <- NVFP4 round-trip, one thread per group, g < nGroups.
extern "C" __global__ void nvfp4_round_rows(float* __restrict__ x, const int nGroups) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nGroups) {
        return;
    }
    float* p = x + static_cast<size_t>(g) * 16;
    float v[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = p[i];
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float s   = nvfp4Scale(amax);
    const float inv = 1.0f / s;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        p[i] = s * e2m1Round(v[i] * inv);
    }
}

// ---------------------------------------------------------------------------
// Index scores. grid (T_q, nChunks), block 256 (8 warps); one warp per
// candidate. q: [T_q, nHeads*headDim] (post-QK-norm, no RoPE); k: cache base of
// the KV-source layer, [*, nKvHeads*headDim]; scores: [T_q, ldS] at column j.
template <typename KvT>
__device__ void sparseIndexScore(const float* __restrict__ q, const KvT* __restrict__ k,
                                 float* __restrict__ scores, const int ldS,
                                 const int posOffset, const int nHeads, const int nKvHeads,
                                 const int headDim, const int nRoute, const int nSink,
                                 const int nLocal, const int topK) {
    const int row = blockIdx.x;
    const int p   = posOffset + row;
    if (!isSparseRow(p, nSink, nLocal, topK)) {
        return;
    }
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int nWarp = blockDim.x >> 5;

    // Routing queries (heads 0..nRoute-1 = KV group 0), NVFP4-rounded in
    // groups of 16 along head_dim, staged in shared memory.
    __shared__ float qs[SPARSE_MAX_ROUTE * SPARSE_MAX_DIM_PER_LANE * 32];
    const float* qRow = q + static_cast<size_t>(row) * nHeads * headDim;
    const int nQ = nRoute * headDim;
    for (int i = threadIdx.x; i < nQ; i += blockDim.x) {
        qs[i] = qRow[i];
    }
    __syncthreads();
    for (int g = threadIdx.x; g < nQ / 16; g += blockDim.x) {
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(qs[g * 16 + i]));
        const float s = nvfp4Scale(amax), inv = 1.0f / s;
        for (int i = 0; i < 16; ++i) qs[g * 16 + i] = s * e2m1Round(qs[g * 16 + i] * inv);
    }
    __syncthreads();

    const int kvStride = nKvHeads * headDim;
    const int jEnd     = p - nLocal;   // inclusive
    float* sRow = scores + static_cast<size_t>(row) * ldS;
    for (int j = nSink + blockIdx.y * nWarp + warp; j <= jEnd; j += gridDim.y * nWarp) {
        const KvT* kj = k + static_cast<size_t>(j) * kvStride;   // KV head 0
        float kd[SPARSE_MAX_DIM_PER_LANE];
        int nd = 0;
        for (int d = lane; d < headDim; d += 32) kd[nd++] = loadKv(kj, d);
        float s = 0.0f;
        for (int h = 0; h < nRoute; ++h) {
            float acc = 0.0f;
            int i = 0;
            for (int d = lane; d < headDim; d += 32) acc += qs[h * headDim + d] * kd[i++];
            acc = warpSum(acc);
            s += fmaxf(acc, 0.0f);
        }
        if (lane == 0) {
            sRow[j] = s;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void sparse_index_score_f32(
    const float* q, const float* k, float* scores, int ldS, int posOffset, int nHeads,
    int nKvHeads, int headDim, int nRoute, int nSink, int nLocal, int topK) {
    sparseIndexScore<float>(q, k, scores, ldS, posOffset, nHeads, nKvHeads, headDim,
                            nRoute, nSink, nLocal, topK);
}

extern "C" __global__ __launch_bounds__(256) void sparse_index_score_fp16(
    const float* q, const __half* k, float* scores, int ldS, int posOffset, int nHeads,
    int nKvHeads, int headDim, int nRoute, int nSink, int nLocal, int topK) {
    sparseIndexScore<__half>(q, k, scores, ldS, posOffset, nHeads, nKvHeads, headDim,
                             nRoute, nSink, nLocal, topK);
}

// ---------------------------------------------------------------------------
// Top-k by radix select. grid (T_q), block 1024. Scores are >= 0, so their
// IEEE bits order like unsigned ints. Four 8-bit MSB passes find the k-th
// largest value exactly; every score above it plus the first `need` ties fill
// idx[row, 0..topK). Order inside the row is unspecified (attention is
// order-free).
extern "C" __global__ __launch_bounds__(1024) void sparse_index_topk(
    const float* __restrict__ scores, const int ldS, int* __restrict__ idx,
    const int posOffset, const int nSink, const int nLocal, const int topK) {
    const int row = blockIdx.x;
    const int p   = posOffset + row;
    if (!isSparseRow(p, nSink, nLocal, topK)) {
        return;
    }
    const int jBeg = nSink, jEnd = p - nLocal;   // candidates, inclusive
    const unsigned* bits = reinterpret_cast<const unsigned*>(scores + static_cast<size_t>(row) * ldS);

    __shared__ unsigned hist[256];
    __shared__ unsigned sPrefix, sNeed, sCntHi, sCntTie;
    if (threadIdx.x == 0) {
        sPrefix = 0u;
        sNeed   = static_cast<unsigned>(topK);
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0u;
        __syncthreads();
        const unsigned maskHi = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        const unsigned prefix = sPrefix;
        for (int j = jBeg + threadIdx.x; j <= jEnd; j += blockDim.x) {
            const unsigned v = bits[j];
            if ((v & maskHi) == prefix) {
                atomicAdd(&hist[(v >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned need = sNeed, cum = 0u;
            int b = 255;
            for (; b > 0; --b) {
                if (cum + hist[b] >= need) break;
                cum += hist[b];
            }
            sPrefix = prefix | (static_cast<unsigned>(b) << shift);
            sNeed   = need - cum;
        }
        __syncthreads();
    }

    const unsigned thr  = sPrefix;
    const unsigned ties = sNeed;                  // how many == thr to take
    const int      nHi  = topK - static_cast<int>(ties);
    if (threadIdx.x == 0) {
        sCntHi  = 0u;
        sCntTie = 0u;
    }
    __syncthreads();
    int* out = idx + static_cast<size_t>(row) * topK;
    for (int j = jBeg + threadIdx.x; j <= jEnd; j += blockDim.x) {
        const unsigned v = bits[j];
        if (v > thr) {
            out[atomicAdd(&sCntHi, 1u)] = j;
        } else if (v == thr) {
            const unsigned t = atomicAdd(&sCntTie, 1u);
            if (t < ties) {
                out[nHi + static_cast<int>(t)] = j;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Attention over the kept keys. grid (nHeads, T_q), block 128 (4 warps).
// Dense rows (p + 1 <= nSink + topK + nLocal) attend to [0, p]. q/out:
// [T_q, nHeads*headDim]; k/v: [*, nKvHeads*headDim]; idx: [T_q, topK].
template <typename KvT>
__device__ void attentionSparse(const float* __restrict__ q, const KvT* __restrict__ k,
                                const KvT* __restrict__ v, float* __restrict__ out,
                                const int* __restrict__ idx, const int nHeads,
                                const int nKvHeads, const int headDim, const int posOffset,
                                const float scale, const int nSink, const int nLocal,
                                const int topK) {
    const int hq   = blockIdx.x;
    const int row  = blockIdx.y;
    const int p    = posOffset + row;
    const int hkv  = (hq * nKvHeads) / nHeads;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nWarp = blockDim.x >> 5;
    const int kvStride = nKvHeads * headDim;
    const bool sparse  = isSparseRow(p, nSink, nLocal, topK);
    const int  nKeys   = sparse ? (nSink + topK + nLocal) : (p + 1);
    const int* sel     = idx + static_cast<size_t>(row) * topK;

    __shared__ float sc[SPARSE_MAX_KEYS];
    __shared__ int   key[SPARSE_MAX_KEYS];
    __shared__ float red[32];

    for (int i = threadIdx.x; i < nKeys; i += blockDim.x) {
        int j;
        if (!sparse)            j = i;
        else if (i < nSink)     j = i;
        else if (i < nSink + topK) j = sel[i - nSink];
        else                    j = p - nLocal + 1 + (i - nSink - topK);
        key[i] = j;
    }

    const float* qv = q + static_cast<size_t>(row) * nHeads * headDim
                        + static_cast<size_t>(hq) * headDim;
    float qd[SPARSE_MAX_DIM_PER_LANE];
    {
        int n = 0;
        for (int d = lane; d < headDim; d += 32) qd[n++] = qv[d];
    }
    __syncthreads();

    // Pass 1: scores, one warp per key.
    float mLoc = -INFINITY;
    for (int i = warp; i < nKeys; i += nWarp) {
        const KvT* kv = k + static_cast<size_t>(key[i]) * kvStride
                          + static_cast<size_t>(hkv) * headDim;
        float acc = 0.0f;
        int n = 0;
        for (int d = lane; d < headDim; d += 32) acc += qd[n++] * loadKv(kv, d);
        acc = warpSum(acc) * scale;
        if (lane == 0) sc[i] = acc;
        mLoc = fmaxf(mLoc, acc);
    }
    if (lane == 0) red[warp] = mLoc;
    __syncthreads();
    float mx = -INFINITY;
    for (int w = 0; w < nWarp; ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();

    // Pass 2: exp + sum.
    float sLoc = 0.0f;
    for (int i = threadIdx.x; i < nKeys; i += blockDim.x) {
        const float e = __expf(sc[i] - mx);
        sc[i] = e;
        sLoc += e;
    }
    sLoc = warpSum(sLoc);
    if (lane == 0) red[warp] = sLoc;
    __syncthreads();
    float sum = 0.0f;
    for (int w = 0; w < nWarp; ++w) sum += red[w];
    const float inv = 1.0f / sum;

    // Pass 3: out[d] = sum_i p_i * v[key_i][d]; one thread per d.
    float* ov = out + static_cast<size_t>(row) * nHeads * headDim
                    + static_cast<size_t>(hq) * headDim;
    for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < nKeys; ++i) {
            acc += sc[i] * loadKv(v + static_cast<size_t>(key[i]) * kvStride
                                    + static_cast<size_t>(hkv) * headDim, d);
        }
        ov[d] = acc * inv;
    }
}

extern "C" __global__ __launch_bounds__(128) void attention_sparse_f32(
    const float* q, const float* k, const float* v, float* out, const int* idx, int nHeads,
    int nKvHeads, int headDim, int posOffset, float scale, int nSink, int nLocal, int topK) {
    attentionSparse<float>(q, k, v, out, idx, nHeads, nKvHeads, headDim, posOffset, scale,
                           nSink, nLocal, topK);
}

extern "C" __global__ __launch_bounds__(128) void attention_sparse_fp16(
    const float* q, const __half* k, const __half* v, float* out, const int* idx, int nHeads,
    int nKvHeads, int headDim, int posOffset, float scale, int nSink, int nLocal, int topK) {
    attentionSparse<__half>(q, k, v, out, idx, nHeads, nKvHeads, headDim, posOffset, scale,
                            nSink, nLocal, topK);
}
