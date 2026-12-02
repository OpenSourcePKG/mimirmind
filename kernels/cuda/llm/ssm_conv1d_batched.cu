// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling
//
// Batched causal depthwise 1-D convolution + SiLU — M-Cuda.Batch
// batched variant of ssm_conv1d (Qwen3-Next GatedDeltaNet). Processes
// nSeq independent sequences, each with its own conv input (the caller
// prepends that sequence's rolling conv-tail), in ONE launch. Math per
// (seq, t, channel) is byte-identical to the single-sequence kernel;
// only a per-sequence offset (blockIdx.y) is added. Cat C-P0 of the
// hybrid batch-dim audit 2026-07-24 (per-sequence conv-tail state).
//
// Layout (per-sequence strides derive from T,channels,K — no new param):
//   convInput : [nSeq, (K-1+T), channels]  seqStride = (K-1+T)*channels
//   out       : [nSeq, T, channels]        seqStride = T*channels
//   kern      : [channels, K]              shared across sequences
// Launch: grid = dim3(ceil(T*channels / LOCAL), nSeq, 1), block = LOCAL.

#include <cuda_runtime.h>

#ifndef SSM_CONV1D_LOCAL
#define SSM_CONV1D_LOCAL 256
#endif

extern "C" __global__ __launch_bounds__(SSM_CONV1D_LOCAL)
void ssm_conv1d_batched(
    const float* __restrict__ convInput,
    const float* __restrict__ kern,
    float*       __restrict__ out,
    const int                 T,             // uniform tokens/slot (varlen: max, for grid)
    const int                 channels,
    const int                 K,
    // 5.21-II varlen (nullptr => uniform, bit-identical): per-slot token count +
    // ragged input/output token offsets. inOff = prefix-sum of (seqT[s]+K-1) rows
    // (each slot's input carries its own K-1 conv-tail); outOff = prefix-sum of
    // seqT (= the recurrence's seqOff).
    const int* __restrict__ seqT   = nullptr,
    const int* __restrict__ inOff  = nullptr,
    const int* __restrict__ outOff = nullptr)
{
    const int seq   = blockIdx.y;
    const int Tseq  = (seqT != nullptr) ? seqT[seq] : T;
    const int gid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = Tseq * channels;
    if (gid >= total) {
        return;
    }
    const int c = gid % channels;
    const int t = gid / channels;

    const size_t inBase  = (size_t)((inOff  != nullptr) ? inOff[seq]
                                    : seq * (T + K - 1)) * channels;
    const size_t outBase = (size_t)((outOff != nullptr) ? outOff[seq]
                                    : seq * T) * channels;
    const float* in = convInput + inBase;

    float acc = 0.0f;
    for (int kk = 0; kk < K; ++kk) {
        acc += in[(size_t)(t + kk) * channels + c] *
               kern[(size_t)c * K + kk];
    }
    out[outBase + (size_t)gid] = acc / (1.0f + expf(-acc));  // SiLU
}

// 5.18.10.2 — batched conv-input PACK. Replaces the host loop of 2*nSeq tiny
// cudaMemcpyAsync per layer (state->convInput + tokens->convInput): the
// 2026-09-03 decode-gap decomposition measured gdn.conv at 18.1 ms/step at
// conc64 (~16x above its ~1 ms traffic floor) — ~7000 micro-copies per step
// across 36 GDN layers made the section launch-bound. One launch builds every
// slot's [conv-tail (K-1 rows) | Tslot token rows] block. Pure copies =
// bit-identical to the memcpy loop. Frozen slots are packed exactly like the
// loop did (the copies always ran; only the SAVE is masked).
//   convState : [nSeq, (K-1)*channels]  per-slot rolling conv tail
//   qkvMixed  : token rows [*, channels], slot seq's tokens at tokOff(seq)
//   convInput : [rows, channels], slot seq's block at inOff(seq) rows
// Decode (seqT==nullptr): Tslot=1, inOff=seq*K, tokOff=seq (pre-varlen layout).
// Launch: grid = dim3(ceil(maxRows*channels / LOCAL), nSeq, 1), block = LOCAL,
//         maxRows = (K-1) + T.
extern "C" __global__ __launch_bounds__(SSM_CONV1D_LOCAL)
void gdn_conv_pack_batched(
    const float* __restrict__ convState,
    const float* __restrict__ qkvMixed,
    float*       __restrict__ convInput,
    const int                 T,             // uniform tokens/slot (varlen: max)
    const int                 channels,
    const int                 K,
    const int* __restrict__ seqT,            // nullptr => uniform T
    const int* __restrict__ inOff,           // nullptr => seq * (T + K - 1)
    const int* __restrict__ tokOff)          // nullptr => seq * T
{
    const int seq       = blockIdx.y;
    const int stateRows = K - 1;
    const int Tseq      = (seqT != nullptr) ? seqT[seq] : T;
    const int rows      = stateRows + Tseq;
    const int gid       = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * channels) {
        return;
    }
    const int r = gid / channels;
    const int c = gid % channels;

    const size_t inBase = (size_t)((inOff != nullptr) ? inOff[seq]
                                   : seq * (T + K - 1)) * channels;
    float v;
    if (r < stateRows) {
        v = convState[((size_t)seq * stateRows + r) * channels + c];
    } else {
        const size_t tokBase = (size_t)((tokOff != nullptr) ? tokOff[seq]
                                        : seq * T) + (r - stateRows);
        v = qkvMixed[tokBase * channels + c];
    }
    convInput[inBase + (size_t)r * channels + c] = v;
}

// 5.18.21.6 — FUSED conv1d-silu + post-conv prep. Collapses gdn.conv.k
// (ssm_conv1d_batched -> qkvMixed) + gdn.split (fused_post_conv_prep_warp reads
// qkvMixed) into ONE launch: the per-head q/k/v reads are replaced by an on-the-fly
// causal conv1d + SiLU, so the qkvMixed intermediate never touches HBM (one fewer
// launch + one fewer [nRow, channels] round-trip). Result is tolerance-equal to the
// two-kernel path (the conv Sigma_kk order + SiLU are byte-identical to
// ssm_conv1d_batched; the two L2 sum-of-squares use the same shared-memory tree as
// fused_post_conv_prep_warp, so identical reassociation). ONE BLOCK per compact
// (t_global, head) row, blockDim.x == S (guarded host-side for the prod S shape).
//
// Ragged: the conv window for compact token t_global lives in convInput at row
// winRow = convInOff[seq] + (t_global - seqOff[seq]); the owning seq is found by a
// cheap lane-0 scan of seqOff (nSeq <= 64). convInput/kern/layout match
// ssm_conv1d_batched + fused_post_conv_prep_warp exactly.
//   convInput : [totalConvRows, channels]      (packed [state | tokens] per seq)
//   kern      : [channels, K]
//   q/k/vOut  : [nRow, dstHeads, S]
// Launch: grid = nRow*dstHeads, block = S, shared = 2*S floats + 1 int (winRow).
// Owning slot of compact token tGlobal: seqOff[seq] <= tGlobal < seqOff[seq+1]
// (nSeq small). seqOff may hold only nSeq start offsets, so the last seq's upper
// bound is nRow (never read seqOff[nSeq]).
__device__ __forceinline__ int gdn_owning_seq(int tGlobal, const int* seqOff,
                                              int nSeq, int nRow)
{
    int seq = nSeq - 1;
    for (int e = 0; e < nSeq; ++e) {
        const int lo = seqOff[e];
        const int hi = (e + 1 < nSeq) ? seqOff[e + 1] : nRow;
        if (tGlobal >= lo && tGlobal < hi) { seq = e; break; }
    }
    return seq;
}

// Window-row loaders for gdn_conv_split_fuse_body: at(kk, c) returns channel c
// of conv-window row kk (0..K-1) for the block's token.
struct GdnPackedWindow {            // packed [state | tokens] convInput block
    const float* convInput;
    int          winRow;
    int          channels;
    __device__ __forceinline__ float at(int kk, int c) const {
        return convInput[(size_t)(winRow + kk) * channels + c];
    }
};
struct GdnDirectWindow {            // 5.21.18: state tail + qkvMixed, no pack
    const float* convState;         // [nSeq, K-1, channels]
    const float* qkvMixed;          // [nRow, channels]
    int          seq;
    int          tLocal;            // token index inside its slot
    int          tokBase;           // seqOff[seq]
    int          stateRows;         // K-1
    int          channels;
    __device__ __forceinline__ float at(int kk, int c) const {
        const int j = tLocal + kk;  // row of the virtual [state | tokens] block
        return (j < stateRows)
            ? convState[((size_t)seq * stateRows + j) * channels + c]
            : qkvMixed[(size_t)(tokBase + j - stateRows) * channels + c];
    }
};

// Shared math of the fused conv1d-silu + split kernels (identical operation
// order for both loaders, so the packed and the direct variant are
// bit-identical: the loader only changes WHERE a value is read from).
template <typename Window>
__device__ __forceinline__ void gdn_conv_split_fuse_body(
    const Window&             win,
    const float* __restrict__ kern,
    float*       __restrict__ qOut,
    float*       __restrict__ kOut,
    float*       __restrict__ vOut,
    float*                    smem,
    const int                 rowIdx,
    const int                 h,
    const int                 srcHeadsKV,
    const int                 S,
    const int                 keyDim,
    const int                 K,
    const float               eps)
{
    const int s = threadIdx.x;                      // one element per thread (s < S)
    const int srcHeadKV = h % srcHeadsKV;           // GQA repeat for q/k
    const int cq = srcHeadKV * S + s;               // q channel
    const int ck = keyDim + srcHeadKV * S + s;      // k channel
    const int cv = 2 * keyDim + h * S + s;          // v channel (no repeat)

    // inline causal conv1d + SiLU for the three channels (byte-identical math).
    float aq = 0.0f, ak = 0.0f, av = 0.0f;
    for (int kk = 0; kk < K; ++kk) {
        aq += win.at(kk, cq) * kern[(size_t)cq * K + kk];
        ak += win.at(kk, ck) * kern[(size_t)ck * K + kk];
        av += win.at(kk, cv) * kern[(size_t)cv * K + kk];
    }
    const float xq = aq / (1.0f + expf(-aq));       // SiLU
    const float xk = ak / (1.0f + expf(-ak));
    const float xv = av / (1.0f + expf(-av));

    smem[s]     = xq * xq;
    smem[S + s] = xk * xk;
    __syncthreads();
    for (int off = S >> 1; off > 0; off >>= 1) {
        if (s < off) {
            smem[s]     += smem[s + off];
            smem[S + s] += smem[S + s + off];
        }
        __syncthreads();
    }
    const float qScale = 1.0f / fmaxf(sqrtf(smem[0]), eps);
    const float kScale = 1.0f / fmaxf(sqrtf(smem[S]), eps);

    const size_t dstRow = (size_t)rowIdx * S;
    qOut[dstRow + s] = xq * qScale;
    kOut[dstRow + s] = xk * kScale;
    vOut[dstRow + s] = xv;
}

extern "C" __global__ __launch_bounds__(1024)
void gdn_conv_split_fuse(
    const float* __restrict__ convInput,
    const float* __restrict__ kern,
    const int*   __restrict__ seqOff,      // [nSeq+1] compact-token prefix sum
    const int*   __restrict__ convInOff,   // [nSeq] conv-input row offset per seq
    float*       __restrict__ qOut,
    float*       __restrict__ kOut,
    float*       __restrict__ vOut,
    const int                 nRow,        // total compact tokens
    const int                 nSeq,
    const int                 srcHeadsKV,  // = hK (GQA source heads for q/k)
    const int                 dstHeads,    // = hV
    const int                 S,
    const int                 channels,    // = convDim (convInput/qkvMixed width)
    const int                 keyDim,      // = hK * S
    const int                 K,           // conv kernel width (d_conv)
    const float               eps)
{
    const int rowIdx = blockIdx.x;                  // (t_global, head)
    if (rowIdx >= nRow * dstHeads) {
        return;
    }
    const int h       = rowIdx % dstHeads;
    const int tGlobal = rowIdx / dstHeads;

    extern __shared__ float smem[];                 // [0,S): q sq | [S,2S): k sq
    __shared__ int winRow;
    if (threadIdx.x == 0) {
        const int seq = gdn_owning_seq(tGlobal, seqOff, nSeq, nRow);
        winRow = convInOff[seq] + (tGlobal - seqOff[seq]);
    }
    __syncthreads();
    const GdnPackedWindow win{convInput, winRow, channels};
    gdn_conv_split_fuse_body(win, kern, qOut, kOut, vOut, smem, rowIdx, h,
                             srcHeadsKV, S, keyDim, K, eps);
}

// 5.21.18 — gdn_conv_split_fuse WITHOUT the gdn_conv_pack_batched staging copy:
// the conv window is read straight from the slot's rolling conv tail
// (convState, rows 0..K-2 of the virtual [state | tokens] block) and from the
// compact projection output qkvMixed (token rows). Same values in the same
// operation order as the packed kernel => bit-identical q/k/v; the pack
// launch and its [sum(K-1+Tslot), channels] write+read disappear.
// convState must NOT be overwritten before this kernel runs: the caller issues
// gdn_conv_save_direct AFTER it.
// Launch: grid = nRow*dstHeads, block = S, shared = 2*S floats + 3 ints.
extern "C" __global__ __launch_bounds__(1024)
void gdn_conv_split_fuse_direct(
    const float* __restrict__ convState,   // [nSeq, K-1, channels]
    const float* __restrict__ qkvMixed,    // [nRow, channels]
    const float* __restrict__ kern,
    const int*   __restrict__ seqOff,      // [nSeq] compact-token start per seq
    float*       __restrict__ qOut,
    float*       __restrict__ kOut,
    float*       __restrict__ vOut,
    const int                 nRow,
    const int                 nSeq,
    const int                 srcHeadsKV,
    const int                 dstHeads,
    const int                 S,
    const int                 channels,
    const int                 keyDim,
    const int                 K,
    const float               eps)
{
    const int rowIdx = blockIdx.x;                  // (t_global, head)
    if (rowIdx >= nRow * dstHeads) {
        return;
    }
    const int h       = rowIdx % dstHeads;
    const int tGlobal = rowIdx / dstHeads;

    extern __shared__ float smem[];                 // [0,S): q sq | [S,2S): k sq
    __shared__ int ownSeq;
    __shared__ int ownBase;
    if (threadIdx.x == 0) {
        ownSeq  = gdn_owning_seq(tGlobal, seqOff, nSeq, nRow);
        ownBase = seqOff[ownSeq];
    }
    __syncthreads();
    const GdnDirectWindow win{convState, qkvMixed, ownSeq, tGlobal - ownBase,
                              ownBase, K - 1, channels};
    gdn_conv_split_fuse_body(win, kern, qOut, kOut, vOut, smem, rowIdx, h,
                             srcHeadsKV, S, keyDim, K, eps);
}

// 5.18.10.3 — batched row split: in[r, 0..wa) -> a[r], in[r, wa..wa+wb) -> b[r]
// for all rows in ONE launch. Un-interleaves the output of a fused projection
// GEMM ([row, wa+wb]) back into the two compact consumer buffers, so every
// downstream kernel (conv pack, siluMul, recurrence) stays unchanged. Pure
// copies. Launch: grid = dim3(ceil((wa+wb) / LOCAL), rows, 1), block = LOCAL.
extern "C" __global__ __launch_bounds__(SSM_CONV1D_LOCAL)
void gdn_row_split2(
    const float* __restrict__ in,
    float*       __restrict__ a,
    float*       __restrict__ b,
    const int                 wa,
    const int                 wb)
{
    const int r   = blockIdx.y;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int w   = wa + wb;
    if (gid >= w) {
        return;
    }
    const float v = in[(size_t)r * w + gid];
    if (gid < wa) {
        a[(size_t)r * wa + gid] = v;
    } else {
        b[(size_t)r * wb + (gid - wa)] = v;
    }
}

// 5.18.10.2 — batched conv-tail SAVE (the third memcpy of the host loop):
// slot seq's next rolling conv tail = the LAST (K-1) rows of its packed block,
// i.e. rows [Tslot, Tslot + K - 1). Frozen slots (activeMask[seq]==0) keep
// their tail byte-identical (skip), exactly like the loop's `continue`.
// Launch: grid = dim3(ceil((K-1)*channels / LOCAL), nSeq, 1), block = LOCAL.
extern "C" __global__ __launch_bounds__(SSM_CONV1D_LOCAL)
void gdn_conv_save_batched(
    const float* __restrict__ convInput,
    float*       __restrict__ convState,
    const int                 T,             // uniform tokens/slot (varlen: max)
    const int                 channels,
    const int                 K,
    const unsigned char* __restrict__ activeMask,   // nullptr => all active
    const int* __restrict__ seqT,            // nullptr => uniform T
    const int* __restrict__ inOff)           // nullptr => seq * (T + K - 1)
{
    const int seq = blockIdx.y;
    if (activeMask != nullptr && activeMask[seq] == 0) {
        return;                              // frozen: tail stays byte-identical
    }
    const int stateRows = K - 1;
    const int Tseq      = (seqT != nullptr) ? seqT[seq] : T;
    const int gid       = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= stateRows * channels) {
        return;
    }
    const int r = gid / channels;
    const int c = gid % channels;
    const size_t inBase = (size_t)((inOff != nullptr) ? inOff[seq]
                                   : seq * (T + K - 1)) * channels;
    convState[((size_t)seq * stateRows + r) * channels + c] =
        convInput[inBase + (size_t)(Tseq + r) * channels + c];
}

// 5.21.18 — conv-tail SAVE without the packed convInput: slot seq's next tail =
// rows [Tseq, Tseq + K - 1) of its virtual [state | tokens] block, read from
// convState (rows < K-1, i.e. Tseq < K-1) or qkvMixed. Reads and writes the
// SAME convState in place, so each thread owns one channel of one slot and
// loads its whole new tail into registers before writing any row (no other
// thread touches that column). Frozen slots keep their tail byte-identical.
// Pure copies => bit-identical to gdn_conv_save_batched over the packed block.
// Must run AFTER every reader of the old tail (gdn_conv_split_fuse_direct).
// Launch: grid = dim3(ceil(channels / LOCAL), nSeq, 1), block = LOCAL.
#ifndef GDN_CONV_SAVE_DIRECT_MAX_ROWS
#define GDN_CONV_SAVE_DIRECT_MAX_ROWS 8
#endif
extern "C" __global__ __launch_bounds__(SSM_CONV1D_LOCAL)
void gdn_conv_save_direct(
    const float* __restrict__ qkvMixed,      // [nRow, channels]
    float*                    convState,     // [nSeq, K-1, channels] (in place)
    const int                 channels,
    const int                 K,             // K-1 <= GDN_CONV_SAVE_DIRECT_MAX_ROWS
    const unsigned char* __restrict__ activeMask,   // nullptr => all active
    const int* __restrict__ seqT,            // [nSeq]
    const int* __restrict__ seqOff)          // [nSeq] compact-token start
{
    const int seq = blockIdx.y;
    if (activeMask != nullptr && activeMask[seq] == 0) {
        return;                              // frozen: tail stays byte-identical
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const int stateRows = K - 1;
    const int Tseq      = seqT[seq];
    const int tokBase   = seqOff[seq];
    float* const st = convState + (size_t)seq * stateRows * channels;
    float tail[GDN_CONV_SAVE_DIRECT_MAX_ROWS];
    for (int r = 0; r < stateRows; ++r) {
        const int j = Tseq + r;              // row of the virtual block
        tail[r] = (j < stateRows)
            ? st[(size_t)j * channels + c]
            : qkvMixed[(size_t)(tokBase + j - stateRows) * channels + c];
    }
    for (int r = 0; r < stateRows; ++r) {
        st[(size_t)r * channels + c] = tail[r];
    }
}
