// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "compute/ComputeOps.hpp"
#include "compute/IHyperConnectionOps.hpp"
#include "compute/IMoeGroupedOps.hpp"
#include "compute/IPagedAttentionOps.hpp"
#include "compute/IPleOps.hpp"
#include "compute/IRuneSteerOps.hpp"
#include "compute/cuda/CudaMoeGroupedOps.hpp"
#include "compute/cuda/CudaPagedAttentionOps.hpp"
#include "compute/cuda/ScalarStagingRing.hpp"
#include "compute/cuda/MoeTopKRouteDevice.hpp"
#include "core/config/Config.hpp"
#include "runtime/KvCache.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace mimirmind::core::cuda {
class CudaComputeContext;
class CudaStream;
class CudaMemoryAllocator;
}

namespace mimirmind::compute::cuda {

// cuDNN 9 SDPA prefill-attention wrapper (defined in CudnnSdpaPrefill.hpp;
// only linked when MIMIRMIND_HAVE_CUDNN_SDPA). Forward-declared so the
// unique_ptr member needs no header here — the .cpp includes the full type.
class CudnnSdpaPrefill;

/**
 * HIP/ROCm implementation of the backend-neutral `compute::ComputeOps`
 * interface. Parallel to the Level-Zero `compute::l0::GpuOps` — same
 * public surface (all 25 virtuals from `ComputeOps` plus the L0-mirrored
 * feature-flag constructor arguments), but every kernel launch goes
 * through `CudaModule` + `CudaKernel` + `CudaStream` instead of L0
 * modules / command queues.
 *
 * Same class name (`GpuOps`) as the L0 side; disambiguation happens
 * through the `compute::cuda::` namespace vs `compute::l0::`. This
 * mirrors the `src/core/gpu/{l0,hip}/` primitive layout.
 *
 * Skeleton stage (Schritt 3b sub-A): the ctor loads every `.ptx`
 * from the resolved directory and allocates the persistent
 * FlashAttention partial scratch + the two shared `curLen` USM slots
 * that L0 uses for command-list-replay parity. Feature-flag getters
 * are fully functional; `noteQ8_0ReorderApplied` maintains its
 * counters. Kernel-launch methods land group-by-group in the sub-B..E
 * commits — the remaining stubs throw with an actionable message.
 *
 * The class is deliberately structured so a partial implementation
 * still links and lets the L0 backend keep running unchanged. Once a
 * consumer holds `ComputeOps&` (Schritt 3c) and the runtime picks
 * this backend on HIP_TARGET_HOST, any stubbed method surfaces as a
 * clear runtime error rather than a link-time hole.
 *
 * Not thread-safe. Construct once at startup, share across the engine.
 */
class GpuOps : public ::mimirmind::compute::ComputeOps,
               public ::mimirmind::compute::IHyperConnectionOps,
               public ::mimirmind::compute::IPleOps,
               public ::mimirmind::compute::IRuneSteerOps {
public:
    /// Same 4-arg shape as `GpuOps` — the config knobs propagate 1:1
    /// so a config.json that steered the L0 backend keeps steering
    /// the HIP one. The ctor also allocates persistent scratch and
    /// resolves the K-tile pick up-front so the dispatch hot path
    /// stays branch-cheap.
    GpuOps(core::cuda::CudaComputeContext& ctx,
              bool                          flashPrefillEnabled        = true,
              bool                          flashPrefillGqaQ8Enabled   = true,
              bool                          flashPrefillGqaQ8BqEnabled = false,
              std::size_t                   flashPrefillKTileQ8        = 128,
              core::config::TriState        q8_0ReorderMode            =
                  core::config::TriState::Disable);
    ~GpuOps() override;

    GpuOps(const GpuOps&)            = delete;
    GpuOps& operator=(const GpuOps&) = delete;
    GpuOps(GpuOps&&)                 = delete;
    GpuOps& operator=(GpuOps&&)      = delete;

    // ---- ComputeOps overrides (all stubbed in the skeleton) -----------

    void rmsNormAsync(const float* x, std::size_t M, std::size_t K,
                      const float* weight, float eps, float* y) override;

    void layerNormAsync(const float* x, std::size_t M, std::size_t K,
                        const float* weight, const float* bias, float eps,
                        float* y) override;

    void rmsNormGemmaAsync(const float* x, std::size_t M, std::size_t K,
                           const float* weight, float eps, float* y) override;

    void rmsNormNoWeightAsync(const float* x, std::size_t M, std::size_t K,
                              float eps, float* y) override;

    void rmsNormQkvAsync(float* qBuf, const float* qWeight,
                         void* kBase, const float* kWeight,
                         void* vBase,
                         std::size_t qRows, std::size_t kvRows,
                         std::size_t headDim, float eps,
                         std::size_t writeOffset, std::size_t kvDim,
                         runtime::KvDtype kvDtype = runtime::KvDtype::F32,
                         bool useStagingSlot = false) override;

    void addRmsNormAsync(float* x, const float* delta,
                         std::size_t M, std::size_t K,
                         const float* weight, float eps, float* y) override;

    void addBiasAsync(float* y, std::size_t M, std::size_t K,
                      const float* bias) override;

    void addResidualAsync(float* y, const float* x, std::size_t n) override;

    void siluMulAsync(float* gate, const float* up, std::size_t n) override;
    void roundBf16InplaceAsync(std::span<float> buf) override;
    void siluMulSplitAsync(const float* w13, float* out,
                           std::size_t rows, std::size_t nff) override;

    void geluMulAsync(float* gate, const float* up, std::size_t n) override;

    void geluErfAsync(float* x, std::size_t n) override;
    void geluErfMulAsync(float* gate, const float* up, std::size_t n) override;
    void reluAsync(float* x, std::size_t n) override;

    void tanhInPlaceAsync(float* x, std::size_t n) override;

    void encoderEmbedAddAsync(float* x, const float* posTable,
                              const float* typeVec, std::size_t T,
                              std::size_t hidden, std::size_t posOffset) override;

    void mulScalarAsync(float* y, float s, std::size_t n) override;
    void zeroAsync(float* y, std::size_t n) override;

    void scaledAddResidualAsync(float* dst, const float* src,
                                float scale, std::size_t n) override;

    void ropeInPlaceAsync(void* xBase,
                          std::size_t seqLen, std::size_t numHeads,
                          std::size_t headDim, std::size_t startPos,
                          float base,
                          std::size_t writeOffsetStride = 0,
                          runtime::KvDtype kvDtype = runtime::KvDtype::F32) override;

    void ropeInPlaceWithFactorsAsync(void* xBase, const float* freqFactors,
                                     std::size_t seqLen, std::size_t numHeads,
                                     std::size_t headDim, std::size_t startPos,
                                     float base,
                                     std::size_t writeOffsetStride = 0,
                                     runtime::KvDtype kvDtype = runtime::KvDtype::F32) override;

    // Interleaved (GPT-J / llama) RoPE — arch=llama. freqFactors nullable
    // (null = plain, non-null = llama3 scaling). See ComputeOps.hpp.
    void ropeInPlaceInterleavedAsync(void* xBase, const float* freqFactors,
                                     std::size_t seqLen, std::size_t numHeads,
                                     std::size_t headDim, std::size_t startPos,
                                     float base,
                                     std::size_t writeOffsetStride = 0,
                                     runtime::KvDtype kvDtype = runtime::KvDtype::F32) override;

    void mropeInPlaceAsync(void* xBase, std::size_t seqLen,
                           std::size_t numHeads, std::size_t headDim,
                           std::size_t startPos, float base,
                           const std::int32_t* sections,
                           std::size_t writeOffsetStride = 0,
                           runtime::KvDtype kvDtype = runtime::KvDtype::F32) override;
    // M-Cuda.Batch Cat B: batched IMRoPE — nSeq sequences, each with its
    // own x region (xSeqStride) and start position (startPosDev[nSeq]), in
    // one launch. CUDA-only, parity-gated. x layout provisional (Phase D).
    void mropeInPlaceBatchedAsync(void* xBase, std::size_t nSeq,
                                  std::size_t xSeqStride, std::size_t seqLen,
                                  std::size_t numHeads, std::size_t headDim,
                                  const std::int32_t* startPosDev, float base,
                                  const std::int32_t* sections,
                                  std::size_t writeOffsetStride = 0,
                                  runtime::KvDtype kvDtype = runtime::KvDtype::F32) override;

    void splitHeadPairAsync(const float* src, float* a, float* b,
                            std::size_t seqLen, std::size_t numHeads,
                            std::size_t headDim) override;

    void sigmoidGateMulAsync(float* y, const float* g, std::size_t rows,
                             std::size_t dim, std::size_t gateDim) override;

    void l2NormInPlaceAsync(float* x, std::size_t rows, std::size_t dim,
                            float eps) override;
    void causalConv1dSiluAsync(const float* convInput, const float* kernel,
                               float* out, std::size_t T, std::size_t channels,
                               std::size_t kernelSize) override;
    // M-Cuda.Batch Cat C-P0: batched variant — nSeq independent sequences,
    // each with its own conv input (caller prepends the per-sequence conv
    // tail), in one launch. CUDA-only (parity-gated before wiring).
    void causalConv1dSiluBatchedAsync(const float* convInput,
                                      const float* kernel, float* out,
                                      std::size_t nSeq, std::size_t T,
                                      std::size_t channels,
                                      std::size_t kernelSize,
                                      const std::int32_t* seqT   = nullptr,
                                      const std::int32_t* inOff  = nullptr,
                                      const std::int32_t* outOff = nullptr) override;
    // 5.18.21.6: fused conv1d-silu + post-conv prep (q/k/v gather + q/k L2-norm)
    // in one launch — skips the qkvMixed round-trip between conv.k and split.
    void gdnConvSplitFuseAsync(const float* convInput, const float* kernel,
                               const std::int32_t* seqOff,
                               const std::int32_t* convInOff,
                               float* qOut, float* kOut, float* vOut,
                               std::size_t nRow, std::size_t nSeq,
                               std::size_t srcHeadsKV, std::size_t dstHeads,
                               std::size_t S, std::size_t channels,
                               std::size_t keyDim, std::size_t kernelSize,
                               float eps) override;
    // 5.18.10.2: batched conv-input pack / conv-tail save (replace the
    // launch-bound per-slot D2D memcpy loops; pure copies, bit-identical).
    void gdnConvPackBatchedAsync(const float* convState, const float* qkvMixed,
                                 float* convInput, std::size_t nSeq,
                                 std::size_t T, std::size_t channels,
                                 std::size_t kernelSize,
                                 const std::int32_t* seqT   = nullptr,
                                 const std::int32_t* inOff  = nullptr,
                                 const std::int32_t* tokOff = nullptr) override;
    void gdnRowSplit2Async(const float* in, float* a, float* b,
                           std::size_t rows, std::size_t wa,
                           std::size_t wb) override;
    void gdnConvSaveBatchedAsync(const float* convInput, float* convState,
                                 std::size_t nSeq, std::size_t T,
                                 std::size_t channels, std::size_t kernelSize,
                                 const unsigned char* activeMask = nullptr,
                                 const std::int32_t* seqT  = nullptr,
                                 const std::int32_t* inOff = nullptr) override;
    // 5.21.18: pack-free fused conv+split and in-place conv-tail save.
    void gdnConvSplitFuseDirectAsync(const float* convState,
                                     const float* qkvMixed, const float* kernel,
                                     const std::int32_t* seqOff,
                                     float* qOut, float* kOut, float* vOut,
                                     std::size_t nRow, std::size_t nSeq,
                                     std::size_t srcHeadsKV,
                                     std::size_t dstHeads, std::size_t S,
                                     std::size_t channels, std::size_t keyDim,
                                     std::size_t kernelSize,
                                     float eps) override;
    void gdnConvSaveDirectAsync(const float* qkvMixed, float* convState,
                                std::size_t nSeq, std::size_t channels,
                                std::size_t kernelSize,
                                const unsigned char* activeMask,
                                const std::int32_t* seqT,
                                const std::int32_t* seqOff) override;
    void gatedDeltaNetRecurrentAsync(const float* q, const float* k,
                                     const float* v, const float* gLog,
                                     const float* beta, float* state,
                                     float* out, std::size_t T, std::size_t H,
                                     std::size_t S) override;
    // M-Cuda.Batch Cat C-P0: batched-state variant. nSeq independent
    // sequences, each with its own [H,S,S] state, in one launch. CUDA-only
    // (not in the ComputeOps interface yet; parity-gated before wiring).
    void gatedDeltaNetRecurrentBatchedAsync(const float* q, const float* k,
                                            const float* v, const float* gLog,
                                            const float* beta, float* state,
                                            float* out,
                                            const GdnBatchedShape& shape) override;

    // 5.18.10.5 Inc-1 — bf16-state v3 decode kernel (isolated) + f32->bf16 cast.
    // `stateBf16` is a __nv_bfloat16 buffer (void* to keep the header CUDA-free).
    // GpuOps-only (concrete); not on the ComputeOps abstraction.
    void gatedDeltaNetRecurrentBatchedV3Bf16Async(
            const float* q, const float* k, const float* v, const float* gLog,
            const float* beta, void* stateBf16, float* out,
            const GdnBatchedShape& shape);
    void castF32ToBf16Async(const float* src, void* dst, std::size_t n);

    void gatedDeltaNetRecurrentGateFusedBatchedAsync(
            const float* q, const float* k, const float* v, const float* alpha,
            const float* beta, const float* ssmA, const float* ssmDt,
            float* state, float* out, const GdnBatchedShape& shape) override;

    void gatedDeltaNetVerifyBatchedAsync(const float* q, const float* k,
                                         const float* v, const float* gLog,
                                         const float* beta, const float* stateIn,
                                         float* stateOut, float* out,
                                         std::size_t nSeq, std::size_t T,
                                         std::size_t H, std::size_t S) override;

    void gatedDeltaNetFoldAsync(const float* k, const float* v, const float* gLog,
                                const float* beta, float* state,
                                std::size_t acceptLen, std::size_t H,
                                std::size_t S) override;

    void argmaxRowsAsync(const float* logits, std::int32_t* out,
                         std::size_t nRows, std::size_t vocab) override;
    void deltanetGateAsync(const float* alpha, const float* ssmA,
                           const float* ssmDt, float* gLog,
                           std::size_t T, std::size_t H) override;
    void deltanetChunkCumGateAsync(const float* gLog, float* gCum,
                                   std::size_t T, std::size_t H,
                                   std::size_t chunkSize) override;
    void deltanetChunkForwardAsync(const float* q, const float* k, const float* v,
                                   const float* gCum, const float* beta,
                                   const float* a0, float* state, float* out,
                                   std::size_t T, std::size_t H, std::size_t S,
                                   std::size_t chunkSize) override;
    // M-Cuda.Batch Cat C-P1 / 5.21.9: batched chunked-prefill variants — nSeq
    // sequences in one launch (grid.y = nSeq), each with its own slabs and
    // per-sequence state/scratch. shape.seqT/seqOff enable the serving RAGGED
    // token-major layout (nullptr => uniform T). CUDA-only, parity-gated.
    void deltanetChunkCumGateBatchedAsync(const float* gLog, float* gCum,
                                          const GdnBatchedShape& shape,
                                          std::size_t chunkSize) override;
    void deltanetKktSolveInverseBatchedAsync(const float* k, const float* beta,
                                             float* a0,
                                             const GdnBatchedShape& shape,
                                             std::size_t chunkSize) override;
    void deltanetChunkForwardBatchedAsync(const float* q, const float* k,
                                          const float* v, const float* gCum,
                                          const float* beta, const float* a0,
                                          float* state, float* out,
                                          float* scratch,
                                          const GdnBatchedShape& shape,
                                          std::size_t chunkSize) override;
    void deltanetKktSolveInverseAsync(const float* k, const float* beta,
                                      float* a0, std::size_t T, std::size_t H,
                                      std::size_t S, std::size_t chunkSize) override;
    void moeTopKRouteDeviceAsync(const float* logits, std::int32_t* outIdx,
                                 float* outWeight, std::size_t T,
                                 std::size_t nExperts, std::size_t K,
                                 float wScale) override;
    void moeSigmoidTopKRouteBiasDeviceAsync(const float* logits, const float* bias,
                                            std::int32_t* outIdx, float* outWeight,
                                            std::size_t T, std::size_t nExperts,
                                            std::size_t K, float wScale) override;
    [[nodiscard]] bool moeSigmoidTopKRouteBiasDeviceAvailable() const noexcept override {
        return true;
    }
    [[nodiscard]] bool supportsMoeGrouping() const override { return true; }
    void moeGroupBuildAsync(const std::int32_t* expIdx, const float* kw,
                            std::int32_t* expOffset, std::int32_t* rowSrcTok,
                            float* rowKw, std::int32_t* asnToRow,
                            std::size_t R, std::size_t nExperts,
                            std::size_t K) override;
    void moeOeaRerouteAsync(const float* logits, std::int32_t* expIdx,
                            float* kw, std::int32_t* active, std::size_t T,
                            std::size_t nExperts, std::size_t K, int minShare,
                            float wScale) override;
    void moeGatherRowsAsync(const float* x, const std::int32_t* rowSrcTok,
                            float* xCompact, std::size_t dModel,
                            std::size_t R) override;
    void moeScatterExpertOutAsync(const float* y, const std::int32_t* asnToRow,
                                  const float* kw, float* accum,
                                  std::size_t dModel, std::size_t T,
                                  std::size_t K) override;
    void writeKvTokensBatchedAsync(const float* kProj, const float* vProj,
                                   const std::uint32_t* writeBlockIdDev,
                                   const std::int32_t* writeSlotDev,
                                   void* kPool, void* vPool,
                                   std::size_t nSeq, std::size_t blockSize,
                                   std::size_t width,
                                   runtime::KvDtype kvDtype
                                       = runtime::KvDtype::F32,
                                   const std::uint8_t* activeMask
                                       = nullptr) override;
    void moeGroupTilesAsync(const std::int32_t* expOffset,
                            std::int32_t* tileExpert, std::int32_t* tileRow0,
                            std::int32_t* tileRows, std::int32_t* nTiles,
                            std::size_t nExperts, std::size_t maxTiles,
                            std::size_t tileM) override;
    void moeGroupedGemmNvfp4Async(const float* x, const unsigned char* w,
                                  float* y, const std::int32_t* tileExpert,
                                  const std::int32_t* tileRow0,
                                  const std::int32_t* tileRows,
                                  std::size_t K, std::size_t N,
                                  std::size_t maxTiles,
                                  bool decodeSmallM = false) override;
    void moeGroupedGemmNvfp4M1NBAsync(const float* x, const unsigned char* w,
                                      float* y, const std::int32_t* tileExpert,
                                      const std::int32_t* tileRow0,
                                      const std::int32_t* tileRows,
                                      std::size_t K, std::size_t N,
                                      std::size_t maxTiles) override;
    void moeGroupedGemmNvfp4DeintAsync(const float* x, const unsigned char* w,
                                       float* y, const std::int32_t* tileExpert,
                                       const std::int32_t* tileRow0,
                                       const std::int32_t* tileRows,
                                       std::size_t K, std::size_t N,
                                       std::size_t nExperts,
                                       std::size_t maxTiles,
                                       bool decodeSmallM = false) override;
    // E-d.4b FP4-tensor-core grouped MoE. The 11 device ops live in
    // CudaMoeGroupedOps (8.30.11.4); GpuOps owns one instance (_mgo) and hands it
    // back from the accessor. Availability + scratch-size queries stay on GpuOps
    // (ComputeOps virtuals; consulted before the interface is reached).
    [[nodiscard]] ::mimirmind::compute::IMoeGroupedOps*
        moeGroupedOps() noexcept override { return &_mgo; }
    [[nodiscard]] bool moeGroupedGemmNvfp4TcAvailable() const noexcept override;
    [[nodiscard]] std::size_t
    moeGroupedGemmNvfp4TcBanksScratchBytes(std::size_t nExperts) const noexcept override;
    [[nodiscard]] std::size_t
    moeGroupedGemmNvfp4TcBanksGateUpScratchBytes(std::size_t nExperts) const noexcept override;
    void sigmoidInPlaceAsync(std::span<float> y) override;

    // 5.27 I-3 Hyper-Connections (qwen4_exp) — the CUDA backend implements the
    // segregated IHyperConnectionOps interface (8.30.6); the accessor hands it
    // back so callers reach these without a base-class throw-default stub.
    [[nodiscard]] ::mimirmind::compute::IHyperConnectionOps*
        hyperConnectionOps() noexcept override { return this; }

    // 7.11 Rune projection / conditional steer (kernels/cuda/common/rune_steer.cu).
    [[nodiscard]] ::mimirmind::compute::IRuneSteerOps* runeSteerOps() noexcept override {
        return this;
    }
    void rowDotAsync(const float* x, std::size_t rows, std::size_t d, const float* w,
                     float* out, bool normalize) override;
    void steerRowsAsync(float* x, std::size_t rows, std::size_t d, const float* v,
                        float alpha, const float* gate, float threshold,
                        const float* coef) override;
    void hcGroupedRmsNormAsync(const float* x, const float* wBaked, float* normed,
                               std::size_t T, std::size_t hc, std::size_t d,
                               float eps) override;
    void hcSiluScaleAsync(float* x, std::size_t n, float scale) override;
    void hcWeightedMeanStreamsAsync(const float* w2, const float* normed,
                                    float* mixed, std::size_t T, std::size_t hc,
                                    std::size_t d) override;
    void hcInjectScatterAsync(float* x, const float* moduleOut, const float* inj,
                              std::size_t T, std::size_t hc, std::size_t d) override;
    void hcStreamBroadcastAsync(const float* src, float* dst, std::size_t T,
                                std::size_t hc, std::size_t d) override;
    // 5.27 I-4 PLE — the CUDA backend implements the segregated IPleOps
    // interface (8.30.6); the accessor hands it back.
    [[nodiscard]] ::mimirmind::compute::IPleOps*
        pleOps() noexcept override { return this; }
    void pleGateAsync(const float* keyNormed, const float* queryNormed,
                      const float* value, float* gated, std::size_t T,
                      std::size_t hc, std::size_t d) override;
    void pleConvSiluAsync(const float* x, const float* state, const float* w,
                          float* out, std::size_t T, std::size_t hcd, std::size_t K,
                          std::size_t dilation, std::size_t stateLen) override;
    void gatherHeadsFromChannelsAsync(const float* src, float* dst,
                                      std::size_t T, std::size_t offset,
                                      std::size_t srcHeads, std::size_t dstHeads,
                                      std::size_t S,
                                      std::size_t convTotalWidth) override;

    void fusedPostConvPrepAsync(const float* qkvMixed, float* qOut, float* kOut,
                                float* vOut, std::size_t T,
                                std::size_t srcHeadsKV, std::size_t dstHeads,
                                std::size_t S, std::size_t convTotalWidth,
                                std::size_t keyDim, float eps) override;

    void xQuantI8Async(const float* x, std::int8_t* y, float* scale,
                       std::size_t M, std::size_t K) override;

    void xQuantQ8_1BlocksAsync(const float* x, std::int8_t* y,
                               float* scale, std::size_t K) override;

    void kvQuantCommitQ8Async(const float* xSrc, void* kvDst,
                              std::size_t T, std::size_t kvDim,
                              std::size_t writeOffset) override;

    void kvCommitFp16Async(const float* xSrc, void* kvDst,
                           std::size_t T, std::size_t kvDim,
                           std::size_t writeOffset) override;

    void kvCommitFp8Async(const float* xSrc, void* kvDst,
                          std::size_t T, std::size_t kvDim,
                          std::size_t writeOffset) override;

    void qkvSplitAsync(const float* fused, float* Yq,
                       void* YkBase, void* YvBase,
                       std::size_t M, std::size_t Nq, std::size_t Nkv,
                       bool hasV,
                       std::size_t writeOffset = 0,
                       runtime::KvDtype kvDtype = runtime::KvDtype::F32,
                       bool useStagingSlot = false) override;

    void attentionAsync(const float* q, const void* k, const void* v,
                        std::size_t T_q, std::size_t T_k,
                        std::size_t nHeads, std::size_t nKvHeads,
                        std::size_t headDim,
                        std::size_t positionOffset,
                        float scale, float* out,
                        std::size_t slidingWindow = 0,
                        runtime::KvDtype kvDtype = runtime::KvDtype::F32) override;

    void nvfp4RoundRowsAsync(float* x, std::size_t n) override;
    void sparseIndexSelectAsync(const float* q, const void* k, runtime::KvDtype kvDtype,
                                std::size_t T_q, std::size_t positionOffset,
                                std::size_t nHeads, std::size_t nKvHeads,
                                std::size_t headDim, std::size_t nRoute,
                                std::size_t nSink, std::size_t nLocal, std::size_t topK,
                                float* scores, std::size_t ldS,
                                std::int32_t* idx) override;
    void attentionSparseAsync(const float* q, const void* k, const void* v,
                              runtime::KvDtype kvDtype, std::size_t T_q,
                              std::size_t nHeads, std::size_t nKvHeads,
                              std::size_t headDim, std::size_t positionOffset,
                              float scale, const std::int32_t* idx, std::size_t nSink,
                              std::size_t nLocal, std::size_t topK, float* out) override;

    void attentionEncoderAsync(const float* q, const float* k, const float* v,
                               std::size_t T, std::size_t nHeads,
                               std::size_t nKvHeads, std::size_t headDim,
                               float scale, float* out) override;
    void attentionEncoderWindowedAsync(const float* q, const float* k, const float* v,
                                       std::size_t T, std::size_t nHeads,
                                       std::size_t nKvHeads, std::size_t headDim,
                                       float scale, std::size_t window, float* out) override;

    // Track runtime.maxContextTokens so the cuDNN SDPA prefill graphs cover the
    // full prefill length instead of falling back to the slow hand kernel above
    // a hardcoded cap (the head_dim=256 prefill cliff). Called at serving setup.
    void setCudnnPrefillMaxSeqLen(std::size_t smax) override;

    void attentionEncoderCrossAsync(const float* q, const float* k,
                                    const float* v, std::size_t Tq,
                                    std::size_t Tk, std::size_t nHeads,
                                    std::size_t nKvHeads, std::size_t headDim,
                                    float scale, float* out) override;

    void attentionEncoderBatchedAsync(const float* q, const float* k,
                                      const float* v, float* out,
                                      const std::int32_t* seqLens,
                                      std::size_t B, std::size_t Tmax,
                                      std::size_t nHeads, std::size_t nKvHeads,
                                      std::size_t headDim, float scale) override;

    void matmulQ8_0VecReorderAsync(const void* wReordered,
                                   std::size_t N, std::size_t K,
                                   const float* x, float* y) override;

    void setReplayMaxKTiles(std::size_t n) noexcept override {
        _replayMaxKTiles = n;
    }

    // ---- Feature-flag + status (functional, not stubbed) --------------

    [[nodiscard]] std::string_view selfTestStatus() const noexcept override {
        return _selfTestStatus;
    }

    [[nodiscard]] bool prefillFlashEnabled() const noexcept override {
        return !_prefillFlashDisabled;
    }
    [[nodiscard]] bool prefillFlashGqaQ8Enabled() const noexcept override {
        return !_prefillFlashGqaQ8Disabled;
    }
    [[nodiscard]] bool prefillFlashGqaQ8BqEnabled() const noexcept override {
        return _prefillFlashGqaQ8BqEnabled;
    }
    [[nodiscard]] std::size_t prefillFlashKTileQ8() const noexcept override {
        return _prefillFlashKTileQ8;
    }
    [[nodiscard]] std::string_view prefillFlashKTileQ8Source() const noexcept override {
        return _prefillFlashKTileQ8Source;
    }

    // Layer-2 profile-apply (5.19). No-op unless the build linked cuDNN SDPA;
    // never overrides an explicit MIMIRMIND_ATTN_CUDNN (env = debug override).
    void setPrefillCudnn(bool on) noexcept override {
#if MIMIRMIND_HAVE_CUDNN_SDPA
        _prefillCudnnEnabled = on;
#else
        (void)on;   // no cuDNN in this build — stays on the hand kernel
#endif
    }
    [[nodiscard]] bool prefillCudnnEnvOverridden() const noexcept override {
        return _prefillCudnnEnvSet;
    }

    // Layer-2 profile-apply (5.21.26); never overrides MIMIRMIND_DEVICE_ALLOC.
    void setDeviceOnlyAlloc(bool on) noexcept override { _deviceOnlyAlloc = on; }
    [[nodiscard]] bool deviceOnlyAllocEnvOverridden() const noexcept override {
        return _deviceOnlyAllocEnvSet;
    }

    [[nodiscard]] core::config::TriState q8_0ReorderMode() const noexcept override {
        return _q8_0ReorderMode;
    }
    [[nodiscard]] std::string_view q8_0ReorderModeName() const noexcept override;

    [[nodiscard]] std::size_t q8_0ReorderTensorCount() const noexcept override {
        return _q8_0ReorderTensorCount;
    }
    [[nodiscard]] std::size_t q8_0ReorderTotalBytes() const noexcept override {
        return _q8_0ReorderTotalBytes;
    }

    void noteQ8_0ReorderApplied(std::size_t bytes,
                                std::string_view label) noexcept override;

    // Schritt 3c.1 — stream / recording ops. push/pop are no-ops
    // (HIP streams reorder freely at the driver level; the L0
    // UnorderedScope has no direct equivalent to enable). Memcpy
    // goes through cudaMemcpyAsync on the shared stream; flush
    // syncs the stream.
    void pushUnorderedScope() override;
    void popUnorderedScope()  override;
    void appendMemoryCopy(void* dst, const void* src, std::size_t bytes) override;
    void flush() override;
    void profileSection(const char* name) override;
    void profileStepEnd() override;
    void readbackToHost(void* hostDst, const void* deviceSrc,
                        std::size_t bytes) override;
    void uploadToDevice(void* deviceDst, const void* hostSrc,
                        std::size_t bytes) override;

    // Schritt 3c.2 — neutral buffer factory. Routes through the shared
    // `CudaMemoryAllocator` in `CudaAllocKind::Device` mode and installs
    // a deleter closure that calls back with the same kind so the
    // deallocate side hits the matching `cudaFree` path.
    [[nodiscard]] compute::ComputeBuffer allocate(std::size_t bytes) override;
    [[nodiscard]] compute::ComputeBuffer allocateWeight(std::size_t bytes) override;
    void uploadHostBytes(void* deviceDst, const void* hostSrc,
                         std::size_t bytes) override;

    // 8.16 Stage B — project the CUDA allocator's per-category live/peak bytes.
    [[nodiscard]] std::array<std::uint64_t, core::gpu::kAllocCategoryCount>
        allocatorCategoryLiveBytes() const override;
    [[nodiscard]] std::array<std::uint64_t, core::gpu::kAllocCategoryCount>
        allocatorCategoryPeakBytes() const override;

    // ---- HIP-native accessors ----------------------------------------
    //
    // Mirror `GpuOps::queue()` / `allocator()` — consumers that need
    // the raw HIP handle downcast to `GpuOps&`, exactly how L0
    // consumers downcast to `GpuOps&`. Kept out of the `ComputeOps`
    // base for the same reason.

    [[nodiscard]] core::cuda::CudaStream&           stream() noexcept;
    [[nodiscard]] core::cuda::CudaMemoryAllocator&  allocator() noexcept;

    /// Persistent USM-equivalent slot for the current KV-cache length /
    /// decode position. Mirrors `GpuOps::curLenSlot()`; kernels bind
    /// it as a device pointer and dereference at launch time. In HIP
    /// this is a plain `cudaMalloc`'d int; the host must use
    /// `cudaMemcpy(...H2D)` to update it (no zero-copy USM equivalent
    /// on discrete gfx1101).
    [[nodiscard]] std::int32_t* curLenSlot() noexcept { return _curLenSlotUsm; }

    // ---- M-Q3N.5 Kernaufgabe 4: CUDA-graph decode capture support -------
    //
    // Decode kernels read the KV length from `_curLenSlotUsm` (a device
    // slot). In immediate mode each op stages the value in via a per-kernel
    // async H2D copy — which would bake a record-time value into a captured
    // graph. For capture the engine disables per-kernel staging and updates
    // the slot ONCE per token, outside the graph.

    /// Enable/disable per-kernel curLen staging copies. Disable during graph
    /// capture + replay; the engine then owns the slot via updateDecodeCurLen().
    void setPerKernelCurLenStaging(bool on) noexcept { _perKernelCurLenStaging = on; }

    /// Push `v` (current KV length) into the shared curLen slot once,
    /// bypassing the staging gate. Call OUTSIDE the captured region, before
    /// each graph launch; enqueued on the compute stream (ordered before the
    /// subsequent launch).
    void updateDecodeCurLen(std::int32_t v);

private:
    // 8.30.11.4 — ctor helper: allocate the persistent device scratch (flash
    // partial-tile buffer, curLen + staging-offset slots, scalar staging ring)
    // and set up decode-profiling events. Grouped out of the GpuOps ctor.
    void initPersistentScratch();

    core::cuda::CudaComputeContext& _ctx;

    // 8.30.11.4 — the segregated FP4-TC grouped-MoE ops, owned here and handed
    // back from moeGroupedOps(). Constructed after _ctx (uses it).
    CudaMoeGroupedOps _mgo;

    // 8.30.11.4 — the segregated paged-attention ops, owned here and handed
    // back from pagedAttentionOps(). Constructed after _ctx (uses it).
    CudaPagedAttentionOps _pao;

    struct Impl;
    std::unique_ptr<Impl>         _pimpl;

    // attentionPrefillFlashAsync helpers (extracted verbatim; 8.30.11.4). The
    // cuDNN early-return and the two dynamic-smem opt-in blocks are self-contained
    // pieces of the prefill-attn kernel selection; the interdependent eligibility
    // flags + the final launch cascade stay inline.
    [[nodiscard]] bool tryAttnPrefillCudnn(
        const float* q, const void* k, const void* v, std::size_t T_q,
        std::size_t nHeads, std::size_t nKvHeads, std::size_t headDim,
        std::size_t positionOffset, float scale, float* out,
        std::size_t slidingWindow, runtime::KvDtype kvDtype);
    // Resolve the one-shot dynamic-smem opt-in for the F32 multi-warp-TC / FP16
    // GQA-TC prefill kernels; clears the `use*` flag if the opt-in was rejected.
    void resolveF32MwtcPrefillSmem(bool& useF32Mwtc, std::size_t headDim);
    void resolveFp16GqaTcPrefillSmem(bool& useFp16GqaTc, std::size_t nQPerKv,
                                     std::size_t headDim);

    // M-Q3N.5 device-side MoE top-K router launcher (holds the moe_topk
    // module + kernel; loaded once). Delegated to by moeTopKRouteDeviceAsync.
    MoeTopKRouteDevice            _moeTopKRoute;

    // Persistent scratch — layout identical to the L0 side for pattern
    // parity. Sizes are constants below.
    void*                _flashPartialUsm{nullptr};
    std::int32_t*        _curLenSlotUsm{nullptr};
    std::int32_t*        _stagingOffsetSlotUsm{nullptr};
    // M-Q3N.5 K4: when false, per-kernel curLen staging is skipped and the
    // engine owns _curLenSlotUsm (graph capture/replay). Default true.
    bool                 _perKernelCurLenStaging{true};
    std::size_t          _flashPartialBytes{0};
    std::size_t          _replayMaxKTiles{0};

    // Pinned host ring buffer for scalar-int32 H2D updates (8.30.11.4:
    // ScalarStagingRing collaborator, RAII). Each stagedInt32ToDevice /
    // updateDecodeCurLen call stages a value into the next pinned slot (truly
    // async H2D because the source is pinned) — see the class doc.
    ScalarStagingRing _scalarRing;

    /// Stage `value` into the next pinned slot, issue an async H2D copy
    /// on the compute stream, and return. The device slot sees the
    /// value in stream-order — subsequent kernel launches on the same
    /// stream observe the update without a host sync.
    void stagedInt32ToDevice(std::int32_t* devicePtr, std::int32_t value);

    std::string          _selfTestStatus{"pending"};

    // Feature-flag cache — resolved once in the ctor, immutable
    // afterwards except for the two setter test hooks.
    bool                 _prefillFlashDisabled{false};
    bool                 _prefillFlashGqaQ8Disabled{false};
    // R3 — query-row (BQ) tiled GQA Q8_0 kernel. Positive sense (unlike
    // its siblings) because it defaults OFF: config.features.flashPrefillGqaQ8Bq.
    bool                 _prefillFlashGqaQ8BqEnabled{false};
    // P3.a — opt-in GQA-head-packed F32 prefill flash. Env
    // MIMIRMIND_ATTN_PREFILL_GQA=1. Routes the F32 KV prefill path (the
    // only path Qwen3-Next reaches) through the head-packed kernel that
    // reads each K/V row once per KV group instead of once per query
    // head. Bit-exact with the plain kernel; off by default until the
    // GB10 A/B validates the win.
    bool                 _prefillGqaF32Enabled{false};
    // P3.b — opt-in TF32 tensor-core GQA-head-packed F32 prefill flash.
    // Env MIMIRMIND_ATTN_TC_PREFILL=1. Runs QK^T and P.V on TF32 tensor
    // cores (bit-NEAR, not bit-exact — parity-gated with a tolerance).
    // Requires the F32 KV GQA shape (headDim<=256, mult of 16); falls
    // back to the plain kernel otherwise. Implies the head-packed tiling.
    bool                 _prefillTcF32Enabled{false};
    // 5.21.6 — opt-in wide-M FP16 tensor-core PREFILL MoE-GEMM. Env
    // MIMIRMIND_MOE_PREFILL_TC=1. Selected in moeGroupedGemmNvfp4Async for the
    // prefill (large-M) path only; decode (small-M) path unchanged. Bit-near.
    bool                 _moePrefillTcEnabled{false};
    // Step 3 — opt-in FP16 tensor-core FA-2 prefill (q-tiled, needs fp16 KV).
    // Env MIMIRMIND_ATTN_FP16_TC=1. Bit-near (fp16); parity-gated.
    bool                 _prefillFp16TcEnabled{false};
    // Step 3.2 — opt-in GQA-head-packed multi-warp FP16 tensor-core FA-2.
    // Env MIMIRMIND_ATTN_FP16_GQA_TC=1. Needs fp16 KV + GQA shape; bit-near.
    bool                 _prefillFp16GqaTcEnabled{false};
    // Lazy one-shot dynamic-smem opt-in cache for the Step 3.2 kernel. The
    // needed byte count depends on runtime headDim/nQPerKv, so the opt-in
    // (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) is attempted on the
    // first eligible dispatch; on rejection the path falls back to scalar.
    bool                 _prefillFp16GqaTcSmemAttempted{false};
    bool                 _prefillFp16GqaTcSmemOk{false};
    std::size_t          _prefillFp16GqaTcSmemBytes{0};
    // Multi-warp TF32 FA-2 for the F32 KV path (opt-in, MIMIRMIND_ATTN_F32_MWTC=1).
    // Bit-near (TF32); parity-gated. Same lazy dynamic-smem opt-in as the fp16
    // GQA-TC kernel (dominant term qS+oRun = 2 * HPB*16*headDim*4).
    bool                 _prefillF32MwtcEnabled{false};
    bool                 _prefillF32MwtcSmemAttempted{false};
    bool                 _prefillF32MwtcSmemOk{false};
    std::size_t          _prefillF32MwtcSmemBytes{0};
    // cuDNN 9 SDPA prefill-attention path (opt-in, MIMIRMIND_ATTN_CUDNN=1).
    // Only present when the build linked cuDNN (MIMIRMIND_HAVE_CUDNN_SDPA).
    // Bit-near (bf16); parity-gated. Single-forward causal only (posOff==0).
    // DEFAULT-ON (promoted from experimental env 2026-08-21): cuDNN-9 SDPA
    // flash prefill attention is a validated, parity-gated win (measured
    // -19.7% prefill on qwen3.6-35B; hand kernel fallback on posOff>0 /
    // non-causal / cuDNN-error / no-cuDNN-build). Kept out of the ephemeral
    // env layer so a from-scratch restart cannot silently drop it and regress
    // prod to the slow path (see ADR 2026-08-21-hw-fingerprint-perf-profiles +
    // lesson_spark_prod_drops_perf_flags). MIMIRMIND_ATTN_CUDNN=0 disables for
    // A/B or a latency-sensitive single-shot use (cold first-touch of a new
    // shape pays a one-time cuDNN graph build; warm serving dominates).
    bool                 _prefillCudnnEnabled{true};
    // Whether the ctor read an explicit MIMIRMIND_ATTN_CUDNN. If so, the
    // Layer-2 per-HW profile must not override it (env = debug override, wins).
    bool                 _prefillCudnnEnvSet{false};
    // 5.21.26: device-only allocations (ScopedDeviceOnlyAlloc) use cudaMalloc
    // on integrated GPUs. Off by default; MIMIRMIND_DEVICE_ALLOC or the
    // per-HW profile turns it on (env wins).
    bool                 _deviceOnlyAlloc{false};
    bool                 _deviceOnlyAllocEnvSet{false};
#if MIMIRMIND_HAVE_CUDNN_SDPA
    std::unique_ptr<CudnnSdpaPrefill> _cudnnSdpa;   // lazily created on first use
    std::size_t _cudnnPrefillSmax{32768};           // max prefill seqlen for the
                                                    // cuDNN graphs; tracks
                                                    // runtime.maxContextTokens
#endif
    std::size_t          _prefillFlashKTileQ8Configured{128};
    std::size_t          _prefillFlashKTileQ8{128};
    std::string          _prefillFlashKTileQ8Source{"pinned (config)"};

    core::config::TriState _q8_0ReorderMode{core::config::TriState::Disable};
    std::size_t          _q8_0ReorderTensorCount{0};
    std::size_t          _q8_0ReorderTotalBytes{0};

    // Local-size constants shared with the HIP kernel .hip sources.
    // Kept in the class rather than in a header the kernels also
    // include because .hip files are compiled by hipcc separately and
    // consume their own local macros; parity is maintained by
    // convention (mirrored from `GpuOps` kernel constants).
    static constexpr std::uint32_t kRmsnormLocalSize      = 128;
    static constexpr std::uint32_t kRuneDotLocalSize      = 256;   // == RUNE_DOT_LOCAL
    static constexpr std::uint32_t kLayernormLocalSize    = 128;
    static constexpr std::uint32_t kElementwiseLocalSize  = 256;
    static constexpr std::uint32_t kRopeLocalSize         = 256;
    static constexpr std::uint32_t kXQuantI8LocalSize     = 128;
    static constexpr std::uint32_t kKvQuantCommitLocalSize = 32;
    static constexpr std::uint32_t kAttentionLocalSize    = 16;
    // Matches QKV_SPLIT_LOCAL / QKV_SPLIT_FP16_LOCAL in
    // kernels/hip/llm/qkv_split{,_fp16}.hip. Numerically equal to
    // kElementwiseLocalSize today; kept separate so a future retune of
    // the elementwise WG size doesn't silently un-tune qkv_split.
    // (2026-07-17 followup from matmul_q8_0_vec launch-geometry audit.)
    static constexpr std::uint32_t kQkvSplitLocalSize     = 256;

    // Cap on how many Q-heads share one KV-head that the head-packed
    // Q8_0 prefill kernel can serve. Must match the compile-time
    // register-array + LDS bound inside
    // `attention_prefill_flash_q8_0_gqa.hip`. Dispatch falls back to
    // the plain Q8_0 kernel when nQPerKv exceeds this.
    static constexpr std::size_t kFlashPrefillGqaMaxQPerKv = 8;
    // R3 — the BQ-tiled GQA Q8_0 kernel's compile-time
    // ATTN_FLASH_PREFILL_N_Q_PER_KV_MAX (smaller than the plain GQA
    // kernel's 8, to keep oRun/scores inside the static-shared budget once
    // the BQ query-row dimension is added). Dispatch falls back to the
    // plain (non-BQ) GQA kernel when nQPerKv exceeds this.
    static constexpr std::size_t kFlashPrefillGqaBqMaxQPerKv = 4;
    // Must match ATTN_FLASH_PREFILL_BQ in attention_prefill_flash_q8_0_gqa_bq.cu.
    static constexpr std::uint32_t kFlashPrefillGqaBqRows = 4;
    // Cap on headDim for the P3.b TF32 tensor-core prefill kernel — must
    // match ATTN_TC_MAX_HEADDIM (shared-tile sizing) in
    // attention_prefill_flash_f32_gqa_tc.cu. Dispatch falls back to the
    // scalar kernel above this.
    static constexpr std::size_t kFlashTcMaxHeadDim = 256;

    // Attention fan-out. `attentionAsync` dispatches to one of these
    // three helpers based on T_q, T_k, positionOffset and kvDtype,
    // matching the L0 GpuOps routing logic. Kept private to make the
    // public API a single entry point.
    void attentionPlainAsync(const float*     q,
                             const void*      k,
                             const void*      v,
                             std::size_t      T_q,
                             std::size_t      T_k,
                             std::size_t      nHeads,
                             std::size_t      nKvHeads,
                             std::size_t      headDim,
                             std::size_t      positionOffset,
                             float            scale,
                             float*           out,
                             std::size_t      slidingWindow,
                             runtime::KvDtype kvDtype);
    void attentionPrefillFlashAsync(const float*     q,
                                    const void*      k,
                                    const void*      v,
                                    std::size_t      T_q,
                                    std::size_t      nHeads,
                                    std::size_t      nKvHeads,
                                    std::size_t      headDim,
                                    std::size_t      positionOffset,
                                    float            scale,
                                    float*           out,
                                    std::size_t      slidingWindow,
                                    runtime::KvDtype kvDtype);
    void attentionDecodeFlashAsync(const float*     q,
                                   const void*      k,
                                   const void*      v,
                                   std::size_t      T_k,
                                   std::size_t      nHeads,
                                   std::size_t      nKvHeads,
                                   std::size_t      headDim,
                                   std::size_t      positionOffset,
                                   float            scale,
                                   float*           out,
                                   std::size_t      slidingWindow,
                                   runtime::KvDtype kvDtype);

public:
    // M-Cuda.Batch (attention): batched decode flash-attention over nSeq
    // sequences, each with its own query, contiguous KV cache and length.
    // CUDA-only, F32, parity-gated. Caller owns partialScratch
    // [nSeq, nHeads, maxKTiles, 2+headDim] and curLenDev [nSeq]; per-seq
    // KV/partial strides are provisional (settled in Phase D).
    void attentionDecodeFlashBatchedAsync(const float* q, const float* k,
                                          const float* v, float* partialScratch,
                                          float* out, std::size_t nSeq,
                                          std::size_t maxKTiles,
                                          std::size_t qSeqStride,
                                          std::size_t kvSeqStride,
                                          std::size_t partialSeqStride,
                                          std::size_t outSeqStride,
                                          std::size_t nHeads,
                                          std::size_t nKvHeads,
                                          std::size_t headDim,
                                          const std::int32_t* curLenDev,
                                          float scale, std::size_t slidingWindow,
                                          runtime::KvDtype kvDtype
                                              = runtime::KvDtype::F32) override;
    // Paged attention: the 3 device ops (decode V1 / split-K V2 / causal T>1
    // prefill) live in CudaPagedAttentionOps (8.30.11.4); GpuOps owns one
    // instance (_pao) and hands it back from the accessor. The cuDNN
    // query/graceful pair stays on GpuOps (ComputeOps virtuals; consulted to
    // pick the path before this interface is reached).
    [[nodiscard]] ::mimirmind::compute::IPagedAttentionOps*
        pagedAttentionOps() noexcept override { return &_pao; }
    [[nodiscard]] bool pagedPrefillCudnnAvailable() const noexcept override;
    [[nodiscard]] bool pagedPrefillAttentionCudnnAsync(
            float* out, const float* query, const void* keyCache,
            const void* valueCache, const std::int32_t* blockTablesDev,
            const std::int32_t* seqTHost, const std::int32_t* startPosDev,
            std::size_t numSeqs, std::size_t numHeads, std::size_t numKvHeads,
            std::size_t headSize, std::size_t blockSize,
            std::size_t maxNumBlocksPerSeq, float scale,
            float* kvScratch, std::size_t maxTkvCap,
            runtime::KvDtype kvDtype = runtime::KvDtype::F32) override;
    // Publicly readable so callers can compute launch upper bounds
    // for `setReplayMaxKTiles`. Parity with `GpuOps`.
    static constexpr std::size_t kFlashKTileSize   = 64;
    static constexpr std::size_t kFlashMaxKTiles   = 32768 / kFlashKTileSize;
    static constexpr std::size_t kFlashMaxHeads    = 64;
    static constexpr std::size_t kFlashMaxHeadDim  = 512;
    static constexpr std::size_t kAttentionMaxTk   = 16384;
};

} // namespace mimirmind::compute::cuda