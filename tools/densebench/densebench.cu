// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling
//
// densebench — dense prefill projection microbench for qwen3.6 on GB10 (5.21.25).
//
// Times, with CUDA events and no host sync between iterations, every GPU step
// the serving prefill spends on one dense projection at chunk M rows:
//   rmsnorm (F32)          — the engine kernel (kernels/cuda/common/rmsnorm.cu)
//   X quant                — amax_f32 + scale_from_amax + cast_f32_to_e4m3 (engine kernels)
//   FP8 GEMM, F32 out      — cuBLASLt per-tensor E4M3, algo = nullptr (what the engine calls)
//   FP8 GEMM, F32 out best — best of the top cuBLASLt heuristics
//   FP8 GEMM, BF16 out     — same, BF16 D (halves the output bytes)
//   BF16 GEMM, BF16 out    — reference
//   row split              — gdn_row_split2 (engine kernel) for the fused qkvz / ba outputs
// The kernels are #included from the engine sources so they are byte-identical.
//
// Build (builder container):
//   nvcc -O3 -std=c++17 -arch=sm_121a -I. tools/densebench/densebench.cu -lcublasLt -o densebench
// Run: ./densebench [M=2048] [iters=20] [managed=0]
//   managed=1 allocates every buffer with cudaMallocManaged, as GpuOps::allocate does on GB10;
//   managed=2 adds cudaMemAdvise(PreferredLocation=GPU, AccessedBy=GPU) + cudaMemPrefetchAsync.

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/cuda/common/cublas_fp8_quant.cu"
#include "kernels/cuda/common/rmsnorm.cu"

// gdn_row_split2 copied verbatim would drag in the whole conv file; include it.
#include "kernels/cuda/llm/ssm_conv1d_batched.cu"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)
#define LK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "cuBLASLt %d at %s:%d\n", (int)s_, __FILE__, __LINE__); std::exit(1); } } while (0)

namespace {

__global__ void fillF32(float* p, long n, unsigned seed) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned h = static_cast<unsigned>(i) * 2654435761u ^ seed;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    p[i] = (static_cast<float>(h & 0xFFFF) / 65535.0f - 0.5f) * 4.0f;
}
__global__ void f32ToBf16(const float* s, __nv_bfloat16* d, long n) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __float2bfloat16(s[i]);
}
__global__ void f32ToE4m3(const float* s, __nv_fp8_storage_t* d, long n) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __nv_cvt_float_to_fp8(s[i] * 50.0f, __NV_SATFINITE, __NV_E4M3);
}

bool gManaged = false;
bool gAdvise = false;
template <class T> cudaError_t dmalloc(T** p, size_t bytes) {
    if (!gManaged) return cudaMalloc(reinterpret_cast<void**>(p), bytes);
    cudaError_t e = cudaMallocManaged(reinterpret_cast<void**>(p), bytes, cudaMemAttachGlobal);
    if (e != cudaSuccess || !gAdvise) return e;
    cudaMemLocation loc{cudaMemLocationTypeDevice, 0};
    cudaMemAdvise(*p, bytes, cudaMemAdviseSetPreferredLocation, loc);
    cudaMemAdvise(*p, bytes, cudaMemAdviseSetAccessedBy, loc);
    return cudaMemPrefetchAsync(*p, bytes, loc, 0, 0);
}

unsigned grid(long n, int b = 256) { return static_cast<unsigned>((n + b - 1) / b); }

struct Timer {
    cudaEvent_t a, b;
    Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    template <class F> float ms(F f, int iters) {
        f(); CK(cudaDeviceSynchronize());                 // warm-up
        CK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) f();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float t = 0; CK(cudaEventElapsedTime(&t, a, b)); return t / iters;
    }
};

struct Lt {
    cublasLtHandle_t h{};
    void* ws{}; size_t wsBytes = size_t{32} << 20;
    Lt() { LK(cublasLtCreate(&h)); CK(cudaMalloc(&ws, wsBytes)); }
};

// D[M,N] (col-major N x M) = W^T(N x K) * X(K x M), like GpuMatmul::cublasFp8Matmul.
struct Gemm {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t aL{}, bL{}, cL{};
    std::vector<cublasLtMatmulHeuristicResult_t> algos;
    Gemm(Lt& lt, int N, int M, int K, cudaDataType_t ab, cudaDataType_t cd,
         const float* aScale, const float* bScale) {
        LK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N;
        LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t));
        LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof n));
        if (ab == CUDA_R_8F_E4M3) {
            int32_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
            LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof sm));
            LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof sm));
            LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &aScale, sizeof aScale));
            LK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bScale, sizeof bScale));
        }
        LK(cublasLtMatrixLayoutCreate(&aL, ab, K, N, K));
        LK(cublasLtMatrixLayoutCreate(&bL, ab, K, M, K));
        LK(cublasLtMatrixLayoutCreate(&cL, cd, N, M, N));
        cublasLtMatmulPreference_t pref{};
        LK(cublasLtMatmulPreferenceCreate(&pref));
        LK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &lt.wsBytes, sizeof lt.wsBytes));
        algos.resize(8); int got = 0;
        LK(cublasLtMatmulAlgoGetHeuristic(lt.h, op, aL, bL, cL, cL, pref, 8, algos.data(), &got));
        algos.resize(got);
        cublasLtMatmulPreferenceDestroy(pref);
    }
    void run(Lt& lt, const void* A, const void* B, void* D, const cublasLtMatmulAlgo_t* algo) {
        const float one = 1.0f, zero = 0.0f;
        LK(cublasLtMatmul(lt.h, op, &one, A, aL, B, bL, &zero, D, cL, D, cL, algo,
                          lt.ws, lt.wsBytes, 0));
    }
};

struct Shape { const char* name; int N; int K; int layers; int splitA; int splitB; };

// D[r, n] = sum_k X[r, k] * Wq[n, k] in double (reference for the FP8 paths).
__global__ void refGemm(const float* X, const float* W, double* D, int M, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (n >= N || r >= M) return;
    double s = 0;
    for (int k = 0; k < K; ++k) s += double(X[long(r) * K + k]) * double(W[long(n) * K + k]);
    D[long(r) * N + n] = s;
}

// 5.21.27: GDN input projection, qkvz part (qkv N=8192 | z N=4096, K=2048), per layer:
//   V0 = one X quant + fused GEMM (N=12288, one W scale) + gdn_row_split2 into the consumers
//   V1 = per GEMM: X quant + GEMM (qkv / z weights with their own W scales), written in place
//   L3 = V1 with one shared X quant
// ba (F32 weights) goes through the F32-TC path in the engine in both variants and is left out.
int gdnPaths(int iters) {
    const int K = 2048, NA = 8192, NB = 4096, NF = NA + NB, MMAX = 2048;
    const std::vector<int> ms = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};
    Lt lt; Timer tm;
    float *x, *wf, *yf, *ya, *yb, *amax, *xs, *wsF, *wsA, *wsB;
    __nv_fp8_storage_t *xq, *wqF, *wqA, *wqB;
    CK(dmalloc(&x, sizeof(float) * MMAX * K));
    CK(dmalloc(&wf, sizeof(float) * NF * K));
    CK(dmalloc(&yf, sizeof(float) * MMAX * NF));
    CK(dmalloc(&ya, sizeof(float) * MMAX * NA));
    CK(dmalloc(&yb, sizeof(float) * MMAX * NB));
    CK(dmalloc(&amax, sizeof(float)));
    CK(dmalloc(&xs, 2 * sizeof(float)));
    for (float** p : {&wsF, &wsA, &wsB}) CK(dmalloc(p, 2 * sizeof(float)));
    CK(dmalloc(&xq, MMAX * K));
    CK(dmalloc(&wqF, long(NF) * K));
    // Activations: unit-ish RMSNorm output; z rows of W get a 4x larger range than qkv rows so the
    // fused per-tensor scale is visibly coarser for qkv (worst case for V0 vs V1).
    fillF32<<<grid(long(MMAX) * K), 256>>>(x, long(MMAX) * K, 11u);
    fillF32<<<grid(long(NF) * K), 256>>>(wf, long(NF) * K, 12u);
    CK(cudaMemset(amax, 0, sizeof(float)));
    CK(cudaDeviceSynchronize());
    {
        std::vector<float> h(long(NF) * K);
        CK(cudaMemcpy(h.data(), wf, sizeof(float) * h.size(), cudaMemcpyDeviceToHost));
        for (long i = long(NA) * K; i < long(NF) * K; ++i) h[i] *= 4.0f;
        CK(cudaMemcpy(wf, h.data(), sizeof(float) * h.size(), cudaMemcpyHostToDevice));
    }
    wqA = wqF; wqB = wqF + long(NA) * K;   // per-tensor quant of the slices below
    auto quantW = [&](const float* w, long n, __nv_fp8_storage_t* q, float* s) {
        amax_f32<<<grid(n), CUBLAS_FP8_LOCAL>>>(w, amax, n);
        scale_from_amax<<<1, 1>>>(amax, s, s + 1);
        cast_f32_to_e4m3<<<grid(n), CUBLAS_FP8_LOCAL>>>(w, q, s + 1, n);
    };
    // V0 weights: one scale for the fused tensor. V1 weights: own scale per slice (separate buffer).
    __nv_fp8_storage_t* wq1 = nullptr;
    CK(dmalloc(&wq1, long(NF) * K));
    quantW(wf, long(NF) * K, wqF, wsF);
    quantW(wf, long(NA) * K, wq1, wsA);
    quantW(wf + long(NA) * K, long(NB) * K, wq1 + long(NA) * K, wsB);
    CK(cudaDeviceSynchronize());
    std::printf("[gdnpaths] qkvz K=%d qkv N=%d z N=%d, per layer (ms) and x30 layers per chunk\n", K, NA, NB);
    std::printf("%6s | %8s %8s %8s | %8s %8s %8s | %8s %8s\n", "M", "V0", "V1", "L3", "V0x30", "V1x30",
                "L3x30", "V1-V0", "L3-V0");
    for (int M : ms) {
        const long xe = long(M) * K;
        auto xquant = [&] {
            amax_f32<<<grid(xe), CUBLAS_FP8_LOCAL>>>(x, amax, xe);
            scale_from_amax<<<1, 1>>>(amax, xs, xs + 1);
            cast_f32_to_e4m3<<<grid(xe), CUBLAS_FP8_LOCAL>>>(x, xq, xs + 1, xe);
        };
        Gemm gF(lt, NF, M, K, CUDA_R_8F_E4M3, CUDA_R_32F, wsF, xs);
        Gemm gA(lt, NA, M, K, CUDA_R_8F_E4M3, CUDA_R_32F, wsA, xs);
        Gemm gB(lt, NB, M, K, CUDA_R_8F_E4M3, CUDA_R_32F, wsB, xs);
        auto v0 = [&] {
            xquant();
            gF.run(lt, wqF, xq, yf, nullptr);
            gdn_row_split2<<<dim3(grid(NF), M), 256>>>(yf, ya, yb, NA, NB);
        };
        auto v1 = [&] {
            xquant(); gA.run(lt, wq1, xq, ya, nullptr);
            xquant(); gB.run(lt, wq1 + long(NA) * K, xq, yb, nullptr);
        };
        auto l3 = [&] {
            xquant(); gA.run(lt, wq1, xq, ya, nullptr);
            gB.run(lt, wq1 + long(NA) * K, xq, yb, nullptr);
        };
        const float t0 = tm.ms(v0, iters), t1 = tm.ms(v1, iters), t3 = tm.ms(l3, iters);
        std::printf("%6d | %8.4f %8.4f %8.4f | %8.2f %8.2f %8.2f | %+8.2f %+8.2f\n", M, t0, t1, t3,
                    30 * t0, 30 * t1, 30 * t3, 30 * (t1 - t0), 30 * (t3 - t0));
    }
    // Numerics at M=2048: V0 / V1 against an FP64 reference of the unquantized product.
    {
        const int M = MMAX;
        double* ref = nullptr;
        CK(cudaMalloc(&ref, sizeof(double) * M * NF));
        refGemm<<<dim3(grid(NF), M), 256>>>(x, wf, ref, M, NF, K);
        const long xe = long(M) * K;
        amax_f32<<<grid(xe), CUBLAS_FP8_LOCAL>>>(x, amax, xe);
        scale_from_amax<<<1, 1>>>(amax, xs, xs + 1);
        cast_f32_to_e4m3<<<grid(xe), CUBLAS_FP8_LOCAL>>>(x, xq, xs + 1, xe);
        Gemm gF(lt, NF, M, K, CUDA_R_8F_E4M3, CUDA_R_32F, wsF, xs);
        Gemm gA(lt, NA, M, K, CUDA_R_8F_E4M3, CUDA_R_32F, wsA, xs);
        Gemm gB(lt, NB, M, K, CUDA_R_8F_E4M3, CUDA_R_32F, wsB, xs);
        gF.run(lt, wqF, xq, yf, nullptr);
        gdn_row_split2<<<dim3(grid(NF), M), 256>>>(yf, ya, yb, NA, NB);
        std::vector<float> v0a(long(M) * NA), v0b(long(M) * NB), v1a(v0a.size()), v1b(v0b.size());
        CK(cudaMemcpy(v0a.data(), ya, sizeof(float) * v0a.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v0b.data(), yb, sizeof(float) * v0b.size(), cudaMemcpyDeviceToHost));
        gA.run(lt, wq1, xq, ya, nullptr);
        gB.run(lt, wq1 + long(NA) * K, xq, yb, nullptr);
        CK(cudaMemcpy(v1a.data(), ya, sizeof(float) * v1a.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v1b.data(), yb, sizeof(float) * v1b.size(), cudaMemcpyDeviceToHost));
        std::vector<double> r(long(M) * NF);
        CK(cudaMemcpy(r.data(), ref, sizeof(double) * r.size(), cudaMemcpyDeviceToHost));
        auto err = [&](const std::vector<float>& y, int off, int n, const char* tag) {
            double se = 0, sr = 0, mx = 0;
            for (long i = 0; i < long(M) * n; ++i) {
                const double rv = r[(i / n) * NF + off + i % n];
                const double d = double(y[i]) - rv;
                se += d * d; sr += rv * rv; mx = std::max(mx, std::fabs(d));
            }
            std::printf("[gdnpaths] %-6s rel-RMS err vs FP64 %.4e  max abs %.4e\n", tag, std::sqrt(se / sr), mx);
        };
        err(v0a, 0, NA, "V0 qkv"); err(v1a, 0, NA, "V1 qkv");
        err(v0b, NA, NB, "V0 z");  err(v1b, NA, NB, "V1 z");
        CK(cudaFree(ref));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const int M = argc > 1 ? std::atoi(argv[1]) : 2048;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 20;
    const int managedMode = argc > 3 ? std::atoi(argv[3]) : 0;
    const bool managed = managedMode != 0;
    if (argc > 4 && std::strcmp(argv[4], "gdnpaths") == 0) {
        return gdnPaths(iters);
    }
    // qwen3.6-35B-A3B: d_model 2048; GDN 30 layers (hK 16, hV 32, S 128): qkvz = 2*2048+4096 | 4096,
    // ba = 32 | 32, out 4096->2048; full attention 10 layers (16 q heads x 256, gate doubles q;
    // 2 kv heads x 256), o 4096->2048.
    const std::vector<Shape> shapes = {
        {"gdn.qkvz", 12288, 2048, 30, 8192, 4096},
        {"gdn.ba",      64, 2048, 30,   32,   32},
        {"gdn.out",   2048, 4096, 30,    0,    0},
        {"attn.q",    8192, 2048, 10,    0,    0},
        {"attn.k",     512, 2048, 10,    0,    0},
        {"attn.v",     512, 2048, 10,    0,    0},
        {"attn.o",    2048, 4096, 10,    0,    0},
    };
    int dev = 0; cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, dev));
    std::printf("[densebench] %s sm_%d%d SMs=%d M=%d iters=%d buffers=%s\n", p.name, p.major, p.minor,
                p.multiProcessorCount, M, iters,
                managedMode == 2 ? "managed+advise" : managed ? "managed" : "device");
    gManaged = managed;
    gAdvise = managedMode == 2;
    Lt lt; Timer tm;
    const long maxK = 4096, maxN = 12288;
    float *x, *y, *ya, *yb, *normW, *amax, *xs, *ws;
    __nv_bfloat16 *xb, *wb, *yh;
    __nv_fp8_storage_t *xq, *wq;
    CK(dmalloc(&x, sizeof(float) * M * maxK));
    CK(dmalloc(&y, sizeof(float) * M * maxN));
    CK(dmalloc(&ya, sizeof(float) * M * maxN));
    CK(dmalloc(&yb, sizeof(float) * M * maxN));
    CK(dmalloc(&yh, sizeof(__nv_bfloat16) * M * maxN));
    CK(dmalloc(&normW, sizeof(float) * maxK));
    CK(dmalloc(&amax, sizeof(float)));
    CK(dmalloc(&xs, 2 * sizeof(float)));
    CK(dmalloc(&ws, 2 * sizeof(float)));
    CK(dmalloc(&xb, sizeof(__nv_bfloat16) * M * maxK));
    CK(dmalloc(&wb, sizeof(__nv_bfloat16) * maxN * maxK));
    CK(dmalloc(&xq, M * maxK));
    CK(dmalloc(&wq, maxN * maxK));
    fillF32<<<grid(M * maxK), 256>>>(x, M * maxK, 1u);
    fillF32<<<grid(maxK), 256>>>(normW, maxK, 2u);
    float* wgen = nullptr;                                 // W source, [maxN, maxK]
    CK(dmalloc(&wgen, sizeof(float) * maxN * maxK));
    fillF32<<<grid(maxN * maxK), 256>>>(wgen, maxN * maxK, 3u);
    f32ToBf16<<<grid(maxN * maxK), 256>>>(wgen, wb, maxN * maxK);
    f32ToE4m3<<<grid(maxN * maxK), 256>>>(wgen, wq, maxN * maxK);
    CK(cudaFree(wgen));
    f32ToBf16<<<grid(M * maxK), 256>>>(x, xb, M * maxK);
    CK(cudaMemset(amax, 0, sizeof(float)));
    const float sc[2] = {0.02f, 50.0f};
    CK(cudaMemcpy(ws, sc, sizeof sc, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xs, sc, sizeof sc, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    // Row norm over d_model (= K of the input projections).
    const float tNorm = tm.ms([&] { rmsnorm<<<M, RMSNORM_LOCAL_SIZE>>>(x, normW, y, 1e-6f, 2048); }, iters);
    std::printf("[densebench] rmsnorm F32 [%d,2048]                 %8.3f ms  (%.0f GB/s)\n", M, tNorm,
                (3.0 * M * 2048 * 4) / (tNorm * 1e6));

    std::printf("%-9s %6s %5s | %8s %8s %8s %8s %8s %8s | %7s %7s | %s\n", "shape", "N", "K",
                "xquant", "fp8F32", "fp8F32*", "fp8BF16*", "bf16*", "split", "TF/s", "TF/s*", "algos");
    double chunk[6] = {0, 0, 0, 0, 0, 0};   // per chunk over all layers: xq, fp8F32, best F32, bf16out, bf16, split
    for (const auto& s : shapes) {
        const long xe = static_cast<long>(M) * s.K;
        auto xquant = [&] {
            amax_f32<<<grid(xe), CUBLAS_FP8_LOCAL>>>(x, amax, xe);
            scale_from_amax<<<1, 1>>>(amax, xs, xs + 1);
            cast_f32_to_e4m3<<<grid(xe), CUBLAS_FP8_LOCAL>>>(x, xq, xs + 1, xe);
        };
        const float tQ = tm.ms(xquant, iters);
        // restore a sane scale for the GEMM inputs
        CK(cudaMemcpy(xs, sc, sizeof sc, cudaMemcpyHostToDevice));

        Gemm g8(lt, s.N, M, s.K, CUDA_R_8F_E4M3, CUDA_R_32F, ws, xs);
        Gemm g8h(lt, s.N, M, s.K, CUDA_R_8F_E4M3, CUDA_R_16BF, ws, xs);
        Gemm g16(lt, s.N, M, s.K, CUDA_R_16BF, CUDA_R_16BF, nullptr, nullptr);
        const float tDef = tm.ms([&] { g8.run(lt, wq, xq, ya, nullptr); }, iters);
        auto best = [&](Gemm& g, const void* A, const void* B, void* D) {
            float b = 1e30f;
            for (auto& a : g.algos) b = std::min(b, tm.ms([&] { g.run(lt, A, B, D, &a.algo); }, iters));
            return b;
        };
        const float tBest = best(g8, wq, xq, ya);
        const float tH = best(g8h, wq, xq, yh);
        const float t16 = best(g16, wb, xb, yh);
        float tSplit = 0;
        if (s.splitA > 0) {
            tSplit = tm.ms([&] {
                gdn_row_split2<<<dim3(grid(s.splitA + s.splitB), M), 256>>>(ya, yb, y, s.splitA, s.splitB);
            }, iters);
        }
        const double fl = 2.0 * M * s.N * s.K;
        std::printf("%-9s %6d %5d | %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f | %7.1f %7.1f | %zu/%zu/%zu\n",
                    s.name, s.N, s.K, tQ, tDef, tBest, tH, t16, tSplit,
                    fl / (tDef * 1e9), fl / (tBest * 1e9), g8.algos.size(), g8h.algos.size(),
                    g16.algos.size());
        chunk[0] += tQ * s.layers;  chunk[1] += tDef * s.layers; chunk[2] += tBest * s.layers;
        chunk[3] += tH * s.layers;  chunk[4] += t16 * s.layers;  chunk[5] += tSplit * s.layers;
    }
    std::printf("[densebench] per %d-row chunk, all 40 layers (ms): xquant %.1f | fp8 F32 default %.1f | "
                "fp8 F32 best %.1f | fp8 BF16-out best %.1f | bf16 best %.1f | row split %.1f\n",
                M, chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5]);
    return 0;
}
