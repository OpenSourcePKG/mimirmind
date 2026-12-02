// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#include "mimirmind/GdnBenchMode.hpp"

#include "mimirmind/CliArgs.hpp"
#include "core/config/Config.hpp"
#include "core/gpu/cuda/CudaComputeContext.hpp"
#include "core/gpu/cuda/CudaEvent.hpp"
#include "compute/cuda/GpuOps.hpp"
#include "compute/ComputeBuffer.hpp"
#include "compute/ComputeOps.hpp"   // GdnBatchedShape
#include "compute/GatedDeltaNet.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace mimirmind::cli {

namespace {

using Clock = std::chrono::steady_clock;

// Prod qwen3.6 (qwen35moe) GatedDeltaNet layer shape.
constexpr std::size_t kHk     = 16;               // key heads
constexpr std::size_t kHv     = 32;               // value heads (= recurrence H)
constexpr std::size_t kS      = 128;              // head / state dim
constexpr std::size_t kKeyDim = kHk * kS;         // 2048
constexpr std::size_t kConvDim = 2 * kKeyDim + kHv * kS;   // 8192 (q|k|v)
constexpr std::size_t kDConv  = 4;                // conv kernel size
constexpr float       kEps    = 1.0e-6F;
constexpr std::size_t kWorkers = compute::ComputeOps::kGdnChunkFwdWorkers;

std::vector<std::size_t> envList(const char* name, std::vector<std::size_t> def) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return def;
    }
    std::vector<std::size_t> out;
    std::string s{e};
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t comma = s.find(',', pos);
        const std::string tok = s.substr(pos, comma == std::string::npos
                                                  ? std::string::npos
                                                  : comma - pos);
        const long v = std::strtol(tok.c_str(), nullptr, 10);
        if (v > 0) {
            out.push_back(static_cast<std::size_t>(v));
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out.empty() ? def : out;
}

int envInt(const char* name, int def) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return def;
    }
    const int v = std::atoi(e);
    return v > 0 ? v : def;
}

bool envOn(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

void fillNormal(std::vector<float>& v, std::mt19937& g, float scale, float mean = 0.0F) {
    std::normal_distribution<float> d(mean, scale);
    for (auto& x : v) {
        x = d(g);
    }
}

struct Err {
    double maxAbs{0.0};
    double refMax{0.0};
    bool   finite{true};
    [[nodiscard]] double rel() const { return refMax > 0.0 ? maxAbs / refMax : maxAbs; }
};

Err compare(const std::vector<float>& a, const std::vector<float>& ref) {
    Err e;
    for (std::size_t i = 0; i < a.size() && i < ref.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(ref[i])) {
            e.finite = false;
            continue;
        }
        e.maxAbs = std::max(e.maxAbs, static_cast<double>(std::fabs(a[i] - ref[i])));
        e.refMax = std::max(e.refMax, static_cast<double>(std::fabs(ref[i])));
    }
    return e;
}

/// One benchmark configuration's device buffers (ragged serving layout with
/// uniform seqT, exactly what the ContinuousBatcher prefill hands the GDN
/// block: rows packed by seqOff, conv input blocks at convInOff).
class Workspace {
public:
    Workspace(compute::cuda::GpuOps& ops, std::size_t nSeqIn, std::size_t tIn,
              std::size_t cIn, std::mt19937& g)
        : _ops(ops), nSeq(nSeqIn), T(tIn), C(cIn), rows(nSeqIn * tIn),
          inRows(nSeqIn * (tIn + kDConv - 1)), maxChunks((tIn + cIn - 1) / cIn) {
        const std::size_t f = sizeof(float);
        qkvMixed  = ops.allocate(rows * kConvDim * f);
        convState = ops.allocate(nSeq * (kDConv - 1) * kConvDim * f);
        convInput = ops.allocate(inRows * kConvDim * f);
        convOut   = ops.allocate(rows * kConvDim * f);
        q = ops.allocate(rows * kHv * kS * f);
        k = ops.allocate(rows * kHv * kS * f);
        v = ops.allocate(rows * kHv * kS * f);
        // q2/k2/v2: alternate q/k/v for the unfused and 5.21.18 direct checks.
        q2 = ops.allocate(rows * kHv * kS * f);
        k2 = ops.allocate(rows * kHv * kS * f);
        v2 = ops.allocate(rows * kHv * kS * f);
        alphaRaw = ops.allocate(rows * kHv * f);
        betaRaw  = ops.allocate(rows * kHv * f);
        beta     = ops.allocate(rows * kHv * f);
        gLog     = ops.allocate(rows * kHv * f);
        gCum     = ops.allocate(rows * kHv * f);
        ssmA     = ops.allocate(kHv * f);
        ssmDt    = ops.allocate(kHv * f);
        convW    = ops.allocate(kConvDim * kDConv * f);
        a0       = ops.allocate(nSeq * maxChunks * kHv * C * C * f);
        state    = ops.allocate(nSeq * kHv * kS * kS * f);
        stateAr  = ops.allocate(nSeq * kHv * kS * kS * f);
        out      = ops.allocate(rows * kHv * kS * f);
        outAr    = ops.allocate(rows * kHv * kS * f);
        scratch  = ops.allocate(kWorkers * 7 * C * kS * f);
        seqTDev  = ops.allocate(nSeq * sizeof(std::int32_t));
        seqOffDev = ops.allocate(nSeq * sizeof(std::int32_t));
        convInOffDev = ops.allocate(nSeq * sizeof(std::int32_t));

        // Realistic-magnitude synthetic inputs: projection output ~N(0,1),
        // conv weights small, decay gate in the trained range (A<0, dt~0),
        // small random carried state (exercises the S0 path of K2).
        std::vector<float> h(rows * kConvDim);
        fillNormal(h, g, 1.0F);
        upload(qkvMixed, h);
        std::vector<float> cs(nSeq * (kDConv - 1) * kConvDim);
        fillNormal(cs, g, 1.0F);
        upload(convState, cs);
        std::vector<float> w(kConvDim * kDConv);
        fillNormal(w, g, 0.3F);
        upload(convW, w);
        std::vector<float> ab(rows * kHv);
        fillNormal(ab, g, 1.0F);
        upload(alphaRaw, ab);
        fillNormal(ab, g, 1.0F);
        upload(betaRaw, ab);
        std::vector<float> a(kHv), dt(kHv);
        std::uniform_real_distribution<float> ua(-1.0F, -0.05F);
        for (auto& x : a) { x = ua(g); }
        fillNormal(dt, g, 0.5F);
        upload(ssmA, a);
        upload(ssmDt, dt);
        state0.resize(nSeq * kHv * kS * kS);
        fillNormal(state0, g, 0.05F);
        std::vector<std::int32_t> sT(nSeq), sOff(nSeq), cOff(nSeq);
        for (std::size_t s = 0; s < nSeq; ++s) {
            sT[s]   = static_cast<std::int32_t>(T);
            sOff[s] = static_cast<std::int32_t>(s * T);
            cOff[s] = static_cast<std::int32_t>(s * (T + kDConv - 1));
        }
        ops.appendMemoryCopy(seqTDev.get(), sT.data(), nSeq * sizeof(std::int32_t));
        ops.appendMemoryCopy(seqOffDev.get(), sOff.data(), nSeq * sizeof(std::int32_t));
        ops.appendMemoryCopy(convInOffDev.get(), cOff.data(), nSeq * sizeof(std::int32_t));
        resetState();
        ops.flush();

        shape.nSeq   = nSeq;
        shape.T      = T;
        shape.H      = kHv;
        shape.S      = kS;
        shape.seqT   = static_cast<const std::int32_t*>(seqTDev.get());
        shape.seqOff = static_cast<const std::int32_t*>(seqOffDev.get());
    }

    void upload(compute::ComputeBuffer& dst, const std::vector<float>& src) {
        _ops.appendMemoryCopy(dst.get(), src.data(), src.size() * sizeof(float));
    }
    std::vector<float> download(const compute::ComputeBuffer& src, std::size_t n) {
        std::vector<float> h(n);
        _ops.appendMemoryCopy(h.data(), src.get(), n * sizeof(float));
        _ops.flush();
        return h;
    }
    void resetState() {
        upload(state, state0);
        upload(stateAr, state0);
        _ops.appendMemoryCopy(beta.get(), betaRaw.get(), rows * kHv * sizeof(float));
    }

    const std::int32_t* seqT() const { return static_cast<const std::int32_t*>(seqTDev.get()); }
    const std::int32_t* seqOff() const { return static_cast<const std::int32_t*>(seqOffDev.get()); }
    const std::int32_t* convInOff() const { return static_cast<const std::int32_t*>(convInOffDev.get()); }

    // ---- the serving-prefill stages, same calls/args as Qwen3_5MoeBackend ----
    void pack() {
        _ops.gdnConvPackBatchedAsync(convState.as<float>(), qkvMixed.as<float>(),
                                     convInput.as<float>(), nSeq, T, kConvDim,
                                     kDConv, seqT(), convInOff(), seqOff());
    }
    void convSplitFused() {
        _ops.gdnConvSplitFuseAsync(convInput.as<float>(), convW.as<float>(),
                                   seqOff(), convInOff(), q.as<float>(),
                                   k.as<float>(), v.as<float>(), rows, nSeq,
                                   kHk, kHv, kS, kConvDim, kKeyDim, kDConv, kEps);
    }
    /// 5.21.18 pack-free variant (prod default): window read from convState +
    /// qkvMixed; toAlt writes q2/k2/v2 for the bit-identity check.
    void convSplitDirect(bool toAlt) {
        _ops.gdnConvSplitFuseDirectAsync(
            convState.as<float>(), qkvMixed.as<float>(), convW.as<float>(),
            seqOff(), toAlt ? q2.as<float>() : q.as<float>(),
            toAlt ? k2.as<float>() : k.as<float>(),
            toAlt ? v2.as<float>() : v.as<float>(), rows, nSeq, kHk, kHv, kS,
            kConvDim, kKeyDim, kDConv, kEps);
    }
    void saveDirect() {
        _ops.gdnConvSaveDirectAsync(qkvMixed.as<float>(), convState.as<float>(),
                                    nSeq, kConvDim, kDConv, nullptr, seqT(),
                                    seqOff());
    }
    void convK() {
        _ops.causalConv1dSiluBatchedAsync(convInput.as<float>(), convW.as<float>(),
                                          convOut.as<float>(), nSeq, T, kConvDim,
                                          kDConv, seqT(), convInOff(), seqOff());
    }
    void split(bool toAlt) {
        _ops.fusedPostConvPrepAsync(convOut.as<float>(),
                                    toAlt ? q2.as<float>() : q.as<float>(),
                                    toAlt ? k2.as<float>() : k.as<float>(),
                                    toAlt ? v2.as<float>() : v.as<float>(),
                                    rows, kHk, kHv, kS, kConvDim, kKeyDim, kEps);
    }
    void save() {
        _ops.gdnConvSaveBatchedAsync(convInput.as<float>(), convState.as<float>(),
                                     nSeq, T, kConvDim, kDConv, nullptr, seqT(),
                                     convInOff());
    }
    void gate() {
        _ops.sigmoidInPlaceAsync(std::span<float>{beta.as<float>(), rows * kHv});
        _ops.deltanetGateAsync(alphaRaw.as<float>(), ssmA.as<float>(),
                               ssmDt.as<float>(), gLog.as<float>(), rows, kHv);
    }
    void k0(std::size_t c) {
        _ops.deltanetChunkCumGateBatchedAsync(gLog.as<float>(), gCum.as<float>(), shape, c);
    }
    void k1(std::size_t c) {
        _ops.deltanetKktSolveInverseBatchedAsync(k.as<float>(), beta.as<float>(),
                                                 a0.as<float>(), shape, c);
    }
    void k2fwd(std::size_t c) {
        _ops.deltanetChunkForwardBatchedAsync(
            q.as<float>(), k.as<float>(), v.as<float>(), gCum.as<float>(),
            beta.as<float>(), a0.as<float>(), state.as<float>(), out.as<float>(),
            scratch.as<float>(), shape, c);
    }
    void ar() {
        _ops.gatedDeltaNetRecurrentGateFusedBatchedAsync(
            q.as<float>(), k.as<float>(), v.as<float>(), alphaRaw.as<float>(),
            betaRaw.as<float>(), ssmA.as<float>(), ssmDt.as<float>(),
            stateAr.as<float>(), outAr.as<float>(), shape);
    }
    /// The pre-5.21.18 prod ragged chunked sequence (CONV_BATCHPACK +
    /// CONV_SPLIT_FUSE + GATE_FUSE materialisation + K0/K1/K2), minus the
    /// projections.
    void prodPipeline() {
        pack();
        convSplitFused();
        save();
        gate();
        k0(C);
        k1(C);
        k2fwd(C);
    }
    /// 5.21.18 prod sequence: no pack, direct split, in-place save after it.
    void prodPipelineDirect() {
        convSplitDirect(false);
        saveDirect();
        gate();
        k0(C);
        k1(C);
        k2fwd(C);
    }

    compute::cuda::GpuOps& _ops;
    std::size_t nSeq, T, C, rows, inRows, maxChunks;
    compute::ComputeBuffer qkvMixed, convState, convInput, convOut;
    compute::ComputeBuffer q, k, v, q2, k2, v2;
    compute::ComputeBuffer alphaRaw, betaRaw, beta, gLog, gCum, ssmA, ssmDt, convW;
    compute::ComputeBuffer a0, state, stateAr, out, outAr, scratch;
    compute::ComputeBuffer seqTDev, seqOffDev, convInOffDev;
    std::vector<float> state0;
    compute::GdnBatchedShape shape;
};

struct Timing {
    double gpuMs{0.0};       // CUDA-event time per call (stream-ordered)
    double enqueueUs{0.0};   // host time to enqueue one call (launch cost)
};

class Timer {
public:
    Timer(compute::cuda::GpuOps& ops, core::cuda::CudaComputeContext& ctx, int iters)
        : _ops(ops), _ctx(ctx), _iters(iters),
          _e0(ctx.cudaContext()), _e1(ctx.cudaContext()) {}

    template <class F>
    Timing run(F&& fn) {
        fn();
        _ops.flush();   // warmup (module load, smem opt-in, caches)
        _e0.record(_ctx.stream());
        const auto t0 = Clock::now();
        for (int i = 0; i < _iters; ++i) {
            fn();
        }
        const auto t1 = Clock::now();
        _e1.record(_ctx.stream());
        _e1.synchronize();
        Timing t;
        t.gpuMs = static_cast<double>(_e1.elapsedMs(_e0)) / _iters;
        t.enqueueUs =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / _iters;
        return t;
    }

    /// Host wall per call including the stream sync (what a caller that
    /// waits for the result observes).
    template <class F>
    double wallMs(F&& fn) {
        fn();
        _ops.flush();
        const auto t0 = Clock::now();
        for (int i = 0; i < _iters; ++i) {
            fn();
            _ops.flush();
        }
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count()
               / _iters;
    }

private:
    compute::cuda::GpuOps&          _ops;
    core::cuda::CudaComputeContext& _ctx;
    int                             _iters;
    core::cuda::CudaEvent           _e0, _e1;
};

int smCount() {
    int dev = 0;
    int n = 0;
    if (cudaGetDevice(&dev) != cudaSuccess
        || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        return 0;
    }
    return n;
}

// Per-(chunk,head) K2 GEMM flops (2 flops/MAC): U/UQ = 2*C*S*S each,
// KQ = C*C*S, D = C*S*C, W@D = C*S*C, state update = S*S*C.
double k2Flops(std::size_t C, std::size_t chunks) {
    const double c = static_cast<double>(C);
    const double s = static_cast<double>(kS);
    return 2.0 * (2.0 * c * s * s + c * c * s + c * s * c + c * s * c + s * s * c)
           * static_cast<double>(kHv) * static_cast<double>(chunks);
}

// ---------------------------------------------------------------------------
// Section 1 — per-stage pipeline breakdown + numerics, T x nSeq sweep.
// ---------------------------------------------------------------------------
void runPipelineSweep(compute::cuda::GpuOps& ops,
                      core::cuda::CudaComputeContext& ctx, bool tcMode,
                      int iters, int sms) {
    const auto Ts    = envList("MIMIRMIND_GDNBENCH_T", {512, 1024, 2048, 4096});
    const auto nSeqs = envList("MIMIRMIND_GDNBENCH_NSEQ", {1, 2, 4, 8});
    constexpr std::size_t C = 64;   // the only chunk size the backend dispatches
    std::mt19937 g(1234);
    Timer tm(ops, ctx, iters);

    std::printf("\n[gdnbench] === 1. per-stage serving-prefill GDN pipeline "
                "(ragged layout, C=%zu, K1/K2 %s) ===\n", C,
                tcMode ? "TENSOR-CORE (MIMIRMIND_GDN_CHUNK_TC=1)" : "SCALAR");
    std::printf("[gdnbench] times = CUDA-event GPU ms per call (avg of %d); "
                "enq = host enqueue us per call; wall = host ms incl. sync\n", iters);
    std::printf("[gdnbench-csv] mode,T,nSeq,pack,convsplit_fused,conv_k,split,"
                "save,gate,k0,k1,k2,chunk_sum,ar,pipe_gpu,pipe_enq_us,pipe_wall,"
                "k2_tflops,k2_G,k2_waves,out_rel,state_rel,ar_cpu_rel,"
                "unfused_qkv_maxabs,direct_split,direct_save,pipe_direct_gpu,"
                "direct_qkv_maxabs,direct_save_maxabs\n");

    for (std::size_t T : Ts) {
        for (std::size_t nSeq : nSeqs) {
            const std::size_t rows = nSeq * T;
            const bool unfusedCmp = rows <= 8192;
            Workspace w(ops, nSeq, T, C, g);

            // ---- numerics first, on fresh inputs ----
            w.resetState();
            w.pack();
            w.convSplitFused();
            w.gate();
            w.k0(C);
            w.k1(C);
            w.k2fwd(C);
            w.ar();
            ops.flush();
            const std::size_t nOut = rows * kHv * kS;
            const std::size_t nSt  = nSeq * kHv * kS * kS;
            const auto outC  = w.download(w.out, nOut);
            const auto outA  = w.download(w.outAr, nOut);
            const auto stC   = w.download(w.state, nSt);
            const auto stA   = w.download(w.stateAr, nSt);
            const Err eOut = compare(outC, outA);
            const Err eSt  = compare(stC, stA);

            // GPU AR vs the CPU reference recurrence (slot 0 only; anchors the
            // GPU reference itself). Done once per T at nSeq==1.
            double arCpuRel = -1.0;
            if (nSeq == 1 && T <= 1024) {
                const auto qh = w.download(w.q, T * kHv * kS);
                const auto kh = w.download(w.k, T * kHv * kS);
                const auto vh = w.download(w.v, T * kHv * kS);
                const auto gh = w.download(w.gLog, T * kHv);
                const auto bh = w.download(w.beta, T * kHv);
                const auto stN = static_cast<std::ptrdiff_t>(kHv * kS * kS);
                const auto oN  = static_cast<std::ptrdiff_t>(T * kHv * kS);
                std::vector<float> st(w.state0.begin(), w.state0.begin() + stN);
                std::vector<float> o(T * kHv * kS);
                compute::gatedDeltaNetRecurrent(qh.data(), kh.data(), vh.data(),
                                                gh.data(), bh.data(), st.data(),
                                                o.data(), T, kHv, kS);
                std::vector<float> outA0(outA.begin(), outA.begin() + oN);
                const Err eo = compare(outA0, o);
                std::vector<float> stA0(stA.begin(), stA.begin() + stN);
                const Err es = compare(stA0, st);
                arCpuRel = std::max(eo.rel(), es.rel());
                if (!eo.finite || !es.finite) {
                    arCpuRel = 1.0e30;
                }
            }

            // 5.21.18: the pack-free split + in-place save must be BIT-identical
            // to pack + packed split + packed save (convState still holds the
            // tail the pack above read; the numerics block never saved).
            const std::size_t nConvSt = nSeq * (kDConv - 1) * kConvDim;
            double directQkvMax = 0.0, directSaveMax = 0.0;
            {
                w.convSplitDirect(true);
                ops.flush();
                const Err dq = compare(w.download(w.q2, nOut), w.download(w.q, nOut));
                const Err dk = compare(w.download(w.k2, nOut), w.download(w.k, nOut));
                const Err dv = compare(w.download(w.v2, nOut), w.download(w.v, nOut));
                directQkvMax = std::max({dq.maxAbs, dk.maxAbs, dv.maxAbs});
                if (!dq.finite || !dk.finite || !dv.finite) {
                    directQkvMax = 1.0e30;
                }
                const auto tail0 = w.download(w.convState, nConvSt);
                w.save();                                   // packed reference
                ops.flush();
                const auto tailPacked = w.download(w.convState, nConvSt);
                w.upload(w.convState, tail0);
                w.saveDirect();
                ops.flush();
                const auto tailDirect = w.download(w.convState, nConvSt);
                directSaveMax = compare(tailDirect, tailPacked).maxAbs;
                w.upload(w.convState, tail0);
                ops.flush();
            }

            // Unfused conv.k + split must reproduce the fused kernel's q/k/v.
            double unfusedMax = -1.0;
            if (unfusedCmp) {
                w.pack();
                w.convK();
                w.split(true);
                ops.flush();
                const Err eq = compare(w.download(w.q2, nOut), w.download(w.q, nOut));
                const Err ek = compare(w.download(w.k2, nOut), w.download(w.k, nOut));
                const Err ev = compare(w.download(w.v2, nOut), w.download(w.v, nOut));
                unfusedMax = std::max({eq.maxAbs, ek.maxAbs, ev.maxAbs});
            }

            // ---- timings (inputs reused; values drift, timing does not) ----
            const Timing tPack  = tm.run([&] { w.pack(); });
            const Timing tFuse  = tm.run([&] { w.convSplitFused(); });
            const Timing tConvK = tm.run([&] { w.convK(); });
            const Timing tSplit = tm.run([&] { w.split(false); });
            const Timing tSave  = tm.run([&] { w.save(); });
            const Timing tDirSplit = tm.run([&] { w.convSplitDirect(false); });
            const Timing tDirSave  = tm.run([&] { w.saveDirect(); });
            const Timing tGate  = tm.run([&] { w.gate(); });
            const Timing tK0    = tm.run([&] { w.k0(C); });
            const Timing tK1    = tm.run([&] { w.k1(C); });
            const Timing tK2    = tm.run([&] { w.k2fwd(C); });
            const Timing tAr    = tm.run([&] { w.ar(); });
            const Timing tPipe  = tm.run([&] { w.prodPipeline(); });
            const double wall   = tm.wallMs([&] { w.prodPipeline(); });
            const Timing tPipeD = tm.run([&] { w.prodPipelineDirect(); });

            const double chunkSum = tK0.gpuMs + tK1.gpuMs + tK2.gpuMs;
            const double tflops =
                k2Flops(C, w.maxChunks * nSeq) / (tK2.gpuMs * 1.0e-3) / 1.0e12;
            const std::size_t G = std::min(kWorkers, nSeq * kHv);
            const double waves = sms > 0 ? static_cast<double>(G) / sms : 0.0;

            std::printf("[gdnbench] T=%4zu nSeq=%zu | pack %6.3f fuse %6.3f "
                        "(conv.k %6.3f + split %6.3f) save %5.3f gate %5.3f | "
                        "k0 %6.3f k1 %7.3f k2 %7.3f = chunk %7.3f vs AR %8.3f "
                        "(%.2fx) | pipe %7.3f ms (enq %5.1f us, wall %7.3f)\n",
                        T, nSeq, tPack.gpuMs, tFuse.gpuMs, tConvK.gpuMs,
                        tSplit.gpuMs, tSave.gpuMs, tGate.gpuMs, tK0.gpuMs,
                        tK1.gpuMs, tK2.gpuMs, chunkSum, tAr.gpuMs,
                        tAr.gpuMs / chunkSum, tPipe.gpuMs, tPipe.enqueueUs, wall);
            std::printf("[gdnbench]           k2: %.2f TFLOP/s, G=%zu workers "
                        "(%.2f waves/%d SM), items/worker=%.2f | numerics vs "
                        "AR: out rel %.2e  state rel %.2e%s | AR vs CPU %s | "
                        "fused vs unfused conv max|d| %s\n"
                        "[gdnbench]           5.21.18 direct: split %6.3f "
                        "save %5.3f | pipe %7.3f ms (pack path %7.3f, %.1f%%) | "
                        "bit-identity q/k/v max|d| %.3e  tail max|d| %.3e%s\n",
                        tflops, G, waves, sms,
                        static_cast<double>(nSeq * kHv) / static_cast<double>(G),
                        eOut.rel(), eSt.rel(),
                        (eOut.finite && eSt.finite) ? "" : " NON-FINITE",
                        arCpuRel < 0.0 ? "n/a"
                                       : (std::to_string(arCpuRel)).c_str(),
                        unfusedMax < 0.0 ? "n/a"
                                         : (std::to_string(unfusedMax)).c_str(),
                        tDirSplit.gpuMs, tDirSave.gpuMs, tPipeD.gpuMs,
                        tPipe.gpuMs,
                        100.0 * (tPipeD.gpuMs - tPipe.gpuMs) / tPipe.gpuMs,
                        directQkvMax, directSaveMax,
                        (directQkvMax == 0.0 && directSaveMax == 0.0)
                            ? "" : "  NOT BIT-IDENTICAL");
            std::printf("[gdnbench-csv] %s,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                        "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.4f,%.3f,%zu,%.3f,"
                        "%.3e,%.3e,%.3e,%.3e,%.4f,%.4f,%.4f,%.3e,%.3e\n",
                        tcMode ? "tc" : "scalar", T, nSeq, tPack.gpuMs,
                        tFuse.gpuMs, tConvK.gpuMs, tSplit.gpuMs, tSave.gpuMs,
                        tGate.gpuMs, tK0.gpuMs, tK1.gpuMs, tK2.gpuMs, chunkSum,
                        tAr.gpuMs, tPipe.gpuMs, tPipe.enqueueUs, wall, tflops, G,
                        waves, eOut.rel(), eSt.rel(), arCpuRel, unfusedMax,
                        tDirSplit.gpuMs, tDirSave.gpuMs, tPipeD.gpuMs,
                        directQkvMax, directSaveMax);
            std::fflush(stdout);
        }
    }
}

// ---------------------------------------------------------------------------
// Section 2 — chunk-size sweep (K0/K1/K2 only). The scalar kernels cap C at
// 64 (DELTANET_KKT_MAX_C / DELTANET_CHUNK_FWD_MAX_C); the TC kernels only
// engage at C==64, so every other C runs the scalar kernels in either mode.
// ---------------------------------------------------------------------------
void runChunkSweep(compute::cuda::GpuOps& ops,
                   core::cuda::CudaComputeContext& ctx, bool tcMode, int iters) {
    const auto Cs    = envList("MIMIRMIND_GDNBENCH_C", {32, 64, 128});
    const auto Ts    = envList("MIMIRMIND_GDNBENCH_CSWEEP_T", {2048});
    const auto nSeqs = envList("MIMIRMIND_GDNBENCH_CSWEEP_NSEQ", {1, 4});
    std::mt19937 g(4321);
    Timer tm(ops, ctx, iters);
    std::printf("\n[gdnbench] === 2. chunk-size sweep (K0+K1+K2; mode %s) ===\n",
                tcMode ? "TC" : "SCALAR");
    std::printf("[gdnbench-csv2] mode,T,nSeq,C,kernels,k0,k1,k2,chunk_sum,ar,"
                "out_rel,state_rel\n");
    for (std::size_t T : Ts) {
        for (std::size_t nSeq : nSeqs) {
            for (std::size_t C : Cs) {
                if (C > 64) {
                    std::printf("[gdnbench] T=%4zu nSeq=%zu C=%3zu | SKIPPED: "
                                "scalar kernels are compiled for C<=64 and the TC "
                                "kernels for C==64 only (not implemented)\n",
                                T, nSeq, C);
                    continue;
                }
                Workspace w(ops, nSeq, T, C, g);
                w.resetState();
                w.pack();
                w.convSplitFused();
                w.gate();
                w.k0(C);
                w.k1(C);
                w.k2fwd(C);
                w.ar();
                ops.flush();
                const std::size_t nOut = nSeq * T * kHv * kS;
                const std::size_t nSt  = nSeq * kHv * kS * kS;
                const Err eOut = compare(w.download(w.out, nOut), w.download(w.outAr, nOut));
                const Err eSt  = compare(w.download(w.state, nSt), w.download(w.stateAr, nSt));
                const Timing t0 = tm.run([&] { w.k0(C); });
                const Timing t1 = tm.run([&] { w.k1(C); });
                const Timing t2 = tm.run([&] { w.k2fwd(C); });
                const Timing ta = tm.run([&] { w.ar(); });
                const bool tcKernels = tcMode && C == 64;
                const double sum = t0.gpuMs + t1.gpuMs + t2.gpuMs;
                std::printf("[gdnbench] T=%4zu nSeq=%zu C=%3zu (%s) | k0 %6.3f "
                            "k1 %7.3f k2 %7.3f = %7.3f ms vs AR %8.3f (%.2fx) | "
                            "out rel %.2e state rel %.2e\n",
                            T, nSeq, C, tcKernels ? "tc" : "scalar", t0.gpuMs,
                            t1.gpuMs, t2.gpuMs, sum, ta.gpuMs, ta.gpuMs / sum,
                            eOut.rel(), eSt.rel());
                std::printf("[gdnbench-csv2] %s,%zu,%zu,%zu,%s,%.4f,%.4f,%.4f,"
                            "%.4f,%.4f,%.3e,%.3e\n",
                            tcMode ? "tc" : "scalar", T, nSeq, C,
                            tcKernels ? "tc" : "scalar", t0.gpuMs, t1.gpuMs,
                            t2.gpuMs, sum, ta.gpuMs, eOut.rel(), eSt.rel());
                std::fflush(stdout);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Section 3 (opt-in MIMIRMIND_GDNBENCH_DECODE=1) — 5.18.10.5 Inc-1 bf16-state
// v3 AR decode kernel vs f32 v3 at T=1.
// ---------------------------------------------------------------------------
void runDecodeBf16(compute::cuda::GpuOps& ops,
                   core::cuda::CudaComputeContext& ctx) {
    std::printf("\n[gdnbench] === 3. Inc-1 bf16-state v3 AR (decode, T=1) vs f32 "
                "(run with MIMIRMIND_GDN_V3=1 for the v3 f32 baseline) ===\n");
    constexpr std::size_t H = kHv, S = kS, Td = 1;
    Timer tm(ops, ctx, 50);
    for (std::size_t nS : {std::size_t{1}, std::size_t{2}, std::size_t{4},
                           std::size_t{8}, std::size_t{16}, std::size_t{32},
                           std::size_t{64}}) {
        compute::ComputeBuffer q    = ops.allocate(nS * Td * H * S * sizeof(float));
        compute::ComputeBuffer k    = ops.allocate(nS * Td * H * S * sizeof(float));
        compute::ComputeBuffer v    = ops.allocate(nS * Td * H * S * sizeof(float));
        compute::ComputeBuffer gLog = ops.allocate(nS * Td * H * sizeof(float));
        compute::ComputeBuffer beta = ops.allocate(nS * Td * H * sizeof(float));
        compute::ComputeBuffer stF  = ops.allocate(nS * H * S * S * sizeof(float));
        compute::ComputeBuffer stBf = ops.allocate(nS * H * S * S * 2);
        compute::ComputeBuffer outF = ops.allocate(nS * Td * H * S * sizeof(float));
        compute::ComputeBuffer outB = ops.allocate(nS * Td * H * S * sizeof(float));
        ops.castF32ToBf16Async(stF.as<float>(), stBf.get(), nS * H * S * S);
        compute::GdnBatchedShape shape;
        shape.nSeq = nS; shape.T = Td; shape.H = H; shape.S = S;
        const double msF = tm.run([&] {
            ops.gatedDeltaNetRecurrentBatchedAsync(
                q.as<float>(), k.as<float>(), v.as<float>(), gLog.as<float>(),
                beta.as<float>(), stF.as<float>(), outF.as<float>(), shape);
        }).gpuMs;
        const double msB = tm.run([&] {
            ops.gatedDeltaNetRecurrentBatchedV3Bf16Async(
                q.as<float>(), k.as<float>(), v.as<float>(), gLog.as<float>(),
                beta.as<float>(), stBf.get(), outB.as<float>(), shape);
        }).gpuMs;
        const double stElems = static_cast<double>(nS * H * S * S);
        std::printf("[gdnbench]   nSeq=%2zu | f32 %7.4f ms (%5.1f GB/s) | bf16 "
                    "%7.4f ms (%5.1f GB/s) | speedup %4.2fx\n",
                    nS, msF, stElems * 8 / (msF * 1e-3) / 1e9, msB,
                    stElems * 4 / (msB * 1e-3) / 1e9, msF / msB);
        std::fflush(stdout);
    }
}

} // namespace

int runGdnBench(const CliArgs& args, const ::mimirmind::core::config::Config& cfg) {
    (void)args;
    core::cuda::CudaComputeContext ctx;   // auto-select device (GB10)
    compute::cuda::GpuOps ops(ctx,
                              cfg.features.flashPrefill,
                              cfg.features.flashPrefillGqaQ8,
                              cfg.features.flashPrefillGqaQ8Bq,
                              cfg.features.flashPrefillKTileQ8,
                              cfg.features.q8_0Reorder);

    const bool tcMode = envOn("MIMIRMIND_GDN_CHUNK_TC");
    const int  iters  = envInt("MIMIRMIND_GDNBENCH_ITERS", 10);
    const int  sms    = smCount();
    std::printf("\n[gdnbench] GatedDeltaNet serving-prefill microbench (no model "
                "load; synthetic inputs at the qwen3.6 GDN shape hK=%zu hV=%zu "
                "S=%zu convDim=%zu dConv=%zu) | %d SMs | K1/K2 mode: %s\n",
                kHk, kHv, kS, kConvDim, kDConv, sms,
                tcMode ? "tensor-core" : "scalar");
    std::printf("[gdnbench] note: MIMIRMIND_GDN_PREFILL_R2/V3 only switch the "
                "single-session AR prefill kernel; neither touches this path.\n");

    if (!envOn("MIMIRMIND_GDNBENCH_SKIP_PIPELINE")) {
        runPipelineSweep(ops, ctx, tcMode, iters, sms);
    }
    if (!envOn("MIMIRMIND_GDNBENCH_SKIP_CSWEEP")) {
        runChunkSweep(ops, ctx, tcMode, iters);
    }
    if (envOn("MIMIRMIND_GDNBENCH_DECODE")) {
        runDecodeBf16(ops, ctx);
    }
    std::printf("[gdnbench] done\n");
    return 0;
}

} // namespace mimirmind::cli
