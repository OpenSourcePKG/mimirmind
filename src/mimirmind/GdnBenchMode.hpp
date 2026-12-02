// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

namespace mimirmind::core::config { struct Config; }
namespace mimirmind::cli { struct CliArgs; }

namespace mimirmind::cli {

/**
 * `mimirmind gdnbench` — disposable GatedDeltaNet serving-prefill
 * microbenchmark. Boots ONLY a CUDA compute context + GpuOps (no model
 * weights, no serving) and replays the ragged serving-prefill GDN stage
 * sequence of Qwen3_5MoeBackend at the prod qwen3.6 shape (hK=16, hV=32,
 * S=128, dConv=4) on synthetic inputs:
 *
 *  1. per-stage CUDA-event timings (conv pack, fused conv+split vs
 *     conv.k + split, conv save, gate, K0 cumgate, K1 KKT inverse, K2 chunk
 *     forward, AR recurrence, whole pipeline + host enqueue/wall time) over a
 *     T x nSeq sweep, with numerics: chunked out/final state vs the GPU AR
 *     recurrence, GPU AR vs the CPU reference, fused vs unfused conv q/k/v;
 *  2. a chunk-size sweep of K0/K1/K2 (C > 64 is reported as unsupported);
 *  3. opt-in (MIMIRMIND_GDNBENCH_DECODE=1) the bf16-state decode AR check.
 *
 * K1/K2 run the tensor-core kernels when MIMIRMIND_GDN_CHUNK_TC=1 (process-
 * wide latch), otherwise the scalar kernels — run the binary once per mode.
 * Sweep knobs: MIMIRMIND_GDNBENCH_{T,NSEQ,C,CSWEEP_T,CSWEEP_NSEQ} (comma
 * lists), MIMIRMIND_GDNBENCH_ITERS, MIMIRMIND_GDNBENCH_SKIP_{PIPELINE,CSWEEP}.
 * Not a production path; safe standalone.
 */
[[nodiscard]] int runGdnBench(const CliArgs& args,
                              const ::mimirmind::core::config::Config& cfg);

} // namespace mimirmind::cli
