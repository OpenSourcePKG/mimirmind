# Perf-Regression Ledger

Post-deploy performance entries. Newest first. Box = Spark GB10 (xd-ki-pkg1),
model qwen3.6-35B-A3B-NVFP4 unless noted.

## 2026-12-07 — 8.34.11/12 Net view + Hugin daemon DEPLOYED on GB10 prod (bin 1f780545, 22:31)

Rollback: `build-cudnn/mimirmind.prodbak_83412` (f96053d8) / `.prodbak_83411` (e6657b43), `admin.prodbak_83411`,
`config.serve.json.prodbak_83411`, `docker stop mimirmind-hugin`. Server/admin code only, serving paths untouched:
`/v1/models` byte-identical, needle/followup/tool ok (also while a trace ran), admin live test 34/34, illegal 0.
Hugin daemon idle 119 MiB; attached ~4 GiB MemAvailable, given back after the idle release.

## 2026-12-07 — 8.34.10 models tab DEPLOYED on GB10 prod (bin e6657b43, 21:31)

Rollback: `build-cudnn/mimirmind.prodbak_83410` (1afbde2d) + `build-cudnn/admin.prodbak_83410`.
Server code only (new `/v1/admin/models`, `/v1/models` refactor). `/v1/models` byte-identical
before/after, needle/followup/tool ok, health 200, admin live test 34/34, illegal 0.

## 2026-12-07 — 8.34 admin API + admin UI DEPLOYED on GB10 prod (bin 1afbde2d, 21:06)

Binary 1afbde2d (perf-src + 8.34.2-8.34.8, commits 96bad91..HEAD), profile unchanged.
Admin UI dist in `build-cudnn/admin`. Rollback: `build-cudnn/mimirmind.prodbak_8349`
(0ef88d23) and remove `build-cudnn/admin`; perf-src originals in
`backup-8349/perfsrc_orig_modified.tgz`.

- No compute change: server/admin code only (key store, per-key usage, sessions,
  system time series sampler every 5 s, login cookie, static UI).
- kolibri1 smoke: needle/followup ok, tool ok, health 200, illegal 0, embed side-model
  bit-identical to the 5.21.31 deploy.
- Pegenaut 108/122 checks, 0 regressions vs the 5.21.31 deploy.
- Greedy vs 5.21.31 deploy 6/12 (restart noise on kolibri1, earlier deploys 5-8/12).
- Admin live test 33/33: login cookie (HttpOnly/SameSite/Secure), CSRF 403, cookie
  rejected on inference, key create/usage, revoke + abort of a running stream and a
  blocking request, revoke without abort, sessions with live progress, time series
  with NVML util/power/clock/temp on GB10 (NVML gives no memory values there).

## 2026-12-06 — 5.21.31 condense live requests DEPLOYED on GB10 prod (bin 0ef88d23, 19:26)

Binary 0ef88d23 (a9cf542), profile unchanged (96f8c352). Rollback:
`build-cudnn/mimirmind.prodbak_52131` (ac0046a7) + `ptx.prodbak_52131`.

- Prod primary kolibri1 runs the L0 slab: condense is shared-pool only, no effect there.
- kolibri1 smoke: needle/followup ok, tool ok, TTFT 4k 6.01 s (5.21.30 deploy: 6.01 s),
  health 200, illegal 0, embed side-model ok.
- Pegenaut 108/122 checks, 0 regressions vs the 5.21.30 deploy.
- Greedy vs 5.21.30 deploy 8/12 (restart noise on kolibri1, earlier deploys 5-8/12).

## 2026-12-06 — 5.21.31 condense live requests after retires (qwen3.6, 64 slots)

Commit a9cf542, bin 0ef88d23. A retire leaves a hole below the live requests and the
decode step kept running that row until a new request filled it. The batcher now moves the
highest decoding request into the lowest hole (vLLM InputBatch.condense): block row, ckpt
ring and sampling state change owner, only the recurrent SSM+conv rows are copied.

Long streams (400 tok) decoding after staggered short ones (48 tok) retire, tail tok/s
per stream (A / off / A2):

| scenario | condense on | condense off | condense on (A2) |
|---|---|---|---|
| 6 short + 1 long | 45.4 | 20.1 | 44.5 |
| 12 short + 2 long | 26.0 | 15.6 | 25.6 |
| 20 short + 2 long | 25.9 | 13.2 | 25.6 |
| 30 short + 4 long | 24.0 | 10.5 | 23.7 |

- pdec 1 / 4 / 16 unchanged (45.3-46.4 / 89-90 / 222-227 agg).
- Goldset 30/30, identical across all three runs; greedy N64 == F64 == N64b 12/12.
- Warm hits 3 = 3, needle/follow-up ok, illegal 0.
- First window (short requests of 1-2 tokens) retired before the long ones were admitted,
  so it mostly measured no holes; only 30+4 showed +17 %. Keep short requests running.

## 2026-12-06 — 5.21.30 compact slot placement DEPLOYED on GB10 prod (bin ac0046a7, 16:15)

Binary ac0046a7 (956480d), profile unchanged (96f8c352). Rollback:
`build-cudnn/mimirmind.prodbak_52130` (ba9b813f) + `ptx.prodbak_52130`.

- Prod primary kolibri1 runs the L0 slab: compaction is shared-pool only, no effect there.
- kolibri1 smoke: needle/followup ok, tool ok, TTFT 4k 6.01 s (5.21.29 deploy: 6.02 s),
  health 200, illegal 0, embed side-model ok.
- Pegenaut 106/120 checks: the two "regressions" `chatDE_name.lang/.clean` were not judged
  (answer is a correct short German reply with an emoji), no real regression.
- Greedy vs 5.21.29 deploy 6/12 (restart noise on kolibri1, earlier deploys 5-8/12).

## 2026-12-06 — 5.21.30 compact slot placement (qwen3.6, 64 slots)

Commit 956480d, bin ac0046a7. Root cause of the slow few-stream decode: warm-resident
slots held the low slot indices, new requests landed behind them, and every decode step
ran the idle hole rows (dummy tokens through the MoE experts too). Same at 16 slots.

| run | 1 stream fresh / filled | 4 streams agg fresh / filled | greedy run-to-run |
|---|---|---|---|
| warm slots off (reference) | 44.6 / 45.7 | 86.8 / 87.9 | – |
| compaction off (old) | 15.4 / 18.7 | 65.5 / 51.6 | 3/12 |
| compaction on (A) | 45.9 / 45.9 | 89.0 / 89.3 | 12/12 |
| compaction on (A2) | 45.2 / 45.3 | 88.7 / 88.6 | 12/12 |

- Warm-slot hits unchanged (3 = 3); needle/follow-up (6144 cached) ok; goldset 30/30.
- Greedy now identical across runs and servers (C64 == C64b 12/12): the hole rows were
  what made greedy history-dependent.

## 2026-12-06 — 5.21.29 shared KV pool DEPLOYED on GB10 prod (bin ba9b813f, profile flag, 13:37)

Binary ba9b813f (f577341..b1bdb68) + GB10 profile `MIMIRMIND_KV_POOL_SHARED` apply:true.
Rollback: `build-cudnn/mimirmind.prodbak_52129` (9915adbf) + `ptx.prodbak_52129`,
`configs/hw/007898c7ed2e02b2/probe-result.json.prodbak_52129` (or apply:false).

- Prod primary kolibri1 runs the L0 slab: unaffected by the flag (no paged pool built).
- kolibri1 smoke: needle/followup ok, tool ok, TTFT 4k 6.02 s (5.21.27 deploy: 6.02 s),
  health 200 (kolibri1/rerank/embed/laya), illegal=0.
- Pegenaut check 108/122 = 5.21.27 deploy, 0 regressions.
- Greedy vs 5.21.27 deploy 5/12; kolibri1 greedy varies across restarts on the same
  binary too (A vs A2 8/12, same server 6/12, 5227 vs 5227b 7/12) -> noise.
- qwen3.6 with the profile, no explicit env, 64 slots: pool 29.3 GiB (42 contexts),
  TTFT 1.20/2.19/4.69 s at 4k/8k/16k, pdec 64 423 tok/s, goldset 30/30.

## 2026-12-05 — 5.21.29.5/.8 64-slot shared-pool endurance (qwen3.6, NOT deployed)

8 rounds of mixed load (pdec 64, conc 16x4k / 8x16k / 32x2k, mixed, needle) per run.

| run | pool | ckpt rings | MemAvailable min | pdec 64 | goldset |
|---|---|---|---|---|---|
| before .8 (fixed 24 GiB reserve) | 37.5 GiB / 53 ctx | 8/slot (up to ~32 GiB) | 0.67 GB | 395-436 | 30/30 |
| after .8 (f5691a7, reserve from caps) | 30.4 GiB / 43 ctx | 2/slot (8 GiB budget) | 8.42 GB | 404-437 | 30/30 |

- Perf unchanged; warm mixed TTFT 0.8 s; 0 waits / exhausted / illegal.
- After .8 MemAvailable still drifts ~0.35 GB/round while the cross-slot store fills toward its 16 GiB cap (reserved in the pool sizing).
- 4-8 "request queue full" per run at round boundaries = bench artifact (maxInflight 64).

## 2026-12-05 — 5.21.29.2/.3 shared paged KV block pool (qwen3.6, NOT deployed, default static)

Commits f577341 (block tables) + 584f8b2 (sizing, admission, release). Opt-in
`MIMIRMIND_KV_POOL=shared`; prod (kolibri1, slab) unaffected. Device-only alloc on.

| run | slots | pool | TTFT 16k | conc 4x4k | pdec 4 | pdec 64 | avail after load |
|---|---|---|---|---|---|---|---|
| S16 static | 16 | 11.3 GiB | 4.92 s | 3504 tok/s | 58.1 | – | 41.8 GB |
| H16 shared | 16 | 11.3 GiB | 4.77 s | 3618 tok/s | 58.3 | – | 41.8 GB |
| H64 shared | 64 | 37.5 GiB (53 ctx) | 4.90 s | 3316 tok/s | 31.7 | 431 | 8.9 GB |
| W64 shared 6000 blk | 64 | 2.1 GiB | – | 3503 tok/s | 61.7 | 438 | 44.8 GB |

- Greedy S16 == H16 12/12 (and 5.21.29.2: static / shared / 12000-block / control all 12/12).
- Goldset 30/30 in every run; 0 illegal / 0 exhausted.
- Small pool: warm slots evicted (48-70), 8 x 16k concurrent queued (waits=1), all finished.
- 64-slot decode slower (pdec 4: 32-62 vs 58, noisy) = separate 5.21.30, not the pool.
- Static 64 slots (5.21.28) left 4.7 GB available; shared leaves 8.9 GB at the 24 GiB reserve.

## 2026-12-04 — 5.21.27 L4 DEPLOYED on GB10 prod (bin 9915adbf, 21:34) + B1 decode-gate fix

- **Review blocker B1 (fixed, 72a020b):** the split threshold only looked at `nRow`, so a pure
  decode step with 64+ sequences (`MIMIRMIND_SERVING_MAXBATCH=64`) would also have taken the four
  GEMMs. The split is now gated on ragged forwards (prefill, mixed step); pure decode keeps the fuse
  at any batch width. No change for <= 63 slots, so the A/B below stays valid.
- **Smoke of the fixed binary (qwen3.6, 16 slots):** TTFT 4k 1.205 s, 16k 5.066 s; decode 16 streams
  219 tok/s aggregate; needle / follow-up OK; goldset 30/30 (2 texts differ from the 27b run,
  both correct); greedy 4/12 vs the earlier run = the within-server floor (greedy vs greedy2 on
  one server 3-4/12); 0 illegal.
- **Deploy (kolibri1 prod set, binary + ptx only, no profile change):** backups
  `build-cudnn/mimirmind.prodbak_52127` (8d0d3e8c) + `ptx.prodbak_52127`. kolibri1 does not take the
  GDN path: needle / follow-up / tool OK, TTFT 4k 6.016 s (was 6.017 at the 5.21.26 deploy),
  embed fingerprint unchanged, health 200, 0 illegal. Pegenaut check pre (old binary) 108/122 ->
  post 108/122, 0 regressions.
- **Rollback:** fast `MIMIRMIND_GDN_PROJ_SPLIT_MINROWS=0` in the env file + recreate the container
  (env is baked at create; `docker start` does not re-read it); full: copy `*.prodbak_52127` back
  through the builder container (build-cudnn is root-owned).
- **Not from L4:** qwen3.6 with `prod_qwen.env` as is (64 slots) exhausted the box (123.8 / 124.5 GB
  used, conc 4x4k ~500 tok/s, 16k-under-decode TTFT 442 s) in the OLD path run A just as in B ->
  tracked separately as roadmap 5.21.28 (device-only alloc at 64 slots), all qwen windows use 16.

## 2026-12-04 — 5.21.27 L4 prefill-only GDN projections without row split (L3 rejected) — alternating A/B

**Threshold (tools/densebench `gdnpaths`, qkvz part, 30 layers, device memory):** fused + `gdn_row_split2`
(V0) vs 4 GEMMs into the consumer buffers (V1), ms per chunk: M=8 2.25 / 1.97, M=16 2.38 / 3.50,
M=32 3.17 / 3.44, M=64 3.94 / 2.58, M=256 8.43 / 5.12, M=2048 57.50 / 36.49. V1 wins from M=64 up and
loses at 16-32 (cuBLASLt kernel choice) -> `_gdnProjSplitMinRows = 64` (`MIMIRMIND_GDN_PROJ_SPLIT_MINROWS`,
0 = always fuse). Decode batches (<= 16 rows) and the captured decode graphs keep the fuse.

**Numerics (same bench, FP64 reference, z rows given a 4x wider range):** V0 and V1 rel-RMS error
3.597e-2 for qkv and for z, max abs error identical. E4M3 is a float format, so the shared per-tensor
scale of the fused tensor costs no precision; the earlier 3/12 greedy difference was rounding noise.

**L4 engine A/B (qwen3.6, device alloc on, order A -> B -> A2 -> B2 -> C -> B3 -> C2, 5 reps each,
medians; A = `SPLIT_MINROWS=0`, B = L4):**

| | A / A2 | B / B2 / B3 | delta |
|---|---|---|---|
| TTFT 4k | 1.214 / 1.216 s | 1.182 / 1.188 / 1.145 s | -3.5 % |
| TTFT 8k | 2.269 / 2.267 s | 2.177 / 2.173 / 2.162 s | -4.3 % |
| TTFT 16k | 5.167 / 5.206 s | 4.973 / 5.017 / 5.023 s | -3.5 % |
| conc 4x4k aggregate prefill | 3407 / 3402 tok/s | 3616 / 3496 / 3562 | +4.5 % |
| 16k under 4 decoders: TTFT (2 rounds per run) | 4.99-5.44 s, mean 5.27 | 4.83-5.24 s, mean 5.08 | -3.6 % (noisy) |
| ... decode ITL inside the burst | mean 598 ms | mean 579 ms | -3 % |
| single decode 4k / 8k / 16k runs | 18.15-18.08 / 15.22-15.25 / 21.23-21.09 | 18.24-18.46 / 15.23-15.39 / 20.92-20.99 | -1..+1 % |
| parallel decode 4 streams, aggregate | 58.5 / 58.4 tok/s | 58.2 / 57.9 / 58.15 | -0.5 % (noise) |

- The first V0/V1 run's 16k -8 % was server-to-server noise; the alternating runs give -3.5 %.
- Correctness: own 30-prompt goldset with checkers (facts, math, instructions, code, 4 languages,
  tool fire / no fire, reasoning, recall from 6k and 14k contexts at 5-85 % depth) 30/30 in every run,
  A->B 0 degradations and 30/30 identical texts; greedy 12 short prompts A==B 12/12 (below the
  threshold, so the fused path); needle / follow-up OK; 0 illegal access. The long-context goldset
  items are the ones that exercise L4.
- Memory: FP8 weight caches for the separate qkv / z tensors, ~750 MB once on the first prefill;
  no per-forward allocation.

**L3 (shared X quantisation for qkv + z; beta/alpha are F32 weights on the F32-TC path and never
quantise X): REJECTED, not committed.** densebench predicted -4.2 ms per chunk (~0.7 %). Engine C / C2
vs B / B2 / B3: TTFT 4k 1.187 / 1.181 vs 1.145-1.188 s, 8k 2.179 / 2.159 vs 2.162-2.177 s,
16k 4.983 / 4.902 vs 4.973-5.023 s, conc 3637 / 3573 vs 3496-3616 tok/s — inside the run-to-run
spread, not measurable end to end. Bit-identical to L4 (greedy B==C 12/12, goldset identical 30/30).

## 2026-12-04 — L3/L4 measurement: GDN projections fused + row split vs 4 GEMMs (5.21.27) — MEASUREMENT ONLY

qwen3.6, device alloc on (5.21.26), same binary 8d0d3e8c. V0 = `GDN_PROJ_FUSE_BATCH=1` (2 wide FP8 GEMMs +
`gdn_row_split2`, today's default), V1 = `GDN_PROJ_FUSE_BATCH=0` (4 FP8 GEMMs writing straight into the
consumer buffers, 4 X-quants instead of 2).

| | V0 | V1 | delta |
|---|---|---|---|
| TTFT 4k | 1.221 s | 1.157 s | -5 % |
| TTFT 16k | 5.173 s | 4.743 s | -8 % (see caveat) |
| conc 4x4k / 2x16k aggregate prefill | 3427 / 3275 tok/s | 3580 / 3241 | +4.5 % / -1 % |
| 16k under 4 decoders, TTFT | 5.49 / 5.40 s | 5.16 / 4.97 s | -6..-8 % |
| single-stream decode | 18.2 / 14.7 tok/s | 17.0 / 13.9 | -5..-6 % |
| profiled per prefill forward (graph builds excluded) | 661.0 ms | 639.6 ms | -3.3 % |

- Profile per forward: gdn.rsplit 27.7 -> 0 ms, gdn.gemm 44.0 -> 66.4 ms (+2 quants and narrower GEMMs),
  everything else within +-2 ms.
- Caveat: single 16k TTFT varies up to 6 % between two identically configured fresh servers (5.21.26:
  A 6.31 s vs A2 5.93 s), and the profiled runs show only 5.13 -> 5.08 s. The robust prefill gain is
  ~3-5 %; the 16k -8 % needs an alternating A/B to confirm.
- Decode loses 5-6 % without the fusion (it was built for decode), so L4 belongs on the prefill path only.
- Greedy V0 vs V1 3/12 (not bit-identical: the fused tensor shares one per-tensor E4M3 scale); needle
  and follow-up OK, 0 illegal access.
- L3 estimate on top of V1 (densebench, device): one X-quant instead of 4 per GDN layer saves
  3 x 0.114 ms x 30 = ~10 ms per forward (~1.5 %); in attention (q/k/v) ~2.3 ms (~0.3 %).
  BF16 GEMM output: ~12 ms per forward (~1.8 %), but every consumer would have to read BF16.
- Unrelated finding: the profiler's coarse `attn` bucket includes the one-time cuDNN graph build
  (one forward with attn = 3.9 s); exclude such forwards when comparing profiles.

## 2026-12-04 — 5.21.26 device-only alloc DEPLOYED to GB10 prod (bin 8d0d3e8c, profile flag)

kolibri1 prod model set (kolibri1 + rerank + embed + laya), same binary, A / A2 = prod profile,
B = profile with `MIMIRMIND_DEVICE_ALLOC` apply:true (the deploy path, not the env override):

| kolibri1 | A / A2 | B | delta |
|---|---|---|---|
| TTFT 4k / 8k / 16k | 6.39-6.39 / 12.63-12.65 / 26.10-26.08 s | 6.02 / 11.92 / 24.67 s | -6 % each |
| conc 4x4k / 8x4k / 2x16k aggregate prefill | 603-603 / 604-603 / 581-581 tok/s | 639 / 640 / 614 | +6 % |
| 16k under 4 decoders: TTFT / decode ITL in burst | 27.5-27.1 s / 934-925 ms | 25.7 s / 885 ms | -6 % / -5 % |

- Pegenaut prompt check 106/120 in A, B and A2; `--cmp` A->B 0 regressions, A->A2 0 regressions.
- Needle / follow-up / tool call OK in all runs; 0 illegal access, 0 segfault.
- embed + rerank outputs identical in A, B, A2.
- kolibri1 greedy is not reproducible even across two identical servers (A==A2 8/12, within one
  server 6/12); A==B 6/12 is inside that noise.
- Smaller gain than qwen3.6 (-15 %): kolibri1 prefill (~600 tok/s) is dominated by other stages.

Deploy 18:15: `build-cudnn/mimirmind` 4ca94ed6 -> 8d0d3e8c (perf-src = HEAD 03daac0, adds 5.21.23 +
inactive profiler sections + 5.21.26), ptx replaced (161 -> 159 files, the two missing were unused by
the running set), `configs/hw/007898c7ed2e02b2/probe-result.json` with the flag. Log shows
`profile applied: device-only scratch/KV alloc -> on`. Post-deploy: needle/follow-up/tool OK, TTFT 4k
6.39 -> 6.02 s, health 200. Rollback: `build-cudnn/mimirmind.prodbak_52126`, `ptx.prodbak_52126`,
`probe-result.json.prodbak_52126` (or set the flag to apply:false).

## 2026-12-04 — Device-only scratch / KV allocation on GB10 (5.21.26) — A/B, qwen3.6

**Change:** `core::gpu::ScopedDeviceOnlyAlloc` marks kernel-only allocations (paged-KV pool, the large
`BlockBuffers` activation fields, backend / `MoeGroupedTcRunner` grow scratch). With
`MIMIRMIND_DEVICE_ALLOC=1` or the per-HW profile flag, `GpuOps::allocate` serves them from `cudaMalloc`
(zeroed once) instead of `cudaMallocManaged`. Everything the host touches stays managed. A blanket switch
of all non-weight buffers segfaulted: the host writes embeddings (`embeddingLookup` -> xBuf) and reads
router logits (`moeTopKRoute` -> upOut) and logits through those pointers.

Same binary, prod qwen3.6 env, fresh server per run, A / A2 = off, B = on:

| | A / A2 | B | delta |
|---|---|---|---|
| TTFT 4k | 1.418 / 1.438 s | 1.236 s | -13 % |
| TTFT 8k | 2.664 / 2.726 s | 2.281 s | -15 % |
| TTFT 16k | 6.311 / 5.931 s | 5.188 s | -15 % |
| conc 4x4k / 8x4k / 4x8k / 2x16k aggregate prefill | 2934-2917 / 2973-2916 / 3011-2991 / 2681-2730 tok/s | 3422 / 3460 / 3504 / 3090 | +14..+18 % |
| 16k under 4 decoders: TTFT / decode ITL in burst | 6.17-6.44 s / 737-747 ms | 5.06 s / 598 ms | -20 % / -19 % |
| single-stream decode (4k / 16k runs) | 17.7 / 20.5 tok/s | 18.0 / 21.1 | +2..3 % |

- Greedy 12 prompts: A==B 12/12 and A==A2 12/12 (bit-identical). Needle, follow-up OK; 0 illegal access.
- Profile per prefill forward -23 %: attn.kvwrite 30.5 -> 0.5 ms, gdn.rsplit -46 %, moe.dgemm -40 %,
  attn.qkv -38 %, gdn.gemm -26 %. Gap to vLLM at 16k: 2.38x -> ~2.0x.

## 2026-12-04 — Dense prefill projections + managed-memory tax (5.21.25) — MEASUREMENT ONLY

**Tools:** `tools/densebench` (engine rmsnorm / X-quant / row-split kernels #included, cuBLASLt
per-tensor FP8 as `GpuMatmul::cublasFp8Matmul`), `tools/kvwritebench` (engine
`kv_write_tokens_batched_fp16`), new profiler sub-sections `gdn.gemm/rsplit/outgemm/post`,
`attn.qkv/qknorm/rope/kvwrite`. M = 2048 rows (one prefill chunk), clk 2405 MHz, prod stopped.

| per 2048-row chunk, 40 layers | device (cudaMalloc) | managed (as GpuOps::allocate on GB10) | managed + advise/prefetch |
|---|---|---|---|
| X quant (amax + cast, F32 -> E4M3) | 23.7 ms | 40.4 ms | 39.1 ms |
| FP8 GEMM, F32 out (cuBLASLt default algo) | 42.7 ms | 55.8 ms | 55.8 ms |
| FP8 GEMM, BF16 out (best algo) | 30.7 ms | 38.4 ms | 37.0 ms |
| gdn row split (fused qkvz/ba -> consumers) | 26.9 ms | 37.4 ms | 36.5 ms |
| rmsnorm F32 [2048, 2048], one call | 0.144 ms | 0.214 ms | 0.218 ms |

- FP8 GEMM core reaches 115-160 TFLOP/s on device memory (vLLM's CUTLASS FP8 linears: ~36.7 ms
  per chunk) — the GEMM kernel is not the gap. cuBLASLt's default algo is already the best.
- The engine section times match the **managed** column (gdn.gemm 47.2 vs 47.8 predicted, gdn.rsplit
  37.4 vs 37.3, gdn.outgemm 21.8 vs 23.6, attn.qkv 15.9 vs 16.6 ms per chunk).
- `attn.kvwrite` ~28 ms per chunk (2.8 ms per layer) in the engine = **first-touch faults** on the
  11 GiB managed paged-KV pool: fresh pages 1.77 ms vs 0.028 ms touched vs 0.008 ms device per
  2048-row write. Each new request writes never-touched blocks until the pool has wrapped once, so a
  freshly started server (all benches above) pays it; steady-state prod pays less.
- vLLM allocates through the PyTorch caching allocator (cudaMalloc).

## 2026-12-04 — Like-for-like prefill vs vLLM, 4k/8k/16k (5.21.24) — MEASUREMENT ONLY

**Setup:** same box, same NVFP4 checkpoint, clk 2392-2411 MHz, one client
(`bench5224/pfx_bench.py`: streaming, usage token counts, deterministic varied prompts, nonce at
position 0, temp 0, thinking off). Token counts identical on both engines (3993 / 7907 / 16033).
- **mimirmind** perf-src = HEAD 3d7e7ab + profiler-only sub-sections (no-op without
  `MIMIRMIND_DECODE_PROFILE`), `prod_qwen.env` + GB10 profile + qwen3.6 overlay (prefillChunk 2048,
  prefillMaxRows 8192, cuDNN paged prefill, mixedStep, interleaveFold), maxBatch 16, kv fp16.
- **vLLM** 0.22.1 (nvcr 26.06), `--max-model-len 32768 --max-num-seqs 16 --no-enable-prefix-caching`,
  defaults otherwise: chunk 2048, MoE = MARLIN W4A16 (vLLM sees no native FP4 on sm121), attention
  FlashAttention 2, GDN = Triton/FLA, dense linears = ModelOpt FP8 via CUTLASS sm120 blockwise.

| test | mimirmind | vLLM | ratio |
|---|---|---|---|
| TTFT 4k (n=5, median, sd) | 1.480 s (0.019) | 0.619 s (0.018) | 2.39x |
| TTFT 8k (n=5) | 2.755 s (0.27) | 1.224 s (0.013) | 2.25x |
| TTFT 16k (n=4 clean*) | 6.208 s (0.06) | 2.608 s (0.013) | 2.38x |
| conc4 x 4k, aggregate prefill tok/s (n=3) | 2975 | 6735 | 2.26x |
| conc8 x 4k | 2920 | 6740 | 2.31x |
| conc4 x 8k | 2969 | 6540 | 2.20x |
| conc2 x 16k | 2755 | 6126 | 2.22x |
| 16k prefill while 4 streams decode, TTFT | 6.23 / 6.53 s | 2.74 / 2.79 s | 2.3x |
| decode ITL during that prefill, p50 | 739 / 759 ms | 312 / 313 ms | 2.4x |
| single-stream decode tok/s (4k ctx) | 17.6 | 74.8 | 4.3x |
| mean GPU util (nvidia-smi, whole suite) | 91.9 % | 95.1 % | |

\* 16k rep 0 shared the warm-up prompt and was served from the mimirmind prefix cache
(14336 cached, 0.89 s); excluded. vLLM had APC off.

**Profiler overhead** (`DECODE_PROFILE=1 PROFILE_EVERY=1`, syncs at every section): TTFT +1.6 % (4k),
+2.5 % (16k).

**16k prefill, GPU time by stage (s)** — mimirmind from section profile (cold request), vLLM from a
torch-profiler kernel trace (2.57 s busy of 2.58 s span):

| stage | mimirmind | vLLM | gap |
|---|---|---|---|
| dense projections + norms (GDN in/out, attn qkv/o) | ~1.75 | ~0.55 | ~1.2 |
| MoE routed GEMMs (gate/up + down) | 1.05 | 0.86 (Marlin) | 0.2 |
| MoE glue (router, prep, silu, scatter) | 0.83 | ~0.18 | 0.65 |
| MoE shared expert | 0.52 | ~0.06 | 0.45 |
| GDN core (conv, split/L2norm, k1, k2) | ~1.0 | 0.51 (FLA) | 0.5 |
| attention SDPA (cuDNN vs FA2) | 0.57 | 0.29 | 0.28 |
| attention KV gather + bf16 casts | 0.10 | — | 0.1 |
| **total** | **~5.85** | **2.57** | **~3.3** |

The ratio is flat from 4k to 16k and across concurrency, so the gap is per-token cost in linear
stages, not attention or scheduling. KV gather (0.6 %) and the 10 per-forward syncs in the cuDNN
paged path are not levers. Details:
Synaipse `research/2026-12-04-prefill-gap-vs-vllm-5-21-24`.

## 2026-12-04 — Batched cold prefill leaves a warm-slot checkpoint (5.21.23) — MEASURED, not deployed

**Model:** qwen3.6 (`config.serve.qwen.bak.json` + `prod_qwen.env`, MAXBATCH 16), no running decoders.
Old = prod bin 4ca94ed6, new = perf-src with the fix. Windows 14-16 (`backup-gdnaudit/gdn_window1{4,5,6}.sh`).

| GB10 | old | split every C | split deepest C | split L-64 (shipped) |
|---|---|---|---|---|
| follow-up after 3.6k | 1.25-1.52 s (0 cached) | 0.62 s | 0.60 s | 0.16-0.19 s (3580 cached) |
| follow-up after 7.3k | 2.39-2.81 s (0 cached) | 0.52 s | 0.50 s | 0.17-0.19 s (7213 cached) |
| cold 7.3k batched forward | 2.30-2.33 s | 2.72 s (+18%) | 2.60 s (+12%) | – |
| cold 2.9k batched forward | 0.92 s | – | – | 1.01 s (+9%) |
| conc16 x 2k wall | 12.2-13.5 s | 13.9-14.9 s | 14.4-14.7 s | 13.5 s |
| conc4 x 6k wall | 9.3 s | 11.0 s | 10.5 s | 9.9 s |

Follow-ups after >8192-token prompts were already warm (single-slot path). Forced tool call
(tool_rep.py) on qwen3.6 is unreliable in old AND new (2-5/10 old, 0-4/10 new; JSON lands in
reasoning) — pre-existing, prod is kolibri1. Deploy only matters once qwen3.6 serves again.

## 2026-12-04 — kolibri1 ragged slab fold (5.34.36) — DEPLOYED

**Model:** kolibri1 (`config.serve.json` + `prod_kolibri_cap16.env`, MAXBATCH 16), perf-src build
with febba16 (A/B by env `MIMIRMIND_SLAB_RAGGED`). Prod bin c64acef4 unchanged, restored after
window 13 (`backup-gdnaudit/gdn_window13.sh`, logs `trace13_K_{base,ragged}.log`).

| load (GB10) | base | ragged fold |
|---|---|---|
| 4 dec + 1x16k: decode gap max | 33.3 / 34.6 s | 1.09 / 1.10 s |
| 4 dec + 1x16k: prompt TTFT | 33.4 / 34.6 s | 36.0 / 35.9 s (+4..8%) |
| 4 dec + 2x4x8k: wall / gap max | 126.2 / 66.3 s | 133.2 / 1.12 s |
| 8 dec + 3x4x2k: wall / gap max | 45.3 / 16.2 s | 50.3 / 1.28 s |
| conc16 x 2k (no decoders) wall | 59.9 s | 59.4 s |
| conc1 x 16k TTFT | 30.5 s | 30.4 s |

Gap p50 during a prefill is ~1.0 s (one fold step = 512-token chunk + decode rows); before, decoders
emitted nothing until the prompt finished. Needle/follow-up/forced tool call correct in both.
Default ON in code for backends with runBlockRagged; deploy needs a prod rebuild + go.

**DEPLOYED 2026-12-04 01:39** (user go): prod bin 4ca94ed6 (perf-src, febba16 + 5.21.15-22),
`ssm_conv1d_batched.ptx` swapped; config 92903cd9 unchanged. Rollback:
`build-cudnn/mimirmind.prodbak_53436` (c64acef4) + `build-cudnn/ptx.prodbak_53436`.
Deploy log `backup-53436/deploy.log`: probe 10/10 identical, decode conc1 34.1 -> 33.7 tok/s,
conc8 66.1 -> 67.4 tok/s, pgcheck 108/122 both (0 regressions), fold 4 dec + 16k gap max 1.03 s,
illegal=0, restarts=0. Forced tool call (tool_rep.py, 10 tries): 9/10 without decoders, 8/10 with
decoders; the misses are kolibri emitting a malformed tool format (`<name>…</name>` + think) and
occur without the fold too.

## 2026-12-04 — Fold + separate cuDNN Q/KV buckets (5.21.21 / 5.21.22) — MEASURED, not deployed

**Model:** qwen3.6 (`config.serve.qwen.bak.json` + `prod_qwen.env`, MAXBATCH 16), perf-src
build with 9918eee (fold, default ON for fold-capable Qwen) + 023c283 (Q bucket). Prod
(kolibri1, bin c64acef4) unchanged; kolibri1 runs neither path (no fold, no paged cuDNN).
Windows 11/12 (`backup-gdnaudit/gdn_window1{1,2}.sh`), prod restored after each.

**Root cause (window 11, DECODE_PROFILE per prefill forward):** the cuDNN SDPA ragged graph
used ONE bucket for Q and KV, so Q was padded to the KV power-of-two bucket. `attn.paged` per
chunk: 26 ms at pos 0, 540 ms at pos 8192 (bucket 16k), 1868 ms at pos 16384 (bucket 32k),
1957 ms for T=991 at pos 18432 — T-independent, ~7 s of a 16k TTFT.

| metric (GB10) | before | after |
|---|---|---|
| attn.paged, 2048-chunk at pos 16384 | 1868 ms | 176 ms |
| 16k-token prompt TTFT (19.4k tok) | 13.7-13.9 s | 7.6-8.1 s |
| warm follow-up at pos 18k / 28k | 2.39 s / - | 0.53 s / 0.38 s |
| 4 decoders + 16k: gap p50 / max | 0.93 / 2.6 s | 0.75-0.79 / 0.90 s |
| 4 decoders + 2x4x8k: wall / gap max | 36 / 1.2 s | 30 / 0.80 s |
| conc16 x 2k cold prefill wall | 13.4-13.9 s | 13.4 s |

Needle + warm follow-up correct; errlines=3 is pre-existing (also in off runs).

## 2026-12-02 — GDN serving-prefill audit (5.21.15) — MEASUREMENT ONLY, no deploy

**Model:** qwen3.6 (NOT prod since kolibri1 became primary; qwen config
`config.serve.qwen.bak.json` + `prod_qwen.env`, MAXBATCH 16). Prod binary `c64acef4`
unchanged, prod restored after both windows (kolibri1 healthy).
**Tool:** `mimirmind gdnbench` extended (per-stage CUDA-event timings, numerics vs AR/CPU,
T x nSeq x C sweep) + HTTP pure-prefill load with unique nonces (no prefix reuse).

**Engine A/B, completion time of max_tokens=1 requests (s):**

| run | 4.9k c1 | 9.7k c1 | 2.4k c16 mean / wall |
|---|---|---|---|
| prod-equivalent (chunk-TC, PREFILL_CHUNK 512) | 2.86 | 7.41 | 10.8 / 20.2 |
| scalar chunk (`GDN_CHUNK_TC=0`) | 5.31 | 12.33 | 21.5 / 40.3 |
| AR recurrence (`GDN_CHUNK_MIN_T=1e6`) | 3.56 | 8.64 | 13.0 / 24.4 |
| chunk-TC + `PREFILL_CHUNK=1024` | 2.18 | 5.55 | 6.9 / 13.0 |
| chunk-TC + `PREFILL_CHUNK=2048` | **1.72** | **4.38** | 7.6 / **12.9** |
| chunk-TC + `PREFILL_CHUNK=4096` | 1.98 | 4.54 | 8.2-9.1 / 12.5-13.7 |
| AR + `PREFILL_CHUNK=2048` | 2.27 | 5.51 | 9.0 / 15.5 |

- qwen3.6 has NO `MIMIRMIND_PREFILL_CHUNK` overlay -> 512 default; 2048 = -40% single-user
  TTFT, -36% conc16 wall. Biggest lever found (MoE weight reads + paged re-gathers amortise).
- TC chunk vs AR: -20% (chunk 512) / -24% (chunk 2048) TTFT. Scalar chunk = 1.5-1.9x WORSE
  than AR: `GDN_CHUNK=1` without `GDN_CHUNK_TC=1` is a footgun.
- **gdbprofile anomaly resolved:** `config.gdbprofile.json` + prod env == prod (2.89 vs 2.86 s,
  identical section split). The 09-20 `gdn.k2=52%` reproduces exactly (50.5%) with
  `GDN_CHUNK_TC=0` — that run lacked the TC env, the config file is innocent.
- Section split @ chunk 2048 (DECODE_PROFILE): GDN = 43% of prefill (proj 13.1, k2 10.7,
  tail 8.3, split 4.8, conv-pack 3.6, k1 2.6, k0 0.1, gate 0.1); @ chunk 512 GDN = 33%.

**gdnbench (TC, per GDN layer, T=2048 nSeq=1):** pack 0.81 + conv/split-fused 1.07 + k0 0.03
+ k1 0.59 + k2 2.34 = pipe 4.84 ms vs AR 11.08 (chunk-sum 3.75x). Pre-stages (pack+fuse) now
cost ~2/3 of k0+k1+k2. k2 TC 3.5-4.2 TFLOP/s (~1.5% bf16 peak), grid G=min(96,nSeq*32): 0.67
waves at nSeq=1, 1.33 at nSeq=2; ncu: 16.7% theoretical occupancy (128 regs x 256 thr,
64 KiB dyn smem state), 16 B spills. Numerics: TC out/state rel 3.5e-3..7.8e-3 vs AR
(bf16 operands, accepted by the 5.21.9 needle gate); scalar 4e-7..1.8e-6; GPU AR vs CPU ref
< 1e-6; fused vs unfused conv bit-identical. C=128 not implemented (scalar MAX_C=64, TC C==64).

Full report: Synaipse `research/2026-12-02-gdn-prefill-audit`. Raw logs on the box:
`/opt/mimirmind/backup-gdnaudit/`.

## 2026-11-24 — Kolibri-1 prefill: grouped FP4-TC expert GEMM (5.34.33 C1) — DEPLOYED, TTFT -75..80%

**Model:** Kolibri-1 (prod chat primary). **Binary:** `33aa1b3c` (perf-src tree:
working tree incl. uncommitted Kolibri A1–B1 + C1), PTX dir replaced from the
same build. Config unchanged (`880b7611`). Rollback:
`build-cudnn/mimirmind.prodbak_53433` (= `5ba74725`) + `build-cudnn/ptx.prodbak_53433`.

**Change:** prefill chunks with T >= 16 run the routed experts through the
CUTLASS grouped NVFP4 GEMM (`MoeGroupedTcRunner`, shared with qwen3.6) — each
routed expert read once per chunk instead of 6 experts per token (fused-K).
W4A4 (activations act-quantised to NVFP4). `MIMIRMIND_KOLIBRI_MOE_GROUPED_MIN_T=0`
switches it off.

**Measured (bench536.py, unique-prefix RAG prompt 1962 tok, 256 out, kolibri1-only):**

| | before | C1 (T>=16) |
|---|---|---|
| TTFT p50 c1 | 14.8 s | 3.0 s |
| TTFT p50 c8 | 75 s | 16 s |
| TTFT p50 c32 | 259 s | 54 s |
| RAG agg tok/s c32 | 13.3 | 43.4 |
| decode c1 / c8 | 34 / 59 tok/s | unchanged |

Live prod (multi-model) RAG c1 after deploy: TTFT 15.2 s -> 4.0 s. Pegenaut
check 108/122 (prod before: 98/110; run-to-run noise ~±5 checks, only diff
ragEN_temp which also flips without C1). Oracle layer parity not measured
(parity smoke OOM rc=137 for old and new binary alike).

**Rejected:** C2 (skip per-block prefill drain on CUDA) — no speed gain and 18
Pegenaut regressions on the fused-K path; reverted.

## 2026-11-15 — Layer-2 profile silently dropped 2026-11-08..15 (fingerprint drift) — FIXED (5.19.1)

**Model:** Kolibri-1 (prod chat primary). **Binary:** `fb75762d` (= `0c83f029` +
8.30.11.6 refactor + 5.19.1), rollback `build-cudnn/mimirmind.prodbak_5191`.

**Regression window:** a host kernel update (7.0.0-1019 -> 7.0.0-1025-nvidia,
reboot 2026-11-08) changed the HW fingerprint `a68b756b` -> `d9fef024`. Every
boot since then logged `per-HW profile not deployed` at INFO and ran WITHOUT
cuDNN SDPA prefill, cuBLAS-FP8 prefill, MMQ, MMQ-TC, cuDNN paged prefill,
MoE silu+quant fuse, and MoE decode reg mode 4. Second occurrence (first:
CUDA 13.3 update, 2026-09-15). **No perf delta was measured for the window.**
The flag set's last anchored win was -47.5% prefill on qwen3.6 (5.19).

**Fix:** profiles now also resolve via a stable hw-class key (no kernel
release, no device UUID). GB10 = `configs/hw/007898c7ed2e02b2`. A miss now
WARNs, and names stale same-device profile dirs. Boot-log A/B: all 7 flags
applied, every non-probe boot line identical to baseline, coherent completion.
ADR `decisions/2026-11-15-hw-class-key-profile-fallback`.

## 2026-09-23 — KV/memory idle-growth investigation — NO LEAK (reserved+ratcheted plateau)

**Trigger:** user report "KV cache ~50 GB on GB10 and keeps growing even when idle".

**Live check (box xd-ki-pkg1, container `mimirmind-serve` up 14h, maxBatch=64,
neither `MIMIRMIND_GDN_XSLOT` nor `MIMIRMIND_GDN_PREFIX_CKPT` set → code-default ON):**
- System (unified LPDDR5x): 121 GB total / 83 GB used / 36 free.
- Process RSS `VmRSS` = 78.08 GB; `VmHWM` = 78.10 GB ≈ current.
- **Idle proof:** 0 inference requests in 15 min (only 5s `GET /v1/system/status`
  health-polls). RSS **bit-identical 78081652 kB across 3 samples over 4 min**
  (12:58:33 / 13:00:33 / 13:02:33) → flat, NOT growing.

**Verdict — NO leak.** The 78 GB is a reserved + high-water-ratcheted plateau:
- Weights (NVFP4) 27.6 GB — fixed.
- Base paged-KV pool 47.2 GB — reserved ONCE at boot to capacity
  (`kv_tokens_capacity` 131072 × maxBatch 64), never grows/frees. = `kv_bytes_resident`.
- → 74.8 GB fixed floor; remaining ~3 GB = retained GDN warm-state.
- Per-slot GDN ckpt rings (`keepWarm=true` after clean request end,
  `ServingSession.cpp:155-161,2415`, `ContinuousBatcher.cpp:254-283`) + cross-slot
  xslot prefix store (`MIMIRMIND_GDN_XSLOT`, cap 64 **entries**, `ServingSession.cpp:172-181,2597`,
  `GdnPrefixIndex.hpp`) **persist across request-end AND idle by design** — evicted
  only on a NEW insert, never released while idle. So memory ratchets UP during load
  and stays at the high-water mark. That is the perceived "keeps growing".

**Findings (code weaknesses, not active bugs):**
1. xslot store capped by ENTRY count (64), **not by bytes** — each entry holds full
   prefix KV rows `[0,pos)`, scales with prefix len up to maxContext → worst-case tens of GB.
2. xslot `PrefixImage` allocs are **not** wrapped in a `ScopedAllocCategory` →
   invisible to `kv_bytes_resident`/`alloc_kv_cache`; land in `alloc_unknown`+`device_used`.
   The KV gauges UNDERSTATE GDN retained state.
3. Refcount-leak risk: a request ending without `retireSlot` (crash/exception path)
   leaves its xslot entry pinned forever → could grow past 64. Not observed (RSS flat).

**Memory-reclaim levers (if plateau too high for co-residency) — NOT a leak fix:**
dominant term is the 47 GB reserved base KV pool → `MIMIRMIND_SERVING_MAXBATCH` 64→32
or smaller `maxContext`; secondary `MIMIRMIND_GDN_XSLOT[_MAX]` / `MIMIRMIND_GDN_PREFIX_CKPT=0`.

**Follow-up:** roadmap 5.28.8 (xslot byte-cap + AllocCategory-wrap + retireSlot audit).
No deploy, no code change. Prod untouched.

## 2026-09-22 — /v1/decide/heads + /v1/decide/train (8.23.6/8.23.7) — DEPLOYED, decode-NEUTRAL

**Change:** admin endpoints for runtime head upload (`POST /v1/decide/heads`) and
in-process head training (`POST /v1/decide/train`: embed on bge-m3 → softmax linear
probe → hot-reload). New `LinearProbeTrainer` + `DecideEngine::trainHead/upsertHead`.
All off the chat path; prod has no decide model so both routes 404 (inert).

**Deploy:** pushed (origin/main); prod runs the rebuilt build-cudnn binary (8.20.3
gauges present, mixedStep=1 pressureGate=1 confirmed).

**Anchor (like-for-like `loadtest_kv`, qwen3.6, maxtok96 ctxmult20):** conc32 agg
71.7 / decode_est 97.3 tok/s / ttft_p50 8.78 vs the same-session earlier soak conc32
agg 72.9 / decode 98.0 / ttft 8.37 → within run noise (−1.6% agg / −0.7% decode) =
NEUTRAL. conc64 agg ~99 / decode ~150 (scales up), 0 errors, coherence OK
("Merkur, Venus, Mars"), SM clock healthy (boost to 3003 MHz). Neutral by
construction — the new code never touches the decode loop.

**Rollback:** revert the commits (additive; no runtime flag).

## 2026-09-22 — Prometheus /metrics memory + KV gauges (8.20.3) — DEPLOYED, decode-NEUTRAL

**Change:** memory + KV gauges on `/metrics` (device total/free/used, model_weight_bytes,
kv_bytes_resident, kv_blocks_total, kv_tokens_capacity, kv_tokens_used, per-AllocCategory
live bytes). Sourced from `engine->memoryTelemetry()` (the 8.16 owner-stats snapshot) + a new
`ContinuousBatcher::kvTokensInUse()` summing per-slot `Slot::pos`. Completes 8.20.

**Deploy:** build-cudnn green, restart-deployed to prod (main+8.23 already live; this adds the gauges).

**Perf:** decode-anchor NEUTRAL by construction — gauges are pull-only, evaluated solely on
`/metrics` scrape (never on the decode path); `kvTokensInUse()` takes the batcher mutex briefly,
same as the existing `activeSlots()` gauge. No counters/atomics added to the token loop. Prod
soak-adjacent check: mixed-step default-on, 0 CUDA errors. Gauges cross-check exactly vs
`/v1/system/memory` (weights 27.6 GB, kv resident 47.2 GB, capacity 131072×16); kv_tokens_used
tracks a live decode (0→55→78→102→0).

**Rollback:** revert the commit (gauges are additive; no runtime flag). No perf risk to roll back for.

## 2026-09-21 — GDN conv+split fusion (5.18.21.6) — DEPLOYED, ~3% prefill

**Change:** commit `2419978`. New `gdn_conv_split_fuse` kernel folds the standalone
conv1d-silu (`gdn.conv.k`) into the warp post-conv-prep (`gdn.split`): each q/k/v read
becomes an inline causal conv1d+SiLU reading `convInput` directly, so the `qkvMixed`
intermediate never touches HBM and one launch is dropped. Same conv Σ-order + SiLU + the
same shared-memory L2 tree as the two-kernel path → output matches baseline. Gated behind
`MIMIRMIND_GDN_CONV_SPLIT_FUSE` (default OFF), ragged serving prefill + conv-batch-pack +
S≤1024; falls back otherwise.

**Deploy:** flag made durable in `prod_recreate.sh` (backup `prod_recreate.sh.pre-convsplit`);
prod recreated, `MIMIRMIND_GDN_CONV_SPLIT_FUSE=1` live, PROD_OK.

**A/B + prod validation (@~3.3-3.5k tok, full prod flags):**
- Stage-pair: `gdn.conv.k` 6.16 + `gdn.split` 7.56 = **13.72 ms/chunk** (baseline) →
  `gdn.conv.k` ABSENT + `gdn.split` 7.82 = **7.82 ms/chunk** (fused) = ~5.9 ms/chunk saved.
- Prod warm prefill **0.542 ms/tok** vs 0.561 baseline = **~3% faster/token**.
- Parity: coherence OK, Walter-Moers byte-identical head + no loop (both A/B phases + prod).

**Rollback:** `MIMIRMIND_GDN_CONV_SPLIT_FUSE=0` (env) or restore `prod_recreate.sh.pre-convsplit`.
Context: this is the one compute win of the 5.18.21 prefill campaign; the remaining ~3x vs
vLLM is at the CUTLASS sm120 floor (MoE-GEMM) + distributed micro-inefficiency, not reachable.

## 2026-09-20 — FRESH vLLM prefill head-to-head (5.18.21.5) — 3.6x gap is REAL, NOT stale

**Measurement:** prefill_h2h.sh, client-timed TTFT (max_tokens=1, temp=0, per-run nonce → no
prefix-cache), ~3468tok, clk 2405MHz, sanctioned swap.
- **mimirmind** current prod (4.7.1 + glue-fusion + cuDNN-paged + all prod flags): **~1945ms** (0.56 ms/tok)
- **vLLM** nvcr 26.06, same NVFP4 model: **~541ms** (0.156 ms/tok)
- **Gap = 3.6x** — reproduced on CURRENT prod; the 09-15 anchor was NOT stale.

**Redirect:** attn is NOT the main lever (O(T²) slope ⇒ attn ~20-30% at 3468tok; zeroing it still
leaves ~2.5-3x). The 3.6x is dominated by the LINEAR terms — MoE-glue (dgemm/prep/scatter/silu/gather
~38%) + GDN/mamba (~31%), each ~3x slower/token than vLLM. MoE-GEMM is already parity (3 neutral
levers). vLLM's edge = fused MoE glue + optimized mamba chunked-scan. Next real levers: GDN prefill
(Phase 2) + MoE-glue fusion. FlashInfer attn kernel = dead end on GB10 (sm_121=FA2 class).
Note: research/2026-09-20-attn-prefill-oracle-flashinfer-not-a-lever-gb10.

## 2026-09-20 — CUTLASS v4.4.2 → v4.7.1 bump (5.18.21.2) — PERF-NEUTRAL

**Change:** `third_party/cutlass` git checkout v4.4.2 → v4.7.1 (vLLM's version), rebuild
`mimirmind_cutlass_moe` + relink `mimirmind`. Built clean — NO API breaks (RasterOrderOptions
detail-ns + CollectiveBuilder/KernelScheduleAuto compatible; `[100%] Built target mimirmind` rc=0).

**Serve-A/B (ab_cutlass471.sh, prod config.serve.json, clock 2405MHz confirmed under load):**
- Warm prefill **171 / 173 / 172 ms / 319tok** = IDENTICAL to 4.4.2's 170–172ms → **perf-neutral**.
- Coherence OK; Walter-Moers 1194 chars, no loop → numerics stable under the new schedule.

**Verdict:** REFUTES the "4.4.2 KernelScheduleAuto resolves to a weaker sm120 FP4 schedule"
hypothesis (was the "highest-ceiling" delta-2 lever). 3rd consecutive neutral MoE-GEMM result
(after w13-fusion + glue-fusion) → the prefill gap vs vLLM is NOT in the MoE GEMM; it is
distributed (confirms Phase-0). Prod currently LIVE on the 4.7.1 binary. No baseline-binary
backup (root-owned build dir); revert = `git checkout v4.4.2` + rebuild. keep-vs-revert: user decision.

## 2026-09-20 — MoE glue-fusion: fuse per-expert gather into TC act-quant (5.18.21.2)

**Deploy:** commit 922f778 (branch feat/moe-tc-w13-fusion-raster; build-cudnn binary
live on prod via docker start re-exec). The standalone `rt.gather` (~4%/9.2ms of warm
prefill) is fused INTO the TC-path act-quant via an optional `srcMap` on
`moe_act_quant_nvfp4_gather_rows` — reads ungathered `moeInput` at `rowSrcTok[logical]`,
skips the `xComp` intermediate. Bit-identical by design; `rt.gather` retained only for
the non-TC scalar decode path (M=1 `runMoeFfn`).

**Serve-A/B (ab_gluew13.sh, sanctioned swap):**
- `rt.gather` GONE from all TC-prefill profiler lines (0 occurrences); decode M=1 keeps
  it (0.18ms, intended).
- PROD-config warm prefill = **170–172ms / 319tok** (cold 629ms) = 0.536ms/tok vs baseline
  0.543ms/tok (215ms/396tok) → **on-par, bit-identical, NO regression**. TTFT win in the
  noise at this prompt size; net = clean structural simplification (fewer launches, no
  intermediate buffer).
- Coherence OK ("Hauptstadt Frankreich = Paris"); Walter-Moers open-ended = no degeneration
  loop (rep-penalty prod default, still load-bearing).

**Gotcha:** profile prefill TTFT on prod `config.serve.json`, NOT `config.gdbprofile.json`
— the latter's GDN-chunked-TC path is degraded (`gdn.k2=212ms/52%`) and drowns any MoE
delta. `c067f8f` (w13 gate+up fusion, gateup=1) = perf-neutral, likely env-gated OFF.
Full detail: research/2026-09-20-qwen36-serve-prefill-runtime-profile-cutlass-tc-already.

## 2026-09-17 — string `pattern` (regex) grammar enforcement (5.31)

**Deploy:** commit d5872d1. A JSON-Schema string `pattern` is compiled to EBNF via
xgrammar's OWN regex converter `RegexToEBNF` (the one Grammar::FromRegex uses;
forward-declared, symbol in libxgrammar.a) and spliced as the value rule — covers
char classes/quantifiers/groups/alternation/anchors/\d\w\s (converter emits
\u-escapes FromEBNF accepts, sidestepping hand-EBNF char-class limits). Precedence
over maxLength; convert failure falls through (never breaks tool-calling). Validated
standalone (^[A-Z]{2}[0-9]{4}$, \d{3}-\d{4}, [a-z]+@..., ^(cat|dog|fish)$, \w+,
^\s*$) + deployed RELEASE: ^[A-Z]{2}[0-9]{4}$ from junk prompt -> "AB1234" (matches,
det.); ^(red|green|blue)$ from "purple" -> "red"; int-range+enum+float+chat clean.
Backup mimirmind.pre-pattern. Structured-output coverage now: enum, type, integer
range, float upper-bound, maxLength, pattern — see reference/2026-09-17-structured-
output-two-enforcement-paths-profile-toggle.

## 2026-09-17 — number (float) upper-bound grammar enforcement (5.31)

**Deploy:** commit 40884ea. Extends the integer range to `type: number`: a decimal
fraction is unbounded so llama.cpp does NOT range-bound floats; we enforce the
meaningful direction (value <= max) exactly — integer-part range + top fraction
<= 0.frac(max) via a digit-wise numFracLeEbnf; lower side superset-safe (never
rejects a valid value). Base value_num capped 20 int + 15 frac digits. Validated
standalone ([0,1],[0,1.5],[0,0.99],[1,10.25],[0,1000] — fixed an
alternation-precedence bug where the optional fraction bound only to the last
integer-range alternative) + deployed RELEASE: temp maximum:2 -> temp=2.0 (model
asked for 5, det.); maximum:1.5 -> 0.93; integer-range/enum/chat clean. Backup
mimirmind.pre-floatrange.

## 2026-09-17 — integer min/max exact grammar range enforcement (5.31, llama.cpp-style)

**Deploy:** commit 7b2625b. Compile an integer `minimum`/`maximum` into an EXACT
digit-wise EBNF range (llama.cpp `build_min_max_int` approach: split [lo,hi] into
prefix-aligned subranges → per-subrange digit patterns) inside the schema-driven
value rule. xgrammar/our XML EBNF don't enforce numeric ranges for free (vLLM falls
back to the regex-FSM `outlines` backend for that); we do it in-grammar. Base
value_int also capped at 20 digits (any 64-bit value) so an UNbounded integer can't
run away to a 140-digit number. Validated standalone vs xgrammar ([0,20],[1,255],
[3,17],[10,9999]... exact, no leading zeros) + deployed RELEASE: count maximum:20 ->
count in [1,20] (10, det.); count no-maximum -> 20 digits (was 140); enum+typed clean.
Two enforcement paths documented (in-grammar vs FSM/outlines) with a planned
per-model-profile toggle: reference/2026-09-17-structured-output-two-enforcement-
paths-profile-toggle. Backup mimirmind.pre-intrange.

## 2026-09-17 — default frequency penalty 0 — fixes short/looping list answers (5.31)

**Deploy:** commit 6563b88 (branch; user pushes). Root cause of "answer always too
short/degenerate" (chat-trace 1ecfc47d, POST all earlier fixes): the default
frequency penalty (0.5, window 512) punishes RECURRING tokens, but a list/table
answer legitimately repeats structure ("- ","(","Roman",years) → qwen3.6 drifts off
the clean list format, truncates early, and even loops on its own ("...Ein Roman für
Erwachsene! Und Tiere! Und Kinder!..." x4). A/B (clean context, temp=0): freq 0.5 →
loop + 357 tok short; freq ~0 → full clean deterministic list (437 tok, 22 works, no
loop). qwen3.6 generation_config ships NO frequency_penalty; vLLM default is 0 —
mimirmind imposed an aggression the model never declared. Fix: frequencyPenaltyDefault
0.5→0 + antiLoopFrequency 0.5→0 (LlmConfig); exact-token repetition penalty 1.10 kept
as loop guard. Validated on deployed RELEASE with the NEW default (no client override):
complete clean deterministic list; plain chat clean. Backup mimirmind.pre-freqpenalty.

NOTE — this is the THIRD over-aggressive anti-loop mechanism found to degrade qwen3.6
output (after the answer-floor temp lift and, earlier, greedy-vs-sampling): the pattern
is that reactively-added loop-safety (temp lift + freq penalty) hurts quality more than
it helps; align with the model's generation_config + keep only the mild repetition
penalty. Also open: `count` still degenerates to a 140-DIGIT integer (type fix made it
digits-only but [0-9]+ has no length bound) — needs an integer digit-length cap
(mimirmind safety) and/or per-param bounds in Pegenaut's MCP tool config.

## 2026-09-16 — answer-floor temp-lift OFF by default (per-model config) — fixes tool-answer quality (5.31)

**Deploy:** commit 9993b3a (branch; user pushes). Root cause of bad tool-answers
(short / broken markdown / hallucinated `<result_list>`,`<ref_list>` tags /
non-deterministic, chat-trace 15c39a8a): the non-thinking anti-loop answer floor
lifted a greedy (temp=0) answer to min(generation_config.temp=1.0, cap 0.7) = temp
0.7 top_p 0.95 top_k 20. On qwen3.6 (3B-A) summarising a ~5 KB tool result, temp>0
garbles formatting. A/B (reconstructed round-1 x3): temp 0.7 AND 0.3 messy +
non-deterministic; **temp 0 + penalties = clean, deterministic (526 tok identical),
loop-free** (the rep+freq penalties run independently and already break the greedy
loop the lift targeted).

**Fix:** temp-lift cap moved from a hardcoded server constant to per-(machine,model)
config — LlmConfig.answerFloorTempCap default 0 = lift OFF (greedy stays greedy;
penalties carry loop-protection). Re-enable per checkpoint via HW-fingerprint model
overlay (ProbePicks.applyAnswerFloorTempCap key MIMIRMIND_ANSWER_FLOOR_TEMP_CAP ->
_config.answerFloorTempCap, per-model, no global env). MIMIRMIND_ANSWER_FLOOR_TEMP_CAP
still overrides per-request.

**Validation (deployed RELEASE):** round-1 tool-answer x3 IDENTICAL clean markdown;
"answer sampling floor" log gone; plain chat + tool-call (whitespace/type/schema
fixes) regressions clean. Backup mimirmind.pre-answerfloor. Rollback: env
MIMIRMIND_ANSWER_FLOOR_TEMP_CAP=0.7 (restore old lift) or restore backup binary.

## 2026-09-16 — tool-arg value rules now COMPILED FROM THE JSON SCHEMA (roadmap 5.31, vLLM-style)

**Deploy:** replaced the hardcoded type switch with a schema-driven generator
(`valueRuleFromSchema`) — the vLLM "feed the schema, type/enum come for free"
approach, adapted to the RAW (unquoted) Qwen-XML value: enum→exact literal set,
integer/number/boolean→typed base rule, string+maxLength→bounded `[^<]{0,N-1}`,
else→permissive whitespace-safe `value`. SchemaParams carries each property's full
subschema; each key's rule compiled once. Commit af615a6 (branch; user pushes).
Forced RELEASE recompile (rm root-owned .o in container), backed up prev binary to
mimirmind.pre-schemafix, prod_recreate (PROD_OK 135s).

**Validation (deployed RELEASE):**
- ENUM: convert_temp(unit: enum[celsius,fahrenheit,kelvin]) x3 → unit is EXACTLY an
  enum literal (UNIT_IN_ENUM 3/3), value a real int, no invented keys. An enum
  value now cannot ramble at all (grammar-enforced from the schema).
- websearch regression: count integer-or-absent, query leads with content+author,
  no non-schema keys; plain chat coherent.

**Why not literal xgrammar FromJSONSchema:** vLLM emits JSON tool calls and hands the
schema to xgrammar's JSON compiler; qwen3.6 uses the Qwen-Coder XML format whose wire
value has no JSON quotes, so a JSON-string grammar (quoted) wouldn't match — we read
the schema keywords ourselves. Also xgrammar's own JSON-Schema path does NOT enforce
maxLength/pattern/numeric-range (documented gap), so enum+type are the reliable wins;
unbounded-string rambling is model quality, not grammar (same as vLLM). Rollback:
restore mimirmind.pre-schemafix + prod_recreate, or MIMIRMIND_TOOL_GRAMMAR=0.

## 2026-09-16 — tool-arg integer/number/boolean type-constraint LIVE (roadmap 5.31, follow-up)

**Deploy:** follow-up to the whitespace fix. `ToolCallConstraint.cpp` used one
string `value` rule for ALL params → an integer param (`count`) could decode into
a 150-digit string / text ramble; the model also invented non-schema params
(`language`,`read_top` in chat-trace 38a5af75). Fix: JSON-Schema-type-aware value
rules — integer `"-"? [0-9]+`, number `"-"? [0-9]+ ("." [0-9]+)?`, boolean
`"true"|"false"`; string/array/object keep the permissive rule. Commit 0078262
(branch fix/tool-arg-degeneration-salvage-resample; user pushes). Forced RELEASE
recompile (rm the root-owned .o in the builder container), `VALUE_INT_IN_BINARY`
verified via strings, prod-binary backed up to mimirmind.pre-countfix, deployed
via prod_recreate (PROD_OK 155s).

**Validation (deployed RELEASE, Walter-Moers x5, tool_choice=required):**
- `count` integer-or-absent 5/5 (never a degenerate string).
- `extra_nonschema_keys=none` 5/5 — invented params gone (grammar strictly
  enumerates schema keys).
- query still leads with content + author name; weather-tool + plain-chat clean.

**Regression watch:** string params can still RAMBLE (877-char query; a weather
`city` full of think-aloud reasoning) — model output quality, not
grammar-expressible. Rollback: restore mimirmind.pre-countfix + prod_recreate, or
`MIMIRMIND_TOOL_GRAMMAR=0`.

## 2026-09-16 — tool-arg whitespace-value grammar fix LIVE (roadmap 5.31)

**Deploy:** `ToolCallConstraint.cpp` value rule `value ::= [^<]+` →
`value ::= [!-;=-~] [^<]*` (leading char must be printable-ASCII content; kills
whitespace-only / newline-leading required args). Commit 399f8b4 (branch
fix/tool-arg-degeneration-salvage-resample; user pushes). Root cause found live
via cuda-gdb on the serve process (chat-trace 2bd53443, "Liste die Werke von
Walter Moers"): the old rule forbade only the EMPTY value, so the 3B-active model
on a forced (tool_choice=required) OOD tool call shipped `{"query":"\n"}` ~40-60%
of the time — even through the grammar-masked salvage. Forced RELEASE recompile
(deleted the root-owned .o inside the builder container — a plain `cmake --build`
had relinked the stale restored .o), `FIX_IN_BINARY`/`OLD_GONE` verified via
strings; deployed via prod_recreate (preflight-gated, PROD_OK 140s).

**Validation (deployed RELEASE binary, Walter-Moers x5, tool_choice=required):**
- 5/5 queries WHITESPACE_ONLY=False, 5/5 contain the author name (was ~40-60%
  dead pre-fix). Plain-chat coherence intact; no regression.
- cuda-gdb harness on the debug binary earlier showed 2/3 need NO salvage at all
  (first-pass query now leads with content) + a tool_choice=auto control where
  the model answers directly (no forced search) — the OOD forcing was the trigger.

**Regression watch:** integer params (e.g. `count`) still share the string value
rule → can degenerate to a long digit/ramble string (follow-up: type-aware value
rule). Rollback: `MIMIRMIND_TOOL_GRAMMAR=0` (disables the whole tool grammar).
Evidence: Synaipse bugs/2026-09-16-toolarg-degeneration-grammar-value-rule-
debugger-confirmed + solutions/2026-09-16-toolarg-whitespace-value-grammar-fix-
validated.

## 2026-09-16 — qwen4_exp multi-chat serving bounded GATE (roadmap 5.27.14)

**Context:** qwen4_exp (Qwen3.8-Flash-Next NVFP4, arch qwen4_exp: Hyper-Connections
+ PLE n-gram + MoE-512, blocks=48 d_model=2560) batched serving forward landed
(5.27.11, HC+PLE per-slot correct). This is the post-diag-cleanup validation:
the MIMIRMIND_Q4E_DIAG/q4ediag/dumpNorm surface was removed (4 files, 126 LOC),
clean CUDA rebuild PASS (0 errors), binary boots + loads (SERVE_UP ~370s).

**Correctness (all PASS on the cleanup-rebuilt binary, serving-class + batcher on,
GROUPED_MOE=3, config.serve.qwen4exp.json maxActive=64 ctx=8192):**
- Needle-in-haystack retrieval: PASS (extracted the planted code from ~3k-tok filler).
- 8 concurrent (6 distinct + 2 dup): all coherent, SERVE_ALIVE, DUP_IDENTICAL
  (slot-consistency in real serving).
- Tool-calling (Qwen3-Coder XML path): auto→tool_call, required→tool_call,
  round-trip→NL answer, no-tool control→no tool_call. Fully functional.

**Perf (conc32 anchor, 32×96 tok, temp=0, one-GPU swap; qwen3.6 = restored prod):**
- qwen4_exp: TTFT 501 ms, 32/32 OK in 213.9 s → **14.4 tok/s aggregate**
- qwen3.6:   TTFT 205 ms, 32/32 OK in  21.5 s → **142.7 tok/s aggregate**
- → qwen4_exp **~9.9× slower aggregate throughput, ~2.4× worse TTFT** at conc32.

**Read:** correctness is production-grade; throughput is NOT serving-viable as-is.
The ~10× gap is far beyond the "expected slower" (x4-stream HC activations) — prime
suspect is the **PLE host-gather** (16 rows/token gathered from the ~44 GiB NVMe
host-mmap table, per slot, per decode step) serialising every step under concurrency.
qwen4_exp stays an experimental quality-ceiling bet, NOT a throughput serving target;
README/doc/roadmap serving mirrors intentionally NOT updated. Unlocking it needs the
PLE gather optimised (batched device-side gather / resident table) + decode levers
(roadmap 5.27.9 I-8). Prod qwen3.6 restored clean (32/32, 142.7 tok/s post-restore).

**Bounded gate — deferred (user choice):** long soak (bounded-mem, 0-err), conc64
anchor, deep quality A/B vs qwen3.6. Diag surface removed + gate committed here;
those remain as a follow-up on-box run. Evidence: /opt/mimirmind/qwen4exp_gate_527_14.log.

## 2026-09-15 — HW profile re-key (fingerprint drift) restores cuDNN-paged prefill

**Deploy:** the 5.19 Layer-2 perf profile had silently stopped loading — the HW
fingerprint drifted 78f59405170233c2 -> a68b756bff8519e8 (CUDA 13.3 update), so
`loadProbePicks` found no match ("per-HW profile not deployed") and prod ran with
NONE of the profile flags. Re-keyed configs/hw/a68b756bff8519e8 (copy + fingerprint
field) + restored MOE_DECODE_REG value 1->4 (commit 3ebbb2e). Graceful
`docker restart -t 60 mimirmind-serve`; profile now loads (cuDNN SDPA + paged
prefill, F32-TC, cuBLAS-FP8, MMQ+TC, MoE silu-fuse, MoE decode-reg mode 4), serve
healthy + coherent.

**Win (isolated A/B, dedicated container, ~4184-tok ctx, cache-busted, only
ATTN_CUDNN_PAGED toggled, steady reps):**
- ATTN_CUDNN_PAGED=0: ~4.96 s prefill TTFT
- ATTN_CUDNN_PAGED=1: ~2.00 s prefill TTFT  → **-60% (2.48x)** at 4.2k ctx
(documented -42% @3438 tok; the win grows with context length). Prod had silently
lost this ~2.5x prefill win since the CUDA-13.3 drift.

**Full-power vLLM prefill A/B (after mains power-cycle, both ~40W, ~4.2k ctx,
cooldown-spaced):** mimirmind (cuDNN-paged) ~1.90s vs vLLM ~0.527s = **3.6× prefill
gap** — down from the ~6× on 2026-09-14 (that run had cuDNN-paged silently OFF via
the profile drift). The re-key ~halved the prefill gap. Full power itself barely
moved mimir prefill (2.0→1.9s @4.2k); the residual 3.6× is structural kernel
efficiency (5.18.1). DECODE is bandwidth-bound (~14-19 tok/s, power-independent:
same at 16W and 40W) — the ~13-vs-35 "regression" was a power/methodology artefact,
NOT code (roadmap 5.18.20b resolved).

**Regression watch:** LESSON — after any CUDA/driver update, re-check the HW
fingerprint; the per-HW profile silently stops loading and prod runs degraded.
Also: the DGX Spark clamps power under SUSTAINED load (bursts ~40W ok, continuous
decode degrades) — space perf probes with cooldown.
Rollback: remove configs/hw/a68b756bff8519e8 + restart (reverts to no-profile).
Evidence: Synaipse `research/2026-09-15-single-user-decode-14-vs-35-and-hw-profile-not-loading`.
NOTE: single-user M=1 decode ~2.5x drop (13 vs 35) is SEPARATE, unfixed (5.18.20b bisect).

## 2026-09-14 — Full A/B vs vLLM (anchor datapoint, not a deploy)

**Setup:** same nvfp4 ckpt, GB10 @2405 MHz (0.80× throttle, equal both sides),
one-GPU swap. mimirmind = build-cudnn + prod flags, single-model config.ab.json
(ctx 8192, maxActive 32). vLLM = nvcr 26.06, `--max-model-len 8192 --gpu-mem-util
0.9 --max-num-seqs 64`. Runner `/opt/mimirmind/ab_full_vs_vllm.sh`.

**Speed (mimir → vLLM, factor):**
- single-user decode 512-gen: ~14 tok/s (bimodal 22/14/13) → 75.6 tok/s  (~3.4–5.3×)
- single-user prefill-TTFT ~2.3k ctx: ~2.2–2.4 s → 0.37 s  (~6×)
- conc16 agg / TTFT: 30.2 / 25.1 s  vs  257.6 / 3.17 s  (8.5× / 7.9×)
- conc32 agg / TTFT: 36.5 / 48.0 s  vs  297.0 / 6.31 s  (8.1× / 7.6×)
- conc64: mimir 46.6 tok/s, 64/64 OK, TTFT 92.6 s; **vLLM CRASHED 0/64** (timeout/
  conn-reset) — mimir admission holds where vLLM defaults fall over.

**Deviations found:** (1) prefill scheduling still ~linear TTFT despite MIXED_STEP
default-on → #1 lever (roadmap 5.21.13/5.21.14); (2) decode below historical (~14 vs
~35) — suspected anti-loop sampling-floor tax (5.18.17); (3) BUG: enable_thinking:true
garbled @temp=0 (5.30). Output: mimir think=0 = cleanest/correct; vLLM leaks the
"Here's a thinking process:" preamble (Fall A model-behaviour, confirmed on-box).

**Mixed-step confirm (5.21.13):** the A/B ran mixed-step OFF (default-off since the
08-24 multi-model illegal-access revert; env-only). Dedicated single-model re-run
with MIXED_STEP=1+MIXED_BATCH=1: agg +35–48% (30.2→44.4 / 36.5→53.9 / 46.6→62.9),
decode_est +30–68%, but **TTFT stays ~linear** (24.7/45.2/87.1 s) → scheduling is a
throughput lever, NOT a TTFT fix. TTFT gap = prefill compute throughput (912 vs
vLLM ~6095 tok/s, ~6.7×) → roadmap 5.18.18 (masked MoE prefill). Mixed-step prod
enablement blocked by the multi-model illegal-access → roadmap 5.21.14.

Evidence: Synaipse `research/2026-09-14-full-ab-vllm-vs-mimirmind-path-to-parity`.

## 2026-09-13 — GDN prefix-cache DEFAULT-ON (roadmap 5.28.1)

**Deploy:** ContinuousBatcher warm-slot GDN prefix reuse flipped to server-side
default-ON for SSM/GatedDeltaNet backends (opt-out `MIMIRMIND_GDN_PREFIX_CKPT=0`,
instant, no rebuild). Includes recurrent-only checkpoint trim (per-checkpoint
image 83→63 MiB dense-pack). Binary: build-cudnn @ 2026-09-13 16:18.

**Win (TTFT on shared-prefix continuation / RAG / multi-turn):**
- Serial RAG, shared system+context prefix, distinct query:
  - 787 prompt_tok:  667 → 326 ms  (−51%)
  - 1537:           1478 → 650 ms  (−56%)
  - 3037:           4005 → 978 ms  (−76%)
  - 5312:          10117 → 767 ms  (−92%)
- Concurrent RAG (2048-tok prefix): 4×4 −76%, 8×3 −75% (hit-rate holds under batching).
- Multi-turn chat (8×4): 9550 → 3377 ms (−65%), 24/24 turns hit.
- Live post-cutover probe: cold 1.075 s → warm 0.277 s (HIT resume@512, LCP 697).

**Correctness:** contamination gate identical (OTTER×3) OFF & ON; 0 HTTP errors
across 21k (soak) + 5k (re-soak) + bench requests; coherent.

**Memory:** 3h soak (fat) bounded — MemAvailable converged to a flat plateau
(~33.5 GiB free under worst-case constant churn of 12 distinct 1.5k prefixes),
0 leak; post-stop preflight 118 GiB clean reclaim. 45-min re-soak (trimmed)
bounded, 0 errors. Ring cap = 8 ckpts/slot × ~63 MiB (recurrent-only).

**Regression watch:** none. Pure-attention backends unaffected (gated on
backendNeedsSsmScratch). Rollback = `MIMIRMIND_GDN_PREFIX_CKPT=0` + recreate.

Evidence: Synaipse `research/gdn-prefix-cache-hitrate-bench-2026-09-13`,
`research/gdn-prefix-cache-soak-2026-09-13`. Branch feat/5.28.1-gdn-prefix-cache
(needs commit+push: ServingSession.cpp, ContinuousBatcher.{cpp,hpp}).

---

## 2026-09-17 — Thinking-mode sampling: derail fix (per-model thinking preset from profile)

**Symptom (quality, not perf):** `enable_thinking=true` on qwen3.6 (35B-A3B
NVFP4, GB10) DERAILED — a long reasoning chain drifted off-topic mid-thought
(measured: a transitivity logic prompt produced unrelated "Frank Zappa songs"
garbage; a photosynthesis prompt emitted 2800-char reasoning then an EMPTY
answer via finish=length). Non-thinking (server default) was fine and on par
with the vLLM oracle.

**Root cause:** the server thinking floor lifted a greedy request to the model's
`samplingTempDefault` — sourced from `generation_config.json`, which for qwen3.6
ships a GENERIC `do_sample` `temperature=1.0`. The Qwen3 model card's REASONING
preset is temp=0.6 (top_p 0.95, top_k 20), NOT 1.0. temp=1.0 over a 500+ token
chain on a 3B-ACTIVE MoE drifts and derails. (The vLLM "coherent thinking" run
was coherent only because it ran greedy temp=0, not because vLLM samples smarter.)

**Fix (ADR-aligned, profile-driven — no hardcoded per-arch const):** new
`LlmConfig.thinkingTemp/thinkingTopP/thinkingTopK`, populated from the per-model
HW-fingerprint overlay (`MIMIRMIND_THINKING_TEMP/_TOP_P/_TOP_K`) via
ProbeConfig/InferenceEngine. The thinking floor now prefers the thinking preset
BEFORE generation_config BEFORE the generic escape values. qwen3.6 overlay pins
0.6 / 0.95 / 20. Files: LlmConfig.hpp, ProbeConfig.{hpp,cpp}, InferenceEngine.cpp,
ChatCompletionHandler.cpp, configs/hw/{a68b756bff8519e8,78f59405170233c2}/
model-overlays/qwen3.6.json. Ops override: env MIMIRMIND_THINKING_TEMP etc.

**Deploy gotcha:** the live GB10 fingerprint is now **a68b756bff8519e8** (was
78f59405170233c2 pre-CUDA-13.3; the fp folds toolkit/driver version). Overlay
placed under BOTH; only a68b is live. Verified in logs: "per-model overlay FOUND
for 'qwen3.6' — merged" + "profile applied: thinking sampling -> temp=0.6
top_p=0.95 top_k=20".

**Validation (deployed Release, temp=0 request → floor lifts to 0.6):**
- Logic (transitivity): derail GONE — correct answer ("Anna>Ben>Carla").
- Reasoning (train time): "3 Stunden" correct, 46s→21s.
- Photosynthesis / 5 languages: coherent & COMPLETE at max_tokens=2000
  (finish=stop); the earlier empty answers at max_tokens=700 were a token-budget
  artifact of the test (reasoning ate the budget), not the sampling fix.

**Note:** thinking stays server-default-OFF (correct for simple Q&A: think-off
6-24s vs think-on 21-128s and needs answer-budget headroom). This fix only makes
opt-in thinking COHERENT instead of derailing. No perf regression on the default
non-thinking path (guarded by `cr.enableThinking`).

---

## 2026-09-17 — Honesty floor: default OFF, per-model overlay (quality, not perf)

**Change:** the server honesty floor (8.19.11 — prepend a "hedge, don't
confabulate" system prompt when a request ships NO system and NO tools) now
defaults **OFF** and is a per-(machine,model) overlay toggle
(`LlmConfig.honestyFloor`, overlay flag `MIMIRMIND_HONESTY_FLOOR`), not an
env-default-ON server constant.

**Why:** oracle A/B (2026-09-17, qwen3.6 vs vLLM, plain chat) — the floor made
the model REFUSE long-tail knowledge questions ("Liste die Werke von Walter
Moers") that the un-floored vLLM answers at par. Over-refusal is worse than the
confabulation it was meant to curb; grounded/agentic flows carry a system prompt
or tools and never hit the floor anyway.

**Files:** LlmConfig.hpp, ProbeConfig.{hpp,cpp}, InferenceEngine.cpp,
ChatCompletionHandler.cpp. Commit <pending>. Ops override: env
MIMIRMIND_HONESTY_FLOOR=1 re-enables per-request; an overlay can re-enable it for
a checkpoint that over-confabulates.

**Validation (deployed Release, no system + no tools, temp=0):**
- Walter Moers: was REFUSE → now ATTEMPTS (frames correctly, lists; confabulates
  specific titles exactly as vLLM does — model ceiling, needs the search tool).
- Photosynthesis / capital-of-Australia: unchanged, correct → no regression.
- Long-tail (Liechtenstein heads of gov): attempts + self-hedges ("Fürst vs
  Ministerpräsident is a separate office") though confabulates specifics.

**Regression watch:** grounded RAG / agentic / parity / needle flows unaffected
(all carry a system prompt or tools → floor never applied, byte-identical). The
tradeoff (more confabulation on ungrounded long-tail facts) is accepted and
matches the vLLM oracle; the real remedy is the (now-fixed) search tool path.

---

## 2026-10-02 — Decode-gap campaign (5.18.30): flip matmul stages onto CUTLASS-TC

**Change (qwen3.6, GB10, serving decode):** route the DECODE MoE expert GEMM AND
the shared expert through the existing CUTLASS NVFP4 block-scaled tensor-core
grouped kernel (the one prefill already used; mirrors vLLM's
run_fp4_blockwise_scaled_group_mm), instead of the hand register-staged
m2reg/m4reg + blocked paths. Two overlay flags, no new kernel:
- `MIMIRMIND_GROUPED_MOE_DECODE_TC=1` — routed-expert GEMM on CUTLASS-TC (also
  fuses the gather into act-quant + skips the separate scatter).
- `MIMIRMIND_SHEXP_TC_MINM=1` — lower the shared-expert CUTLASS-TC threshold from
  64 to 1 so it takes TC at decode-M too (`_shexpTcMinM` env-gate, commit b29b65a).

**Why:** the single-stream decode gap vs vLLM (re-measured 2026-10-01) is kernel-
compute, not CUDA-graph (graph is +3% for us — we're launch-lean). The stages ran
on hand CUDA-core paths gated off at low M on a stale "blocked wins at low M"
assumption — the same assumption behind the 2026-08-04 GD-c -3.5% verdict, which
today's engine (fused act-quant 5.18.21 + m4reg baseline + device-driven grouping)
flipped positive.

**Measured (server decode-prof, cudaEvent, 32-step avg, overlay-only vs forced-off):**
- moe.gemm 14.8 -> 5.30 ms/step (-64% on that stage; now <= vLLM's marlin 6.2 ms)
- moe.shexp 9.37 -> 8.03 ms/step
- total decode step 49.1 -> 43.2 ms/step (-12%)
Per-stage is the RELIABLE number; HTTP conc throughput was too noisy to A/B cleanly
this session (box in a low-power platform state ~11-22 W under load vs ~38 W
healthy, SM 2405 MHz, throttle-flags 0x0 -> lesson_spark_power_mode_throttle, host
power-mode reset = user action). The earlier "+42%" conc8 A/B was run-variance
inflated; the durable per-step win is ~12%.

**Also tested + REJECTED (no-go, measured):** marlin WNA16 port (moe.gemm already
<= vLLM after decode-TC), CUDA-graph (neutral), router F32->TC (rt.gemm 5.9 ms was
a profiler artifact, no-op), FP8-vec gdn.proj (microbench 74-89% peak vs cuBLASLt
38%, but NO in-engine win -> d2e not serving-predictive; reverted, kept the
microbench_fp8_dense tool). gdn.proj stays on cuBLASLt-FP8 (9.3 ms).

**DEPLOY-CORRECTNESS BUG (fixed, important):** the two overlay flags were first
"shipped" by adding them to the qwen3.6 overlay JSON with apply:true — but they
were NOT applied: `ProbeConfig::mergeOverlay` copies ProbePicks fields over->base
only for KNOWN fields, and these two were never wired. For hours prod ran only the
GDN-fuse (+6%), not decode-TC/shexp, despite the "shipped live" claim (the A/Bs
used explicit container env, so they were valid, just never applied in the
restarted prod). FIX: wire a ProbeConfig overlay flag at FOUR points — ProbeConfig.hpp
(ProbePicks field), parseFlagsBlock (readFlag), **mergeOverlay (copy over->base,
the easily-missed one)**, InferenceEngine (setenv before backend ctor). Verified
post-fix: boot log "profile applied: grouped-MoE decode TC -> on" + "shexp TC
min-M -> 1", moe.gemm 5.30 ms via overlay-only.

**Quality / regression watch:** coherence goldsets (30 prompts, greedy, off vs on)
SHIP-SAFE for both flags (OFF 30/30 == ON 30/30, 0 degradations, benign free-form
wording drift only — the TC path uses a fused per-tensor E4M3 scale, not
bit-identical). Live verify: goldset 30/30, tool-fire/no-fire correct; multi-chat
8/8 + 16/16 distinct concurrent chats each correct (no cross-talk). Prefill /
agentic / needle flows unaffected (the flags only touch the decode MoE path).

**Files:** configs/hw/{78f59405170233c2,a68b756bff8519e8}/model-overlays/qwen3.6.json,
src/runtime/arch/Qwen3_5Backend.hpp + Qwen3_5MoeBackend.cpp (shexp env-gate),
src/runtime/ProbeConfig.{hpp,cpp} + InferenceEngine.cpp (overlay wiring fix),
tools/microbench/fp8_dense_gemv_bench.cu (de-risk tool). Commits local (user pushes).

## 2026-11-22 — 7.2.5 big-block pool release after NVFP4 load (GB10 prod deploy)

**Binary:** prod fb75762d -> 1c493357 (HEAD incl. 7.2.3 shared weight arena, inert
without `sharedWeights` in the config, + 7.2.5 compactAfterLoad). Config unchanged
(243ce00d). Rollback: `build-cudnn/mimirmind.prodbak_725`, or env
`MIMIRMIND_POOL_COMPACT=0` for the old pool behaviour.

**Cause:** the 150 Kolibri-1 routed-expert source slabs (512 MiB pool blocks)
stayed free but resident after the FP4-TC bank repack (banks are not pool
allocations) — ~41 GiB pinned for the process lifetime.

**Window A/B (full 4-model prod config, HEAD binary, OFF vs ON):**

| | OFF | ON |
|---|---|---|
| MemAvailable after load | 24.9 GiB | 66.1 GiB |
| kolibri1 decode conc1 (tok/s) | 29.6 / 29.8 | 29.7 / 30.0 |
| kolibri1 decode conc8 (tok/s) | 62.2 / 64.5 | 62.8 / 64.6 |
| greedy probe (10 prompts) | — | identical 10/10 |

**Live verify after deploy:** health 200 (4 models), restarts 0, MemAvailable
64.5 GiB after a bench, probe identical to the window 10/10, conc1 29.5, conc8
63.2 tok/s, embed + rerank OK, 0 illegal access. Pool release at load: 0.6 s.

## 2026-11-22 — 7.2.4 shared weight arena on 2 MiB pages = GB10 prod default for kolibri1

**Binary:** prod 1c493357 -> fe8e80a9 (HEAD with 7.2.4). **Config:** kolibri1 gets
`"sharedWeights": {"socket": "/src/run/kolibri1.sock"}` (243ce00d -> 880b7611).
Rollback: `build-cudnn/mimirmind.prodbak_724` + `config.serve.json.prodbak_724`;
`MIMIRMIND_ARENA_HUGE=0` keeps the arena on 4 KiB pages (−4.6% / −2.5% decode).

**Window A/B (Kolibri-1-only server, out724b):** arena 45.8 GiB PMD-mapped; decode
conc1 29.73 vs managed 29.70, conc8 63.93 vs 63.87 tok/s; answers identical 10/10.

**Live verify after deploy:** health 200 (4 models), restarts 0, 46924 MiB collapsed
(3336 MiB = freed load-time holes, logged as WARN), 903 tensors published on the
socket, probe identical to pre-deploy prod 10/10, conc1 29.4/29.8, conc8 62.9/64.5
tok/s, embed + rerank OK, 0 illegal access, MemAvailable 64.7 GiB.
Hugin can now attach to prod with `--attach /src/run/kolibri1.sock`.

## 2026-11-22 — 7.8 zeroAsync (no zeroing by multiply-with-0) on GB10 prod

**Binary:** prod fe8e80a9 -> 5ba74725 (HEAD: 7.8 zeroAsync fix + inert 7.2.2 stage
taps; no kernel changes). **Config:** unchanged (880b7611). Rollback:
`build-cudnn/mimirmind.prodbak_78`.

**Why:** sequence-start resets of the GDN SSM/conv state and the MoE accumulators
(serving slots included) "zeroed" with `mulScalarAsync(buf, 0)`; 0 * NaN = NaN, so a
buffer holding a NaN/Inf pattern stayed poisoned. Now a memset (`zeroAsync`).

**Live verify:** health 200 (4 models), restarts 0, conc1 29.5 -> 29.6, conc8
64.3 -> 63.2 tok/s (in the run-to-run range of the 7.2.4 deploy: 62.9 / 64.5),
embed + rerank OK, 0 illegal access, 0 NaN log lines, MemAvailable 64.7 GiB.
Greedy probe 9/10 identical to the pre-deploy run; the one differing answer
(transformer explanation) is word-for-word the 7.2.4 / 7.2.5 reference, i.e. the
long-running pre-deploy prod was the outlier (near-tie token), not the new binary.

## 2026-11-30 — 5.28.8 cross-slot prefix pin release + byte budget on GB10 prod

**Binary:** prod 33aa1b3c -> 6d57862b, built in the 5.34.33 tree (`perf-src`) plus
the 5.28.8 changes (commit 97d58c8 + the uncommitted ServingSession wiring); no
kernel or PTX changes. **Config:** unchanged (880b7611). Rollback:
`build-cudnn/mimirmind.prodbak_5288`.

**Why:** only `retireSlot` released a slot's cross-slot store pin; failure, cancel,
stop and shutdown paths did not, so such entries could never be evicted. The store
is also capped by bytes now (`MIMIRMIND_GDN_XSLOT_MAX_MIB`, default 16384).
Dormant on current prod: only GDN-hybrid models use the store, and prod serves
kolibri1 (no recurrent layers) — no "cross-slot ... ENABLED" log line, as expected.

**Live verify:** health 200 (4 models), restarts 0, greedy probe identical 10/10
pre vs post, conc1 33.8 -> 33.5, conc8 64.5 -> 64.1 tok/s (noise), embed + rerank OK,
kolibri1 socket up, 0 illegal access, 0 NaN, MemAvailable ~64 GiB.

## 2026-12-01 — kolibri1 serving capacity: 16 slots x 16384 context (5.34.34)

**Binary:** unchanged (6d57862b). **Config:** `runtime.maxContextTokens` 32768 -> 16384
(cfg 880b7611 -> 872ff204); env `MIMIRMIND_SERVING_MAXBATCH` 32 -> 16
(`prod_kolibri_cap16.env`, container recreated). Rollback: `backup-cap16/config.serve.json.pre_cap16`
+ `prod_kolibri_cap32.env`.

**Why:** kolibri1 serves from the per-slot F32 KV slab (200 KiB/token). 32 x 32768 reserved
205 GiB of lazily-backed managed memory on a box with ~60 GiB free after boot — OOM once enough
slots fill long contexts. 16 x 16384 = 50 GiB (+3 GiB single-session) fits.

**Live verify:** probe identical 10/10; conc1 33.7 -> 33.3, conc8 66.5 -> 64.5 tok/s (noise);
conc16 112.4 agg, errs 0; conc32 ok 32/32, errs 0 (16 queue); 11485-token prompt OK, TTFT 24.9 s;
prompts over 16384 tokens -> HTTP 400 "prompt too long"; embed + rerank OK; 0 illegal / OOM / NaN;
allocator `unknown` 225 GB -> 61 GB.

## 2026-12-01 — allocator category tags for KV / scratch / slab session (5.34.35 stage 1)

**Binary:** prod 6d57862b -> 534c0a31 (perf-src tree + commit 0e0f15f); telemetry only, no kernel
changes. **Config:** unchanged (872ff204, 16 x 16384). Rollback: `build-cudnn/mimirmind.prodbak_tags`.

**Live verify:** probe identical 10/10; conc1 33.8 -> 33.3, conc8 66.6 -> 64.6 tok/s (noise);
embed + rerank OK; 0 illegal / NaN. `/v1/system/memory`: kv_cache 0 -> 57.0 GB, scratch 0.14 GB,
session 0.27 GB, unknown 61 -> 2.9 GB.

## 2026-12-01 01:34 — 5.34.35 stage 2: KV-token budget admission (commit 5740a86) — GB10 prod

- Binary c64acef4 (perf-src), rollback `build-cudnn/mimirmind.prodbak_kvbudget` (= 534c0a31) +
  `backup-kvbudget/win/config.serve.json.pre_kvbudget` (16k ctx). kolibri1: 16 slots x **32768** ctx
  (cfg 92903cd9), automatic budget 56929 MiB = 291480 tokens (200 KiB/token).
- Tight test (budget forced to 12 GiB): 6x16k → 2 requests queued ("request waits"), idle slot released
  (16362 tokens), 3x24k all served; 0 illegal / OOM / NaN.
- Prod: probe 10/10 identical; conc1 32.4 / conc8 63.9 / conc16 116.1 / conc32 119.8 agg tok/s
  (before: 33.3 / 64.6 / —) → no regression. 1x24k needle correct.

## 2026-12-25 22:35 — 5.34.15 Phase A: Kolibri-1 warm-slot prefix reuse (commit a37ab86) — GB10 prod

- Binary f1eda79c (perf-src), env `MIMIRMIND_ATTN_WARM_SLOT=1` added to the prod env file. Rollback:
  `build-cudnn/mimirmind.prodbak_53415` (= d448dfd7) + `prod_kolibri_cap16.env.prodbak_53415`.
  Host: driver 580.196.07, kernel 7.0.0-1028 (GB10 profile re-keyed, a694546).
- A/B (same host): hole skip alone output-identical (probe 10/10, decode equal). Warm slot on:
  follow-up TTFT 8k 13.4 s -> 0.21 s, 4k 6.6 s -> 0.17 s, 28k 46.9 s -> 0.25 s; wrong prefix cold.
- 3h soak (10 multi-turn + 4 cold workers): 0 errors / illegal, warm hit rate 90 %, device memory
  plateau 102.3 GiB (weights + KV budget), decode conc1 34.2 / conc16 123.9 tok/s (A 34.4 / 124.1).
- Live verify: probe 10/10 identical vs A, multi-turn texts 8/8, cc2 28k follow-up 0.25 s, 0 illegal.
- Known: warm resume is not bit-identical to cold prefill (e.g. trailing period), same class as
  vLLM prefix caching.

## 2026-12-25 23:10 — 5.34.15 warm-slot customer isolation (cacheScope) — GB10 prod

- Binary 2c3a5cbe. Warm-slot match key now = token prefix + rune set + customer scope (tenant,
  else API key; like vLLM `cache_salt`). Rollback to the unscoped build:
  `build-cudnn/mimirmind.prodbak_53415s` (= f1eda79c); to pre-5.34.15: `mimirmind.prodbak_53415`.
- Live verify: probe 10/10 vs A, multi-turn texts 8/8, 28k follow-up 0.28 s, 0 illegal. Two-key
  test (temp key, deleted afterwards): key B on key A's system prompt -> cached 0; B's own
  follow-up -> cached 4996 (0.2 s).
- Not scoped yet: GDN cross-slot store (qwen3.6, not loaded in prod).

## 2026-12-26 00:05 — 5.34.15.1 GDN cross-slot store scoped per customer (commit 0f47081) — GB10 prod

- Binary 361825e1 (prod stays Kolibri-1; the store is only used by GDN models such as qwen3.6).
  Rollback: `build-cudnn/mimirmind.prodbak_534151d` (= 2c3a5cbe).
- GPU gate (qwen3.6, maxBatch 2, MIXED_STEP=0): old bin leaked (other key cached 4096), new bin
  cached 0 across keys, own follow-ups cached 4096 (TTFT 1.6 -> 0.4 s).
- Live verify: probe 10/10 vs A, multi-turn texts 8/8, 28k follow-up 0.28 s, 0 illegal.

## 2026-12-26 12:25 — 5.34.15.2 LRU warm-slot eviction + 5.34.15.3 cross-slot store under mixed step (commit 9d56d8b) — GB10 prod

- Binary 331a55e8 (prod stays Kolibri-1, env unchanged incl. MIMIRMIND_ATTN_WARM_SLOT=1).
  Rollback: `build-cudnn/mimirmind.prodbak_53415_23x` (= 361825e1).
- Gate qwen3.6 (maxBatch 2, MIXED_STEP=1): other key cached 0, own follow-ups cached 5120
  (TTFT 0.16 s), 2 cross-slot hits (before: 0 store snapshots under mixed step). Cold A1 2.16 s
  vs 1.85 s before (single sample, not yet A/B-confirmed).
- Gate Kolibri-1 (prod env): probe 10/10, multi-turn texts 8/8 (8k 13.4 -> 0.18 s, 28k 46.9 ->
  0.28 s), two-key test: the last follow-up now keeps its warm slot (cached 4996, before: miss).
- Live verify: probe 10/10 vs A, 0 illegal, hugin running.
- 13:03 cold-TTFT A/B/A2/B2 (qwen3.6, MIXED_STEP=1, maxBatch 2, xslot on; A = 361825e1, B = 331a55e8;
  unique prompts, warm-up first, median of 3): 1k 0.48/0.48/0.46/0.49 s, 5k 1.71/1.68/1.67/1.64,
  8k 2.72/2.75/2.72/2.61, 16k 5.73/5.91/5.73/5.46, 2x8k burst 5.46/5.65/5.44/5.41. B and B2 disagree
  in sign, all within ±3 % noise -> no cold-TTFT cost from the 512-aligned split. The gate's 2.16 s
  A1 was the first request after boot (no warm-up). Harness `backup-53415/ttftab.{sh,py}`
  (caveat: seeds use Python `hash()`, so prompt lengths differ by ~2 % between runs).

## 2026-12-26 14:28 — 8.25.8 unique tool-call ids + 5.34.15.4 prefix-stable thinking default (commit 284e799) — GB10 prod

- Binary ee54f404 (prod stays Kolibri-1, env/config unchanged). Rollback:
  `build-cudnn/mimirmind.prodbak_8258` (= 331a55e8), script `backup-53415/restore8258.sh`.
- Gate (Kolibri-1 prod env): probe 10/10 vs A, multi-turn texts 8/8 (8k 0.18 s, 28k 0.28 s),
  two-key ISO4 PASS, Pegenaut 105/120 pre = post (0 regressions), 0 illegal.
- Claude Code via Bifröst (inventory 4-bug task, ~12.3k-token prompt): before = loop on duplicate
  `call_0` ids ("[Tool use interrupted]"); after = solved, 18 turns, 82 s (188 s with proxy-rewritten
  ids on 331a55e8). Turn 2 cached 12256 of 12835 (before 1336 -> 19-25 s re-prefill), because the
  Kolibri template's thinking flag no longer flips between turn 1 and the tool loop.

## 2026-12-26 17:25 — 5.34.15.5 identical-prompt resend resumes the warm slot (commit 84991bd) — GB10 prod

- Binary 379aacec tested in a swap window; prod restored to ee54f404 afterwards.
- Before: a prompt fully contained in a resident slot (LCP == prompt length: client retry,
  regenerate, stream-then-blocking resend) was skipped by `findWarmSlot` -> full cold prefill.
  After: back off to LCP-1 and recompute the last prompt token (vLLM behaviour).
- Kolibri-1 resend: 8.6k-token prompt (14 Claude Code tools) 17.5-18.1 s -> 1.0 s (cached 8589);
  15.9k Claude Code history 35.3-35.8 s -> 4.65 s (cached 15933).
- Gate: probe 10/10 vs A, multi-turn texts 8/8, ISO4 PASS, Pegenaut 105/120 pre = post
  (0 regressions), 0 illegal.
- Text: 8.6k case identical cold vs warm; 15.9k case identical for ~60 tokens, then a greedy
  near-tie flips (single-token T=1 recompute of the last prompt token vs inside a prefill chunk;
  KV rows [0, L-1) are the same). Same non-batch-invariance class as vLLM prefix caching.
- Side finding (pre-existing on ee54f404, not this change): with stream:true the text after a
  `<` is held back and dropped on finish=length (blocking 417 chars, stream 204, cut before
  `qty <= threshold`).
- 17:32 LIVE on GB10 prod: binary 379aacec (env/config unchanged). Rollback:
  `build-cudnn/mimirmind.prodbak_534155` (= ee54f404), script `backup-53415/restore534155.sh`.
  Live verify: probe 10/10 vs A, hugin running, 0 illegal.

## 2026-12-26 17:55 — 8.25.10 SSE stream no longer drops text after a '<' (commit abca0a4) — GB10 prod

- Binary 5a0d21ff tested in a swap window; prod restored to 379aacec afterwards.
- Cause: `ResponseCleaner::safeEmitLen` held everything from the last '<' until a '>' arrived
  (meant for split "<think>"/"<|WORD_start|>" markers), and the held tail was never flushed at
  end of stream. Any answer with `a < b` / `qty <= x` lost its rest over SSE, for finish=stop and
  finish=length alike (before: 122/219, 14/250, 203/394 chars streamed vs blocking).
- Fix: hold only while the tail can still become such a marker; `ResponseCleaner::flush()` at end
  of stream routes the held tail through the tool-call detector / held-content / UTF-8 flush.
- Gate: stream == blocking 7/7 (plain and with 14 tools, stop and length, '<'-leading HTML,
  tool call, 15.9k Claude Code history); probe 10/10, multi-turn texts 8/8, ISO4 PASS,
  Pegenaut 105/120 pre = post (0 regressions), 0 illegal. Harness `backup-53415/streampar.py`.
- 18:02 LIVE on GB10 prod: binary 5a0d21ff (env/config unchanged). Rollback:
  `build-cudnn/mimirmind.prodbak_82510` (= 379aacec), script `backup-53415/restore82510.sh`.
  Live verify: probe 10/10 vs A, hugin running, 0 illegal.

## 2026-12-26 18:50 — 8.25.9 streamed Hermes tool calls + stream usage (commit 824102b) — GB10 prod

- Binary af1f5082 tested in a swap window; prod restored to 5a0d21ff afterwards.
- Before: a streamed tool call arrived as one chunk after the closer (1413-token Write: first
  byte at 69.8 s = end of decode) and `usage.completion_tokens` was 0 for tool-call streams.
- After (Kolibri-1, Hermes JSON): the call is announced (id + name) once the name is decoded,
  then the arguments stream raw. Read call: 13 fragments, first at 0.52 s of 1.00 s; 60-line
  Write: 787 fragments, first at 0.53 s of 29.96 s. completion_tokens == blocking in 10/10.
- max_tokens mid-call: the streamed arguments stay unclosed and finish_reason is "length"
  (blocking returns no call), so a client never executes half a Write.
- Stream == blocking 10/10 (text exact; tool-call arguments JSON-equal; the stream keeps the
  model's raw spacing). 0 streamed-vs-parsed mismatch warnings. Probe 10/10, multi-turn texts
  8/8, ISO4 PASS, 0 illegal. Pegenaut 106 -> 105: `ragX_de_on_en.fact` answers "1,2 Kilogramm"
  instead of "1,2 kg" (regex wants "kg"); a freshly started server answers "Kilogramm" on the
  old binary too (8.25.10 gate post on 5a0d21ff), so not a regression of this change.
- Side finding: the tool-call grammar triggers on `<function=` (Qwen XML), so it never fires for
  Kolibri's Hermes JSON calls; matches vLLM for tool_choice auto (no constraint there either).
- 18:53 LIVE on GB10 prod: binary af1f5082 (env/config unchanged). Rollback:
  `build-cudnn/mimirmind.prodbak_8259` (= 5a0d21ff), script `backup-53415/restore8259.sh`.
  Live verify: probe 10/10 vs A, hugin running, 0 illegal.
- 18:56 Claude Code via Bifröst on af1f5082 (inventory 4-bug task): solved, tests OK, 18 turns,
  83.6 s (82 s on ee54f404). Every tool_use block now arrives as progressive input_json_delta
  (Read 22, Bash 8-16, the two Edits 195 / 213 fragments) instead of one; message_delta
  output_tokens 21-225 per turn (was 0); 0 "[Tool use interrupted]", 0 mismatch warnings.
  Turn 2+ cached all but the new tail (e.g. 12256 of 12835). Turn 1 26.4 s = cold 12k prefill
  (first request after deploy).

## 2026-12-26 19:10 — Pegenaut check: `ragX_de_on_en.fact` accepts "Kilogramm" (harness only)

- `futhark-test/pgcheck.py` (Spark only, backup `pgcheck.py.bak_kgfix`): fact regex
  `1[.,]2\s?kg` -> `1[.,]2\s?(kg|Kilogramm)\b`. Kolibri answers "1,2 kg" or "1,2 Kilogramm"
  depending on server state (fresh server = "Kilogramm", 7 of 40 stored runs), which flipped the
  baseline between 105 and 106 and showed up as a false regression in gates.
- Survey of all 40 stored runs: no other fact check fails on wording; the remaining misses are
  real (German answers to English questions in ragEN_temp / chatEN_expl / chatEN_date, derails,
  off-topic answers, chatDE_name / chatDE_who identity).
- Rejudged: g8259 pre/post, g82510 pre/post, flaky1/2 all 106/120, 0 regressions.
  New Kolibri-1 baseline: 106/120.

## 2026-12-26 20:40 — kolibri1 warm-slot resume across the SWA window gives garbage; warm slot OFF on prod

- Found while measuring 7.4.4.6: an identical resend of a Pegenaut RAG prompt (LCP == prompt,
  5.34.15.5 path) answered a different question; a resume at 301 answered with the system text.
- Deterministic shape (same binary af1f5082, single stream, `threshold.py`): resume a warm slot
  at 460 and prefill to end 503 -> identical to cold; to end 520+ -> wrong, non-deterministic
  ("1111...", "eineinein...", answer to another question). Kolibri-1 SWA window = 513, so the bad
  case is a resumed prefill chunk (offset > 0) whose queries straddle position 513. Cold prefill
  (chunk at 0, then at 512) is always correct. The identical-resend failure is a follow-on: it
  reads KV that an earlier bad resume wrote.
- Ruled out: slot compaction (slab path has no shared pool), SWA ring (slab is linear), prefill
  kernel window mask (base per-query kernel, nQPerKv=12 so no GQA/TC variant), cuDNN buckets,
  scalar staging ring. Env bisect (one knob per restart, 8 probes each): `MIMIRMIND_ATTN_CUDNN=0`
  6/8 bad, `MIMIRMIND_KOLIBRI_MOE_GROUPED_MIN_T=0` 5/8, `MIMIRMIND_DEVICE_ALLOC=0` 3/8 -> none of
  them is the cause. Remaining suspects: SWA-layer prefill at offset > 0 (K/V write + RoPE or the
  base prefill kernel). Root cause open.
- 20:38 prod mitigation (user go): `prod_kolibri_cap16.env` MIMIRMIND_ATTN_WARM_SLOT=1 -> 0
  (backup `prod_kolibri_cap16.env.prodbak_warmslot`), same binary af1f5082. Verify: threshold
  probe 6/6 and ragDE_rate resend 2/2 identical to cold, 0 warm hits, 0 illegal, hugin running.
  Cost: follow-up turns on kolibri1 prefill the whole prompt again (TTFT of 5.34.15 lost).
- The ragDE_rate misses in the 7.4.4.6 prompt runs (f5a/f5c, "Hallo Stefan, ich bin Pegenaut,
  dein") were this bug, not the prompt.

## 2026-12-26 21:08 — 5.34.15.6 root cause + fix: host embedding write races the previous prefill chunk (slab)

- Stage dumps (debug-only binary, rows 440-530, cold P vs warm P on identical tokens): the warm
  resume runs as two forwards, [460,512) T=52 and [512,521) T=9. Layer-0 input of the second one
  has row norms ~500 (embeddings 15-58); rows 460-511 match cold exactly. Not KV, not attention.
- Cause: `SlabDecodeStepper::prefillSlot` embeds on the HOST straight into xBufP (unified
  memory). A non-final chunk returns without a sync, and T <= 256 is not drained per block, so
  the previous chunk's 50 blocks were still running on xBufP and overwrote the new embeddings.
  Cold prefill starts with a full 512 chunk (drained per block), so it never hit; the 513 SWA
  window was a coincidence, the real edge is the chunk boundary 512. Same host write in
  `prefillRagged`.
- Fix: `_ops.flush()` before the host embedding in prefillSlot and prefillRagged (returns at
  once after a readback). Gate on GB10 (binary 1f84b0b8, warm slot ON): seq P/P' 9/9 correct
  (was 8/8 garbage), threshold sweep 7/7 + repeat 8/8 SAME, resend 2/2 incl. LCP 548, parallel
  x2: no garbage (6/6 + 2/6 SAME; the 4 DIFFs are "Das Funkmodul RX-47" vs "Das RX-47", both
  correct, cold flips the same way with batch composition). Pegenaut old 106/120 and 108/122,
  0 regressions vs g8259_post; fixed5 116/116, 0 regressions vs p74446c_f5b. 88 warm hits,
  0 illegal. Not deployed (prod still af1f5082, warm slot off).
- 21:21 LIVE on GB10 prod: binary 1f84b0b8 + `MIMIRMIND_ATTN_WARM_SLOT=1` again. Rollback:
  `build-cudnn/mimirmind.prodbak_53156` (= af1f5082) + `prod_kolibri_cap16.env.prodbak_53156`
  (warm slot 0), script `backup-53415/restore53156.sh`. Live verify: seq P/P' 9/9 correct, resend
  2/2 incl. LCP 548, 9 warm hits, 0 illegal, hugin running.

## 2026-12-27 — 7.4.4.6 Pegenaut answer language: prompt fix v2 measured (harness only, no engine change)

- The 2026-11-22 language-rule fix is not in Pegenaut (f2594a9) and alone no longer gives English
  answers. Two more German triggers: the date line suffix "(time zone Europe/Berlin)" and the
  German RAG block/labels (`rag-context`, Quelle/Seite/<KONTEXT>) for an English UI.
- Pegenaut probe, kolibri1, greedy: current templates 106/120 and 108/122. fixed3 (no time zone)
  111/120, fixed3o (offset) 111/118, fixed4 (English RAG block for all UIs) 111/112 but ragDE_power
  regresses. fixed5 (RAG block + labels follow the UI locale) 113/114, 116/116, 113/114 and
  116/116 on prod 5.34.15.6: 10 improvements (ragEN_temp, ragEN_price, qaEN_vendor, chatEN_expl);
  the only flagged item, chatDE_name, is a correct short German answer. The 113/114 misses were
  the 5.34.15.6 engine bug.
- Revised handoff v2 written (Synaipse handoffs/pegenaut); sending it is the user's call. Rune
  7.4.4.5 stays parked.

## 2026-12-27 14:13 — 8.25.11 leading `<think>` stripped from reasoning_content (commit 2969d48) — GB10 prod

- Kolibri-1 with `enable_thinking:true`: its Jinja template pre-opens `<think>` only when
  thinking is off, so the model writes the opener itself and it landed in `reasoning_content`.
  The cleaner now drops one leading opener (streaming and blocking), like vLLM's Qwen3 parser.
- Gate (binary 2d5fd63b): thinkprobe old 1/4 -> new 4/4 (stream == blocking, thinking-off and
  finish=length unchanged); SSE anchor kolibri1 IDENTICAL; Pegenaut old 106/120 and fixed5
  116/116, 0 regressions; 0 illegal. Text path only, no compute change.
- LIVE 14:13: binary 2d5fd63b, env unchanged (warm slot 1). Rollback:
  `build-cudnn/mimirmind.prodbak_82511` (= 1f84b0b8), script `backup-53415/restore82511.sh`.
  Live verify: thinkprobe 4/4, seq P/P' correct (cached 460), 0 illegal, hugin running.

## 2026-12-27 20:18 — 8.25.12 Hermes JSON grammar for tool_choice required + 8.25.14 dialect-aware salvage (commits 3e6ea83, b4b0a22) — GB10 prod

- 8.25.12: with `<tool_call>\n` prefilled (required / named tool) the Hermes JSON call is forced
  to `{"name": <offered>, "arguments": <schema>}` + `\n</tool_call>` (xgrammar FromJSONSchema +
  Concat). Hermes `auto` now runs without a grammar (the XML TagDispatch never fired on JSON).
- 8.25.14: the salvage re-decode prefills `<tool_call>\n` and uses the Hermes grammar on Hermes
  models instead of the XML opener; XML models unchanged. GenerateParams in its own header.
- Gate (binary 75e32d86): forced tool calls 6/6 (old binary also 6/6 on these prompts, calls
  identical: a guarantee, not a measured fix); 18 tool cases and all email-summary cases
  (3-mail thread in Pegenaut format, long mail, thread with tools, follow-up) byte-identical old
  vs new, blocking and stream; auto write_file decode 32.5 tok/s old and new; thinkprobe 4/4; SSE
  anchor IDENTICAL; Pegenaut old 106/120 and fixed5 116/116, 0 regressions; 0 illegal. Salvage
  could not be provoked on Kolibri (it calls tools directly), covered by a unit test.
- Pre-existing, not a regression: a greedy resend of the same prompt (stream right after blocking)
  resumes from the warm slot and words the summary differently; both versions carry the same facts.
- LIVE 20:18: binary 75e32d86, env unchanged. Rollback `build-cudnn/mimirmind.prodbak_82514`
  (= 2d5fd63b), script `backup-53415/restore82514.sh`. Live verify: Laya /v1/systemone unchanged,
  email summaries byte-identical to the gate run, forced 6/6, thinkprobe 4/4, 13 warm hits,
  0 illegal, hugin running. Probes: backup-53415/{emailprobe,reqprobe,salvprobe,layacheck}.py.
