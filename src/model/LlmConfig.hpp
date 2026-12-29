// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling

#pragma once

#include "core/gguf/GgufReader.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mimirmind::model {

using ::mimirmind::core::gguf::GgufReader;
using ::mimirmind::core::gguf::GgufTensor;
using ::mimirmind::core::gguf::MetadataValue;
using ::mimirmind::core::gguf::GgmlType;
using ::mimirmind::core::gguf::GgufArray;
using ::mimirmind::core::gguf::GgufValueType;
using ::mimirmind::core::gguf::typeInfo;

/**
 * Architecture-agnostic config for a decoder-only LLM stored in GGUF.
 * Works for any architecture that exposes the standard llama.cpp metadata
 * keys (gemma, gemma2, gemma3, gemma4, llama, mistral, qwen2, phi3, ...).
 * The `architecture` field disambiguates downstream code paths that care
 * about per-arch quirks (Gemma 3 sliding window, Llama RoPE scaling, ...).
 *
 * Required keys throw if missing; optional keys fall back to sensible
 * defaults and are logged at INFO so it's visible *which* defaults
 * kicked in.
 *
 * Reference: github.com/ggerganov/llama.cpp src/llama-model.cpp.
 */
struct LlmConfig {
    std::string architecture;

    // Whether the model's chat template actually uses a <think> reasoning
    // block. nullopt = unknown -> the chat encoder falls back to its
    // <think>-token-presence heuristic (unchanged for GGUF and any model
    // whose dir was not probed). Set false for models that ship the <think>
    // token in vocab but never use it in their template (Qwen3-Coder-Next):
    // injecting the empty pre-closed block into their generation prompt is
    // out-of-distribution and yields degenerate output (bare <tool_call> +
    // early EOS).
    std::optional<bool> templateUsesThink{};

    // Whether the model renders tool DEFINITIONS as structured XML
    // (<function><name>…<parameters><parameter>…, Qwen3-Coder-Next) rather than
    // qwen3.6's `tool | tojson`. nullopt = unknown -> the chat encoder uses the
    // qwen3.6 JSON form (unchanged for GGUF / unprobed models). Set from the
    // checkpoint's chat_template.jinja at load. Feeding a structured-XML model
    // the JSON form (or vice versa) breaks auto-mode tool calling — the model
    // emits a bare ```json/```html body instead of a parseable <tool_call>.
    std::optional<bool> toolDefsStructuredXml{};

    // The model's own Jinja chat_template, stored verbatim for the opt-in
    // JinjaChatTemplate renderer (8.24): from GGUF `tokenizer.chat_template`
    // or the HF `chat_template.jinja`. Empty when the model ships none.
    std::string chatTemplate;

    // Server-decided opt-in for the Jinja renderer (8.24.4). Default OFF ->
    // behaviour identical to the hardcoded ChatTemplate encoders; the encode
    // path falls back to them when this is off, the template is empty, or a
    // render/parse error occurs. Flipped per-model once its prompt-token parity
    // is proven (8.24.5/8.24.6). Ops override: MIMIRMIND_ENABLE_JINJA.
    bool enableJinja{false};

    // Server-decided tool-call PARSER selection (8.25.4). Empty -> auto-detect
    // from the architecture (chat-style + tool-format) via
    // ToolCallParserRegistry::resolve; a non-empty name (per-model
    // config.serve.json tool_call_parser) pins a specific registered parser
    // ("qwen3-coder-xml" / "hermes" / "gemma"). Never a user/request toggle.
    std::string toolCallParser{};

    // Required — throws if missing from metadata.
    std::uint32_t blockCount        {0};
    std::uint32_t contextLength     {0};
    std::uint32_t embeddingLength   {0};
    std::uint32_t feedForwardLength {0};
    std::uint32_t headCount         {0};
    std::uint32_t headCountKv       {0};

    // Optional — defaults applied + logged.
    std::uint32_t keyLength         {0};        // 0 = derive embedding/head_count
    std::uint32_t valueLength       {0};        // 0 = same as keyLength
    std::uint32_t keyLengthSwa      {0};        // SWA-layer key length (Gemma 4)
    std::uint32_t valueLengthSwa    {0};        // SWA-layer value length (Gemma 4)
    float         rmsNormEps        {1e-6F};

    // 8.19.7: model-recommended sampling truncation (HF generation_config
    // .json top_p/top_k). The server applies these ONLY when a request asks
    // for sampling (temperature > 0) without its own top_p/top_k — matching
    // vLLM's generation-config-backed defaults. Untruncated sampling of a
    // model that ships top_k=20/top_p=0.95 (qwen3.6) produces tail garbage:
    // foreign tool markup, degenerate call arguments. Neutral values mean
    // "checkpoint shipped no recommendation" (GGUF path, older exports).
    float         samplingTopPDefault {1.0F};
    std::uint32_t samplingTopKDefault {0};
    // 5.x: model-recommended TEMPERATURE from generation_config.json, set ONLY
    // when the checkpoint ships do_sample=true. The non-thinking anti-loop
    // sampling floor lifts a greedy request to this (+ the top_p/top_k above) so
    // the escape values are model-declared, not hardcoded per-arch in the server
    // (vLLM reads the same field). 0 = no recommendation => floor is a no-op.
    float         samplingTempDefault {0.0F};
    // 5.x: CAP on the non-thinking answer-floor temperature lift. 0 = the lift is
    // OFF (a greedy answer stays greedy — temp 0 — and the repetition/frequency
    // penalties below carry loop-protection). This is per-(machine,model) config,
    // NOT a server constant: on a small-active model (qwen3.6 3B-A) lifting a
    // greedy tool-answer to temp>0 garbles the formatting, so its profile keeps
    // this 0; a checkpoint that still loops under penalties can re-enable a hot
    // cap (e.g. 0.7) via its HW-fingerprint model overlay. Ops override:
    // MIMIRMIND_ANSWER_FLOOR_TEMP_CAP.
    float         answerFloorTempCap {0.0F};

    // 5.31: model-recommended THINKING sampling — distinct from the generic
    // generation_config sampling above. A checkpoint's generation_config.json
    // ships ONE do_sample temperature (qwen3.6: 1.0) that the vendor's model
    // card OVERRIDES for reasoning (Qwen3 thinking preset: temp 0.6, top_p 0.95,
    // top_k 20; explicitly NOT the generic 1.0). The thinking floor blindly
    // reused samplingTempDefault=1.0, which is too hot for a small-active model's
    // long reasoning chain -> the chain drifts and derails (measured: temp 1.0
    // thinking runs go off-topic mid-chain on qwen3.6 3B-A). These carry the
    // vendor's THINKING recommendation per-(machine,model) via the HW-fingerprint
    // overlay, taking priority over generation_config in the thinking floor.
    // 0 / 1.0 / 0 (unset) = fall back to samplingTempDefault/TopP/TopK, then to
    // the generic anti-degeneration values in the handler. Ops override:
    // MIMIRMIND_THINKING_TEMP / _TOP_P / _TOP_K.
    float         thinkingTemp {0.0F};
    float         thinkingTopP {1.0F};
    std::uint32_t thinkingTopK {0};

    // 8.19.11 -> 5.31: server-side HONESTY FLOOR (prepend a "hedge, don't
    // confabulate" system prompt when a request ships NO system and NO tools).
    // DEFAULT OFF: an oracle A/B (2026-09-17, qwen3.6 vs vLLM) showed it makes the
    // model REFUSE long-tail knowledge questions that the un-floored vLLM answers
    // at par — over-refusal is worse than the confabulation it was meant to curb,
    // and grounded/agentic flows (which carry a system prompt or tools) never hit
    // it anyway. Per-(machine,model) via the HW-fingerprint overlay, NOT a server
    // env-default: a checkpoint that genuinely over-confabulates can re-enable it
    // in its overlay. Ops override: MIMIRMIND_HONESTY_FLOOR (0/1) still wins.
    bool          honestyFloor {false};

    // 5.x: server-side repetition-control defaults + anti-loop safety floor, moved
    // out of hardcoded constants in ChatCompletionHandler into per-model config so
    // a model that does not loop is not saddled with another model's tuned
    // penalties. Initialisers reproduce the historical constants (behaviour-neutral
    // default); repetitionPenaltyDefault is also populated from
    // generation_config.json (HF `repetition_penalty`) when present. penaltyWindow
    // is a token-count over recent history.
    // 5.31: DEFAULT 0 (was 0.5). A per-token frequency penalty punishes RECURRING
    // tokens — but a list/table answer legitimately repeats structure ("- ", "(",
    // "Roman", years), so a 0.5 penalty made the model DRIFT off the clean list
    // format, truncate early, and even fall into its OWN loop (A/B on the Pegenaut
    // tool-answer path: freq 0.5 -> looping+short; freq ~0 -> full clean list).
    // qwen3.6's generation_config ships NO frequency_penalty, and vLLM defaults it
    // to 0 — so mimirmind was imposing an aggression the model never asked for. The
    // repetition penalty below (1.10, exact-token) stays as the loop guard.
    float         frequencyPenaltyDefault  {0.0F};
    float         repetitionPenaltyDefault {1.10F};
    // 5.x: WIDE default window (was 64). vLLM applies frequency_penalty over the
    // WHOLE output; a narrow window let a NEAR-repetition loop — recurring words
    // spread over a long answer — escape the penalty (measured: 64 → severe
    // rambling ~1/6, up to 38 repeated 5-grams + non-terminating runs; 512 →
    // 0 severe, ≤9). Capped by the per-slot recent history (ServingSession
    // kSlotRecentCap). Ops override: MIMIRMIND_PENALTY_WINDOW.
    std::uint32_t penaltyWindowDefault     {512U};
    // Applied only when the client disabled ALL penalties (leaving greedy with no
    // escape) — a wide window catches long-block / near-repetition loops.
    float         antiLoopRepetition {1.10F};
    // 5.31: DEFAULT 0 (was 0.50) — same reason as frequencyPenaltyDefault: the
    // frequency penalty degrades structured/list answers. If a client disables all
    // penalties, the safety floor now re-applies only the exact-token repetition
    // penalty (1.10), not a frequency penalty.
    float         antiLoopFrequency  {0.0F};
    std::uint32_t antiLoopWindow     {512U};
    // Explicit attention softmax scale (GGUF `<arch>.attention.scale`).
    // 0 = unset → attention uses the default 1/sqrt(head_dim). Qwen3-Next
    // (`qwen35moe`) ships this key; llama.cpp:
    // `kq_scale = f_attention_scale ? f_attention_scale : 1/sqrt(head_dim)`.
    float         attentionScale    {0.0F};
    float         ropeFreqBase      {10000.0F}; // global / full-attention layers
    float         ropeFreqBaseSwa   {10000.0F}; // sliding-window layers (Gemma 3/4)
    // Gemma 4 p-RoPE: fraction of the full-attention head_dim that is rotated
    // (partial_rotary_factor from rope_parameters.full_attention). 1.0 = full
    // rotary. <1 (e.g. 0.25) = only the first partial*head_dim dims rotate, the
    // rest are identity — the "proportional/pruned" RoPE the global layers use
    // for long-context stability. When the checkpoint ships no rope_freqs.weight
    // the backend synthesises the equivalent freq_factors from this.
    float         ropePartialRotaryFull {1.0F};

    // YaRN / rope_scaling long-context extension (roadmap 8.8). Empty type =
    // no scaling (base RoPE). "yarn" → NTK-by-parts freq interpolation applied
    // DYNAMICALLY: only when a request's length exceeds ropeOrigMaxPos, so
    // short/normal prompts stay bit-identical to base RoPE. See compute/YarnRope.hpp.
    std::string   ropeScalingType   {};          // "" | "yarn" | "linear"
    float         ropeScalingFactor {1.0F};      // extension scale (e.g. 4)
    std::uint32_t ropeOrigMaxPos    {0};         // original_max_position_embeddings
    float         ropeBetaFast      {32.0F};     // YaRN high-freq correction
    float         ropeBetaSlow      {1.0F};      // YaRN low-freq correction
    std::uint32_t slidingWindow     {0};        // 0 = disabled (Gemma 3+ uses 4096)

    // Gemma 3/4 sliding-window-attention pattern. Empty = all layers are
    // full attention. Otherwise size == blockCount and entry b is true if
    // block b is SWA, false if it's a global-attention block.
    std::vector<bool> slidingWindowPattern{};

    // Per-layer KV head count. Empty = uniform headCountKv across layers
    // (Qwen / Llama). On Gemma 4 it's typically e.g. 8 for SWA layers and
    // 2 for the (sparser) full-attention layers.
    std::vector<std::uint32_t> headCountKvPerLayer{};

    // MoE (Gemma 4). 0 = dense model (no expert routing).
    std::uint32_t expertCount       {0};        // total experts per block
    std::uint32_t expertUsedCount   {0};        // top-K experts activated per token

    // MoE expert feed-forward lengths + gating scale. Populated when the
    // model ships them (Qwen3-Next `qwen35moe`; also some Gemma 4 MoE).
    // `expertFeedForwardLength` (GGUF `<arch>.expert_feed_forward_length`)
    // is the per-routed-expert intermediate width; `expertSharedFeedForwardLength`
    // (`<arch>.expert_shared_feed_forward_length`) sizes the always-on shared
    // expert. Zero ⇒ derive from `feedForwardLength` at use-site.
    // `expertWeightsScale` (`<arch>.expert_weights_scale`) multiplies the
    // (renormalised top-K softmax) router weights. Zero ⇒ no extra scale.
    std::uint32_t expertFeedForwardLength       {0};
    std::uint32_t expertSharedFeedForwardLength {0};
    float         expertWeightsScale            {0.0F};

    // --- Qwen3-Next / GatedDeltaNet hybrid (qwen35moe) -------------------
    // Linear-attention ("gated delta net") SSM hyperparameters. All zero on
    // non-hybrid archs. GGUF keys `<arch>.ssm.{conv_kernel,inner_size,
    // state_size,time_step_rank,group_count}`. For Qwen3.6-35B-A3B:
    //   conv_kernel=4, inner_size=4096, state_size=128, time_step_rank=32,
    //   group_count=16. See research/qwen3next-gated-deltanet-recon-2026-07-21.
    std::uint32_t ssmConvKernel   {0};  // ssm_d_conv  — causal conv1d width
    std::uint32_t ssmInnerSize    {0};  // ssm_d_inner — = value_dim (H_v*S_v)
    std::uint32_t ssmStateSize    {0};  // ssm_d_state — GatedDeltaNet head_dim
    std::uint32_t ssmTimeStepRank {0};  // ssm_dt_rank — num v-heads (H_v)
    std::uint32_t ssmGroupCount   {0};  // ssm_n_group — num k-heads  (H_k)

    // GatedDeltaNet output-gate activation. The reference RMSNormGated gates the
    // normed core-attn output by `ACT2FN[config.output_gate_type or hidden_act]`
    // (gate). qwen3.6/gemma etc. omit output_gate_type -> silu; qwen4_exp sets
    // "sigmoid". false (=silu) keeps every existing arch bit-for-bit.
    bool          ssmOutputGateSigmoid {false};

    // NextN / MTP speculative-decode head. >0 ⇒ the model appends
    // `nextnPredictLayers` dense-attention MTP block(s) past the main stack
    // (`blk.<blockCount>.nextn.*`). Not executed in the main forward pass;
    // stored here so the spec-decode path (M-Q3N.5+) can find them.
    std::uint32_t nextnPredictLayers {0};

    // --- qwen4_exp (Qwen3.8-Flash-Next) extras (roadmap 5.27) ---------------
    // Same hybrid backbone as qwen3_5_moe PLUS Hyper-Connections (learned multi-
    // stream residual mixing) and PLE per-layer n-gram embeddings (a ~48 GiB FP8
    // sparse lookup, ~16 rows/token, served off-VRAM via mmap in I-4). All
    // default-zero/empty so every other arch is byte-unaffected. Parsed in
    // Qwen3_5MoeConfig for model_type "qwen4_exp"; consumed by Qwen4ExpBackend
    // in I-3 (Hyper-Connections) / I-4 (PLE).
    std::uint32_t              hcCount           {0};   // hyper-connection residual streams (hc_count, e.g. 4)
    std::uint32_t              hcLowrank         {0};   // hyper-connection input-mix bottleneck (hc_lowrank, e.g. 320)
    std::uint32_t              ngramSize         {0};   // n-gram order (e.g. 3)
    std::uint32_t              ngramVocabBase    {0};   // ngram_vocab_size_base
    std::uint32_t              headsPerNgram     {0};
    std::uint32_t              splitNgramParts   {0};
    std::uint32_t              pleEmbedDim       {0};   // PLE embedding width
    std::uint32_t              pleConvKernelSize {0};
    std::vector<std::uint32_t> pleLayerIds       {};    // layers PLE feeds into
    std::string               pleEmbeddingDtype {};    // e.g. "float8_e4m3fn"

    // Interleaved-MRoPE (IMRoPE) dimension sections. Empty on archs without
    // mRoPE. Length 4 when present (Qwen3-Next / Qwen2.5-VL). GGUF key
    // `<arch>.rope.dimension_sections`.
    std::vector<std::int32_t> ropeSections{};

    // Per-layer "is this a recurrent (GatedDeltaNet linear-attention)
    // layer?" mask. Empty = every layer is standard attention (all non-hybrid
    // archs). When present, size == blockCount; entry b is true if block b is
    // a linear-attention layer, false if it's a full (softmax) attention
    // layer. Derived from `<arch>.attention.recurrent_layers` (bool array)
    // when present, else synthesised from `<arch>.full_attention_interval`
    // (default 4) via `(b+1) % interval != 0` — the llama.cpp qwen35moe
    // convention (every `interval`-th layer is full attention).
    std::vector<bool> recurrentLayerPattern{};

    // Gemma 4 "shared KV layers": last N layers reuse an earlier layer's
    // K/V cache instead of computing their own. GGUF key
    // `<arch>.attention.shared_kv_layers`. 0 = every layer computes its
    // own K/V (the historical default we've been assuming).
    // Populated for E4B (=18) and 26B-A4B (=some value); zero elsewhere.
    // Consumers should treat `blockCount - sharedKvLayers` as the
    // "n_layer_kv_from_start" threshold — layers >= this reuse an
    // earlier layer's K/V per the llama.cpp reuse callback
    // `n_kv_from_start - (is_swa(il) ? 2 : 1)`.
    std::uint32_t sharedKvLayers    {0};

    // --- Bienenelfe-1.1 (`kolibri1_1`) sparse attention (roadmap 5.40) -----
    // All empty / zero on every other arch, so they are byte-unaffected.
    //
    // `kvSourceLayer`: empty = every layer owns its K/V. Otherwise size ==
    // blockCount and entry b is the layer whose K/V cache block b attends over
    // (== b for a layer that projects and writes its own K/V). Unlike Gemma 4's
    // suffix-based `sharedKvLayers`, the map is arbitrary (Bienenelfe-1.1: 9,14,49
    // read layer 4; 34,39,44 read layer 29).
    std::vector<std::uint32_t> kvSourceLayer{};
    // `sparseAttentionPattern[b]` = block b is an `indexed_attention` layer
    // (NoPE, attends to sinks + recent + indexer top-k). `indexerPattern[b]` =
    // block b runs the coarse block selection and hands its pool on to the
    // following reindexers (the other sparse layers re-run only the fine step).
    std::vector<bool> sparseAttentionPattern{};
    std::vector<bool> indexerPattern{};
    std::uint32_t indexTopK        {0};  // fine-selected tokens per query (2048)
    std::uint32_t indexPoolSize    {0};  // coarse pool in tokens (16384)
    std::uint32_t indexBlockSize   {0};  // coarse block = key-mean group (16)
    std::uint32_t indexLocalTokens {0};  // always-attended recent tokens incl. self (128)
    std::uint32_t indexSinkTokens  {0};  // always-attended leading tokens (8)
    std::uint32_t indexRouteHeads  {0};  // query heads of KV group 0 that score (12)
    // `kv_cache_qat`: sparse-layer K/V, routing queries and block keys are
    // rounded to NVFP4 (group 16) in the forward, as in training.
    bool          sparseKvNvfp4Round {false};
    // Leading dense SwiGLU layers in front of the MoE stack (`mlp_only_layers`
    // = [0, n)), with their own intermediate width. 0 = all layers MoE.
    std::uint32_t denseLeadLayers            {0};
    std::uint32_t denseLeadFeedForwardLength {0};

    // Gemma 4 final-logit softcap. GGUF key
    // `<arch>.final_logit_softcapping`. When > 0 the sampler applies
    // `cap * tanh(logit / cap)` to the output logits before penalties,
    // temperature scaling, and softmax — matches llama.cpp's placement
    // inside the compute graph (`src/models/gemma4.cpp`). Argmax-invariant,
    // so greedy decode is unaffected in bit-identical terms; sampling
    // (temperature > 0) picks a strictly different distribution shape.
    // Attention-logit softcap (Gemma 2) was dropped in Gemma 4 — no
    // corresponding field here. Populated for gemma4 (typically 30.0);
    // zero for archs that don't declare the key.
    float         finalLogitSoftcap {0.0F};

    [[nodiscard]] std::uint32_t headDim() const noexcept {
        if (keyLength > 0) {
            return keyLength;
        }
        return headCount > 0 ? embeddingLength / headCount : 0;
    }

    /// Effective attention softmax scale for a given head_dim. Returns the
    /// explicit `attentionScale` when the model ships it (>0), else the
    /// conventional `1/sqrt(head_dim)`. Matches llama.cpp's kq_scale pick.
    [[nodiscard]] float attentionScaleFor(std::size_t headDim_) const noexcept {
        if (attentionScale > 0.0F) {
            return attentionScale;
        }
        return headDim_ > 0
                   ? 1.0F / std::sqrt(static_cast<float>(headDim_))
                   : 0.0F;
    }

    /// Per-layer head_dim. For Gemma 4 returns `keyLengthSwa` on SWA
    /// layers and `keyLength` (full) on global-attention layers. For
    /// every other arch (uniform attention) it just returns `headDim()`.
    [[nodiscard]] std::uint32_t headDim(std::size_t blockIdx) const noexcept {
        if (blockIdx < slidingWindowPattern.size() && keyLengthSwa > 0) {
            return slidingWindowPattern[blockIdx] ? keyLengthSwa : keyLength;
        }
        return headDim();
    }

    /// Per-layer KV head count. Reads `headCountKvPerLayer[blockIdx]` if
    /// the model ships a per-layer array, else falls back to the global
    /// `headCountKv` value.
    [[nodiscard]] std::uint32_t headCountKvFor(std::size_t blockIdx) const noexcept {
        if (blockIdx < headCountKvPerLayer.size()) {
            return headCountKvPerLayer[blockIdx];
        }
        return headCountKv;
    }

    /// Layer whose K/V cache block `blockIdx` reads (itself unless the
    /// Bienenelfe-1.1 `kvSourceLayer` map points elsewhere).
    [[nodiscard]] std::size_t kvSourceFor(std::size_t blockIdx) const noexcept {
        return blockIdx < kvSourceLayer.size() ? kvSourceLayer[blockIdx] : blockIdx;
    }

    /// True iff block `blockIdx` projects and stores its own K/V.
    [[nodiscard]] bool ownsKv(std::size_t blockIdx) const noexcept {
        return kvSourceFor(blockIdx) == blockIdx;
    }

    /// True iff block `blockIdx` is a sparse (`indexed_attention`) layer.
    [[nodiscard]] bool isSparseAttentionLayer(std::size_t blockIdx) const noexcept {
        return blockIdx < sparseAttentionPattern.size() &&
               sparseAttentionPattern[blockIdx];
    }

    /// True iff block `blockIdx` is a leading dense-FFN layer.
    [[nodiscard]] bool isDenseLeadLayer(std::size_t blockIdx) const noexcept {
        return blockIdx < denseLeadLayers;
    }

    /// True iff block `blockIdx` is a GatedDeltaNet linear-attention layer.
    /// False for every layer on non-hybrid archs (empty pattern).
    [[nodiscard]] bool isRecurrentLayer(std::size_t blockIdx) const noexcept {
        return blockIdx < recurrentLayerPattern.size() &&
               recurrentLayerPattern[blockIdx];
    }

    /// True iff this is a hybrid arch with at least one recurrent
    /// (linear-attention) layer — i.e. the SSM path is active.
    [[nodiscard]] bool isHybridRecurrent() const noexcept {
        return !recurrentLayerPattern.empty();
    }

    /// GatedDeltaNet dims, derived from the SSM hyperparameters. All return
    /// 0 on non-hybrid archs. `ssmConvDim` is the depthwise-conv channel
    /// count `key_dim*2 + value_dim = d_inner + 2*n_group*d_state` (the
    /// `ssm_conv1d.weight` dim[1]).
    [[nodiscard]] std::uint32_t ssmHeadDim()   const noexcept { return ssmStateSize; }
    [[nodiscard]] std::uint32_t ssmNumKHeads() const noexcept { return ssmGroupCount; }
    [[nodiscard]] std::uint32_t ssmNumVHeads() const noexcept { return ssmTimeStepRank; }
    [[nodiscard]] std::uint32_t ssmConvDim()   const noexcept {
        return ssmInnerSize + 2U * ssmGroupCount * ssmStateSize;
    }

    /// Recurrent SSM state elements per linear-attention layer per sequence:
    /// the `[head_dim, head_dim]` memory matrix per v-head, i.e.
    /// `S_v * S_v * H_v = ssm_d_state^2 * ssm_dt_rank`. For 35B-A3B this is
    /// 128*128*32 = 512Ki floats = 2 MiB (F32) per linear layer per sequence.
    /// Used to size the SSM state pool (M-Q3N.3). Zero on non-hybrid archs.
    [[nodiscard]] std::size_t ssmStateElemsPerLayer() const noexcept {
        return std::size_t{ssmStateSize} * ssmStateSize * ssmTimeStepRank;
    }

    /// Causal-conv rolling state elements per linear-attention layer per
    /// sequence: `(conv_kernel - 1) * conv_dim`. Zero on non-hybrid archs.
    [[nodiscard]] std::size_t ssmConvStateElemsPerLayer() const noexcept {
        return ssmConvKernel == 0
                   ? 0
                   : std::size_t{ssmConvKernel - 1U} * ssmConvDim();
    }

    /// KV-cache bytes required per newly-decoded token, summed across
    /// all layers. Formula: `sum_{b=0..blockCount-1} 2 * n_kv(b) * head_dim(b) * dtypeBytes`
    /// where the leading `2` covers K + V. Respects per-layer variations
    /// (Gemma 4 mixed SWA/full head_dim, per-layer n_kv).
    ///
    /// `dtypeBytes` is the size of one element in the runtime KV dtype:
    ///   4 = F32 (current default)
    ///   2 = FP16 (M10.2 Phase 0)
    ///   1 = Q8_0 approximation (per-element cost incl. block scale is
    ///       closer to 1.0625 for GGUF-Q8_0; caller should round up when
    ///       using this for capacity planning)
    ///
    /// Used by BatchCapacityProbe to estimate memory-limited batch size
    /// and by KvCache to size preallocations. Never throws.
    [[nodiscard]] std::size_t kvBytesPerToken(std::size_t dtypeBytes = 2) const noexcept {
        std::size_t total = 0;
        for (std::size_t b = 0; b < blockCount; ++b) {
            // Shared-KV consumers (Bienenelfe-1.1) still count: KvCache sizes a
            // slot per layer today. Drop them here only together with the
            // allocation (roadmap 5.40.6 capacity lever).
            const std::size_t nKv = headCountKvFor(b);
            const std::size_t hd  = headDim(b);
            // 2 = K + V. Per-block product cannot exceed a few KB even for
            // the largest models, so plain size_t multiplication is safe.
            total += 2U * nKv * hd * dtypeBytes;
        }
        return total;
    }

    /// Populate from the reader's metadata. Throws on missing required
    /// keys; logs every value found at INFO.
    void parseFromGguf(const GgufReader& reader);
};

} // namespace mimirmind::model