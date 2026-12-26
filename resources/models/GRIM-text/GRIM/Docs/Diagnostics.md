# Diagnostics & Telemetry

## RMSNorm expected output
$$\text{expected\_output\_rms} = \frac{\text{input\_rms} \cdot \gamma_{\text{rms}}}{\sqrt{\text{input\_rms}^2 + \epsilon}}$$

Not just `gamma_rms`. With small Xavier-init embeddings (rms ≈ 0.006), epsilon contributes ~20%.

## Hidden-state observation boundary
Hidden-state diagnostics must observe the live LM-head input tensor inside the active forward/autograd boundary. Use `liveLmHeadInputOrNull()` to select the adapter output, final normalized hidden states, atom-gap states, or encoder output in executed-input order. Do not recreate durable TrainingState snapshots such as `cached_encoder_output`; they turn current-forward observations into stale global mailboxes. Runtime inference consumers copy logits from `GenerationState::forward_outputs.logits_tensor` before `GenerationState::forward_outputs.clear()`; hidden-state observations must come from live intermediates in the same boundary.

`LMHeadLayer::forward` writes the live LM-input tensor (when it had to materialize one) directly into the active `ModelForwardOutputs` sink alongside `logits_tensor`. Hidden-state diagnostics must read that live Category 1 state inside the same boundary; do not reintroduce wrapper/adopter handoffs or durable mailboxes.

`RhoDiagnostic` now emits two boundary-specific equation logs from `processBatch()`: `RHO_BUILDUP_EQUATION_PRE_BACKWARD` after forward/loss assembly and before `executeAutogradBackward()`, and `RHO_BUILDUP_EQUATION` after backward returns. The pre-backward emission is log-only and must not overwrite telemetry `last_obs[]`; the post-backward emission remains the telemetry-writing path.

`processBatch()` also emits explicit chronology breadcrumbs around the shared training graph: `EXPLICIT_TRAINING_FORWARD_COMPLETE` immediately after `Forward::executeModelForward(...)` returns, and `EXPLICIT_TRAINING_BACKWARD_COMPLETE` immediately after `executeAutogradBackward(...)` returns. These exist specifically to disambiguate the pre-forward `ForwardPass: BATCH_TARGET_DIST` payload summary from the real forward/backward boundaries in `training_<session>.log`.

## Logit-scale population
`LOGIT_SCALE_EQUATION` computes both actual `logit_std` and expected `logit_std` over the same LM-valid target rows: positions where `BatchPayload.target_ids[pos] >= 0`. The required count is `BatchPayload.lm_valid_tokens`; diagnostics must derive concrete row indices from `target_ids` and fail if the counted positions disagree with `lm_valid_tokens`. Do not use a contiguous prefix of the rectangular `[batch_size * max_seq_len]` buffer, and do not include padding/final-position/execution-slot-masked rows. The expected formula uses `h_rms_rms = sqrt(mean_t(rms(h_t)^2))`, not arithmetic `h_rms_mean`, because it is a variance estimate. The weight term must be measured on the executed LM-head effective matrix `W_eff`, not raw durable `W_lm`: if forward applies token-type gating, diagnostics must apply the same transform before computing `W_rms_rms`, otherwise the expected std is inflated (for the default quarter-subspace token gate the raw-vs-effective mismatch is an exact 2x at init).

Logit diagnostics must receive the live logits tensor explicitly before the Phase2 training batch boundary clears the active `forward_outputs` / `loss_state` step owners. Do not add `TrainingState` logits caches or read logits through durable `cached_*` fields.

## LM-head GEMM equation tracing
`ENABLE_GEMM_EQUATION_LOGS` in `Shared/VerboseLogging.hpp` enables focused LM-head GEMM tracing when the BatchLogTape accepts `Debug` and `skipThisPass()` is false. The diagnostic implementation lives in `Shared/TensorContract/LMHeadGemmDiagnostics.{hpp,cu}`; production LM-head and matmul code should only call its narrow hook functions. Forward emits `[LM_HEAD_GEMM_EQUATION]` around `logits = lm_input @ W_eff^T`, including the executed readout order, actual GEMM geometry, sampled `lm_input` / `W_eff` / logits min-max-RMS, `W_eff` row-mean residual, and expected-vs-actual logit RMS. The `sample_shape` fields are bounded diagnostic prefixes (`lm_input` rows capped at 128, `W_eff` rows capped at 512, logits prefix capped at 64x256); use `lm_input_actual_shape`, `logits_actual_shape`, and clamp booleans in the `GEOMETRY` line when determining whether a pass is a full training batch or an autoregressive generation prefill. Backward emits `[LM_HEAD_GEMM_BACKWARD_EQUATION]` plus grad-flow stats for `grad_logits`, `grad_lm_input`, and `grad_W_eff` before the token-type mask propagates the weight gradient. `ENABLE_GRADFLOW_LOGS` is the master compile-time gate for every `[GRADFLOW]` probe, including these forced LM-head samples; it must also be enabled before BatchLogTape Debug/Trace levels or `GRIM_GRADFLOW_THRESHOLD` can activate grad-flow work. Use this path for Issue #132 / early hidden-state alignment collapse investigations.

## Per-step batch geometry
Diagnostics must use the Phase1-authored `BatchPayload` for `batch_size`, `max_seq_len`, `total_tokens`, sequence lengths, and LM valid-token counts. Authored fixed-shape capacity lives in `HyperparameterGroupings.hpp::trainingFixedShapeHP()` / `LanguageModelConfig`; actual allocation capacity lives in Tensor shapes. `TrainingState` must not mirror current-batch geometry (`cached_batch_size` / `cached_seq_len` / `cached_valid_tokens`) or authored capacity (`batch_size`, `max_cached_seq_len`, `max_cached_tokens` / `max_logit_tokens`) as shadow state.

## Kernel timing
Use CUDA events (`cudaEventRecord` / `cudaEventElapsedTime`) — not `cudaStreamSynchronize` wall-time. Sync timing includes draining prior pipeline work.

## Inference sample cadence
`training/Diagnostics/DiagnosticInference.cu` runs the training-time sample generator only when `training.config.inference_diagnostic_enabled=true` and `optimizer_step % training.config.inference_diagnostic_interval == 0`. The interval must be positive when the diagnostic is enabled. `GRIM_SAMPLE_INTERVAL` is not part of the cadence contract; orchestration passes the config-owned toggle and interval through the diagnostic call signature.

## QKV finite scans
`GRIM_DEBUG_QKV` enables full-tensor finite checks around encoder QKV / SDPA boundaries. Clean tensors are silent; any NaN/Inf emits a `[QKV_NONFINITE] FATAL ...` module error with counts and first offending index/value, then throws immediately. Do not log `nan=0 inf=0` summaries — they hide the real anomaly signal.

## Attention breadth diagnostic
`Layers/FlashAttention/AttentionBreadthDiagnostic.cu` owns the layer-recorder entry tagged `[ATTN_BREADTH]` in the attention log file `logs/Attention/<layer>.log` (today the FlashAttention equation sampler passes `layer_idx=-1`, so the output lands in `logs/Attention/-1.log`). It is **not** a BatchLogTape / `training_<session>.log` entry and it is **not** EquationSink output. The standalone hook consumes a **full causal score row** `score[t,0..t]` plus the matching exact `lse(t)` and reconstructs
$$
\alpha_{t,u} = \exp(\mathrm{score}_{t,u} - \mathrm{lse}_t)
$$
before reporting entropy, normalized entropy, effective support $\exp(H)$, participation ratio $1 / \sum_u \alpha_{t,u}^2$, and `alpha_max`. The emitted entry is a compact layer-recorder line so it fits the recorder message budget; `normalized_entropy` and `uniform_fraction` are also copied into the entry scalars as `primary` and `secondary`. This diagnostic is specifically for the “is attention behaving like broad prefix averaging / reducing token distinctness?” question. Do **not** feed sampled or truncated rows into it — a partial row undercounts mass and invalidates the breadth measurement.

## Gradient norm diagnostics
`runGradientNormClipDiagnostic()` consumes the `ClipResult` produced by `GRIM::GradClip::clipGradientNorms()`. It does **not** launch grad-norm kernels or allocate GradNorm scratch. The only grad-norm measurement in the hot loop is the clipping-owned measurement on the optimizer-step boundary; diagnostics and gradient-dependent telemetry may read that measured result but must not create a second measurement path. The delegated `[POSTCLIP_PARAM_GRAD_EMB_LM_EQUATION]` path is the explicit gated exception that may synchronize the clipping stream for host-side parameter-gradient inspection.

Encoder RMS in the clip result is optional telemetry. If the summed encoder-like group count is zero (disabled modules, early init, sparse routing), emit `NaN` for `encoder_rms_pre`; only non-finite sums with a positive count are fatal.

Clip component metrics map only registered `ParamGroupType` values. Telemetry streams 14–15 are reserved because no execution-block parameter-group category exists; do not publish permanent-zero execution gradient measurements or add unregistered ScratchBlock/execution accumulators to `ClipMetrics`.

Clip-result diagnostics validate the `ClipResult` contract directly: pre/post global RMS values must be finite and non-negative, post RMS must not exceed pre RMS, clipped results must actually reduce RMS, and unclipped results must preserve RMS within tolerance. Group-count checks compare `ClipMetrics.groups_processed` against `ClipResult.measured_group_count`, not against the registry-owned parameter-group vector size, so future filtered/fused clipping topologies remain valid.

`emb_rms_pre` is logged in the main `POST-CLIP-MEASURE` line because embedding/LM-head rows are often the highest-variance component. The previous embedding RMS used for spike deltas lives in `TrainingLoopState.diagnostics.prev_emb_rms`; logging sinks only emit text and must not own evolving numeric diagnostic state.

`PostClipParamGradEmbLmEquation.{hpp,cu}` owns `[POSTCLIP_PARAM_GRAD_EMB_LM_EQUATION]`. It is a post-clipping parameter-gradient diagnostic, not an `EmbeddingGradFn` hook: `runGradientNormClipDiagnostic()` delegates to one public call after consuming the clipping-owned measurement. The module consumes the clipping-owner stream passed by Phase2; it must not read `TrainingState` just to discover execution context. When `tie_embeddings=true`, it inspects the single shared embedding/LM gradient buffer. When `tie_embeddings=false`, it inspects both registered buffers and aggregates per-token row RMS host-side over the concatenated LM-head and embedding rows so the diagnostic still reflects the joint embedding-related clip component. It performs blocking D2H copies of the completed parameter-gradient buffer(s) so CPU code can compute row-RMS statistics, so it is permitted only inside the `shouldSyncDiagnostics()` + debug-tape path. It owns no cached token history; its token-frequency line is current-`BatchPayload` context only, while the gradient buffer is the completed registered parameter-gradient buffer.

The current-payload scatter context line counts only real sequence positions from `BatchPayload.seq_lengths` and skips `Tokenizer::PAD_TOKEN_ID`; rectangular padding slots are reported separately as `pad_slots_skipped`. This mirrors the embedding autograd contract that PAD forward rows are zero and PAD backward rows return before sparse scatter-add.

## Optimizer update trace
`Shared/Optimizers/OptimizerUpdateTrace.{hpp,cu}` owns `[OptimizerUpdateTrace]` logging. It is an optimizer-boundary diagnostic, not TensorContract grad-flow and not a per-batch/autograd operation: `PostOptimizerWeightTrace` calls it only after `launchOptimizerUpdate()` has consumed the completed accumulation window. It samples live `ParameterGroup` weights plus optimizer moment buffers and owns no cached pre-batch state. Logs use `optimizer_step` / `iteration` as their identity; do not derive post-optimizer labels from `batch_idx`, and do not reintroduce `[UpdateTrace] ... batch=` logging or multi-line logger payloads.

## LibTorch baselines
Gradient comparisons are valid **only** when the baseline uses an IDENTICAL config (`d_model`, `num_layers`, `num_heads`, `batch_tokens`). Different configs produce inherently different gradient magnitudes.

## Loss / gradient scaling double-application
Loss backward already applies `1/N`. Do **not** add another `1/tokens` scaling in parameter grad kernels.

## TelemetryLattice
Hierarchical streaming statistics use 8 levels. Active telemetry streams are IDs 0–13 and 27–62 (50 streams). IDs 14–26 and 63–93 are retired execution, injection, selector, latent, or reserved slots: the GPU update and CSV logger skip them. The 94-slot capacity remains for existing configuration and stable diagnostic indexing. `view_telemetry.py` filters retired rows from historical CSVs, including legacy MTP names, and plots live `text_loss` (61) and weighted `local_atom_retrieval_loss` (62). Stream 38 (`rho_raw_rms_spread`) is the canonical hidden-state health signal — see [LMHead.md](LMHead.md). Streams 39–44 track h↔W LM-head alignment, streams 45–46 track unigram-frequency-direction alignment, stream 47 tracks the raw `lm_head_w_rms_rms` term used by the logit-scale equation, streams 48–54 publish the compact init-time tied-embedding / optimizer-group invariant mirror directly into `telemetry_<session>.csv`, streams 55–57 track final-layer rho signed/centered/mean-vector diagnostics, and stream 60 (`optimizer_iteration`) mirrors `input.optimizer_step + 1`.

Train-loss spike / EWMA detection is owned by TelemetryLattice. Do not add separate per-batch scalar spike detectors or diagnostic subscribers; they drift from telemetry-owned stream statistics. `Shared/Loss/LossSignals` owns only validation high-loss patience (`validation_high`) for auto-stop; it must not compute spike or delta signals.

`Shared/Telemetry/TelemetryUpdate.{hpp,cu}` is the explicit telemetry-owner boundary. Callers must pass durable owners explicitly (`TrainingState`, `Startup::GpuModelState`, `StartupParameterRegistry`) and must not re-fetch telemetry inputs through `LanguageModel` wrappers inside the helper. Execution/read-gate telemetry must come from reduced durable snapshots (`TelemetryBatchInput`, `TrainingState::h_read_gate_mean`), while parameter probes (execution-block gates, ScratchBlock atom embeddings, final RMS gamma) must fail loud with the probed tensor label if a D2H read fails.

## Atom-token display
Diagnostics may call `UniByte::decode({tid})` on atom-boundary IDs because each ID renders as its literal typed tag (`<INT>`, `</INT>`, `<FLOAT>`, or `</FLOAT>`). Full values are reconstructed from the ordinary model-visible tokens between those boundaries, not from `atom_entry_ids` or `AtomTable`. Aggregate displays such as Rho top-token logs should preserve the opening/closing distinction.

`AtomIdentifierDiagnostic` follows the separate atom-identification task ABI, not the tokenizer's twelve boundary-token ABI. It reports the six typed OPEN decisions and one type-free EXIT decision. EXIT has no independent atom type to diagnose: inference must render its close tag from the opening type persisted by the active request-local span state.

## Accumulation-window logging
`ctx.optimizer.optimizer_step.step` is the zero-based optimizer step index supplied to AdamW/RAdamW and LR scheduling. `OptimizerContext` owns the private in-progress accumulation-slot cursor exposed by `accumulationSlot()`; one slot is exactly one `BatchPayload` upload → forward → loss → backward pass. There is no separate secondary counter/lifecycle, but there are two chronological Phase2 boundaries: `processBatch()` owns the microbatch/autograd boundary, while `runEpoch()` owns accumulation-slot advancement and the optimizer-window boundary after `processBatch()` returns. Diagnostics that fire at the optimizer boundary must consume only the single configured accumulation window size and format it as `accum_window=N`; do not pass separate completed/required log values or derive a parallel step path. Telemetry must receive the same zero-based `optimizer_step` used by the optimizer kernel, even though `runEpoch()` increments the stored step after the optimizer update completes and before the next window begins.

## External references
- [docs/reference/model/log-file-convention.md](../../../../../docs/reference/model/log-file-convention.md) — verify which log file before making claims.
- [docs/development/investigations/plateau-bug-investigation.md](../../../../../docs/development/investigations/plateau-bug-investigation.md) — active training investigation notes.
