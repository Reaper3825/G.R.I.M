# GRIM-text development history

These notes record changes to the model implementation and earlier engineering
investigations. For the supported architecture, interfaces, and procedures, use
the [model and training documentation](../../../topics/model.md).

## November 5, 2025 — CUDA build generator investigation

At the time, model CUDA translation units were compiled into the G.R.I.M. host.
The investigation reported the following NVCC error.

```text
nvcc fatal: A single input file is required for a non-link phase when an outputfile is specified
```

Engineers investigated generated Ninja and MSBuild PDB flags and experimented
with temporary patches. The experiments, target counts, and compatibility
conclusions applied to that machine and build configuration. They do not
establish general requirements for patching installed CMake modules or
downgrading tools. Model separation left NVCC in the repository's CUDA build.

See [Build and runtime troubleshooting](../../../how-to/model/build-runtime.md#troubleshooting).

## December 2025 — Trainer readiness

The original readiness checklist tracked manual TrainingOps and BackwardPhase
fixes. It included an unchecked hardcoded default log-path item. The current
startup logging path derives its location from configuration, and the
registry-based forward and backward pipeline supersedes those manual phases.
The original checklist is complete.

## January 2026 — Autograd migration

Parameter gradients moved into TensorContract. The manual output, encoder, and
input backward phases and encoder gradient getters gave way to registry-owned
parameter storage and tape-driven backward. The registry owns persistent leaf
gradients and the tape manages transient graph state.

See [Autograd](../../../explanation/model/autograd.md).

## January 13, 2026 — Inference readout (Issue #34)

A report described a manual inference path that normalized the first encoder
row while projecting the last. Space-only continuation was the reported
symptom. The old output-forward file describes the implementation from that
period. The current source normalizes the actual selected row before
projection. A new repetition symptom requires its own run and binary evidence.

See [RMSNorm and readout](../../../reference/model/rmsnorm-readout.md) and the
[historical RMSNorm training analysis](../../investigations/model/rmsnorm-training-analysis.md).

## February 2026 — Text-loss architecture

The refactor established saved log probabilities as the source for loss forward
and backward. The separate NLLLossGradFn → LogSoftmaxGradFn chain later gave way
to a fused backward contribution to logits. The former public
`cross_entropy_loss()` and manual ComputeLossBatch orchestration were retired.

See [Loss](../../../reference/model/loss.md).

## April 2026 — Telemetry observer

The telemetry cleanup removed skip, quarantine, rescale, noise, cooldown, and
restart actions from the observer. Its retained API exposes Continue/FatalError.
Older CV, autocorrelation, and multi-thousand-step transient numbers describe
historical observations.

See [Telemetry](../../../reference/model/telemetry.md#monitoring-boundary).

## Other superseded model mechanisms

The following details are retained for interpreting earlier investigations.
Dates are specified above where available.

- The handwritten attention and backward phases were replaced by the pinned
  FlashAttention v2 integration. The old entropy investigation describes that
  earlier handwritten kernel. See [attention entropy investigation](../../legacy/FLASH_ATTENTION_DIAGNOSTIC_ENTROPY_BUG.md).
- Final RMS gamma previously had a hardcoded `lr_mult=0.1` registration. The
  current inventory follows the configured registration policy.
- The former GQA gradient balancing factor was
  `1/sqrt(heads_per_kv_group)`. Current GQA reduction sums grouped query-head
  contributions into the KV-head gradients without that factor.
- Encoder residual centering, LM-head hidden/weight centering, logit centering,
  and PC1 projection were removed. See the [plateau investigation](../../investigations/plateau-bug-investigation.md)
  and [rank geometry](../../../explanation/model/rank-geometry.md). Historical fixed token IDs, recorded
  gradient magnitudes, and weight-decay ratios apply to their named runs.
- ReasoningHead, neural ExecutionBlock/register-machine parameters,
  NumberEncoder, SlotSeedEncoder, decode-time slot selector, learned
  uncertainty-loss weights, and conventional MTP heads are absent from the
  live parameter inventory. Neural register-machine execution auxiliary loss
  and conventional MTP loss are absent from the supported loss assembly. Reserved enum values and legacy checkpoint
  metadata remain historical compatibility information. The
  `ARG_SELECTOR` enum is still used for retrieval precision/type metadata.
- The older embedded-model and `/v1/completions` API sketches describe proposals.
  The supported host/bridge/worker boundary is documented in
  [Build and runtime](../../../how-to/model/build-runtime.md).
- Earlier LoRA design notes proposed attention-only targets and FP32-only
  registration. The implemented model supports QKV, attention output, and
  FFN gate/up/down with configured per-class rank, alpha, and precision. The
  proposed separate LoraParameterRegistry, LoraParameterGroupRegistry, and
  `.trainstate` format were superseded by the existing registry and
  `.grimlorackpt` lifecycle. See [LoRA personalization](../../plans/model/lora-personalization.md).

## RL integration evidence

The RL grammar plan recorded passing focused host checks for the batch
preparation boundary through `Tests/test_rl_batch_preparation_host.py`. The
record concerns the preparation guard and does not establish execution of the
proposed RL optimizer. See the [RL grammar plan](../../plans/model/rl-grammar.md).

The repository also retains [legacy architecture documents](../../legacy/) and
[project reports](../../reports/).
