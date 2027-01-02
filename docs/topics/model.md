# Model and training documentation

GRIM-text is G.R.I.M.'s model runtime. Start with the architecture overview,
then use the guide or reference for the part of the system you are working on.

## Explanation

| Document | What it explains |
|---|---|
| [GRIM-text architecture](../explanation/model/architecture.md) | Model ownership, configuration, training and inference data flow |
| [Autograd](../explanation/model/autograd.md) | Gradient ownership, accumulation, and graph lifetime |
| [Training math](../explanation/model/training-math.md) | Objectives, accumulation weights, clipping, and optimizer updates |
| [Rank geometry](../explanation/model/rank-geometry.md) | Rank bounds and interpretation of gradients and model outputs |

## Reference

| Document | What it covers |
|---|---|
| [Parameters](../reference/model/parameters.md) | Tensor names, shapes, feature gates, tying, precision, LoRA, and checkpoint formats |
| [Loss](../reference/model/loss.md) | TextLossGradFn, objective assembly, saved log probabilities, and fused backward |
| [RMSNorm and readout](../reference/model/rmsnorm-readout.md) | Normalization math, gamma ownership, and inference last-row readout |
| [FlashAttention](../reference/model/flash-attention.md) | Attention integration, tensor conversion, saved buffers, and backward |
| [Batching](../reference/model/batching.md) | Fixed context rows, token budgets, ordering, and partial batches |
| [Telemetry](../reference/model/telemetry.md) | Lattice equations, raw metrics, update order, logging, and observer API |
| [Runtime processes](../reference/model/runtime-processes.md) | Bridge and worker ownership, options, ports |
| [Bridges-2 watcher](../reference/model/bridges2-model-watch.md) | Transfer options, stability, and retention |
| [Remote GRIM datasets](../reference/data/remote-datasets.md) | Private Hugging Face repositories, dataset revisions, upload and download commands |

The [model implementation index](../../resources/models/GRIM-text/GRIM/Docs/README.md)
contains specialized kernel and runtime documentation. See the
[reasoning inference data contract](../reference/data/grim-reasoning-data-contract.md) for
structured prompts, Goal evidence, and supervision.

## How-to guides

- [Build and runtime](../how-to/model/build-runtime.md) — build configuration, process ownership,
  ports, and troubleshooting.
- [Bridges-2 model downloads](../how-to/model/bridges2-model-watch.md) — synchronize model artifacts
  and vocabularies and manage remote checkpoint retention.

- [Identify a training log](../how-to/model/identify-training-log.md) — select and compare evidence.

## Design plans

| Plan | Scope |
|---|---|
| [Define stage](../development/plans/model/define-stage.md) | Proposed variable transactions and staged-training semantics |
| [RL training loop](../development/plans/model/rl-training-loop.md) | Scored-group policy/reference replay and optimizer design |
| [RL grammar](../development/plans/model/rl-grammar.md) | Proposed TOOL/READ grammar and runtime integration |
| [Self-correction RL](../development/plans/model/self-correction-rl.md) | Collection, retry, reward and advantage, and update integration |
| [LoRA personalization](../development/plans/model/lora-personalization.md) | Model adapters and planned MMO publication, queue, and reload |

## Development history and investigations

- [GRIM-text development history](../development/history/model/README.md) — migration chronology,
  old implementations, and superseded design details.
- [RMSNorm training analysis](../development/investigations/model/rmsnorm-training-analysis.md) —
  measurements and health assessments of the cited training log.
- [Vocabulary metrics](../development/investigations/model/vocab-metrics.md) — March 2026 corpus
  and vocabulary measurements.
- [Equation trace](../development/investigations/model/equation-trace.txt) — original run algebra
  and measurements.
- [Plateau investigation](../development/investigations/plateau-bug-investigation.md) — historical
  training run evidence.
- [Project reports](../development/reports/) and [legacy documents](../development/legacy/) — project
  history and earlier architecture.

Use [log attribution](../reference/model/log-file-convention.md) to identify a run by its log
filename and timestamp, model artifact, and configuration.
