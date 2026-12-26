# Model and training documentation

GRIM-text is G.R.I.M.'s model runtime. Start with the architecture overview,
then use the guide or reference for the part of the system you are working on.

## Architecture and concepts

| Document | What it explains |
|---|---|
| [GRIM-text architecture](ARCHITECTURE.md) | Model ownership, configuration, training and inference data flow |
| [Autograd](AUTOGRAD.md) | Gradient ownership, accumulation, and graph lifetime |
| [Training math](TRAINING_MATH.md) | Objectives, accumulation weights, clipping, and optimizer updates |
| [Rank geometry](RANK_GEOMETRY.md) | Rank bounds and interpretation of gradients and model outputs |

## Technical reference

| Document | What it covers |
|---|---|
| [Parameters](PARAMETERS.md) | Tensor names, shapes, feature gates, tying, precision, LoRA, and checkpoint formats |
| [Loss](LOSS.md) | TextLossGradFn, objective assembly, saved log probabilities, and fused backward |
| [RMSNorm and readout](RMSNORM_READOUT.md) | Normalization math, gamma ownership, and inference last-row readout |
| [FlashAttention](FLASH_ATTENTION.md) | Attention integration, tensor conversion, saved buffers, and backward |
| [Batching](BATCHING.md) | Fixed context rows, token budgets, ordering, and partial batches |
| [Telemetry](TELEMETRY.md) | Lattice equations, raw metrics, update order, logging, and observer API |

The [model implementation index](../../resources/models/GRIM-text/GRIM/Docs/README.md)
contains specialized kernel and runtime documentation. See the
[reasoning inference data contract](../GRIM_REASONING_DATA_CONTRACT.md) for
structured prompts, Goal evidence, and supervision.

## Developer guides

- [Build and runtime](BUILD_RUNTIME.md) — build configuration, process ownership,
  ports, and troubleshooting.
- [Bridges-2 model downloads](BRIDGES2_MODEL_WATCH.md) — synchronize model artifacts
  and vocabularies and manage remote checkpoint retention.

## Design plans

| Plan | Scope |
|---|---|
| [Define stage](plans/DEFINE_STAGE.md) | Proposed variable transactions and staged-training semantics |
| [RL training loop](plans/RL_TRAINING_LOOP.md) | Scored-group policy/reference replay and optimizer design |
| [RL grammar](plans/RL_GRAMMAR.md) | Proposed TOOL/READ grammar and runtime integration |
| [Self-correction RL](plans/SELF_CORRECTION_RL.md) | Collection, retry, reward and advantage, and update integration |
| [LoRA personalization](plans/LORA_PERSONALIZATION.md) | Model adapters and planned MMO publication, queue, and reload |

## Development history and investigations

- [GRIM-text development history](history/README.md) — migration chronology,
  old implementations, and superseded design details.
- [RMSNorm training analysis](investigations/RMSNORM_TRAINING_ANALYSIS.md) —
  measurements and health assessments of the cited training log.
- [Vocabulary metrics](investigations/VOCAB_METRICS.md) — March 2026 corpus
  and vocabulary measurements.
- [Equation trace](investigations/equation_trace.txt) — original run algebra
  and measurements.
- [Plateau investigation](../PLATEAU_BUG_INVESTIGATION.md) — historical
  training run evidence.
- [Project reports](../reports/) and [legacy documents](../legacy/) — project
  history and earlier architecture.

Use [log attribution](../LOG_FILE_CONVENTION.md) to identify a run by its log
filename and timestamp, model artifact, and configuration.
