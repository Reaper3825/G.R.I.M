# GRIM-text architecture

GRIM-text is the model runtime used by G.R.I.M. It owns model configuration,
tokenization, model tensors, training and generation. The G.R.I.M. host manages
the public HTTP bridge, which in turn manages the inference worker.

## Components and ownership

| Component | Responsibility |
|---|---|
| G.R.I.M. host and MMO | Start and communicate with the public bridge |
| HTTP bridge | Forward requests and manage the worker process |
| `train_gpu` | Finalize configuration, initialize the model and tokenizer, and dispatch training or inference |
| Parameter registry | Own model tensors, trainable parameter gradients, and the registered inventory |
| TensorContract | Run differentiable operations and manage the autograd tape |
| Training loop | Prepare batch execution, accumulate gradients, clip them, and dispatch optimizer updates |
| Checkpoint writer | Serialize and verify the registered parameter inventory |

See [Build and runtime](../../how-to/model/build-runtime.md), [Parameters](../../reference/model/parameters.md) and
[Autograd](autograd.md).

## Configuration and startup

The executable finalizes one configuration snapshot before Phase 1. Runtime
policy comes from `ai_config.json` and model geometry from the selected compiled
`model.grimcfg`. The grouped hyperparameter views read that snapshot. Phase 1
prepares the tokenizer, model parameters, and checkpoint state for the selected
execution path.

The startup entry point is
[train_gpu.cu](../../../resources/models/GRIM-text/training/train_gpu.cu).
Configuration is resolved in
[HyperParameters_GPU.hpp](../../../resources/models/GRIM-text/Shared/HyperParameters/HyperParameters_GPU.hpp).

## Training data flow

```mermaid
flowchart TD
    A[Finalized configuration and model] --> B[Phase 1 startup]
    B --> C[Prepared BatchPayload]
    C --> D[Shared forward]
    D --> E[Loss assembly]
    E --> F[Autograd backward]
    F --> G[Gradient accumulation]
    G --> H[Global RMS clipping and optimizer]
    H --> I[Checkpoint]
```

For PT and SFT, the prepared payload supplies sequence boundaries, targets and
valid supervision counts. The primary objective is text cross-entropy or
atom-insertion binary cross-entropy, depending on configuration. Text batches
with configured local atom retrieval and queries can add a separate retrieval
objective. Parameter gradients persist across the accumulation window.

See [Batching](../../reference/model/batching.md), [Loss](../../reference/model/loss.md) and [Training math](training-math.md).

The RL stage supports scheduled environment interaction and Goal grading.
The scored-group policy-gradient update remains a proposed extension. Its
design is documented in the [RL training loop plan](../../development/plans/model/rl-training-loop.md).

## Inference data flow

The host sends requests to the public bridge. The worker manages structured
prefill, cached generation and session state. The LM head applies normalization
to the rows selected for projection, and inference samples from the last
logits row.

See [Build and runtime](../../how-to/model/build-runtime.md), [RMSNorm and readout](../../reference/model/rmsnorm-readout.md)
and the [reasoning inference data contract](../../reference/data/grim-reasoning-data-contract.md).

## Diagnostics and verification

Training telemetry records statistics for analysis of model and optimizer
behavior.

See [Telemetry](../../reference/model/telemetry.md) and [Rank geometry](rank-geometry.md).
