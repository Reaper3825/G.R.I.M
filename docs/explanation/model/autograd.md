# Autograd

GRIM-text uses TensorContract for automatic differentiation. The parameter
registry owns model tensors and their persistent gradients. The autograd tape
records operations and propagates derivatives through the forward graph.

## Current flow

### Forward and backward execution

1. Phase 1 allocates parameter tensor owners in
   [ParameterRegistry.hpp](../../../resources/models/GRIM-text/training/Phases/Startup/Model/ParameterRegistry.hpp).
2. [ParameterGroupRegistration.cu](../../../resources/models/GRIM-text/training/Phases/Startup/Model/ParameterGroupRegistration.cu)
   validates and publishes the complete inventory. `ParameterGroup` entries
   borrow the registry's tensors without taking ownership.
3. [Phase2_TrainingLoop.cu](../../../resources/models/GRIM-text/training/Phases/Phase2_TrainingLoop.cu)
   uploads a prepared `BatchPayload`, runs the shared forward pass, and passes
   its graph outputs and matching device bindings to loss and backward.
4. [AutogradTraining.cu](../../../resources/models/GRIM-text/training/Autograd/AutogradTraining.cu)
   assembles the connected objective and calls
   `loss_tensor.backward(nullptr, 1.0f, ctx.payload, ctx.device_bindings)`.
5. TensorContract GradFns add contributions to the tape's gradient destinations.
   The epoch loop completes accumulation, normalizes and clips gradients, and
   dispatches the configured optimizer.

## Persistent gradients

`executeAutogradBackward()` zeroes the registered parameter gradients only when
`accumulate == false`. Subsequent microbatches add to those same buffers.
`ensure_grad()` is not a per-backward reset.

For example, `MatMulGradFn` in
[AutogradAttention.cu](../../../resources/models/GRIM-text/Shared/TensorContract/AutogradAttention.cu)
uses accumulation beta `1.0f`; embedding scatter contributions accumulate through
[EmbeddingGradFn.cu](../../../resources/models/GRIM-text/Shared/TensorContract/GradFns/EmbeddingGradFn.cu).
Tied embedding/LM-head storage is registered once, so both graph branches
contribute to one gradient buffer and receive one optimizer update.

CUDA and cuBLAS calls still use raw pointers such as `float*`. Tensor ownership
and gradient accumulation must remain correct across those calls.

## Ownership and teardown

- Registry tensors and parameter gradients persist across the accumulation
  window; optimizer moments belong to persistent optimizer state.
- The current batch's shared-forward result and `AutogradLossState` are transient.
  `processBatch()` uses `ProcessBatchStepStateClearScope` to clear them.
- Saved tensors and non-leaf gradients belong to the tape, not the registry.
- Diagnostics that run after backward read reduced snapshots.

In LoRA mode the optimizer inventory contains only trainable A/B pairs; the
separate base checkpoint inventory remains read-only. See
[Learned parameters](../../reference/model/parameters.md).

## Implementation entry points

| Function | Responsibility |
|---|---|
| `buildParameterGroups()` | Validate and publish the parameter inventory |
| `processBatch()` | Execute a prepared batch and release transient batch state |
| `executeAutogradBackward()` | Run backward, zeroing persistent gradients at the start of an accumulation window |

See [training math](training-math.md) for normalization and clipping and
[development history](../../development/history/model/README.md#january-2026--autograd-migration) for
the earlier migration.
