# RMSNorm and Readout

RMSNorm scales each activation by its row's root mean square and a learned
per-feature gamma. The encoder has per-layer normalization parameters, and
the LM head applies final normalization before projection.

| Tensor           | Shape    |
| ---------------- | -------- |
| Input and output | `[N, D]` |
| Gamma            | `[D]`    |

Here `N` is the number of rows and `D` is the feature width.

## Row-local normalization

[RMSNormGradFn.cu](../../../resources/models/GRIM-text/Shared/TensorContract/GradFns/RMSNormGradFn.cu)
implements, for each row of width `D`:

```text
s = sqrt(sum_i x_i*x_i / D + epsilon)
y_i = x_i * gamma_i / s
```

Gamma is learned per feature and shared across rows. RMSNorm uses no beta or
mean-subtraction term. Nonuniform gamma may
change directions/angles; output RMS is not automatically one after gamma
learns or when epsilon is significant.

For upstream derivative `dy`, the input and gamma contributions are:

```text
a = sum_j dy_j * gamma_j * x_j / (D * s*s)
dx_i += (dy_i * gamma_i - x_i * a) / s
dgamma_i += sum_rows dy_i * x_i / s
```

The input kernel uses `+=`; gamma contributions use `atomicAdd`.
Both operations add to existing gradients without applying another loss mean.
[Autograd](../../explanation/model/autograd.md) and [training math](../../explanation/model/training-math.md) describe when
persistent gradients are zeroed and how contributions accumulate.

## Parameter and graph ownership

[ParameterRegistry.hpp](../../../resources/models/GRIM-text/training/Phases/Startup/Model/ParameterRegistry.hpp)
owns per-layer `rms1_gamma`/`rms2_gamma` and LM-head `final_rms_gamma`.
[ParameterGroupRegistration.cu](../../../resources/models/GRIM-text/training/Phases/Startup/Model/ParameterGroupRegistration.cu)
applies the configured freezing and registration policy.

Saved inputs, operation outputs, and non-leaf gradients belong to the graph.
Durable parameter gradients remain on the registry inventory. Even when gamma is frozen, backward may still need to compute input gradients.
See [parameters](parameters.md) for shapes and exact configured gates.

## LM-head and inference readout

[lm_head_GPU.cu](../../../resources/models/GRIM-text/Layers/LMHead/lm_head_GPU.cu)
validates the rows being read out, applies final RMSNorm to those actual rows,
then projects them (with the configured optional head-side SwiGLU adapter).
Each projected row uses its own normalized state.

[CachedInferenceForward.cu](../../../resources/models/GRIM-text/Shared/Forward/CachedInferenceForward.cu)
copies the last logits row from the cached forward.
[Phase2_InferenceLoop.cu](../../../resources/models/GRIM-text/training/Phases/Phase2_InferenceLoop.cu)
samples that row during prefill and continuation.

## Troubleshooting

If generation repeats tokens, check the selected projection row, the model
and config loaded by the worker, and the binary associated with the run. See
[log attribution](log-file-convention.md) and the
[historical Issue #34 report](../../development/history/model/README.md#january-13-2026--inference-readout-issue-34).
