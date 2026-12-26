# Training math

Pretraining (PT) and supervised fine-tuning (SFT) share the same forward,
backward, and optimizer infrastructure. The training loop prepares batches,
weights the configured objectives across microbatches, and updates registered
parameters after each accumulation window.

## 1. Prepared payload, forward, and loss

[Phase2_TrainingLoop.cu](../../../resources/models/GRIM-text/training/Phases/Phase2_TrainingLoop.cu)
uploads the prepared `BatchPayload`, calls shared forward, and supplies its
outputs plus matching device bindings to
[AutogradTraining.cu](../../../resources/models/GRIM-text/training/Autograd/AutogradTraining.cu).
The payload supplies geometry and valid target counts to the loss. The loss
consumes that prepared data rather than deriving another set of counts.

The primary objective is atom-insertion BCE when `EnableAtomIdentification`
is set; otherwise it is text `autograd::unified_loss()`. Text batches with
configured retrieval and queries also contribute weighted local-atom retrieval
loss.

### Text CE

[AutogradLoss.cu](../../../resources/models/GRIM-text/Shared/Loss/ComputeLoss/AutogradLoss.cu)
owns saved log probabilities in `TextLossGradFn`.
[CrossEntropyNLL.cu](../../../resources/models/GRIM-text/Shared/Loss/ComputeLoss/CrossEntropyNLL.cu)
skips supervision at target `-1`, rejects invalid targets, and verifies the
measured forward count against `payload.lm_valid_tokens`.

For plain CE over `N` supervised positions:

```text
L = -sum_t log(p[t,target[t]]) / N
dL/dz[t,v] = (p[t,v] - one_hot(target[t])[v]) / N
```

Backward fuses the NLL-family derivative and log-softmax Jacobian directly
into logits gradients from the saved probabilities. Smoothing, focal,
negative-entropy regularization, and class balancing use their configured
derivatives; they do not share the plain-CE shortcut. Class-balanced reduction
uses the sum of target-class weights. See
[Loss](../../reference/model/loss.md).

## 2. Microbatch accumulation

Let `M` be the configured accumulation count. The final window of an epoch can
contain fewer microbatches. Let `n_i` be each microbatch's primary supervision
count, with `N_window = sum_i n_i`.

[AccumulationWeights.hpp](../../../resources/models/GRIM-text/Shared/Batching/AccumulationWeights.hpp)
implements the per-objective backward-root scale:

```text
s_i = M * n_i / N_window
```

`runEpoch()` computes separate counts/scales for primary supervision and
retrieval queries. Host telemetry reports original unscaled microbatch means;
`computeAutogradLoss()` builds the scaled connected roots, and
`executeAutogradBackward()` seeds backward with `1.0`.

[GradientCC_GPU.cu](../../../resources/models/GRIM-text/Shared/Gradients/GradientCC_GPU.cu)
then applies configured `1/M` normalization once, before RMS measurement:

```text
g_window = (1/M) * sum_i s_i * gradient(L_i)
         = sum_i (n_i/N_window) * gradient(L_i)
```

The formula also normalizes a short final window over the microbatches it
actually contains. Each objective is weighted by its own supervision count.
For class-balanced microbatch losses this is a supervised-row-weighted mean of
those microbatch objectives, not necessarily the same as one corpus-wide
class-weight-sum reduction.

Do not add another `1/N` in parameter-gradient kernels or another root `1/M`.

## 3. Persistent gradients and tying

`executeAutogradBackward()` zeroes the registry inventory only at a fresh
window (`accumulate=false`). `ensure_grad()` does not clear each contribution.

For `Y = X @ W.T`, MatMulGradFn in
[AutogradAttention.cu](../../../resources/models/GRIM-text/Shared/TensorContract/AutogradAttention.cu)
implements `dX = G @ W`, `dW = G.T @ X`, using accumulation beta `1.0`.
[EmbeddingGradFn.cu](../../../resources/models/GRIM-text/Shared/TensorContract/GradFns/EmbeddingGradFn.cu)
scatter-adds the matching token/type-gated embedding contributions.
Both paths add their gradients into the same tied buffer.

[ParameterGroupRegistration.cu](../../../resources/models/GRIM-text/training/Phases/Startup/Model/ParameterGroupRegistration.cu)
registers tied embedding/LM-head weights once and rejects duplicate data-pointer
registration. Optimizer/clipping/zeroing all consume that same inventory.

## 4. GQA and readout

The GQA reduction in `AutogradAttention.cu` sums grouped query-head dK/dV
contributions into KV-head gradients using `+=`.

[lm_head_GPU.cu](../../../resources/models/GRIM-text/Layers/LMHead/lm_head_GPU.cu)
applies row-local final RMSNorm and optional head-side SwiGLU residual adapter
before projection. The model also uses its configured token-type gating and
positional behavior.

## 5. Clipping and optimizer

`clipGradientNorms()` first normalizes accumulated gradients, then measures
registered global RMS:

```text
RMS = sqrt(sum_all_registered_elements g*g / registered_element_count)
```

When enabled and above the configured limit, one global coefficient scales
the gradients. Component metrics report diagnostics. The clipping coefficient comes from the
global measurement. `runEpoch()` owns optimizer timing and
[OptimizerUpdate_GPU.cu](../../../resources/models/GRIM-text/Shared/Optimizers/OptimizerUpdate_GPU.cu)
dispatches the configured AdamW or RAdamW update.

Both optimizer step implementations apply group LR/decay multipliers.
[AdamW_Kernal_GPU.cu](../../../resources/models/GRIM-text/Shared/Optimizers/AdamW/AdamW_Kernal_GPU.cu)
uses `m_hat * rsqrt(v_hat + ADAMW_EPSILON)`, with epsilon inside the square root.
[RAdamW_Kernal_GPU.cu](../../../resources/models/GRIM-text/Shared/Optimizers/RAdamW/RAdamW_Kernal_GPU.cu)
uses its rectification policy and `sqrt(v_hat) + epsilon` in the rectified
denominator. Keep the two optimizer formulas distinct when checking their derivatives or
updates.
Bias correction uses the optimizer step's actual chronology.

LoRA mode optimizes only registered A/B pairs while base tensors are frozen.
See [Learned parameters](../../reference/model/parameters.md).

## 6. Verification

Use focused tests for the configured objective's derivatives, additive
branched and tied gradients, padding and token-type gates, partial windows,
and optimizer resume state. For a specific training run, record the input
artifact and configuration using [log attribution](../../reference/model/log-file-convention.md).
