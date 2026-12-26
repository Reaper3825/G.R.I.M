# FlashAttention v2

GRIM-text uses the pinned FlashAttention v2 implementation for scaled dot-product
attention. TensorContract manages precision conversion, saved forward buffers,
and backward. The attention layer prepares query, key, and value tensors.

## Implemented flow

- [TrainingLoop/CMakeLists.txt](../../../resources/models/GRIM-text/training/TrainingLoop/CMakeLists.txt)
  builds `grim_flash_attention` from the GRIM wrapper and diagnostic units,
  using the pinned external FlashAttention source and its required headers.
- [Flash_Attention_Kernal.cu](../../../resources/models/GRIM-text/Layers/FlashAttention/Flash_Attention_Kernal.cu)
  adapts the pinned upstream API.
- [EncoderSelfAttention_GPU.cu](../../../resources/models/GRIM-text/Layers/FlashAttention/EncoderSelfAttention_GPU.cu)
  assembles attention projections and invokes the shared TensorContract path.
- `autograd::scaled_dot_product_attention()` in
  [AutogradAttention.cu](../../../resources/models/GRIM-text/Shared/TensorContract/AutogradAttention.cu)
  converts FP32 BHSD tensors to BF16 BSHD, calls `flash_attn_fwd_ex()`,
  and converts the output back.

## Forward/backward ownership

The SDPA operation allocates Q/K/V/output conversion buffers and FP32 LSE
`[batch, query_heads, sequence]`. For a differentiable call it transfers those
buffers to `ScaledDotProductAttentionGradFn`, together with backward workspace.
Non-differentiable calls release the operation-local buffers without attaching
a backward node. The operation owns these buffers for the graph's lifetime, separately from
persistent TrainingState.

The GradFn calls `flash_attn_bwd_ex()` with the saved scale, causal policy,
ALiBi slopes, dropout probability, and dropout seed. It clears backward output
scratch before use and preserves the forward/backward padding-bound contract.
GQA scratch buffers and reductions must match the actual query and KV head
geometry. The shared backward operation owns that work.

The optional attention-off-by-one epilogue changes output and LSE before
the GradFn captures them. Non-causal padded attention requires uploaded
sequence lengths. Both policies belong to the current attention implementation.

## Verification

After a relevant kernel or pinned-API change, explicitly requested GPU checks
should exercise forward/backward shape, causal/padding policy, GQA, dropout-mask
reproduction, and finite gradients. The build defines a `flash_attention_test`
target, which must be executed to verify the runtime behavior.
