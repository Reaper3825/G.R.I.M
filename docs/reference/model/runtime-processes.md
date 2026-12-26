# Model runtime process reference

## Process startup

```text
G.R.I.M / MMO process manager
  -> public HTTP bridge
    -> train_gpu --inference worker
      -> Phase 1 config/model/tokenizer handoff
      -> Phase 2 generation and session state
```

- [ProcessManager.cpp](../../../MMO/Core/ProcessManager.cpp) manages the bridge.
- [grim_text_server.cpp](../../../resources/models/GRIM-text/GRIM/grim_text_server.cpp)
  manages its worker child and forwards requests, without owning model tensors,
  TrainingContext, tokenizer loading, or token generation.
- [train_gpu.cu](../../../resources/models/GRIM-text/training/train_gpu.cu) finalizes
  the authoritative config snapshot and owns startup and the inference worker.
- [Phase2_InferenceLoop.cu](../../../resources/models/GRIM-text/training/Phases/Phase2_InferenceLoop.cu)
  orchestrates generation over that handoff.

Process options are `--public-port`, `--worker-port`, and optional `--worker-exe`.
The bridge defaults to port 11435 and the worker to port 11436. The bridge locates the GRIM root
through the config file and launches its worker there. These options configure processes, while the worker resolves the model and
vocabulary from its finalized configuration. A live bridge does not establish
that its worker and model are ready.

The bridge shares the host HTTP contract header. Training code and durable
model state belong to the model runtime.


See [Build and runtime](../../how-to/model/build-runtime.md) for build procedure and troubleshooting.
