# Build and Runtime

GRIM-text uses separate CMake projects for the CUDA trainer and the public
HTTP bridge. This guide identifies the build configuration, explains process
startup, and provides a procedure for diagnosing build failures.

## Build and runtime

| Owner | Current definition |
|---|---|
| G.R.I.M host/services | [CMakeLists.txt](../../../CMakeLists.txt), [Sources.cmake](../../../cmake/Sources.cmake) |
| CUDA trainer/model/tokenizer | [TrainingLoop/CMakeLists.txt](../../../resources/models/GRIM-text/training/TrainingLoop/CMakeLists.txt) |
| HTTP bridge | [GRIM/CMakeLists.txt](../../../resources/models/GRIM-text/GRIM/CMakeLists.txt) |

The host's `GRIM_GPU_SOURCES` is empty. It still supports GPU-enabled
dependencies/services. The separate TrainingLoop build enables CUDA and builds the pinned version of
FlashAttention. It requires a supported CUDA toolchain, with no CPU fallback
for the trainer.

[TrainingLoop presets](../../../resources/models/GRIM-text/training/TrainingLoop/CMakePresets.json)
and the trainer's dependency manifest and install directory are separate from
[host presets](../../../CMakePresets.json). The trainer source directory is
`resources/models/GRIM-text/training/TrainingLoop`.

### Build the trainer

Use CMake 3.20 or later and the CUDA and compiler toolchain selected by the
preset. TrainingLoop supports manually staged headers under
`training/third_party` and fallback to the vendored vcpkg manifest. From the repository root, enter
`resources/models/GRIM-text/training/TrainingLoop` and select the matching
configure and build preset.

| Environment | Preset |
|---|---|
| Windows, Visual Studio 2022 and CUDA 12.5 | `windows-release` or `windows-debug` |
| Bridges-2 H100, Ninja | `bridges2-h100-release` |
| Bridges-2 non-H100 launcher, Ninja | `bridges2-v100-release` |

The two Bridges-2 release presets also have `-make` variants for Unix Makefiles.
With the Windows toolchain and dependencies available, run:

```powershell
cmake --preset windows-release
cmake --build --preset windows-release --target train_gpu
```

The `train_gpu` target builds the trainer and inference worker. The build must
finish successfully before launching it.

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

## Troubleshooting

If a build fails:

1. Identify the failing target, its CMake project, and its build cache.
2. Check the selected preset, compiler, CUDA version and architecture, and
   dependency root.
3. Inspect the compiler command and generated rule before choosing a fix.
4. Configure or build the affected target after correcting its configuration.

For the earlier NVCC generator failure, see the
[November 2025 investigation](../../development/history/model/README.md#november-5-2025--cuda-build-generator-investigation).
