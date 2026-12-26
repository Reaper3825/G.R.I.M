# Build GRIM-text and diagnose runtime startup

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

Consult the [runtime process reference](../../reference/model/runtime-processes.md)
to identify the host, HTTP bridge, and worker executable and their configured
ports before debugging startup. Verify bridge liveness and worker/model
readiness independently.

## Troubleshooting

If a build fails:

1. Identify the failing target, its CMake project, and its build cache.
2. Check the selected preset, compiler, CUDA version and architecture, and
   dependency root.
3. Inspect the compiler command and generated rule before choosing a fix.
4. Configure or build the affected target after correcting its configuration.

For the earlier NVCC generator failure, see the
[November 2025 investigation](../../development/history/model/README.md#november-5-2025--cuda-build-generator-investigation).

## Diagnose repeated tokens

Inspect the projection row selected by the forward/readout path, then verify
the model and configuration loaded by the worker and the executable associated
with the run. Use the [RMSNorm/readout reference](../../reference/model/rmsnorm-readout.md#lm-head-and-inference-readout)
and [log attribution](../../reference/model/log-file-convention.md) to identify
the evidence. The [historical Issue #34 report](../../development/history/model/README.md#january-13-2026--inference-readout-issue-34)
records an earlier readout issue.
