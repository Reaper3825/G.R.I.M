> Ownership update: these implementations now belong to the perception DLL.
> Host projectors, panels, memory writers and gesture action dispatch described
> historically below were removed in API v9. See [current provider contract](../README.md).

# Physical Perception File Taxonomy

> Namespace: `GRIM::Perception::Physical`  
> Historical architecture: [`docs/development/history/perception/physical-perception-subsystem.md`](../../../docs/development/history/perception/physical-perception-subsystem.md)

This directory implements the camera perception pipeline. Group files by the
stage that owns them. Each stage loop owns its operators and publishes one
snapshot. Downstream stages read those snapshots from the buses.

## Ownership Rules

1. `Tick*Loop` files are orchestration boundaries. They may own operators and
   mutable stage state.
2. `*Bus` files are latest-snapshot handoff points. They do not run inference.
3. `*Result` / `*DepthMap` files are data contracts. They must not own runtime
   resources, model handles, worker threads, or global singletons.
4. Each operator owns one algorithm or model family. It exposes `Load*`,
   `RouteFrameTo*`, and `Reset*` entry points and reports its state and last error.
5. Cross-stage fusion belongs in the downstream stage, never in the upstream
   producer.
6. New files must land in one of the taxonomy rows below. If a file fits two
   rows, split it before adding it.

## Shared Contracts

| Files | Responsibility |
|---|---|
| `PhysicalSceneStability.hpp` | Frame-change signal used by cadence/cache logic. |
| `PhysicalImageOperatorState.hpp` | Shared model/operator state enum. |
| `PhysicalClassPolicy.*` | Cross-operator class merge/prioritization policy used by Stage 2. |

## Stage 1 — Environment / Frame Producer

| Files | Responsibility |
|---|---|
| `PhysicalEnvironmentLoop.*` | Mainloop entry point; drains the active camera stream, conditions frames, publishes `PhysicalFrameBus`. |
| `PhysicalCameraDirectory.*` | Enumerates selectable camera/NIC/hub sources. |
| `PhysicalCameraSource.*` | Describes one selectable source row. |
| `PhysicalCameraStream.*` | Worker-threaded `cv::VideoCapture` wrapper. |
| `PhysicalCameraControlDiscovery.*` | Native read-only exposure/gain range discovery used to map normalized motion policy onto camera controls. |
| `PhysicalCameraFocusController.*` | Local-camera autofocus/manual-focus negotiation and lightweight raw-frame focus telemetry. |
| `PhysicalStereoCapture.*` | Owns two camera streams, drains bounded timestamped frame queues, and accepts pairs within an explicit skew limit. |
| `PhysicalStereoFrameBus.*` | Immutable latest synchronized left/right frame packet bus for stereo consumers and UI diagnostics. |
| `PhysicalFrameConditioner.*` | Quality gate, stabilization/denoise/exposure/deblur/resize/color conversion, scene-stability timing. |
| `PhysicalCameraExposureController.*` | Adaptive percentile exposure, hardware-primary brightness control with bounded digital trim, post-change settling, highlight protection, frame-wide anti-flicker compensation, and normalized motion shutter/gain policy. |
| `PhysicalFrameBus.*` | Single-producer/multi-consumer latest-frame packet bus. |
| `PhysicalNicScan.hpp`, `PhysicalNicScan_win32.cpp`, `PhysicalNicScan_macos.mm`, `PhysicalNicScan_linux.cpp` | Platform NIC enumeration. Only the host implementation is compiled. |
| `PhysicalEnvironmentLogTag.hpp` | Stage-1 log tag. |

### Frame bus packet contract

`PhysicalFrameBus` publishes an immutable `PhysicalFramePacket`. Each
`FrameView` keeps the packet alive with `std::shared_ptr<const PhysicalFramePacket>`
and exposes shallow `cv::Mat` headers that refer to the packet's `raw_image`,
`calibrated_image`, and `model_image` buffers.

Consumers MUST treat every image as read-only. `raw_image` is reserved for
calibration and diagnostic UI. Inference consumers use `model_image`, which is
created only from `calibrated_image`. If a consumer needs in-place OpenCV
mutation, it must `clone()` into a local scratch image first.

`raw_image` and `calibrated_image` are BGR8. Before a matching camera profile
is available, calibrated/model images are empty and model execution is gated.
`model_image` remains three-channel but may be configured as BGR, RGB, GBR, or
replicated grayscale; consumers that interpret channel semantics must use
`FrameView::metadata.color_space_label`.

### Stereo capture milestone

`PhysicalCameraStream` retains a bounded queue of timestamped decoded frames in
addition to its existing latest-frame slot. `PhysicalStereoCapture` owns an
explicit left/right stream pair and discards the older frame until the oldest frames in both queues are within
`maximum_pair_skew_ms` of each other. Accepted pairs are published on
`PhysicalStereoFrameBus`. The former Physical Environment panel showed rejected
pairs and signed skew on its Stereo tab. Positive skew means the left frame was
captured later than the right frame.

Single-camera and stereo capture are mutually exclusive so both paths cannot
open the same local camera. This milestone stops at pairing frames. Image
rectification and disparity calculations are outside its scope.

## Stage 1 Auxiliary — Calibration

| Files | Responsibility |
|---|---|
| `PhysicalCameraCalibrator.*` | Pulls Stage-1 frames, detects calibration patterns, computes intrinsics/distortion. |
| `PhysicalCalibrationPattern.*` | Pattern geometry + lighting-robust detection helpers. |
| `PhysicalCalibrationStore.*` | Per-camera, per-resolution disk persistence for intrinsic calibration results. |

Calibration is an auxiliary Stage-1 consumer and a Stage-5 prerequisite; it is
not part of the Stage-2 inference path.

Intrinsic profiles are stored under
`data/perception/physical/camera_calibrations/`. The profile key is a stable
hash of the capture source URL and raw image resolution. Selecting a different
camera or resolution clears incompatible in-memory samples and loads only the
matching profile. After loading a profile, the calibrator checks its recorded source and
resolution again. A mismatch returns an error and leaves the profile unapplied.

## Stage 2 — Perception Primitives

| Files | Responsibility |
|---|---|
| `PhysicalPerceptionPrimitivesLoop.*` | Mainloop entry point; owns and schedules all Stage-2 operators. |
| `PhysicalPerceptionPrimitiveBus.*` | Latest coherent Stage-2 result bundle. |
| `PhysicalPerceptionPrimitiveResult.hpp` | Stage-2 result contract and telemetry. |
| `PhysicalPerceptionPrimitivesLogTag.hpp` | Stage-2 log tag. |

### Stage-2 Operators

| Files | Responsibility |
|---|---|
| `PhysicalObjectDetector.*` | Object boxes/classes from ONNX detector. |
| `PhysicalSemanticSegmenter.*` | Dense semantic class image. |
| `PhysicalInstanceSegmenter.*` | SAM-style prompted instance masks. |
| `PhysicalImageClassifier.*` | Whole-frame top-K classification. |
| `PhysicalPoseKeypointEstimator.*` | Per-entity keypoints. |
| `PhysicalSceneTextReader.*` | Scene OCR/text regions. |
| `PhysicalFacialExpressionDetector.*` | Face boxes + expression labels. |
| `PhysicalFaceRecognizer.*` | SFace alignment + normalized identity embeddings from the shared YuNet face landmarks. |
| `PhysicalEntityTracker.*` | Pure-C++ track IDs and temporal smoothing. |

The default object detector asset is
`resources/models/vision/yolov8n_opencv_static.onnx`, a static 640x640 YOLOv8n
export simplified for OpenCV 4.11. The dynamic `yolov8n.onnx` export is kept for
provenance but is not the active Stage-2 model because OpenCV rejects its
`/model.12/Concat` node during import.

On Windows, local camera enumeration and automatic local-device opens use
`CAP_ANY` only. `CAP_DSHOW` / `CAP_MSMF` by-index probes are deliberately skipped
because this OpenCV 4.11 build can warn that those backends cannot capture by
index and has crashed during repeated startup probing.

Local-device URLs accept driver-level focus controls through the existing
camera-open path, with autofocus requested by default. Use
`device:0?autofocus=0` to disable it, or
`device:0?focus=120` to disable autofocus and request a manual lens position.
Focus values and support depend on the camera and driver. Rejected settings
do not stop capture. The former Camera tab showed both the requested and
negotiated state.
The existing calibration path asks the same controller to freeze the current
lens position during sample capture and restore the configured mode afterward.

Stage-2 operators receive `const cv::Mat&` model-space frames. They must not
store frame-bus `cv::Mat` headers beyond the route call.

`PhysicalPerceptionPrimitivesLoop` owns cadence/cache decisions. SAM instance
segmentation has an extra prompt-aware reuse gate: if the object detector result
is a cache hit and the quantized detector-box/class signature is unchanged, the
loop reuses the cached mask bundle instead of re-running SAM, with
`cache_reason=detector_prompt_cache`.

## Stage 2 Auxiliary — Human Interaction

| Files | Responsibility |
|---|---|
| `PhysicalInteractionLoop.*` | Non-blocking mainloop entry point and one-frame background worker for controller-oriented hand input. |
| `PhysicalHandGestureBackend.hpp` | Backend-neutral configuration, RGB input, and adapter interface. |
| `PhysicalMediaPipeHandGestureBackend.cpp` | Optional MediaPipe Tasks C adapter; a visible unavailable adapter is compiled when MediaPipe is off. |
| `PhysicalHandGestureBus.*` | Latest operational/result snapshot consumed by the UI and future controller layer. |
| `PhysicalHandGestureResult.hpp` | MediaPipe-free 21-landmark, handedness, gesture, provenance, and telemetry contract. |
| `PhysicalGestureControlLoop.*` | Temporal hysteresis, arming/cooldown safety, and allowlisted mouse/wake routing. |
| `PhysicalGestureControlConfigIO.*` | Schema-versioned offline binding persistence through the canonical runtime configuration. |
| `PhysicalGestureEventBus.*` | Bounded semantic `Started`/`Held`/`Released` event history for controller consumers. |
| `PhysicalGestureControlResult.hpp` | Backend-free controller event and operational-status contracts. |

The interaction branch consumes `PhysicalFrameBus` independently of the main
Stage-2 primitive bundle. It does not delay Stage 2/3/4/5, and Phase 1 does not
project gestures into model context. The queue holds one pending frame. A new frame replaces that frame if the
worker has not started processing it.

The controller consumes completed interaction snapshots on the main thread. It uses confidence hysteresis and dwell and release timers to convert raw
per-frame labels into gesture events. Once a pointer binding activates,
motion follows a wrist-locked hand independently of short classifier dropouts.
Its control point blends index-tip and index-PIP landmarks, then applies
velocity outlier rejection, a time-aware One Euro filter, and a hysteretic
deadzone. Computer actions are restricted to the allowlisted binding table in
`PhysicalGestureControlConfig`. The
Interaction UI can edit and persist label/action/phase/hold/cooldown/hand
mappings and provides a no-output dry-run mode. Pointer and mouse bindings are
always forced to require an armed control session.

The interaction worker targets 30 FPS. It reduces its rate based on measured
inference time and how often a new frame replaces pending work. The former Live
diagnostics sidebar reported the effective rate, inference p95, pointer sample
rate, raw and filtered coordinates, rejected outliers, frames that skipped the
classifier, and hand reacquisitions. These mechanisms are local and do not add a network path.

## Stage 3 — Spatial Grounding

| Files | Responsibility |
|---|---|
| `PhysicalSpatialGroundingLoop.*` | Mainloop entry point; fuses frame + Stage-2 bundle with matching counters. |
| `PhysicalSpatialGroundingBus.*` | Latest spatial grounding snapshot. |
| `PhysicalSpatialGroundingResult.hpp` | Stage-3 result contract and telemetry. |
| `PhysicalMonocularDepthEstimator.*` | ONNX depth inference. |
| `PhysicalDepthMap.hpp` | Depth-map data contract. |
| `PhysicalSpatialGrounder.*` | Per-track range/surface/path-block/motion grounding. |
| `PhysicalVisualScaleFromDepth.*` | Promotes monocular VO scale using depth. |
| `PhysicalSpatialGroundingLogTag.hpp` | Stage-3 log tag. |

## Stage 5 — Localization / Mapping

| Files | Responsibility |
|---|---|
| `PhysicalLocalizationLoop.*` | Mainloop entry point; owns odometry, scale, and occupancy-grid updates. |
| `PhysicalLocalizationBus.*` | Latest localization snapshot. |
| `PhysicalLocalizationResult.hpp` | Pose/grid result contract. |
| `PhysicalVisualOdometer.*` | ORB + essential-matrix visual odometry. |
| `PhysicalOccupancyGridMapper.*` | Metric log-odds free-space grid. |
| `PhysicalLocalizationLogTag.hpp` | Stage-5 log tag. |

Stage 5 runs before Stage 4 so the world-state snapshot can include
localization results. The stage numbers do not represent execution order.

## Stage 4 — World State / Reasoning Bridge

| Files | Responsibility |
|---|---|
| `PhysicalWorldStateLoop.*` | Mainloop entry point; builds the model-facing world snapshot. |
| `PhysicalWorldStateBus.*` | Latest identity-keyed world-state snapshot. |
| `PhysicalWorldStateResult.hpp` | Stage-4 result contract. |
| `PhysicalWorldStateBuilder.*` | Fuses Stage-2/3 results into stable entity state. |
| `PhysicalWorldStateContextProjector.*` | Projects world state into session/model context. |
| `PhysicalWorldStateMemoryWriter.*` | Writes durable world-state diffs to memory. |
| `PhysicalKnownEntityRegistry.*` | Durable named identity profiles, live track bindings, explicit enrollment, temporal recognition, and deletion. |
| `PhysicalIdentityStore.*` | Versioned, atomic local persistence for named profiles and enrolled biometric templates. |
| `PhysicalFaceIdentityMatcher.*` | Pure model-compatible cosine matching with absolute and runner-up-margin rejection. |
| `PhysicalWorldStateLogTag.hpp` | Stage-4 log tag. |

## Adding or Moving Files

1. Pick exactly one stage/ownership row above.
2. Include via repository-root-relative paths from outside this folder, e.g.
   `#include "perception/physical/PhysicalFrameBus.hpp"`.
3. Keep local implementation includes minimal and direct.
4. Update this taxonomy and the [provider contract](../README.md) when the
   change affects public behavior.
5. Build Release after any physical file move; the recursive CMake glob will
   find sources, but include paths still enforce the ownership boundary.
