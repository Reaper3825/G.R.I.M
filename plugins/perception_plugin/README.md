# Perception provider — API v9

The provider owns digital and physical capture, OCR and native UI inspection,
and the detection, segmentation, classification, pose, face, text, and tracking
operators. It also manages calibration, gesture recognition, spatial grounding,
localization, world-state fusion, internal buses, and the workers, models, and
devices these features use.

## Breaking boundary

No host perception implementation is linked. `PerceptionContextManager`, the
legacy capture/OCR/vision wrappers and their detached initialization are removed.
No compatibility service, automatic question routing, session projection,
automatic durable-memory writes, device-server pointer, environment-panel
factory, gesture input/wake dispatch, or host model-registry wiring remains.
The old three perception tool names and `click_on` are retired. Pure targeting
and input-device primitives remain under `core/input`.

The digital and physical primitives remain private to the provider. C++ and
OpenCV objects stay inside the DLL. UI, session, and memory integrations consume
copied JSON from tools or the `perception.observations` resource.

## Lifecycle

At load, the provider stages its tools, an idle observation resource, and a
system-tick subscription. Capture and inference start when requested through
tools. The provider advances the physical stages on the first host frame after
each 33 ms polling deadline. Those stages still wait for calibration when
required and keep results tied to their source frame.

At unload, the host waits for active tick callbacks. The provider then joins
its analysis and capture workers before releasing engines and frame caches.
Stopping and restarting resets the shutdown flags. The provider uses no detached
workers.

## Tools

All tools accept JSON objects and return structured output. They are Debug tools.

| Tool | Arguments / behavior |
|---|---|
| `perception.observe` | `{}`: latest digital OCR/UI observations, physical primitive state/detections/text, gesture landmarks and world entities; unavailable observations are explicit. Does not capture or persist memory. |
| `perception.digital.start` | `mode`: `active-monitor` (default), `active-window`, `virtual-desktop`, or `monitor` with `monitor_index`; `interval_ms`: 33–60000 (default 1000); `ocr` and `automation` booleans. |
| `perception.digital.stop` | `{}`: stop/join digital workers and clear their buses. |
| `perception.physical.open` | `url` and optional `label`: open an explicit camera source, e.g. `device:0`; alternatively `left_url` and `right_url` open stereo sources, with optional `left_label`, `right_label`, and `maximum_pair_skew_ms`. Replacing an active camera resets the physical pipeline. |
| `perception.physical.close` | `{}`: stop physical stages and close devices. |
| `perception.configure` | `operator` plus object-valued `config`. Config replacement is explicit and not automatically persisted. |
| `perception.calibrate` | `action`: `automatic` (default), `start`, `stop`, `sample`, `solve`, `save`, `load`, `clear`, or `pattern` (with `cols`, `rows`, `square_meters`); requires an open physical camera. |

Operator identifiers: `object_detector`, `semantic_segmenter`, `image_classifier`,
`pose_estimator`, `scene_text_reader`, `facial_expression`, `face_recognizer`,
`entity_tracker`, `instance_segmenter`, `depth`, `hand_gestures`, `conditioning`,
`spatial_grounder`, `odometry`, `occupancy_grid`, and `world_state`.
Supported scalar config fields are enumerated in `perception_config.cpp`; unknown
fields are rejected by the model-operator adapters. An empty model path reports
`NoModelConfigured`. The former `ai_config` and MMO vision settings no longer
load models.
No automatic downloads, dependency installation, or model-server startup occurs.

Digital observations carry frame provenance, desktop/source rectangles, OCR
regions and confidence, and UI-control bounds with the status of the match to
the target. Physical primitive snapshots include their frame ID and each
operator's status and errors. World-state snapshots carry their own frame ID.
Compare frame IDs before combining snapshots from asynchronous stages. The
provider keeps dense masks, depth maps, and detailed operator results inside the
DLL.

## Build and validation

Use installed dependencies and deploy the library only with a host and other
plugins built for the same ABI. API v9 required a coordinated rebuild.

```powershell
cmake -S plugins/perception_plugin -B .codex-build/perception-owned -G "Visual Studio 17 2022" -A x64 -DGRIM_DEPLOY_PLUGINS=OFF -DGRIM_PERCEPTION_PROVIDER_TESTS=ON
cmake --build .codex-build/perception-owned --config Release --target perception_plugin perception_provider_tests --parallel 4
# Ensure installed native dependency DLLs are available on PATH.
ctest --test-dir .codex-build/perception-owned -C Release --output-on-failure
```

The provider test loads the real DLL. It checks rejection of the old ABI, idle
startup without observations, malformed requests, failed initialization, and
repeated shutdown and reload.
It does not open devices or execute inference. Separate input/registry lifecycle
tests and pure click-target geometry tests cover the host decoupling.

MediaPipe is optional and uses the existing audited local binaries when enabled.
The primitive backend reports when MediaPipe is unavailable. OpenCV, Tesseract and ONNX
Runtime are linked by the provider; no GRIM host symbols are imported.
