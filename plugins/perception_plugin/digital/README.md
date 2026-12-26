> Ownership update: these implementations now belong to the perception DLL.
> Host projectors, panels, memory writers and gesture action dispatch described
> historically below were removed in API v9. See [current provider contract](../README.md).

# Digital Perception: Capture Spine and Frame-Coherent Primitives

Namespace: `GRIM::Perception::Digital`

This directory contains screen capture, OCR, and optional native UI inspection.
It produces the observations used for reasoning. Multimodal inference, durable
memory, and input control belong outside these capture and analysis stages.

## Runtime flow

1. `DigitalEnvironmentLoop` captures at a configured cadence on a worker thread.
2. `DigitalCaptureSource` resolves the active monitor, selected monitor, active
   window, or virtual desktop from the live operating-system display directory.
3. `DigitalFrameBus` publishes one immutable `DigitalFramePacket` per attempt.
   Failed attempts are published too, with an empty image and explicit status.
4. `DigitalPerceptionPrimitivesLoop` consumes the exact immutable frame on a
   separate worker. It reports OCR status across platforms. An optional native
   automation provider can also describe UI controls.
5. `DigitalPerceptionPrimitiveBus` publishes one coherent OCR + automation
   snapshot carrying the source frame counter.

Before API v9, the host also used the following consumers.

6. `DigitalContextProjector` pulls capture and primitive snapshots and updates
   `SessionContextManager::VisualContext::DigitalVisual` for the default session.
7. `RouterMetadataBuilder` exposes both OCR and structured controls to reasoning.
8. `UIDigitalEnvironmentPanel` consumes the same buses for human-visible preview
   and telemetry. It never captures pixels itself.

Analyzers and the former Digital Environment panel read from `DigitalFrameBus`.
Independent recapture would break the link between the image and its analysis.

## Files

| File | Ownership |
|---|---|
| `DigitalCaptureTypes.*` | Capture requests, monitor descriptors, metadata, statuses, device origin, and string conversion. |
| `DigitalCaptureSource.*` | Platform source factory and Win32 capture implementation. |
| `DigitalFrameBus.*` | Immutable latest-attempt handoff with per-consumer cursors. |
| `DigitalEnvironmentLoop.*` | Worker lifecycle, cadence, counters, and capture health. |
| `DigitalPerceptionPrimitiveTypes.*` | Portable OCR-region, UI-element, status, and provenance contracts. |
| `DigitalOcrProvider.*` | Cross-platform OCR provider contract and local Tesseract implementation. |
| `DigitalAutomationProvider.*` | Optional platform-native structure provider; Windows UI Automation today. |
| `DigitalPerceptionPrimitivesLoop.*` | Independent frame consumer and provider orchestration worker. |
| `DigitalPerceptionPrimitiveBus.*` | Immutable latest semantic snapshot with frame-counter coherence. |
| `DigitalContextProjector.*` | Capture + primitive buses to live reasoning context. |
| `DigitalCaptureProbe.*` | Deterministic contracts and live capture verification. |

## Capture contract

Successful frames are top-down `CV_8UC3` OpenCV matrices in `BGR8_SRGB`.
`DigitalCaptureMetadata::source_rect` uses physical virtual-desktop pixels and
may have a negative origin. The application opts into per-monitor-v2 DPI
awareness before any window is created.

Every attempt carries timestamps, backend and duration, source rectangle and
display DPI, foreground metadata, explicit status/error, and source device ID,
platform, and transport. The device origin lets the analysis worker tell whether it can run native UI
inspection for that frame.

`DigitalFrameBus` clones a successful image once at publish time. Consumers keep a reference to the immutable packet and share its `cv::Mat`
storage.

## Windows capture backend

Capture uses a checked GDI DIB-section backend with `CAPTUREBLT`. Every resource
allocation and `BitBlt` result is validated. Monitor enumeration comes directly
from `EnumDisplayMonitors` on every capture. The GRIM overlay is marked
`WDA_EXCLUDEFROMCAPTURE`. A future Windows Graphics Capture backend can implement
`DigitalCaptureSource` without changing downstream consumers.

## OCR is the portable baseline

OCR consumes captured pixels and therefore works for any device whose frames can
enter `DigitalFrameBus`: local Windows/macOS/Linux capture, a remote iOS stream,
or a future browser/device agent. The default provider is Tesseract and can be
replaced behind `DigitalOcrProvider` without changing the bus, panel, or router.

OCR returns full text, line rectangles, confidence, provider status, timing, and
the exact source frame counter. A slow OCR pass can skip intermediate frames. It still analyzes the published
image and tags the result with that image's frame counter.

## Optional native automation branch

For a locally captured native Windows frame, `DigitalAutomationProvider` queries
the foreground Windows UI Automation tree. It returns visible roles, names,
automation IDs, enabled state, and desktop bounds. Password controls are marked
and names are replaced with `[protected]`. The result records whether the target
changed between capture and inspection.

Use native controls for structural grounding only when inspection succeeded,
returned elements, and still matches the foreground target in the captured
image. The same snapshot includes OCR as the portable source of text.
The loop will not run host Windows automation against remote, non-Windows, or
non-native frames. Other platforms can add optional providers later; none is a
dependency of the portable pipeline.

## Digital Environment panel

Before API v9, the `Digital` button in the Console toolbar opened this panel.
The capture controls selected the source and interval, requested a frame, paused
and resumed capture, refreshed displays, and toggled layered-window capture.

The `Capture`, `OCR`, and `Windows Automation` views showed capture health or
analysis results. The panel drew OCR regions using frame-local coordinates and
mapped automation controls from physical desktop coordinates into the captured
rectangle. Its frame-sync indicator kept the panel from showing stale boxes as if they
belonged to the current preview.

## Probe

Before the provider migration, the host executable ran this probe and exited.
The command is retained here for historical reference. Use the current provider
contract for capture tools.

```powershell
GRIM.exe --digital-capture-probe --duration 60 --interval-ms 1000 `
  --mode active-monitor --output data/digital_capture_probe.png
```

Modes are `active-monitor`, `monitor`, `active-window`, and `virtual-desktop`.
Use `--monitor-index N` for a selected monitor.

## Primitive exit criteria

- Every successful frame produces OCR or an explicit unavailable, disabled, or
  failed status.
- Windows UI Automation produces typed controls for a matching local foreground
  window and fails explicitly elsewhere.
- Remote/non-Windows provenance cannot be mistaken for a local Windows target.
- OCR and automation share one immutable snapshot and source frame ID.
- Router context exposes OCR text/regions, UI elements, provider health, target
  correlation, device origin, and capture/primitive provenance.
- The panel visualizes exact-frame OCR/UI boxes and reports analysis lag.
- Neither primitive provider captures the screen or controls user input.

## Next phase boundary

The former host `click_on` path used fresh active-window capture and these
structured OCR/native-control bounds outside the primitive providers and
background loop. See [retired targeting helpers](../../../docs/reference/input/tools.md#retired-targeting-helpers)
for the current status of `click_on` and the retained helpers.

The proposed semantic layer would combine overlapping OCR regions and native
controls into UI entities that work across devices. A later step would add
on-demand visual descriptions for canvases, games, images, and video. Decide
what to retain and redact before saving any captured text.
