# Popup Animation and Presentation

The popup displays native 3D frames. Its animation state drives rendering, and a mailbox transfers completed frame generations to native presentation.

## Popup animation

Popup visibility follows UI activity and the idle timer. On Windows, visibility
requests use `load_in` / `fade_out` transitions. The
[voice plugin](../../../plugins/voice_plugin/README.md) owns playback and exposes
status through its tools and resources. Popup animation uses the idle state.

The loop provides the 3D renderer's base transform scale:

```text
scale = 1 + breathe * 0.02
```

Animation clips apply their own scale and alpha effects on top of that base. `updateVoiceAnim()`
in [popup_anim.cpp](../../../popup_ui/popup_anim.cpp) maintains the idle oscillation
and supports a speech pulse when given an active speaking state.

[popup_3d_renderer.cpp](../../../popup_ui/popup_3d_renderer.cpp) evaluates animation
and produces frames. `popupMailboxConsume()` must deliver a new generation
before `presentPopup3DFrame()` updates the native layered window.
Changing animation inputs does not show whether the renderer produced a new
frame or the window displayed it.

## Presets and style changes

[popup_anim_presets.hpp](../../../popup_ui/popup_anim_presets.hpp) distinguishes
one-shot clips from persistent blend poses. Presets can layer scalar
alpha/scale/emissive effects, spin, pose offsets, and mesh-cache animation.
Initialization loads built-ins and configured JSON overrides.

Change the popup's style through its presets and assets. Alternative fades,
flashes, waves, effects driven by audio amplitude, and waveform displays are
possible extensions.
Any chosen extension belongs here or in the separate [3D design](../../development/plans/ui/popup-3d.md).

## Troubleshooting

See [Diagnose popup animation](../../how-to/ui/troubleshoot-overlay.md#diagnose-popup-animation).

## Historical performance notes

See [Historical performance notes](../../development/history/ui/overlay-rendering-history.md#historical-performance-notes).
