# Popup Animation and Presentation

The popup displays rendered 3D frames. Overlay panel styling is handled
separately. Window scaling and fragment-shader replacement tutorials describe
the former sprite popup.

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

1. Check actual visibility and transition state.
2. Check whether TTS is ready and playing. A synthesis failure can occur even
   when rendering works.
3. Check loop delta time and renderer initialization.
4. If state changes but the image freezes, inspect render submission and mailbox
   generation before adding window-resampling code.
5. Inspect actual asset/preset configuration rather than old sprite paths.

Provider selection belongs to
[voice configuration](../../how-to/voice/voice-tuning-guide.md); the selected CosyVoice path
is not a SAPI/XTTS animation requirement.

## Historical performance notes

The old GDI `StretchBlt` fix described a sprite-scaling pipeline and unverified
2-to-60-FPS/GPU-acceleration claims. It is not proof of the current 3D readback
or presentation cost and must not be reapplied as the active renderer design.
A 16 ms sleep specifies the pause between iterations. It does not measure the
frame rate.

Measure current render, readback/mailbox, presentation, and visibility costs
separately before claiming performance. This consolidation ran no host,
voice, renderer, or model runtime.
