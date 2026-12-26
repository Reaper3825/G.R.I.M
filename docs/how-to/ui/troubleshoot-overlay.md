# Troubleshoot overlay input and rendering

Use these checks to locate failures in input routing, widget activation, native cursor ownership, or popup presentation.

## Diagnose cursor and input routing

- **A widget ignores a click.** Check how it activates and whether the gesture
  was canceled. Then check the widget's visible bounds and clipping, which
  panel is on top, and who owns capture or the popup. `mouseInputEnabled` is
  already set by input capture.
- **A click reaches the desktop.** Check the overlay's hit test and native
  capture. Windows can deliver clicks to an app underneath when no panel
  accepts the position and no popup, drag, resize, or router capture is active.
- **GRIM intercepts clicks outside its panels.** Check popup visibility and
  whether a panel is being dragged or resized or a widget has capture.
- **A drag gets stuck or another widget responds to the release.** Check whether
  the press and release were detected, which widget owned input that frame,
  whether the window lost focus or the panel was hidden, and whether Windows
  released native capture.
- **The custom cursor stays visible.** Check which object owns the cursor
  replacement and whether its `Restore()` call succeeded. Cursor appearance is
  independent of input routing and capture.

For manual testing, use a desktop target where clicks have no consequences.
Try overlapping panels, dragging outside a panel before releasing, switching
focus, showing and hiding the popup, and clicking in areas intended to let
input through. Desktop clicks are still possible while GRIM's UI is hidden.

The historical proposal's `mouse_filter_mode`, `require_panel_focus`, and
`click_through_margin` settings are unavailable. There is no supported benchmark
for input performance or click success.

The [UI foundation checks](../../../tests/run_ui_input_foundation.ps1) cover host
input and widget behavior. Verifying native desktop behavior requires a separate
authorized manual test. See [input tools](../../reference/input/tools.md) for commands that send
input to the desktop.

## Diagnose widget input

If a widget ignores a click, check which panel received input, whether clipping
excluded the pointer, and whether the widget saw both the press and the release.
Releasing outside a button's hitbox cancels activation. If the callback still
fails to run, check capture ownership, callback lifetime, deferred refresh, and
coordinate conversion.

From the repository root,
[run_ui_input_foundation.ps1](../../../tests/run_ui_input_foundation.ps1) supplies
host-only focused checks for input/panel/canvas contracts with drawing sinks.
Native visual rendering remains a separate QA check.

## Diagnose popup animation

1. Check actual visibility and transition state.
2. Check whether TTS is ready and playing. A synthesis failure can occur even
   when rendering works.
3. Check loop delta time and renderer initialization.
4. If state changes but the image freezes, inspect render submission and mailbox
   generation before adding window-resampling code.
5. Inspect actual asset/preset configuration rather than old sprite paths.

Provider selection belongs to
[voice configuration](../voice/voice-tuning-guide.md); the selected CosyVoice path
is not a SAPI/XTTS animation requirement.
