# Cursor, capture, and input routing

GRIM reads mouse and keyboard input even when its UI is hidden. This guide
explains how GRIM decides which widget gets that input, how windows keep
receiving events during a drag, and how GRIM changes the system cursor.

The November 8, 2026 source review replaced the old guide to mouse input and
panel visibility. That review covered the code for desktop and game
interactions without testing them live.

- [Cursor and capture](#cursor-and-capture)
- [UI routing and focus](#ui-routing-and-focus)
- [Native window hit-testing and capture](#native-window-hit-testing-and-capture)
- [System cursor ownership](#system-cursor-ownership)
- [Troubleshooting and review](#troubleshooting-and-review)

## Cursor and capture

| Boundary | Owner | Meaning |
|---|---|---|
| Hardware observation | `InputState`, `PlatformInput` | Reads the pointer position and button and key states without consuming OS events |
| UI routing | `UIRoot`, `InputRouter`, widgets | Chooses which GRIM panel and widget receive input |
| Native hit testing and capture | Overlay and viewport window procedures, `PlatformWindow` | Determines which window receives pointer input, including during a drag |
| Cursor appearance | `GRIM::Input::Cursor` | Replaces the system's normal pointer and restores the configured cursor scheme |

### Capture is always enabled

[InputState::shouldProcessMouseInput](../../../core/input_parser.cpp#L12)
always returns `true`. Both `capture()` and `captureFromHWND()` set
`mouseInputEnabled = true` regardless of
`isPopupVisible() || shouldReceiveInputAt(...)`. Hiding a panel or popup leaves
the recorded button state alone and does not block desktop clicks.

`capture()` records the desktop pointer position and the state of mouse buttons
and keys. The UI uses
[captureFromHWND](../../../core/input_parser.cpp#L64), which records window-relative
coordinates and falls back to desktop coordinates without a window. It compares
each button and key with its previous state to detect presses and releases. It
also resets wheel, text, and clipboard data each frame.

[Windows PlatformInput](../../../core/platform_input.cpp#L132) polls buttons and
keys with `GetAsyncKeyState` and reads the pointer with `GetCursorPos` and
`ScreenToClient`. GRIM keeps tracking pointer position, movement, and key state
regardless of panel visibility, even when another app has focus. Polling reads
that state without blocking OS input.

## UI routing and focus

[The application frame tick](../../../core/system_tick.cpp#L19) captures raw input,
updates the shared mouse and keyboard state, and processes wake and global
bindings before checking whether the overlay is the active input window. If it
is inactive, the tick sets `interactionCancelled` to cancel UI gestures. Global
bindings still see the raw input.

[UIRoot::update](../../../ui/ui_root.cpp#L70) updates visible panels and routes
pointer and keyboard input to their respective owners.

- **Pointer.** GRIM uses the panel with capture if there is one. Otherwise it
  uses the panel that owns an open popup or, if there is no popup, the topmost
  visible panel that accepts input at the pointer position.
- **Keyboard.** An open popup takes priority over the focused panel. If neither
  has keyboard ownership, GRIM uses the panel receiving pointer input. Clicking
  away can clear keyboard focus.
- **Cancellation.** Pressing Escape while a widget has capture cancels the
  gesture. Setting `interactionCancelled` also cancels it.

[InputRouter](../../../ui/input/ui_input_router.hpp#L16) runs on the UI thread and
uses the input already collected for that frame. It tracks who owns capture,
popups, focus, and wheel input. After a widget releases capture, the router
keeps pointer capture assigned to that widget for the rest of the frame so a
sibling processed later cannot receive the same click or button release. The
router clears ownership when a panel is hidden or removed or when an owning
widget no longer reports in during the frame.

Widgets check their own bounds and clipping and decide when to activate. A
standard button activates on a valid release inside its hitbox. See
[widgets and layout](../ui/widgets-input-layout.md).

After updating the panels, GRIM uses the widget's capture state to set or
release native pointer capture. That step leaves the system cursor and button
states alone.

## Native window hit-testing and capture

The Windows overlay's
[WM_NCHITTEST](../../../core/window_manager.cpp#L243) handler converts screen
coordinates to window-relative coordinates. It returns `HTCLIENT` if a panel
accepts input there, a panel is being dragged or resized, the router has
capture, or the popup is visible. Otherwise it returns `HTTRANSPARENT`.

GRIM [refreshes its hit-test cache](../../../ui/ui_root.cpp#L290) each frame with
panel rectangles and drag and capture state. The hit test checks pass-through
rectangles before checking panel rectangles. A drag or visible popup can make
the overlay claim positions outside a panel, including positions outside the
popup itself.

When the overlay returns `HTTRANSPARENT`, Windows can deliver clicks to the
desktop or an app underneath according to its window, thread, activation, and
capture rules. When the overlay returns `HTCLIENT`, each widget still decides
whether to activate.

[setInputPointerCapture](../../../core/platform_window_win32.cpp#L341) uses
`SetCapture` and `ReleaseCapture` so a drag can continue outside the window.
[ViewportWndProc](../../../core/platform_window_win32.cpp#L82) also captures the
pointer on a button press and releases capture when the last button goes up or
the window loses focus.
The overlay's `WM_MOUSEACTIVATE` returns `MA_ACTIVATE`.

[UIRoot::updateOverlayInteraction](../../../ui/ui_root.cpp#L161) calls the platform
click-through helper. The [Windows helper](../../../core/platform_window_win32.cpp#L408)
does nothing. On Windows, the overlay's `WM_NCHITTEST` handler determines whether
clicks can pass through. Other platforms implement window interaction
separately. See [popup design](../../development/plans/ui/popup-3d.md) for the native popup's behavior.

## System cursor ownership

[Cursor](../../../core/input/Cursor.hpp#L24) manages changes to the system cursor.
Instances cannot be copied or moved. Derived classes supply a premultiplied ARGB
bitmap. Its width and height must each be 1–256 pixels, the pixel count must
match those dimensions, and the hotspot must be inside the bitmap.

- [Apply](../../../core/input/Cursor.cpp#L150) validates and converts the bitmap,
  then replaces Windows `OCR_NORMAL` with `SetSystemCursor`. The OS consumes the
  replacement handle. A mutex protects the record of the current owner for
  the life of the process. Applying a new cursor clears the previous owner's
  applied flag. `Apply()` returns failure on unsupported platforms.
- [Restore](../../../core/input/Cursor.cpp#L186) restores the user's configured
  cursor scheme through `SPI_SETCURSORS` only for the current owner. An older
  owner cannot undo a newer replacement.

Check the return values of `Apply()` and `Restore()` and use `LastError()` to
diagnose failures. If restoration fails, the object can remain the cursor owner.
The destructor attempts to restore the cursor and catches any exceptions. Call
`Restore()` on the current owner and check its return value to confirm
restoration.

The change affects the normal pointer's appearance across the system. Pointer
position, click handling, capture ownership, and authorization to send desktop
input are separate.

## Troubleshooting and review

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
authorized manual test. The source review involved no test runs, program runs,
captures, or desktop input. See [input tools](../../reference/input/tools.md) for commands that send
input to the desktop.
