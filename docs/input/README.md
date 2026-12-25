# Desktop input

GRIM can send input to the desktop, route keyboard and mouse events to its own
UI, and change the system cursor. Use input tools only with authorization because
they act on the current desktop and the focused application.

| Guide | What it covers |
|---|---|
| [Input tools](TOOLS.md) | The four registered tools, their raw arguments, and what success means |
| [Cursor and capture](CURSOR_FILTERING.md#cursor-and-capture) | How GRIM observes input, how Windows handles clicks and drags, and who can restore the cursor |
| [UI widgets, input, and layout](../ui/WIDGETS_INPUT_LAYOUT.md) | Widget hitboxes, activation, clipping, and canvas geometry |
| [UI panel operations](../ui/PANEL_OPERATIONS.md) | Panel lifecycle and requests to the UI thread, separate from synchronous desktop input calls |

## Ownership

- The [input provider](../../plugins/input_plugin/README.md) owns the four
  desktop tools, argument parsing, and native Windows execution. API v11 moved
  Windows input execution into the provider and removed the host forwarding
  slot from the plugin API.
  See [plugin deployment](../../plugins/README.md#input-plugin).
- The host owns input observation, UI routing, native window hit testing, and
  cursor appearance. Hiding GRIM UI leaves desktop input available.
- The perception provider handles its own capture and observation data. See
  [physical perception](../PHYSICAL_PERCEPTION_SUBSYSTEM.md) for camera and
  gesture control.

## Historical notes

On November 8, 2026, a review of the source brought the earlier input-control,
intelligent-input, exact-click, and mouse-filtering notes together in these
guides. That review was limited to source inspection and involved no builds,
program runs, desktop input, captures, or runtime tests.

Old self-learning and `ActionExecutor` tutorials describe earlier designs.
`click_on` is retired. The codebase still has parsers, geometry helpers, and
low-level methods for scrolling and double-clicking. Those helpers have no tool
registrations.
