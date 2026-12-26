# Desktop input

GRIM can send input to the desktop, route keyboard and mouse events to its own
UI, and change the system cursor. Use input tools only with authorization because
they act on the current desktop and the focused application.

## Tutorial

- [Trace your first plugin tool](../tutorials/plugins/trace-a-tool.md)

## Reference

- [Input tools](../reference/input/tools.md) — registered tools, raw arguments,
  and results.
- [UI panel operations](../reference/ui/panel-operations.md) — panel lifecycle
  and requests to the UI thread.

## Explanation

- [Cursor and capture](../explanation/input/cursor-filtering.md#cursor-and-capture)
  — how input observation, clicks, drags, and cursor restoration work.
- [UI widgets, input, and layout](../explanation/ui/widgets-input-layout.md)
  — hitboxes, activation, clipping, and canvas geometry.

## Ownership

- The [input provider](../../plugins/input_plugin/README.md) owns the four
  desktop tools, argument parsing, and native Windows execution. API v11 moved
  Windows input execution into the provider and removed the host forwarding
  slot from the plugin API.
  See [plugin deployment](../../plugins/README.md#input-plugin).
- The host owns input observation, UI routing, native window hit testing, and
  cursor appearance. Hiding GRIM UI leaves desktop input available.
- The perception provider handles its own capture and observation data. See
  [physical perception](../../plugins/perception_plugin/README.md) for camera and
  gesture control.

## Retained targeting primitives

`click_on` is retired. Parsers, geometry helpers, and low-level methods for
scrolling and double-clicking remain available as implementation primitives.
See [retired targeting helpers](../reference/input/tools.md#retired-targeting-helpers).
