# Input tools

The [input provider](../../../plugins/input_plugin/README.md) owns four Debug tools
for sending input to the Windows desktop. Since API v11, the provider sends
input directly, without host forwarding or a dependency on perception. The
provider DLL must be loaded and handles one call at a time.

## Tools and arguments

The registry publishes the qualified IDs below. You can also use the aliases
declared in the manifest.

| Tool ID | Alias | Raw arguments |
|---|---|---|
| `input.move_mouse` | `move_mouse` | Two signed desktop coordinates in `x y` or `x,y` form |
| `input.click` | `click` | `left`, `right`, or `middle` at the current pointer position. An empty argument defaults to `left`. |
| `input.type` | `type` | Nonempty raw text, including leading and trailing whitespace. Typing uses a 15 ms delay. |
| `input.key` | `key` | A key name or plus-separated combination such as `ctrl+c` |

## Results and limits

- The provider rejects unknown key and mouse button names. It reports an
  error if Windows fails to send input or move the pointer.
- Success means Windows accepted the input. Check the focused application
  separately to see how it responded.
- Typing uses the byte-oriented `VkKeyScanA` function and skips characters
  that it cannot map to a key.
- Sending input through these tools requires Windows.
- The tool manifest marks all four actions as requiring confirmation. The
  [plugin API](../plugins/plugin-api.md) records the removal of the older plugin
  permission bitmask in v24.

See the [provider README](../../../plugins/input_plugin/README.md) for loading and
unloading behavior and commands to test the provider.

## Retired targeting helpers

`click_on` is retired. The [host input code](../../../core/input/README.md) still
contains helpers for calculating click targets and checking click delivery.
These helpers support focused tests and have no tool registrations.
