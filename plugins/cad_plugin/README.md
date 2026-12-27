# CAD plugin

The CAD plugin owns the native CAD panel and its viewport. The current
foundation presents an empty 3D viewport using GRIM's shared bgfx context.

## Ownership and lifecycle

The provider creates the `cad` panel during initialization and attaches it to
its plugin instance. The host supplies the native UI, frame scheduling, view ID
allocator, and bgfx context. The plugin owns its viewport attachment and render
pass. Each provider instance reserves its own panel view ID so replacement
instances cannot release one another's render state.

The panel starts hidden. The existing UI provider discovers it as `panel:cad`.
Use `ui.show` with `{"panel_id":"cad"}` to open the panel and `ui.hide` with the
same argument to hide it. Panel movement, resizing, minimizing, and visibility
update the native viewport through the shared UI attachment. The render pass
clears the visible framebuffer's color and depth buffers each frame.

On retirement, the host detaches the native panel before provider shutdown.
The plugin unregisters its render callback, resets and releases its view ID,
and destroys its native viewport attachment. The host retains its shared bgfx
context.

## Build integration

The provider participates in the shared plugin catalog and deployment system.
Host-tree builds import `GRIM_EXPORT`. Standalone Windows builds require a
matching `GRIM_HOST_IMPORT_LIBRARY`. Standalone macOS builds resolve native
host symbols at load time. See the [native plugin guide](../README.md) and
[plugin ABI](../../docs/reference/plugins/plugin-api.md#native-provider-panels).

## Next implementation phase

Add an independently benchmarkable geometry core with dimensionally accurate
primitive construction, topology validation, and an Open CASCADE backend.
Subsequent work connects tessellated geometry to the existing viewport and adds
camera controls, selection, and parametric operations.
