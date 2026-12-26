# Rendering and Theme

The overlay renderer draws panel surfaces and controls using a shared theme. Its modules share frame and cache ownership while widget interaction follows the input router.

## Module ownership

[OverlayRenderer](../../../ui/overlay_renderer.hpp) has one public API with
the implementation split across these files.

| Implementation | Owns |
|---|---|
| [overlay_renderer.cpp](../../../ui/overlay_renderer.cpp) | Platform init/shutdown, frame begin/end, clipping, dirty regions |
| [overlay_renderer_text.cpp](../../../ui/overlay_renderer_text.cpp) | UTF-8/font/icon atlas loading, text drawing and measurement; sole STB font implementation |
| [overlay_renderer_primitives.cpp](../../../ui/overlay_renderer_primitives.cpp) | Software rectangles, rounded shapes/borders, glow, and lines |
| [overlay_renderer_blur.cpp](../../../ui/overlay_renderer_blur.cpp) | Separable Gaussian blur, scratch, and kernel cache |
| [overlay_renderer_backdrop.cpp](../../../ui/overlay_renderer_backdrop.cpp) | Synthetic backdrop/noise and region copies |
| [overlay_renderer_glass.cpp](../../../ui/overlay_renderer_glass.cpp) | Panel composition, desktop capture, distortion, grain, and panel caches |

Glass composition can call the drawing primitives and blur routines. Other
modules load fonts and manage the platform frame. Panel and window interaction
is handled separately from drawing.

## Rendering and theme

[UITheme](../../../ui/ui_theme.hpp) defines the shared colors, typography,
spacing, sizes, and blur setting. The current palette uses neutral charcoal with
muted blue-gray accents. The older amber and cyan tables describe a proposal.

Use dark or recessed surfaces with legible text, subtle borders and highlights,
and consistent spacing so readers can see which controls belong together.
Use existing tokens instead of copying old hex values into each panel.
[UIDrawHelpers](../../../ui/ui_draw_helpers.hpp) supplies section/divider/widget
helpers; that does not imply every panel already uses identical layouts.

[UIPanel::drawOverlay](../../../ui/primitives/ui_panel.cpp) calls `drawGlassPanel`
with theme values, a panel cache identity, and drag/resize deferral. It renders
rounded chrome dots, a centered title, and a resize grip. Maximized panels
use zero corner radius. Rounded primitives are supported: the old
"cannot draw rounded corners" limitation is obsolete.

## Glass, backdrop, and blur

`drawGlassPanel()` reads the platform blur style and distinguishes native
platform blur from software desktop capture. The software path requests
`PlatformWindow::captureDesktopBehindOverlay()` when there is an overlay handle,
blur is enabled, intensity is positive, and native blur does not own the backdrop.
The old overlay-only/no-desktop-capture restriction is not current.

The glass unit owns geometry/masks, distortion sampling, cache invalidation,
grain, and readable tint/borders. Cache refresh considers frame cadence and
backdrop sample changes; dragging/resizing can defer refresh. This is not a
new instruction to capture desktop content from unrelated widget code.

`blurRegion()` currently constructs normalized Gaussian weights and performs
horizontal and vertical passes over a clipped buffer region. The older header
comment calls it a box blur. Glass composition calculates the distortion and
frost radius from the theme radius and runtime blur intensity. The old recipe
used a fixed radius of 6.

Capture buffers, blur scratch, kernel caches, and per-panel caches have different
owners. The glass code can reuse a previous capture when no fresh image is
available.

## Authoring rules

See [Authoring rules](../../how-to/ui/extend-overlay-widgets.md#authoring-rules).

## Future design work

See [Future design work](../../development/history/ui/overlay-rendering-history.md#future-design-work).
