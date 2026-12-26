# Rendering and Theme

This guide describes the overlay renderer, its shared theme, and how it draws
panels. Use the implementation to verify details from the older glass,
renderer, and styling guides.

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

- Keep drawing in drawing methods and widget interaction state in widgets.
- Use theme tokens/helpers; do not duplicate hover-state arrays in Settings.
- Keep input clipping/hit testing aligned with displayed geometry.
- Preserve renderer clip-stack and frame ownership when adding drawing helpers.
- Do not couple `popup_ui`'s native 3D lifecycle to overlay styling changes.
- Generic panel visibility/discovery comes through
  [panel operations](../../reference/ui/panel-operations.md), not renderer draw commands.
- Use [widget/input/layout contracts](widgets-input-layout.md) for callback
  lifetime, pointer capture, scrolling, and coordinate transforms.

## Future design work

The old polish proposal listed tooltips, keyboard navigation, smooth transitions,
accessibility contrast targets, and advanced theming. Those are design topics,
not verified universal features or fixed 150-ms/60-FPS contracts. Reconsider
them here against actual widget behavior before adopting a requirement.

Earlier estimates for half-resolution blur and dirty-cache updates came from a
proposal. Measuring the current desktop capture and Gaussian blur requires a
named configuration and an authorized native UI test. Use measured results for
performance or visual quality claims. No runtime test or build was performed for this consolidation.
