# Extend overlay widgets and canvases

Use the shared renderer, theme, and canvas primitives when adding a panel or a viewport. Read [widget and layout architecture](../../explanation/ui/widgets-input-layout.md) for routing and lifetime behavior.

## Authoring rules

- Keep drawing in drawing methods and widget interaction state in widgets.
- Use theme tokens/helpers; do not duplicate hover-state arrays in Settings.
- Keep input clipping/hit testing aligned with displayed geometry.
- Preserve renderer clip-stack and frame ownership when adding drawing helpers.
- Do not couple `popup_ui`'s native 3D lifecycle to overlay styling changes.
- Generic panel visibility/discovery comes through
  [panel operations](../../reference/ui/panel-operations.md), not renderer draw commands.
- Use [widget/input/layout contracts](../../explanation/ui/widgets-input-layout.md) for callback
  lifetime, pointer capture, scrolling, and coordinate transforms.

## Extend the canvas

```cpp
#include "ui/primitives/ui_canvas.hpp"

class GameCanvas : public UICanvas {
    void drawCanvasContent(OverlayRenderer& renderer) override {
        drawWorldRect(renderer, {{20,20},{160,80}}, 0xFF303848);
        drawWorldText(renderer, {32,32}, "Room", 0xFFFFFFFF);
    }
};
```
