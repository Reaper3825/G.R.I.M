#pragma once

#include "primitives/ui_3d_viewport.hpp"
#include "primitives/ui_panel.hpp"

class CadPanel final : public UIPanel {
public:
    CadPanel();

    void setViewportAttachment(std::shared_ptr<UI3DViewportAttachment> attachment);
    void setVisible(bool visible) override;
    void update(const InputState& input, float dt) override;
    bool drawOverlay(OverlayRenderer& renderer) override;
    bool shouldPassThroughAt(float x, float y) const override;
    void collectPassThroughRects(std::vector<PanelRect>& rects) const override;

private:
    void syncViewport();

    UI3DViewport viewport_;
};
