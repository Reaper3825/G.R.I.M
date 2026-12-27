#include "cad_panel.hpp"

#include "overlay_renderer.hpp"

#include <algorithm>
#include <utility>

CadPanel::CadPanel()
    : UIPanel("CAD", true, "cad", false)
{
    position = {260.0f, 220.0f};
    size = {1180.0f, 800.0f};
    setVisible(false);
}

void CadPanel::setViewportAttachment(std::shared_ptr<UI3DViewportAttachment> attachment)
{
    if (attachment)
        viewport_.attachViewport(std::move(attachment));
    else
        viewport_.detachViewport();
}

void CadPanel::setVisible(bool visible)
{
    UIPanel::setVisible(visible);
    syncViewport();
}

void CadPanel::update(const InputState& input, float dt)
{
    UIPanel::update(input, dt);
    syncViewport();
}

bool CadPanel::drawOverlay(OverlayRenderer& renderer)
{
    if (!UIPanel::drawOverlay(renderer)) {
        viewport_.syncViewportGeometry(position, false);
        return false;
    }

    syncViewport();
    if (viewport_.getGeometry().visible)
        viewport_.drawOverlay(renderer, position);
    renderer.popClipRect();
    return true;
}

bool CadPanel::shouldPassThroughAt(float x, float y) const
{
    return isVisible() && !isMinimized() && viewport_.containsScreenPoint(x, y);
}

void CadPanel::collectPassThroughRects(std::vector<PanelRect>& rects) const
{
    const auto geometry = viewport_.getGeometry();
    if (isVisible() && !isMinimized() && geometry.visible)
        rects.push_back({geometry.logicalOrigin, geometry.logicalSize});
}

void CadPanel::syncViewport()
{
    constexpr float padding = 16.0f;
    const PanelRect content = getContentRect();
    const float width = std::max(0.0f, content.size.x - 2.0f * padding);
    const float height = std::max(0.0f, content.size.y - 2.0f * padding);
    viewport_.setPosition(content.origin.x - position.x + padding,
                          content.origin.y - position.y + padding);
    viewport_.setSize(width, height);
    viewport_.syncViewportGeometry(position, isVisible() && !isMinimized() && width > 0.0f && height > 0.0f);
}
