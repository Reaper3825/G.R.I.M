#include "core/native_render.hpp"
#include "core/plugin_api.hpp"
#include "core/window_manager.hpp"
#include "ui/primitives/ui_native_3d_viewport_attachment.hpp"
#include "ui/ui_root.hpp"
#include "ui/cad_panel.hpp"

#include <exception>
#include <memory>
#include <optional>
#include <string>

namespace {

class CadProvider {
public:
    explicit CadProvider(GrimPluginHandle instance)
        : viewportName_("CadViewport:" + std::to_string(instance)) {}
    ~CadProvider();

    void initialize(GrimPluginHandle instance);
    void render() const;

private:
    CadPanel panel_;
    std::string viewportName_;
    std::shared_ptr<UINative3DViewportAttachment> viewport_;
    std::optional<bgfx::ViewId> viewId_;
    bool renderPassRegistered_ = false;
};

std::unique_ptr<CadProvider> provider;

void CadProvider::initialize(GrimPluginHandle instance)
{
    viewport_ = std::make_shared<UINative3DViewportAttachment>(UIRoot::get().getHWND(), viewportName_);
    viewId_ = WindowManager::reserveViewIds(viewportName_, WindowManager::ViewIdRange::PanelViewport, 1).at(0);
    panel_.setViewportAttachment(viewport_);
    WindowManager::registerRenderPass(viewportName_, [](uint32_t) {
        if (provider)
            provider->render();
    });
    renderPassRegistered_ = true;
    panel_.attachToProvider(instance);
}

CadProvider::~CadProvider()
{
    if (renderPassRegistered_)
        WindowManager::unregisterRenderPass(viewportName_);
    if (viewId_) {
        GRIM::Render::resetView(*viewId_);
        WindowManager::releaseViewIds(viewportName_);
    }
    panel_.setViewportAttachment({});
    viewport_.reset();
}

void CadProvider::render() const
{
    if (!viewId_ || !viewport_ || !viewport_->lastGeometry().visible || !viewport_->hasFrameBuffer())
        return;

    GRIM::Render::setViewFrameBuffer(*viewId_, viewport_->frameBufferHandle());
    GRIM::Render::setViewRect(*viewId_, 0, 0, viewport_->frameBufferWidth(), viewport_->frameBufferHeight());
    GRIM::Render::setViewClear(*viewId_, BGFX_CLEAR_COLOR | BGFX_CLEAR_DEPTH, 0x222832FF, 1.0f, 0);
    GRIM::Render::touch(*viewId_);
}

} // namespace

extern "C" PLUGIN_EXPORT GrimResult grim_plugin_init(const GrimPluginAPI* table, GrimPluginHandle instance)
{
    const grim::PluginHost api{table, instance};
    if (!api || (api->api_version >> 16) != GRIM_API_VERSION_MAJOR ||
        api->api_version < GRIM_API_VERSION || !api->log)
        return GRIM_ERROR_API_VERSION_MISMATCH;

    try {
        provider = std::make_unique<CadProvider>(instance);
        provider->initialize(instance);
        return GRIM_OK;
    } catch (const std::exception& error) {
        api->log(api.instance(), GRIM_LOG_ERROR, error.what());
        return GRIM_ERROR_UNKNOWN;
    }
}

extern "C" PLUGIN_EXPORT void grim_plugin_shutdown()
{
    // Native panel detachment and callback draining precede provider shutdown.
    provider.reset();
}
