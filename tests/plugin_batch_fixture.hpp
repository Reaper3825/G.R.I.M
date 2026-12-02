#pragma once
#include "core/plugin_api_impl.hpp"
#include "MMO/Core/Registries/ProviderRegistry.hpp"
#include "MMO/Core/ToolResultJson.hpp"
#include <stdexcept>
#include <utility>

class PluginBatchFixture {
public:
    explicit PluginBatchFixture(GRIM::MMO::ProviderDescriptor descriptor)
        : descriptor_(std::move(descriptor)) {}
    PluginBatchFixture(const PluginBatchFixture&) = delete;
    PluginBatchFixture& operator=(const PluginBatchFixture&) = delete;
    ~PluginBatchFixture() { unload(); }
    void load(const nlohmann::json& tools = nlohmann::json::array(), GrimToolDispatch dispatch = nullptr,
              GrimResourceRead readResources = nullptr) {
        handle_ = PluginAPI::ProviderBatch::loadFixture(descriptor_, tools, dispatch, readResources);
    }
    void unload() {
        if (handle_) PluginAPI::ProviderBatch::stopFixture(std::exchange(handle_, 0));
    }
    GrimPluginHandle handle() const { return handle_; }
    const GrimPluginAPI* operator->() const { return &PluginAPI::hostAPI(); }

private:
    GRIM::MMO::ProviderDescriptor descriptor_;
    GrimPluginHandle handle_ = 0;
};

// Exercise retained handler code without adding it back to the tool registry.
inline nlohmann::json invokeRetainedTool(const std::string& provider, const std::string& id,
                                         const std::string& arguments = {}, bool waitForCompletion = false) {
    for (const auto& native : GRIM::MMO::ProviderRegistry::instance().readyNativeProviders()) {
        if (native->identity.name != provider) continue;
        try {
            return native->invokeTool(id, arguments, waitForCompletion);
        } catch (const std::exception& error) {
            return GRIM::MMO::makeToolResult(false, "[Error] Exception while running command: " + id + ": " + error.what(),
                                            "ERR_CMD_EXCEPTION", "");
        } catch (...) {
            return GRIM::MMO::makeToolResult(false, "[Error] Exception while running command: " + id,
                                            "ERR_CMD_EXCEPTION", "");
        }
    }
    throw std::runtime_error("Retained handler provider is unavailable: " + provider);
}
