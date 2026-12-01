#include "core/plugin_tool_result.hpp"
#include "core/plugin_resource_reply.hpp"
#include <string_view>
#include "core/plugin_api.hpp"
#include "system_info_provider.hpp"
#include "system_info_command.hpp"
#include <memory>
#include "plugins/plugin_logging.hpp"

namespace {
std::unique_ptr<GRIM::SystemInfo::Provider> provider;
GrimToolReply call(const GrimToolCall*, void* context) {
    const auto value = formatSystemInfo(static_cast<GRIM::SystemInfo::Provider*>(context)->detectHardware());
    return grim::toolReply(value);
}
}
extern "C" PLUGIN_EXPORT GrimResult grim_plugin_init(const GrimPluginAPI* table, GrimPluginHandle instance) {
    const grim::PluginHost api{table, instance};
    if (!api || (api->api_version >> 16) != GRIM_API_VERSION_MAJOR || api->api_version < GRIM_API_VERSION)
        return GRIM_ERROR_API_VERSION_MISMATCH;
    grim::plugin::setLoggingAPI(api);
    provider = std::make_unique<GRIM::SystemInfo::Provider>(api);
    try { provider->refresh(); } // Probe failure keeps explicit unavailable or stale readings.
    catch (...) { return GRIM_ERROR_UNKNOWN; }
    return GRIM_OK;
}
extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_tool(
    const char* tool_id, const GrimToolCall* request) {
    if (!tool_id) return {GRIM_ERROR_INVALID_PARAM};
    const std::string_view id(tool_id);
    if (id == "system_info") return call(request, provider.get());
    return {GRIM_ERROR_NOT_FOUND};
}

extern "C" PLUGIN_EXPORT GrimResourceReply grim_plugin_read_resources(const GrimResourceQuery* query) noexcept {
    if (!grim::isResourceSnapshot(query) || !provider) return {GRIM_ERROR_UNSUPPORTED};
    try { return grim::resourceReply(provider->resources()); }
    catch (...) { return {GRIM_ERROR_UNKNOWN}; }
}

extern "C" PLUGIN_EXPORT void grim_plugin_shutdown() {
    provider.reset();
    grim::plugin::setLoggingAPI({});
}
