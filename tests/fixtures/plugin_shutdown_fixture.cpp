#include "core/plugin_tool_result.hpp"
#include "core/plugin_resource_reply.hpp"
#include <atomic>
#include <string>
#include <string_view>

#ifndef FIXTURE_NAME
#define FIXTURE_NAME "Shutdown fixture"
#endif

static grim::PluginHost api;
#ifdef FIXTURE_NATIVE_DEPENDENCY
extern "C" __declspec(dllimport) int grim_test_dependency();
#endif
#ifdef FIXTURE_TOOLS
#ifndef FIXTURE_RESULT
#define FIXTURE_RESULT "fixture result"
#endif
static std::atomic_bool ticked = false;
static void tick(double, double, void*) {
    ticked = true;
    grim::resourcesChanged(api);
}
extern "C" PLUGIN_EXPORT GrimResourceReply grim_plugin_read_resources(const GrimResourceQuery* query) noexcept {
    if (!grim::isResourceSnapshot(query)) return {GRIM_ERROR_UNSUPPORTED};
    try {
        const auto item = [](const char* kind) {
            return nlohmann::json{{"resource_id", kind}, {"kind", kind}, {"name", "Fixture"},
                {"runtime_id", uint64_t{1}}, {"state", {{"value", FIXTURE_RESULT}}}};
        };
        auto resources = nlohmann::json::array({item("fixture_init")});
        if (ticked) resources.push_back(item("fixture_tick"));
        return grim::resourceReply(resources);
    } catch (...) { return {GRIM_ERROR_UNKNOWN}; }
}
#endif
extern "C" PLUGIN_EXPORT GrimResult grim_plugin_init(const GrimPluginAPI* value, GrimPluginHandle instance) {
    if (!value || value->api_version != GRIM_API_VERSION) return GRIM_ERROR_API_VERSION_MISMATCH;
    api = {value, instance};
#ifdef FIXTURE_NATIVE_DEPENDENCY
    if (grim_test_dependency() != 42) return GRIM_ERROR_UNKNOWN;
#endif
#ifdef FIXTURE_TOOLS
    api->log(instance, GRIM_LOG_INFO, "init " FIXTURE_RESULT);
    ticked = false;
    if (const auto result = api->subscribe_system_tick(instance, tick, nullptr); result != GRIM_OK)
        return result;
#endif
#ifdef FIXTURE_FAIL_INIT
    return GRIM_ERROR_UNKNOWN;
#endif
    return GRIM_OK;
}
#ifdef FIXTURE_TOOLS
extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_tool(
    const char* tool_id, const GrimToolCall*) {
    const std::string_view id(tool_id);
    if (id == FIXTURE_NAME) return grim::toolReply(true, FIXTURE_RESULT, "", "");
#ifdef FIXTURE_EXTRA
    if (id == FIXTURE_NAME "-extra") return grim::toolReply(true, FIXTURE_RESULT, "", "");
#endif
    return {GRIM_ERROR_NOT_FOUND};
}
#endif
extern "C" PLUGIN_EXPORT void grim_plugin_shutdown() {
    api->log(api.instance(), GRIM_LOG_INFO, FIXTURE_NAME);
    api = {};
}
