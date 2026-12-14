// Exercise the real API implementation and registry with host service sinks.
#include "plugin_batch_fixture.hpp"
#include "core/plugin_manager.hpp"
#include "core/plugin_manifest.hpp"
#include <future>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <condition_variable>
#include <chrono>
#include <atomic>
#include <thread>
#include "core/plugin_tool_result.hpp"
#include "core/plugin_resource_reply.hpp"
#include "MMO/Core/HardwareInventory.hpp"
#include "MMO/Core/Registries/ToolRegistry.hpp"
#include "world_lab/live_world_session.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

GRIM::MMO::HardwareInventory g_hardwareInventory;
static std::vector<std::string> logs;
static std::mutex logsMutex;
void logDebug(const std::string&, const std::string& message) { std::lock_guard lock(logsMutex); logs.push_back(message); }
void logError(const std::string&, const std::string& message) { std::lock_guard lock(logsMutex); logs.push_back(message); }
std::vector<std::string> pluginTestLogSnapshot() {
    std::lock_guard lock(logsMutex);
    return logs;
}
void notifyPopupActivity() {}
void showPopup() {}
std::vector<std::string> pluginNotifications;
void publishPluginNotification(const std::string& title,const std::string& message) { pluginNotifications.push_back(title+": "+message); }

namespace {
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
std::atomic<int> releasedReplies{0};
using Json = nlohmann::json;
Json definition(const char* id) {
    return {{"tool_id", id}, {"description", "A complete test tool"}, {"usage", "test [arguments]"},
        {"category", "test"}, {"argument_format", "raw_text"},
        {"is_informational", false}, {"needs_confirmation", false}};
}

PluginBatchFixture* alphaAPI = nullptr;
GrimToolReply dispatchIdentify(const char*, const GrimToolCall* call) {
    (*alphaAPI)->log(alphaAPI->handle(), GRIM_LOG_INFO, "callback");
    const bool success = std::string_view(call->arguments, call->arguments_size) != "unknown";
    auto result = GRIM::MMO::makeToolResult(success, "owned local message",
        success ? "" : "ERR_TOOL_COMPLETION_UNKNOWN", "", {{"answer", 42}});
    result["provider_field"] = "preserved";
    auto reply = grim::toolReply(result);
    if (reply.delivery == GRIM_OK) {
        reply.release = [](const char* bytes) noexcept {
            delete[] bytes;
            ++releasedReplies;
        };
    }
    return reply;
}

GrimToolReply dispatchEmpty(const char*, const GrimToolCall*) { return {GRIM_OK}; }

Json resourceSnapshot;
GrimResourceReply readFixtureResources(const GrimResourceQuery* query) noexcept {
    if (!grim::isResourceSnapshot(query)) return {GRIM_ERROR_UNSUPPORTED};
    return grim::resourceReply(resourceSnapshot);
}

void loadTools(PluginBatchFixture& provider, std::initializer_list<Json> tools, GrimToolDispatch dispatch = dispatchEmpty) {
    provider.load(Json(tools), dispatch);
}

GrimToolReply dispatchMalformed(const char*, const GrimToolCall*) {
    auto* bytes = new char[1]{'{'};
    return {GRIM_OK, bytes, 1, [](const char* data) noexcept {
        delete[] data;
        ++releasedReplies;
    }};
}

struct Blocking {
    std::promise<void> entered, release;
    std::shared_future<void> released = release.get_future().share();
};
Blocking* blockedCall = nullptr;
GrimToolReply dispatchBlocking(const char*, const GrimToolCall*) {
    blockedCall->entered.set_value();
    blockedCall->released.wait();
    return grim::toolReply(true, "", "", "");
}

void checkName(const PluginBatchFixture* api, const char* expected) {
    const auto* name = (*api)->get_plugin_name(api->handle());
    check(std::string(name) == expected, "Plugin identity changed after another load");
    (*api)->string_free(api->handle(), name);
}

void testWorldVerbArguments() {
    using namespace GRIM::MMO;
    using namespace GRIM::WorldLab;
    PluginBatchFixture provider({.name = "World Verb Fixture", .version = "1.0"});
    auto bare = definition("fixture.bare");
    bare["world_argument_type"] = "none";
    auto raw = definition("fixture.raw");
    raw["world_argument_type"] = "value";
    raw["usage"] = "fixture.raw <text>";
    auto literal = definition("fixture.literal");
    literal["world_argument_type"] = "value";
    literal.erase("usage");
    literal["argument_format"] = "json";
    literal["argument_schema"] = Json::object();
    auto emptyJson = bare;
    emptyJson["tool_id"] = "fixture.empty_json";
    emptyJson["argument_format"] = "json";
    emptyJson["argument_schema"] = {{"type", "object"}};
    loadTools(provider, {bare, raw, literal, emptyJson, definition("fixture.ordinary")},
        +[](const char*, const GrimToolCall* call) {
            const std::string arguments(call->arguments, call->arguments_size);
            if (arguments == "missing feedback") {
                auto result = GRIM::MMO::makeToolResult(true, "", "", "", {{"arguments", arguments}});
                result.erase("message");
                return grim::toolReply(result);
            }
            return grim::toolReply(true, "Fixture received arguments", "", "",
                {{"arguments", arguments}});
        });

    auto& registry = ToolRegistry::instance();
    const auto invoke = [](const std::string& command) {
        return WorldToolDispatch::execute(command, 1);
    };
    const auto arguments = [&](const std::string& command) {
        const auto result = invoke(command);
        check(result.at("status") == "completed", "World verb failed without an entity");
        return result.at("payload").at("arguments").get<std::string>();
    };
    check(arguments("fixture.bare").empty() && arguments("fixture.empty_json") == "{}",
          "Bare verb did not use its provider's empty argument representation");
    check(arguments("fixture.raw\t2 + 2") == "2 + 2" && arguments("fixture.literal 42") == "42",
          "Value verb changed its argument");
    for (const auto* command : {"fixture.bare extra", "fixture.raw", "fixture.literal invalid"}) {
        const auto result = invoke(command);
        const auto examine = "Use examine " + std::string(worldVerbId(command)) + " for usage.";
        check(result.at("status") == "failed" && result.at("feedback").get_ref<const std::string&>().ends_with(examine),
              "World argument rejection did not point to the tool contract");
    }
    const auto unavailable = invoke("fixture.ordinary");
    check(unavailable.at("status") == "failed" &&
          unavailable.at("feedback").get_ref<const std::string&>().find("examine") == std::string::npos,
          "World dispatch suggested examining an unavailable tool");

    const auto copied = Json(*registry.getTool("fixture.raw")).get<RegisteredTool>();
    check(copied.worldArgumentType() == WorldArgumentType::Value && copied.usage == "fixture.raw <text>",
          "Snapshot lost world argument metadata");
    LiveWorldSession live(ProviderRegistry::instance().snapshot().providers);
    check(!live.observation().contains("world_action_templates"),
          "Live advertised provider tools outside inventory");
    live.submitCommand("look");
    check(!live.actionPending(), "Native look entered provider dispatch");
    const auto waitForAction = [&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (live.actionPending() && std::chrono::steady_clock::now() < deadline) {
            live.pollAction();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(!live.actionPending(), "Live tool dispatch timed out");
    };
    live.submitCommand("fixture.literal invalid");
    waitForAction();
    check(live.history().back().feedback.ends_with("Use examine fixture.literal for usage."),
          "Live did not record the tool usage guidance");
    live.submitCommand("examine fixture.literal");
    check(live.history().back().state.contains("tool_details"), "The suggested examine command did not show the tool contract");
    for (const auto* command : {"fixture.bare", "fixture.raw 2 + 2"}) {
        live.submitCommand(command);
        waitForAction();
        check(live.history().back().state.at("host_action").at("status") == "completed",
              "Live rejected a verb without an entity");
    }
    live.submitCommand("inventory");
    check(live.history().back().feedback.find("fixture.raw <text>") != std::string::npos,
          "Live inventory did not make the directly callable tool discoverable");
    const auto usageBeforeSandbox = registry.getTool("fixture.bare")->usage_count;
    live.setToolExecutionMode(ToolExecutionMode::Sandbox);
    live.submitCommand("fixture.bare");
    check(!live.actionPending() && live.history().back().feedback.starts_with("Action rejected: ") &&
          registry.getTool("fixture.bare")->usage_count == usageBeforeSandbox,
          "Live Sandbox dispatched a tool without a scoped handler");
    live.setToolExecutionMode(ToolExecutionMode::Production);
    live.submitCommand("fixture.bare");
    waitForAction();
    check(live.history().back().state.at("host_action").at("status") == "completed" &&
          registry.getTool("fixture.bare")->usage_count == usageBeforeSandbox + 1,
          "Live action did not return to Production");
    live.submitCommand("fixture.raw missing feedback");
    waitForAction();
    const auto& rejectedResult = live.history().back();
    check(live.actionUncertain() && rejectedResult.state.at("action_status") == "unknown" &&
          rejectedResult.feedback == "Action outcome unknown: Tool result requires a nonempty feedback message.",
          "Live accepted a provider result without the required feedback");
}

void testQualifiedTools() {
    using namespace GRIM::MMO;
    const auto dispatcher = +[](const char* localId, const GrimToolCall*) {
        return grim::toolReply(true, localId, "", "");
    };
    const Json manifest{{"schema_version", 2}, {"api_version", GRIM_API_VERSION},
        {"provider", "Qualified Tools Fixture"}, {"tool_namespace", "fixture_ops"}, {"version", "1.0"}};
    PluginBatchFixture first(PluginAPI::readManifestProvider(manifest, "qualified.dll"));
    PluginBatchFixture second({.name = "Other Qualified Fixture", .version = "1.0", .tool_namespace = "other_ops"});
    auto tool = definition("task.cancel");
    tool["usage"] = "task.cancel <reason>";
    tool["world_argument_type"] = "value";
    auto aliased = tool;
    aliased["aliases"] = {"legacy_cancel"};
    loadTools(first, {aliased}, dispatcher);
    loadTools(second, {tool}, dispatcher);

    auto& registry = ToolRegistry::instance();
    const auto entry = registry.getTool("legacy_cancel");
    check(entry && entry->tool_id == "fixture_ops.task.cancel" &&
          entry->usage == "fixture_ops.task.cancel <reason>" &&
          entry->provider.tool_namespace == "fixture_ops", "Manifest failed to qualify the tool and its usage");
    check(Json(*entry).get<RegisteredTool>().provider == entry->provider, "Snapshot lost the namespace");
    for (const auto* id : {"fixture_ops.task.cancel", "other_ops.task.cancel", "legacy_cancel"})
        check(registry.invoke(id, "reason").at("message") == "task.cancel", "Plugin received a qualified ID");
    check(!registry.getTool("task.cancel") && registry.invoke("legacy_cancel", "reason", {.require_canonical_model = true})
        .at("status") == "failed", "Noncanonical tool was accepted during model dispatch");

    const auto rejects = [](const auto& load) {
        try { load(); } catch (const std::exception&) { return; }
        throw std::runtime_error("Invalid provider tool metadata was accepted");
    };
    auto missing = manifest;
    missing.erase("tool_namespace");
    rejects([&] { PluginAPI::readManifestProvider(missing, "missing.dll"); });
    auto invalid = manifest;
    invalid["tool_namespace"] = "invalid.namespace";
    rejects([&] { PluginAPI::readManifestProvider(invalid, "invalid.dll"); });
    PluginBatchFixture collision({.name = "Namespace Collision", .version = "1.0", .tool_namespace = "fixture_ops"});
    rejects([&] { loadTools(collision, {definition("different")}, dispatcher); });
    PluginBatchFixture invalidTool({.name = "Invalid Tool Fixture", .version = "1.0", .tool_namespace = "invalid_ops"});
    rejects([&] { loadTools(invalidTool, {definition("invalid_ops.run")}, dispatcher); });
    rejects([&] { loadTools(invalidTool, {definition("task..run")}, dispatcher); });
}

}

void runPluginBatchTests(const std::filesystem::path&, const std::filesystem::path&);
void runTerminalPluginTests(const std::filesystem::path&);
void runApplicationPluginTests(const std::filesystem::path&);
void runToolInspectionPluginTests(const std::filesystem::path&);
void runSystemInfoPluginTests(const std::filesystem::path&);
void runRuntimePluginTests(const std::filesystem::path&);
void runUIPluginTests(const std::filesystem::path&);
void runInputPluginTests(const std::filesystem::path&);

// Exercise the generic resource ABI with no domain implementation linked into the host.
void runProviderResourceTests() {
    using namespace GRIM::MMO;
    auto& registry = ProviderRegistry::instance();
    const auto baseline = registry.snapshot().resourceCount();
    const auto payload = nlohmann::json::array({{{"resource_id", "item"}, {"kind", "fixture"},
        {"name", "Fixture item"}, {"runtime_id", uint64_t{1}}, {"state", {{"value", 42}}}}});
    resourceSnapshot = payload;
    const auto invalidate = [](GrimPluginHandle instance) { PluginAPI::hostAPI().resources_changed(instance); };
    const ProviderDescriptor descriptor{.name = "resource-provider", .path = "fixture",
        .version = "1.2.3"};
    PluginBatchFixture first(descriptor);
    first.load(Json::array({definition("generation_tool")}), dispatchEmpty, readFixtureResources);
    const auto oldHandle = first.handle();
    check(registry.snapshot().resourceCount() == baseline + 1, "Initial resource missing");
    for (const auto& group : registry.snapshot().providers)
        if (group.provider.name == descriptor.name)
            check(group.tools.size() == 1 && group.resources.at(0).state.at("value") == 42,
                  "Tools and copied resources did not share the provider record");
    const auto revision = registry.resources().version();
    resourceSnapshot = Json::array({Json::object()});
    invalidate(oldHandle);
    check(registry.resources().version() == revision, "Malformed update changed live resources");
    resourceSnapshot = payload;
    resourceSnapshot.push_back(payload[0]);
    invalidate(oldHandle);
    check(registry.resources().version() == revision, "Duplicate update partially committed");

    PluginBatchFixture second(descriptor);
    invalidate(second.handle());
    check(registry.snapshot().resourceCount() == baseline + 1,
          "Incoming instance changed resources while the old instance was live");
    first.unload();
    check(registry.snapshot().resourceCount() == baseline && !ToolRegistry::instance().isRegistered("generation_tool"),
          "Unload retained owned tools or resources");
    resourceSnapshot = payload;
    second.load(Json::array({definition("generation_tool")}), dispatchEmpty, readFixtureResources);
    check(second.handle() != oldHandle, "Replacement did not load with its own identity");
    resourceSnapshot = Json::array();
    invalidate(oldHandle);
    check(registry.snapshot().resourceCount() == baseline + 1, "Stale handle mutated the replacement");
    invalidate(second.handle());
    check(registry.snapshot().resourceCount() == baseline, "Empty snapshot did not remove resources");

}

void runProviderSchedulingTests(const std::filesystem::path&);

static void runSystemTickTests() {
    struct Tick {
        int calls = 0;
        double delta = 0;
        double offset = 0;
    } firstTick, replacementTick;
    const auto callback = [](double delta, double offset, void* data) {
        auto& tick = *static_cast<Tick*>(data);
        ++tick.calls;
        tick.delta = delta;
        tick.offset = offset;
    };

    const GRIM::MMO::ProviderDescriptor descriptor{.name = "tick-provider", .path = "tick.dll",
        .version = "1.2.3"};
    PluginBatchFixture first(descriptor);
    first.load();
    check(first->subscribe_system_tick(first.handle(), callback, &firstTick) == GRIM_OK, "Tick subscription failed");
    check(first->subscribe_system_tick(first.handle(), callback, &firstTick) == GRIM_ERROR_ALREADY_EXISTS,
          "Duplicate tick subscription accepted");
    PluginAPI::dispatchSystemTick(0.125, 1.5);
    check(firstTick.calls == 1 && firstTick.delta == 0.125 && firstTick.offset == 1.5,
          "Provider did not receive frame timing");
    first.unload();

    PluginBatchFixture replacement(descriptor);
    replacement.load();
    check(replacement->subscribe_system_tick(replacement.handle(), callback, &replacementTick) == GRIM_OK,
          "Replacement tick subscription failed");
    PluginAPI::dispatchSystemTick(0.25, 1.75);
    check(firstTick.calls == 1 && replacementTick.calls == 1, "Tick dispatched to the wrong instance");
    replacement.unload();
    PluginAPI::dispatchSystemTick(0.25, 2.0);
    check(replacementTick.calls == 1, "Unloaded provider received a tick");

}

int main(int argc, char** argv) try {
    runProviderResourceTests();
    runSystemTickTests();
    testWorldVerbArguments();
    testQualifiedTools();
    {
        auto& registry = GRIM::MMO::ProviderRegistry::instance();
        const auto count = registry.snapshot().providers.size();
        PluginBatchFixture empty({.name = "zero-tool-provider", .path = "empty.dll", .version = "1.2.3"});
        empty.load();
        check(registry.snapshot().providers.size() == count + 1, "Zero-tool provider was not published");
        empty.unload();
        check(registry.snapshot().providers.size() == count, "Zero-tool provider survived unload");
    }
    PluginBatchFixture alpha({.name = "alpha", .path = "alpha.dll", .version = "1.2.3"});
    alphaAPI = &alpha;
    loadTools(alpha, {definition("alpha_tool"), definition("alpha_second")}, dispatchIdentify);
    Blocking blocked;
    blockedCall = &blocked;
    PluginBatchFixture beta({.name = "beta", .path = "beta.dll", .version = "1.2.3"});
    loadTools(beta, {definition("blocking")}, dispatchBlocking);
    check(alpha.handle() != beta.handle() && alpha.operator->() == beta.operator->(),
          "Providers do not share one API table with distinct handles");
    checkName(&alpha, "alpha");
    checkName(&beta, "beta");
    check(GRIM::MMO::ToolRegistry::instance().invoke("alpha_tool", "").at("status") == "completed", "Command callback used wrong owner");
    check(logs.back() == "[Plugin: alpha] callback", "Callback logging used wrong owner");
    auto tool = GRIM::MMO::ToolRegistry::instance().getTool("alpha_second");
    check(tool && tool->provider.name == "alpha",
          "Staged registration lost provider ownership");
    check(beta->unregister_command(beta.handle(), "alpha_tool") == GRIM_ERROR_PERMISSION_DENIED, "Plugin removed another owner's tool");
    using namespace GRIM::MMO;
    bool duplicateRejected = false;
    try { PluginBatchFixture duplicate({.name = "alpha", .path = "duplicate.dll", .version = "1.2.3"}); duplicate.load(); }
    catch (const std::runtime_error&) { duplicateRejected = true; }
    check(duplicateRejected, "Duplicate identity replaced a retained API");


    const auto execute = [&](const char* command) {
        const auto* text = alpha->execute_command(alpha.handle(), command);
        check(text != nullptr, "Command execution returned no JSON");
        const auto release = [&alpha](const char* bytes) { alpha->string_free(alpha.handle(), bytes); };
        const std::unique_ptr<const char, decltype(release)> result(text, release);
        return Json::parse(result.get());
    };
    const auto beforeReply = releasedReplies.load();
    const auto copiedResult = GRIM::MMO::ToolRegistry::instance().invoke("alpha_tool", "");
    check(copiedResult.at("message") == "owned local message" &&
          copiedResult.at("payload") == Json{{"answer", 42}} &&
          copiedResult.at("provider_field") == "preserved" && releasedReplies == beforeReply + 1,
          "Registry altered the direct result or failed to release its buffer");
    check(execute("alpha_tool") == copiedResult, "Command execution changed the registry result");
    check(execute("alpha_tool unknown").at("status") == "unknown", "Command execution lost provider status");
    check(alpha->execute_command(alpha.handle(), nullptr) == nullptr, "Null execution input accepted");
    check(execute("missing_fixture_tool").at("payload") == Json::object(),
          "Missing-tool result lost its empty object payload");
    const auto beforeMalformed = releasedReplies.load();
    for (auto dispatch : {dispatchEmpty, dispatchMalformed}) {
        PluginBatchFixture brokenProvider({.name = "broken-fixture", .path = "", .version = "1.2.3"});
        loadTools(brokenProvider, {definition("broken")}, dispatch);
        check(GRIM::MMO::ToolRegistry::instance().invoke("broken", "").at("error_code") == "ERR_PLUGIN_RESULT",
              "Undecodable reply accepted");
        brokenProvider.unload();
    }
    check(releasedReplies == beforeMalformed + 1, "Malformed JSON buffer was not released");
    PluginBatchFixture metadata({.name = "metadata", .path = "metadata.dll", .version = "1.2.3"});
    auto complete = definition("metadata_tool");
    complete.update({
        {"description", "copied metadata"}, {"argument_format", "json"},
        {"argument_schema", Json::parse(R"({"type":"object","properties":{"path":{"type":"string"}}})")},
        {"aliases", {"metadata_alias"}}, {"parameters", {{{"name", "path"}, {"type", "path"},
            {"description", "Destination"}, {"required", true}}}},
        {"usage_type", 2}, {"short_description", "Inspect information supplied by a selected entity"},
        {"usage", "metadata_tool <fixture>"}, {"resource_binding", {{"kind", "fixture"},
            {"id_argument", "path"}, {"runtime_argument", "runtime_id"}}}, {"usage_count", 5},
        {"success_count", 3}, {"failure_count", 2}, {"success_rate", 0.6}
    });
    loadTools(metadata, {complete});
    auto snapshot = GRIM::MMO::ToolRegistry::instance().getTool("metadata_alias");
    check(snapshot && snapshot->short_description=="Inspect information supplied by a selected entity",
          "Short description was not copied during registration");
    check(snapshot && snapshot->resource_binding && snapshot->resource_binding->kind == "fixture" &&
          snapshot->resource_binding->id_argument == "path", "Resource binding did not survive registration");
    check(snapshot && snapshot->usage_type == GRIM::MMO::ToolUsage::System &&
          snapshot->description == "copied metadata" && snapshot->version == "1.2.3" &&
          snapshot->parameters[0].required && snapshot->provider.name == "metadata" &&
          snapshot->provider.path == "metadata.dll" && snapshot->argument_format == "json" &&
          snapshot->argument_schema_json.find("properties") != std::string::npos &&
          snapshot->aliases == std::vector<std::string>{"metadata_alias"}, "Descriptor copy lost fields");
    check(snapshot && snapshot->usage_count == 0 && snapshot->success_count == 0 &&
          snapshot->failure_count == 0 && snapshot->success_rate == 1.0f,
          "Plugin registration supplied host execution statistics");
    metadata.unload();

    auto first = definition("batch_first");
    auto second = definition("batch_second");
    second["usage_type"] = 0;
    PluginBatchFixture batchProvider({.name = "batch-fixture", .path = "", .version = "1.2.3"});
    loadTools(batchProvider, {first, second});
    check(ToolRegistry::instance().getTool("batch_first")->usage_type == ToolUsage::Model &&
          ToolRegistry::instance().getTool("batch_second")->usage_type == ToolUsage::Debug,
          "Manifest lost tool metadata");
    batchProvider.unload();

    PluginBatchFixture invalidProvider({.name = "invalid-fixture", .path = "", .version = "1.2.3"});
    const auto rejects = [&](const auto& read, const char* reason) {
        try { read(); } catch (const std::exception&) { return; }
        throw std::runtime_error(reason);
    };
    rejects([&] { invalidProvider.load(Json::object(), dispatchEmpty); },
            "Non-array manifest tools accepted");
    rejects([&] { loadTools(invalidProvider, {first}, nullptr); }, "Missing dispatcher accepted");
    auto invalid = definition("");
    rejects([&] { loadTools(invalidProvider, {first, invalid}); }, "Empty tool ID accepted");
    invalid = definition("invalid");
    invalid["short_description"] = "Too short";
    rejects([&] { loadTools(invalidProvider, {invalid}); }, "Invalid summary accepted");
    invalid.erase("short_description");
    invalid["resource_binding"] = {{"kind", "fixture"}};
    rejects([&] { loadTools(invalidProvider, {invalid}); }, "Raw tool registered as a resource verb");
    invalid["argument_format"] = "json";
    invalid["argument_schema"] = {{"type", "object"}};
    invalid["world_argument_type"] = "value";
    invalid["usage"] = "invalid <value>";
    rejects([&] { loadTools(invalidProvider, {invalid}); }, "Value verb accepted a resource binding");
    invalid["world_argument_type"] = "entity";
    invalid["resource_binding"] = {{"kind", "fixture"}, {"id_argument", "target"}};
    rejects([&] { loadTools(invalidProvider, {invalid}); }, "Unguarded identity mapping accepted");
    invalid.erase("resource_binding");
    rejects([&] { loadTools(invalidProvider, {invalid}); }, "Entity verb accepted without a binding");
    invalid["world_argument_type"] = "other";
    rejects([&] { loadTools(invalidProvider, {invalid}); }, "Unknown world argument type accepted");
    invalid.erase("world_argument_type");
    invalid["usage_type"] = 99;
    rejects([&] { loadTools(invalidProvider, {first, invalid}); }, "Invalid usage type accepted");
    invalid.erase("usage_type");
    invalid["argument_format"] = "json";
    invalid["argument_schema"] = Json::array();
    rejects([&] { loadTools(invalidProvider, {invalid}); }, "Invalid schema accepted");
    check(!ToolRegistry::instance().isRegistered("batch_first"), "Invalid manifest partially published");
    invalidProvider.unload();

    auto running = std::async(std::launch::async, [] { return GRIM::MMO::ToolRegistry::instance().invoke("blocking", ""); });
    blocked.entered.get_future().wait();
    auto stopping = std::async(std::launch::async, [&] { beta.unload(); });
    // Once unregistered, no new invocation can enter; shutdown must still await the old call.
    while (GRIM::MMO::ToolRegistry::instance().isRegistered("blocking")) std::this_thread::yield();
    check(stopping.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout,
          "Shutdown did not wait for an active call");
    check(GRIM::MMO::ToolRegistry::instance().invoke("blocking", "").at("status") == "failed", "Stopping provider accepted a new call");
    blocked.release.set_value();
    check(running.get().at("status") == "completed", "Active call was interrupted");
    stopping.get();
    alpha.unload();
    check(!GRIM::MMO::ToolRegistry::instance().isRegistered("alpha_tool") && !GRIM::MMO::ToolRegistry::instance().getTool("alpha_second"), "Owner cleanup retained tools");
    PluginBatchFixture replacement({.name = "alpha", .path = "new-alpha.dll", .version = "1.2.3"});
    replacement.load();
    checkName(&replacement, "alpha");
    replacement.unload();

    check(argc >= 4, "Expected valid/rejected/replacement DLL fixture folders");
    const auto count = GRIM::MMO::ToolRegistry::instance().toolCount();
    PluginManager::loadBatch(argv[1]);
    check(GRIM::MMO::ToolRegistry::instance().toolCount() == count + 2, "Folder load did not populate registry");
    check(GRIM::MMO::ToolRegistry::instance().invoke("alpha.run", "").at("message") == "fixture result", "Loaded DLL handler failed");
    PluginManager::shutdownBatch();
    check(GRIM::MMO::ToolRegistry::instance().toolCount() == count, "DLL unload left registry entries");
    PluginManager::loadBatch(argv[2]);
    check(GRIM::MMO::ToolRegistry::instance().toolCount() == count, "Rejected DLL left registrations");
    PluginManager::shutdownBatch();
    runPluginBatchTests(argv[3], argc > 4 ? argv[4] : "");
    if (argc > 5 && *argv[5]) runTerminalPluginTests(argv[5]);
    if (argc > 6 && *argv[6]) runApplicationPluginTests(argv[6]);
    if (argc > 7 && *argv[7]) runToolInspectionPluginTests(argv[7]);
    if (argc > 8 && *argv[8]) runSystemInfoPluginTests(argv[8]);
    if (argc > 9 && *argv[9]) runRuntimePluginTests(argv[9]);
    runUIPluginTests(argc > 12 ? argv[12] : "");
    runInputPluginTests(argc > 13 ? argv[13] : "");
    runProviderSchedulingTests(argc > 14 ? argv[14] : "");
    std::cout << "Plugin API ownership tests passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
