#include "MMO/Core/Registries/ProviderRegistry.hpp"
#include "world_lab/live_world_profile_assignments.hpp"
#include "world_lab/live_world_turn.hpp"
#include "world_lab/ollama_chat_stream.hpp"
#include <iostream>

using namespace GRIM::MMO;
using namespace GRIM::WorldLab;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
int main() try {
    {
        OllamaChatStream stream;
        const std::string first = "{\"message\":{\"thinking\":\"Inspect\"},\"done\":false}\n";
        const std::string second = "{\"message\":{\"thinking\":\" the hub.\"},\"done\":false}\n";
        const std::string third = "{\"message\":{\"content\":\"look\"},\"done\":false}\n";
        const std::string final = "{\"message\":{},\"done\":true,\"done_reason\":\"stop\",\"eval_count\":8}";
        check(stream.append(first.substr(0, 17)) && stream.snapshot().empty(),
              "A partial Ollama frame produced a premature reply");
        check(stream.append(first.substr(17) + second) &&
              nlohmann::json::parse(stream.snapshot()).at("message").at("thinking") == "Inspect the hub.",
              "Streamed thinking did not accumulate across HTTP chunks");
        check(stream.append(third + final), "Valid model reply stream was rejected");
        const auto result = stream.finish(200, {});
        const auto reply = nlohmann::json::parse(result.body);
        check(result.error.empty() && result.raw == first + second + third + final &&
              reply.at("message").at("thinking") == "Inspect the hub." && reply.at("message").at("content") == "look" &&
              reply.at("done") == true && reply.at("eval_count") == 8,
              "Completed stream lost its exact bytes, reasoning, command or final metrics");

        OllamaChatStream incomplete;
        check(incomplete.append(first) && !incomplete.finish(200, {}).error.empty(),
              "A stream without its terminal frame was accepted as a complete turn");
        OllamaChatStream cancelled;
        check(cancelled.append(first), "Initial thinking was rejected");
        cancelled.cancel();
        check(!cancelled.append(second) && !cancelled.finish(200, "cancelled").error.empty(),
              "Cancelled thinking stream was accepted as complete");
    }
    {
        namespace fs = std::filesystem;
        const auto directory = fs::temp_directory_path() / makeEnvironmentId();
        struct Cleanup {
            fs::path directory;
            ~Cleanup() { std::error_code error; fs::remove_all(directory, error); }
        } cleanup{directory};
        const auto fixture = directory / "profiles" / "practice-fixture";
        fs::create_directories(fixture / "drives");
        saveJsonFile(fixture / "file_list.json", nlohmann::json::array());
        const nlohmann::json applications{{"version", 1},
            {"applications", nlohmann::json::array({{{"id", "editor"}, {"name", "Fixture Editor"}}})}};
        saveJsonFile(fixture / "applications.json", applications);
        const auto manifest = directory / "manifest.json";
        auto assignments = nlohmann::json::array({
            {{"source_id", "fixture-goal"}, {"profile", "profiles/practice-fixture"}},
            {{"source_id", "reference-goal"}, {"reference_profile", "reference"}}
        });
        const auto writeManifest = [&] {
            saveJsonFile(manifest, {{"format", "grim-live-environment-goal-batch"}, {"version", 1},
                                    {"assignments", assignments}});
        };
        writeManifest();
        const auto profile = liveGoalAssignment(manifest, "fixture-goal").profile;
        check(profile == fs::canonical(fixture) &&
              liveGoalAssignment(manifest, "reference-goal").profile.empty() &&
              liveGoalAssignment(manifest, "ordinary-goal").profile.empty(), "Goal profile lookup selected the wrong fixture");
        LiveSandboxProfile copy(profile);
        const auto staged = fs::path(copy.drivesRoot()).parent_path();
        check(staged != profile && loadJsonFile(staged / "applications.json") == applications,
              "Assigned Sandbox catalog was not staged from its own profile");
        const ProviderDescriptor editor{ToolProviderType::Plugin, "Editor fixture", "editor-fixture", ""};
        LiveWorldSession session({{editor}});
        const auto selection = [](const char* id) {
            return nlohmann::json{{"source_id", id}, {"name", "Editor status review"},
                {"prompt", "Inspect the editor."}, {"goal", GRIM::goalToJson({"Report the editor state.", {}, {}})}};
        };
        session.startGoal("dependencies", selection("fixture-goal"), profile);
        session.submitCommand("look");
        session.submitCommand("go " + session.providerPath(editor.instance));
        session.submitCommand("back");
        const auto modelInput = buildLiveModelInput(session, 3);
        const auto& results = modelInput.at("action_results");
        const auto& briefing = results.at(0).at("feedback").get_ref<const std::string&>();
        check(modelInput.at("prompt") == "Inspect the editor." &&
              modelInput.at("goal").at("target_state") == "Report the editor state." &&
              briefing == "Prompt\nInspect the editor.\n\nGoal\nReport the editor state." &&
              results.back().at("feedback") == briefing &&
              modelInput.dump().find("Editor status review") == std::string::npos,
              "System Hub feedback exposed the Goal title or lost the briefing");
        auto fullWindow = modelInput;
        slideLiveModelInput(fullWindow, modelInput.dump().size());
        check(fullWindow == modelInput, "A complete model input was changed unnecessarily");
        auto expectedWindow = modelInput;
        expectedWindow["action_results"] = nlohmann::ordered_json::array({results.back()});
        expectedWindow["omitted_action_results"] = 2;
        auto slidingWindow = modelInput;
        slideLiveModelInput(slidingWindow, expectedWindow.dump().size());
        check(slidingWindow == expectedWindow && buildLiveModelInput(session, 3) == modelInput,
              "Sliding the model input removed current Goal state or modified session history");
        bool windowRejected = false;
        try { slideLiveModelInput(slidingWindow, expectedWindow.dump().size() - 1); }
        catch (const std::runtime_error&) { windowRejected = true; }
        check(windowRejected, "An oversized latest action was silently discarded");
        session.setToolExecutionMode(ToolExecutionMode::Sandbox);
        check(session.observation().at("sandbox_profile") == "practice-fixture",
              "Entering Sandbox lost the selected Goal profile");
        session.startGoal("dependencies", selection("reference-goal"));
        check(!session.observation().contains("sandbox_profile"), "A new reference Goal inherited the previous profile");
        assignments[0]["profile"] = "profiles/../outside";
        writeManifest();
        bool rejected = false;
        try { (void)liveGoalAssignment(manifest, "fixture-goal").profile; }
        catch (const std::exception&) { rejected = true; }
        check(rejected, "Goal assignment accepted a profile outside its profiles directory");
    }
    {
        const auto directory = std::filesystem::temp_directory_path() / makeEnvironmentId();
        std::filesystem::create_directories(directory);
        struct Cleanup {
            std::filesystem::path directory;
            ~Cleanup() { std::error_code ec; std::filesystem::remove_all(directory, ec); }
        } cleanup{directory};
        auto& providers = ProviderRegistry::instance();
        const auto file = directory / "live_navigation.json";
        const ProviderDescriptor provider{ToolProviderType::Plugin, "Navigation Plugin", "first", ""};
        check(providers.publishResourceFixture(provider), "navigation fixture publication");
        ResourceDescriptor resource;
        resource.resource_id = "navigation-fixture"; resource.name = "Fixture";
        resource.kind = "ui.panel"; resource.runtime_id = 1;
        resource.state = {{"visible", true}};
        auto& resources = providers.resources();
        check(resources.publishResource(provider.instance, resource), "publish before opening Live");
        const auto resourceVersion = resources.version();
        auto staleBinding = resource;
        ++staleBinding.runtime_id;
        resources.removeResource(provider.instance, staleBinding);
        check(resources.getResources(provider.instance) == std::vector{resource} &&
              resources.version() == resourceVersion, "Stale removal changed the live resource");

        LiveWorldSession* live = nullptr;
        int deliveries = 0;
        auto feed = providers.subscribeProviderUpdates({provider}, [&](auto updates) {
            ++deliveries;
            live->applyUpdates(std::move(updates));
        });
        LiveWorldSession session(std::move(feed.initial), file);
        live = &session;
        const auto snapshot = loadJsonFile(file);
        const auto room = snapshot.at("rooms").at(1);
        check(snapshot.at("format") == "grim-live-navigation-snapshot" &&
              snapshot.at("hub_id") == "system_hub" && room.at("provider").at("name") == provider.name &&
              room.at("path") == "/Navigation" && room.at("parent_id") == "system_hub",
              "Startup navigation export mismatch");
        const auto topology = session.document().json();
        session.submitCommand("go /Navigation");
        check(session.observation().at("resources").size() == 1, "Resource published before Live was lost");

        const auto timestamp = std::filesystem::file_time_type::clock::now() - std::chrono::hours(1);
        std::filesystem::last_write_time(file, timestamp);
        resource.state["visible"] = false;
        check(providers.resources().publishResource(provider.instance, resource), "publish resource state");
        resource.state["frame"] = 1;
        check(providers.resources().publishResource(provider.instance, resource), "publish latest resource state");
        providers.dispatchProviderUpdates();
        providers.dispatchProviderUpdates();
        check(deliveries == 1 && session.providerInRoom(session.location())->resources.front() == resource,
              "Resource deliveries did not coalesce to current state");

        auto replacement = provider;
        replacement.instance = "second";
        providers.retire(provider.name, provider.instance);
        check(providers.publishResourceFixture(replacement), "navigation replacement");
        check(providers.resources().publishResource(replacement.instance, resource), "replacement resource fixture");
        providers.dispatchProviderUpdates();
        check(deliveries == 2 && session.observation().at("resources").empty() &&
              session.location() == room.at("room_id").get<std::string>() && session.document().json() == topology,
              "Retirement or a late generation changed startup topology or leaked contents");
        check(std::filesystem::last_write_time(file) == timestamp && loadJsonFile(file) == snapshot,
              "Live updates rewrote the startup navigation export");
        providers.retire(provider.name, replacement.instance);
        LiveWorldSession failing({}, directory);
        check(!failing.navigationPersistenceError().empty() && std::filesystem::is_directory(directory),
              "Persistence failure was not isolated/reported");
    }
    {
        auto& providers = ProviderRegistry::instance();
        const ProviderDescriptor provider{ToolProviderType::Plugin, "Hardware fixture", "hardware-1", ""};
        check(providers.publishResourceFixture(provider), "hardware inspection provider");
        ResourceDescriptor resource;
        resource.resource_id = "cpu"; resource.name = "CPU";
        resource.kind = "system_info.snapshot"; resource.runtime_id = 1;
        resource.state = {{"format", "grim-system-info-resource"}, {"version", 1}, {"component", "cpu"},
            {"data", {{"cpu_cores", 12}}}, {"capture_time_ns", 123000000000LL},
            {"stale", false}, {"error", nullptr}};
        check(providers.resources().publishResource(provider.instance, resource), "publish CPU fixture");
        LiveWorldSession* live = nullptr;
        auto feed = providers.subscribeProviderUpdates({provider}, [&](auto updates) {
            live->applyUpdates(std::move(updates));
        });
        LiveWorldSession session(std::move(feed.initial));
        live = &session;
        session.submitCommand("examine CPU");
        check(session.history().back().feedback.starts_with("Action rejected") &&
              !session.observation().contains("resource_inspection"), "remote resource inspection bypassed room access");
        session.submitCommand("go " + session.providerPath(provider.instance));
        session.submitCommand("examine CPU");
        check(session.history().back().feedback == "CPU\nLogical cores: 12\nStatus: Current",
              "CPU inspection did not return the agreed readable format");
        check(session.history().back().state.at("resource_inspection") == nlohmann::json(RegisteredResource{resource, provider}),
              "Inspection lost structured state, identity, or capture metadata");
        const auto historyState = session.history().back().state;
        // UI panels publish geometry/state every frame. These refreshes must not
        // append full room snapshots or displace unrelated inspection evidence.
        auto panel = resource;
        panel.resource_id = "panel:fixture"; panel.name = "Fixture panel"; panel.kind = "ui.panel";
        panel.state = {{"visible", true}, {"position", {{"x", 0}, {"y", 0}}}};
        check(providers.resources().publishResource(provider.instance, panel), "publish refresh regression fixture");
        providers.dispatchProviderUpdates();
        check(session.history().back().action == "Resources changed" &&
              session.history().back().feedback == "Added: Hardware fixture / Fixture panel (panel:fixture)\n",
              "Resource addition repeated the complete room description");
        const auto refreshHistory = session.history().size();
        for (int frame = 1; frame <= 100; ++frame) {
            panel.state["position"]["x"] = frame;
            check(providers.resources().publishResource(provider.instance, panel), "publish animated panel state");
            providers.dispatchProviderUpdates();
            check(session.history().size() == refreshHistory &&
                  session.observation().at("resource_inspection") == nlohmann::json(RegisteredResource{resource, provider}),
                  "Frame refresh duplicated history or invalidated unrelated inspection");
        }
        check(session.providerInRoom(session.location())->resources.back().state == panel.state,
              "Silent refresh failed to update live resource state");
        const auto stableRevision = providers.resources().version();
        for (int frame = 0; frame < 10; ++frame) {
            check(providers.resources().publishResource(provider.instance, panel), "republish unchanged panel state");
            providers.dispatchProviderUpdates();
        }
        check(session.history().size() == refreshHistory && providers.resources().version() == stableRevision,
              "Unchanged publication created history or resource revision churn");
        providers.resources().removeResource(provider.instance, panel); providers.dispatchProviderUpdates();
        check(session.history().size() == refreshHistory + 1 &&
              session.history().back().feedback == "Removed: Hardware fixture / Fixture panel (panel:fixture)\n",
              "Resource removal was missed or repeated the room snapshot");
        const auto commands = session.observation().at("admissible_commands").get<std::vector<std::string>>();
        check(std::find(commands.begin(), commands.end(), "examine cpu") != commands.end(),
              "Resource inspect action missing");
        check(std::find(commands.begin(), commands.end(), "look") != commands.end() &&
              std::find(commands.begin(), commands.end(), "resources") == commands.end(),
              "Live did not replace the resources alias with look");
        session.submitCommand("examine cpu by id");
        check(session.history().back().feedback == "CPU\nLogical cores: 12\nStatus: Current", "Explicit ID inspection format differs");
        resource.state["stale"] = true;
        resource.state["error"] = {{"kind", "exception"}, {"message", "Fixture capture failed"}};
        check(providers.resources().publishResource(provider.instance, resource), "publish stale CPU");
        providers.dispatchProviderUpdates();
        check(!session.observation().contains("resource_inspection"), "Refresh retained an outdated inspection");
        session.submitCommand("examine cpu");
        check(session.history().back().feedback ==
              "CPU\nLogical cores: 12\nStatus: Stale - latest capture failed.\nCapture error: Fixture capture failed",
              "Stale inspection hid readings or capture failure");
        check(session.history().back().state.at("resource_inspection").at("state").at("capture_time_ns") == 123000000000LL &&
              historyState.at("resource_inspection").at("state").at("stale") == false,
              "Inspection changed capture provenance or historical state");
        resource.state["data"] = nullptr; resource.state["capture_time_ns"] = nullptr;
        check(providers.resources().publishResource(provider.instance, resource), "publish unavailable CPU");
        providers.dispatchProviderUpdates();
        session.submitCommand("examine CPU");
        check(session.history().back().feedback.find("CPU information unavailable") != std::string::npos &&
              session.history().back().feedback.find("Logical cores") == std::string::npos,
              "Unavailable CPU inspection fabricated a core count");
        session.submitCommand("look");
        check(!session.observation().contains("resource_inspection"), "Unrelated action retained inspection result");
        check(session.history().back().feedback == "CPU (cpu)", "Look did not describe the room resources");
        session.submitCommand("resources");
        check(session.history().back().feedback.starts_with("Action rejected:"), "Live accepted the removed resources alias");
        resource.state["component"] = "memory"; resource.state["data"] = {{"ram_total_mb", 32768}};
        check(resourceInspectionFeedback({resource, provider}).find("Total RAM: 32768 MB") != std::string::npos, "Memory formatting lost units");
        resource.state["component"] = "system";
        resource.state["data"] = {{"os_name", "Windows"}, {"arch", "x86_64"}, {"wifi_connected", true},
            {"gpu_count", 1}, {"monitor_count", 1}, {"desktop", {{"origin_x", -1920}, {"origin_y", 0}, {"width", 3840}, {"height", 1080}}}};
        check(resourceInspectionFeedback({resource, provider}).find("Wi-Fi: Connected") != std::string::npos &&
              resourceInspectionFeedback({resource, provider}).find("at (-1920, 0)") != std::string::npos, "System formatting lost Wi-Fi or signed geometry");
        resource.state["component"] = "gpu";
        resource.state["data"] = {{"device_index", 0}, {"name", "Fixture GPU"}, {"vram_mb", 8192},
            {"driver_version", ""}, {"has_cuda", true}, {"has_metal", false}, {"has_rocm", false}};
        check(resourceInspectionFeedback({resource, provider}).find("Total VRAM: 8192 MB") != std::string::npos &&
              resourceInspectionFeedback({resource, provider}).find("Driver: Unavailable") != std::string::npos, "GPU formatting lost capacity or unknown driver");
        resource.state["component"] = "monitor";
        resource.state["data"] = {{"monitor_index", 0}, {"x", -1920}, {"y", -200}, {"width", 1920}, {"height", 1080}, {"is_primary", false}};
        check(resourceInspectionFeedback({resource, provider}).find("Position: (-1920, -200)") != std::string::npos &&
              resourceInspectionFeedback({resource, provider}).find("Primary: No") != std::string::npos, "Monitor formatting lost topology");
        // A display name cannot redirect a command to a different object.
        auto duplicate = resource; duplicate.resource_id = "other";
        check(providers.resources().publishResource(provider.instance, duplicate), "publish ambiguous fixture");
        providers.dispatchProviderUpdates();
        session.submitCommand("examine CPU");
        check(session.history().back().feedback.starts_with("Action rejected: Ambiguous"), "Ambiguous object name was guessed");
        session.submitCommand("examine cpu by id");
        check(session.observation().at("resource_inspection").at("resource_id") == "cpu", "Explicit object ID did not resolve ambiguity");
        providers.retire(provider.name, provider.instance);
        providers.dispatchProviderUpdates();
        session.submitCommand("examine cpu");
        check(session.history().back().feedback.starts_with("Action rejected") &&
              !session.observation().contains("resource_inspection"), "Unloaded object remained inspectable");
    }
    {
        const ProviderDescriptor ui{ToolProviderType::Plugin, "UI Plugin", "ui-1", ""};
        const ProviderDescriptor collision{ToolProviderType::Plugin, "UI-Plugin", "other-1", ""};
        ToolDescriptor tool;
        tool.tool_id = "test_tool";
        tool.description = "Original tool description";
        tool.argument_format = "json";
        tool.resource_binding = ToolResourceBinding{.kind = "fixture"};
        auto unbound = tool;
        unbound.tool_id = "unbound_tool";
        unbound.resource_binding.reset();
        LiveWorldSession session({{ui, {tool, unbound}, {}}, {collision}});
        const auto path = session.providerPath(ui.instance);
        check(path != session.providerPath(collision.instance), "Normalized startup paths collided");
        const auto topology = session.document().json();
        const auto direct = session.submitCommand("examine test_tool");
        check(session.actionHistoryIndex(direct).has_value() &&
              session.history().back().state.contains("tool_details"), "Tool contract required prior inventory");
        session.submitCommand("inventory");
        const auto& inventory = session.history().back();
        const auto& commands = inventory.state.at("admissible_commands");
        check(inventory.feedback.find("test_tool - Original tool description") != std::string::npos &&
              inventory.state.at("tool_catalog").at("tools").size() == 1 && !session.actionPending(),
              "Inventory did not show the world verb catalog as a native action");
        check(std::find(commands.begin(), commands.end(), "inventory") != commands.end() &&
              std::find(commands.begin(), commands.end(), "tools") == commands.end() &&
              std::find(commands.begin(), commands.end(), "open tool_catalog") == commands.end() &&
              std::find(commands.begin(), commands.end(), "close tool_catalog") == commands.end(),
              "Live did not replace catalog controls with inventory");
        check(std::find(commands.begin(), commands.end(), "examine test_tool") == commands.end() &&
              std::find(commands.begin(), commands.end(), "inspect test_tool") == commands.end(),
              "Tool contracts leaked into the ordinary world menu");
        session.submitCommand("inspect test_tool");
        check(session.history().back().feedback.starts_with("Action rejected:"), "Legacy inspect command was accepted");
        session.submitCommand("examine test_tool");
        check(session.history().back().feedback.find("Original tool description") != std::string::npos,
              "Live could not inspect a listed tool from the hub");
        session.submitCommand("go " + path);
        check(session.document().find(session.location())->name == "UI", "Provider room name not shortened");
        auto updated = tool;
        updated.description = "Updated tool description";
        auto other = tool;
        other.tool_id = "other_tool";
        session.applyUpdates({{collision.instance, std::vector{other}}, {"unknown-provider", std::vector{updated}}});
        check(session.observation().at("tools").at(0).at("description") == tool.description,
              "A tool update affected the wrong room");
        check(session.history().back().action == "Tools changed" &&
              session.history().back().feedback.find("other_tool") == std::string::npos,
              "Tool update revealed an unrequested catalog");
        session.applyUpdates({{ui.instance, std::vector{updated}}});
        check(session.observation().at("tools").at(0).at("description") == updated.description,
              "Provider tool change did not reach the current room");
        session.applyUpdates({{ui.instance, std::vector<ToolDescriptor>{}}});
        const auto state = session.observation();
        session.submitCommand("inventory");
        check(state.at("tools").empty() && session.history().back().state.at("tool_catalog").at("tools").size() == 1 &&
              !state.contains("world_revision") &&
              !state.contains("resource_revision") && session.document().json() == topology,
              "Tool withdrawal changed topology, affected another provider, or retained revision fields");
    }
    std::cout << "Live world navigation and resource tests passed\n";
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
