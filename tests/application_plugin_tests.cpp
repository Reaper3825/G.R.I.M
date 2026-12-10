#include "core/plugin_manager.hpp"
#include "core/plugin_api_impl.hpp"
#include "MMO/Core/Registries/ToolRegistry.hpp"
#include "error_manager.hpp"
#include "resources/models/GRIM-text/Shared/Environment/EnvironmentInput.hpp"
#include "world_lab/live_world_session.hpp"
#include "world_lab/world_observation.hpp"
#include "world_lab/world_tool_dispatch.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <fstream>
#include <cstdlib>
#include <thread>
#ifdef GRIM_APPLICATION_TEXTWORLD_TESTS
#include "world_lab/textworld_client.hpp"
#endif

// Native discovery and launch fixtures live inside the DLL. The host supplies no application implementation.
namespace { std::string errorPrefix = "configured:"; }
std::string ErrorManager::getUserMessage(const std::string& code) { return errorPrefix + code; }

void runApplicationPluginTests(const std::filesystem::path& pluginDirectory) {
    namespace fs = std::filesystem;
    const auto check = [](bool ok, const char* message) { if (!ok) throw std::runtime_error(message); };
    auto& registry = GRIM::MMO::ToolRegistry::instance();
    const auto baseline = registry.toolCount();
    const auto folder = fs::temp_directory_path() / ("grim-application-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(folder), "Cannot create application test folder");
    const char* previousConfig=std::getenv("GRIM_APPLICATION_CONFIG_DIR");
    const bool hadConfig=previousConfig!=nullptr;
    const std::string oldConfig=previousConfig?previousConfig:"";
    _putenv_s("GRIM_APPLICATION_CONFIG_DIR",folder.string().c_str());
    struct RestoreConfig { bool had;std::string value;~RestoreConfig(){_putenv_s("GRIM_APPLICATION_CONFIG_DIR",had?value.c_str():"");} } restore{hadConfig,oldConfig};
    struct Cleanup {
        fs::path folder;
        ~Cleanup() {
            PluginManager::shutdownBatch();
            std::error_code error;
            fs::remove(folder / "application_plugin/application_plugin.dll", error);
            fs::remove(folder / "application_plugin/application_plugin.tools.json", error);
            fs::remove(folder / "application_aliases.json", error);
            fs::remove(folder / "test-catalog.exe", error);
            fs::remove(folder / "application_plugin", error);
            for (const auto* session : {"sandbox-one", "sandbox-two"}) {
                fs::remove(folder / session / "profile/applications.json", error);
                fs::remove(folder / session / "profile/drives", error);
                fs::remove(folder / session / "profile", error);
                fs::remove(folder / session, error);
            }
            fs::remove(folder, error);
        }
    } cleanup{folder};
    fs::create_directory(folder / "application_plugin");
    fs::copy_file(pluginDirectory / "application_plugin.dll", folder / "application_plugin/application_plugin.dll");
    fs::copy_file(pluginDirectory / "application_plugin.tools.json", folder / "application_plugin/application_plugin.tools.json");
    PluginManager::loadBatch(folder.string());
    check(registry.toolCount() == baseline + 6, "Application plugin did not publish all world verbs");
    const auto opener = registry.getTool("open");
    check(opener && opener->tool_id == "applications.open", "Console open alias did not resolve to the namespaced verb");
    const auto openCatalog = [] {
        const GrimResourceQuery query{.operation = GRIM_RESOURCE_OPEN, .resource_id = "application_catalog"};
        return GRIM::MMO::ProviderRegistry::instance().resources().read("Application Plugin", {}, query);
    };
    const auto pageEntries = openCatalog().at("entries");
    check(pageEntries.size() == 1, "Application resources were not published at plugin commit");
    const auto app = pageEntries.front();
    const auto applicationId = app.at("resource_id");
    const auto originalTool = registry.getTool("applications.launch");
    check(originalTool.has_value(), "Application launch verb missing");
    const auto snapshot = GRIM::MMO::ProviderRegistry::instance().snapshot();
    const auto inspect = registry.invoke("applications.inspect", nlohmann::json{{"resource_id", applicationId}}.dump());
    check(inspect.at("status") == "completed" &&
          inspect.at("payload").at("value").at("application").at("resource_id") == applicationId,
          "Application inspection did not return the selected descriptor");
    const auto productionStatus = inspect.at("payload").at("value").at("application").at("state");
    const auto sandboxMode = GRIM::MMO::ToolExecutionMode::Sandbox;
    const auto stage = [&](const char* name) {
        const auto profile = folder / name / "profile";
        fs::create_directories(profile / "drives");
        std::ofstream(profile / "file_list.json") << "[]";
        std::ofstream(profile / "applications.json") << R"({"version":1,"applications":[
            {"id":"editor","name":"Sample editor"},{"id":"disabled","name":"Disabled app","available":false}]})";
        const auto root = (profile / "drives").u8string();
        return std::string(root.begin(), root.end());
    };
    const auto firstRoot = stage("sandbox-one");
    const auto secondRoot = stage("sandbox-two");
    check(!registry.getTool("applications.open", sandboxMode) && !registry.getTool("applications.search", sandboxMode) &&
          !registry.getTool("applications.refresh", sandboxMode), "Sandbox advertised a native application action");
    const auto sandboxRequest = [&](const std::string& command, const std::string& root) {
        return GRIM::WorldLab::WorldToolDispatch::execute(command, 1, {}, {}, sandboxMode, root);
    };
    const auto sandboxValue = [](const nlohmann::json& receipt) {
        return nlohmann::json::parse(receipt.at("feedback").get<std::string>()).at("value");
    };
    const auto sandboxIdentities = [&](const std::string& root) {
        const auto list = sandboxRequest("applications.list", root);
        const auto records = sandboxValue(list).at("applications");
        std::map<std::string, std::string> identities;
        for (const auto& item : records) {
            const nlohmann::json args{{"resource_id", item.at("resource_id")}, {"runtime_id", item.at("runtime_id")}};
            identities.emplace(item.at("name").get<std::string>(), args.dump());
        }
        check(identities.size() == 2 && list.at("model_feedback").get<std::string>().find(identities.at("Sample editor")) != std::string::npos,
              "Sandbox did not list the profile's application identities");
        return identities;
    };
    const auto firstApps = sandboxIdentities(firstRoot);
    const auto secondApps = sandboxIdentities(secondRoot);
    const auto firstPage = sandboxRequest(R"(applications.list {"limit":1})", firstRoot);
    check(firstPage.at("status") == "completed" &&
          firstPage.at("model_feedback").get<std::string>().find(R"(applications.list {"offset":1})") != std::string::npos,
          "Provider model feedback omitted the next page command");
    const auto inspectSandbox = [&](const std::string& args, const std::string& root) {
        return sandboxRequest("applications.inspect " + args, root);
    };
    const auto editorArgs = firstApps.at("Sample editor");
    const auto beforeLaunch = sandboxValue(inspectSandbox(editorArgs, firstRoot)).at("application").at("state");
    check(productionStatus.at("availability") == "available" && productionStatus.at("launch_outcome") == "not_requested" &&
          productionStatus.at("running_state") == "unknown" && beforeLaunch.at("availability") == "available" &&
          beforeLaunch.at("launch_outcome") == "not_requested" && beforeLaunch.at("running_state") == "not_running",
          "Production and Sandbox did not report the inspection fields");
    check(sandboxRequest("applications.launch " + editorArgs, secondRoot).at("status") == "failed" &&
          sandboxRequest("applications.launch " + editorArgs, firstRoot).at("status") == "completed",
          "Sandbox lost the guarded launch identity");
    const auto afterLaunch = inspectSandbox(editorArgs, firstRoot);
    const auto launchedState = sandboxValue(afterLaunch).at("application").at("state");
    check(launchedState.at("launch_outcome") == "requested" && launchedState.at("running_state") == "running" &&
          afterLaunch.at("model_feedback").get<std::string>().find("Running status: running") != std::string::npos &&
          sandboxValue(inspectSandbox(secondApps.at("Sample editor"), secondRoot)).at("application").at("state").at("running_state") == "not_running",
          "Sandbox inspection failed to confirm its own launch or shared state across profiles");
    const auto disabled = firstApps.at("Disabled app");
    check(sandboxRequest("applications.launch " + disabled, firstRoot).at("status") == "failed", "Sandbox launched an unavailable app");
    const auto disabledState = sandboxValue(inspectSandbox(disabled, firstRoot)).at("application").at("state");
    check(disabledState.at("availability") == "unavailable" && disabledState.at("launch_outcome") == "failed" &&
          disabledState.at("running_state") == "not_running", "Unavailable application inspection lost the failed launch");
    const auto launchArgs = nlohmann::json{{"resource_id", applicationId}, {"runtime_id", app.at("runtime_id")}};
    const auto legacyLaunchCommand = "applications.launch " + launchArgs.dump();
    const std::string launchCommand = "applications.launch Test editor";
    std::vector<GRIM::MMO::RegisteredResource> originalEntities;
    {
        using nlohmann::json;
        using namespace GRIM::WorldLab;
        const auto expectLaunchDetails = [&](const std::string& text) {
            check(text.find("applications.launch {t}") == std::string::npos &&
                  text.find("World action: applications.launch <application>") != std::string::npos &&
                  text.find("argument_schema_json") == std::string::npos &&
                  text.find("usage_count") == std::string::npos &&
                  text.find("Tool policy calls for user confirmation") != std::string::npos,
                  "Launch inspection did not present a readable call contract");
        };
        const auto expectApplication = [&](const std::string& text) {
            check(text.starts_with("Test editor\n") &&
                  text.find("Application ID (resource_id): " + applicationId.get<std::string>()) != std::string::npos &&
                  text.find("Runtime ID (runtime_id): " + app.at("runtime_id").dump()) != std::string::npos &&
                  text.find(legacyLaunchCommand) == std::string::npos &&
                  text.find("launch_target") == std::string::npos,
                  "Application inspection did not expose the observed identity");
        };

        LiveWorldSession live(snapshot.providers);
        const auto submitLive = [&](const std::string& command) {
            live.submitCommand(command);
            check(live.actionPending(), "Live did not queue the registered resource verb");
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!live.pollAction() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            check(!live.actionPending() && live.history().back().action == command, "Live did not record action completion");
            return live.history().back().state.at("host_action");
        };
        check(submitLive("applications.list").at("status") == "completed" &&
              submitLive(R"(applications.list {"limit":1})").at("status") == "completed",
              "Live did not dispatch both forms of the optional-value listing");
        const auto openedFile = submitLive("applications.open C:/test folder/app.exe");
        check(openedFile.at("status") == "completed", "Live did not dispatch the platform opener");
        check(submitLive("applications.search Mixed Case & stuff").at("status") == "completed", "Live did not dispatch the web search");
        live.submitCommand("go " + live.providerPath(originalTool->provider.instance));
        live.submitCommand("inventory");
        check(submitLive(launchCommand).at("status") == "failed",
              "The tool catalog allowed launch without a visible application");
        live.submitCommand("examine applications.launch");
        expectLaunchDetails(live.history().back().feedback);
        live.submitCommand("examine application_catalog");
        check(live.history().back().feedback.find("Discovered applications: 1") != std::string::npos,
              "Live catalog inspection did not summarize discovery");
        check(live.observation().at("resource_actions") == json::array({"applications.refresh Application Catalog"}),
              "Closed Live catalog exposed an application-entry action");
        live.submitCommand("open application_catalog");
        const auto liveInspect = "examine " + applicationId.get<std::string>() + " in application_catalog";
        check(live.history().back().feedback.find(liveInspect) != std::string::npos,
              "Live catalog did not describe how to inspect an entry");
        check(live.observation().at("resource_actions") == json::array({"applications.inspect Test editor", launchCommand,
              "applications.refresh Application Catalog"}),
              "Live catalog did not project the bound launch action");
        const auto menu = live.observation().at("admissible_commands");
        check(std::find(menu.begin(), menu.end(), launchCommand) != menu.end(), "Live picker omitted the resource launch");
        live.submitCommand(liveInspect);
        expectApplication(live.history().back().feedback);
        check(live.history().back().feedback.find(launchCommand) != std::string::npos,
              "Live inspection did not show the launch action");
        check(live.observation().at("resource_inspection").at("runtime_id") == app.at("runtime_id"),
              "Live inspection did not retain the structured runtime ID");
        const auto launched = submitLive(launchCommand);
        check(launched.at("status") == "completed" &&
              json::parse(launched.at("feedback").get<std::string>()).at("value").at("launch_requested") == true &&
              live.history().back().feedback == "Application launch requested.", "Live did not report the selected application launch");
        live.submitCommand("back");
        check(submitLive(launchCommand).at("status") == "failed", "Leaving the provider room retained Live launch access");

        const auto modelObservation = [](json state) {
            state["episode"] = {{"status", "active"}};
            state["done"] = false;
            const auto input = GRIM::Environment::buildEnvironmentInferenceInput({},
                {{"ok", true}, {"result", {{"state", std::move(state)}}}});
            return input.reasoning_state.at("environment_context").get<std::string>();
        };
        const auto expectCompactApplication = [&](const std::string& text) {
            check(text.find("Test editor") != std::string::npos &&
                  text.find(applicationId.get<std::string>()) == std::string::npos &&
                  text.find("resource_id") == std::string::npos && text.find("runtime_id") == std::string::npos &&
                  text.find("native_id") == std::string::npos && text.find("launch_target") == std::string::npos,
                  "Model feedback exposed an internal application identifier or omitted the name");
        };
        json listing;
        applyHostActionObservation(listing, WorldToolDispatch::execute("applications.list", 1));
        check(listing.at("feedback").get<std::string>().find("launch_target") != std::string::npos,
              "Provider application listing was changed by the model view");
        expectCompactApplication(modelObservation(listing));
        json toolState{{"observation_request", {{"provider", "tool_details"}, {"entity_id", "tool_catalog"},
            {"tool_id", "applications.launch"}}}, {"location_path", "/Application"}};
        resolveToolCatalogObservation(toolState);
        expectLaunchDetails(modelObservation(toolState));
        check(toolState.at("tool_details").at("target_kind") == "application",
              "Launch inspection lost the registered resource kind");
        check(!toolState.at("tool_details").contains("argument_schema"),
              "TextWorld tool details exposed the retired raw argument schema");

        std::map<std::string, json> pages;
        const std::set<std::string> bindings{"catalog"};
        const auto verbs = registry.getRegisteredTools();
        const auto catalogAction = [&](const char* operation, bool open) {
            json state{{"admissible_commands", json::array()}, {"location_path", "/Application"},
                {"observation_request", {{"provider", "application_catalog"}, {"entity_id", "catalog"},
                    {"action", operation}, {"entry", applicationId}}}};
            if (open) state["open_resource_catalogs"] = {{"catalog", "software shelf"}};
            const auto visible = resolveResourceCatalogObservation(state, bindings, pages);
            projectResourceCatalogActions(state, visible, pages, verbs, resourceCatalogEntities(pages));
            return state;
        };
        const auto root = catalogAction("inspect_catalog", false);
        check(modelObservation(root).find("Discovered applications: 1\nOpen the catalog to browse applications.") != std::string::npos,
              "Catalog inspection lost the provider summary");
        const auto page = catalogAction("open", true);
        expectCompactApplication(modelObservation(page));
        check(page.at("feedback").get<std::string>().starts_with("Application Catalog\nDiscovered applications: 1"),
              "Host catalog feedback lost its detailed summary");
        check(modelObservation(page).find(launchCommand) != std::string::npos,
              "Opening the catalog lost the executable launch command from model feedback");
        check(page.at("resource_actions") == json::array({"applications.inspect Test editor", launchCommand, "applications.list"}) &&
              page.at("resource_entities").at(0).at("resource_id") == applicationId &&
              page.at("resource_entities").at(0).at("kind") == "application" &&
              std::find(page.at("admissible_commands").begin(), page.at("admissible_commands").end(), launchCommand) !=
                  page.at("admissible_commands").end(), "Play did not offer launch on the visible application entity");
        const auto details = catalogAction("inspect_entry", true);
        expectApplication(details.at("feedback").get<std::string>());
        const auto observedText = modelObservation(details);
        expectCompactApplication(observedText);
        const auto commandStart = observedText.find("applications.launch ");
        check(commandStart != std::string::npos, "The launch command did not reach model context");
        const auto command = observedText.substr(commandStart, observedText.find('\n', commandStart) - commandStart);
        check(command == launchCommand, "Model context did not contain the exact launch command");
        originalEntities = resourceCatalogEntities(pages);
        const auto result = WorldToolDispatch::execute(command, 1, originalEntities);
        check(result.at("status") == "completed" &&
              json::parse(result.at("feedback").get<std::string>()).at("value").at("launch_requested") == true,
              "TextWorld could not dispatch the command from model context");
        json launchedState;
        applyHostActionObservation(launchedState, result);
        expectCompactApplication(modelObservation(launchedState));
        json inspectedState;
        applyHostActionObservation(inspectedState, WorldToolDispatch::execute("applications.inspect Test editor", 1,
            originalEntities));
        expectCompactApplication(modelObservation(inspectedState));
        const auto verb = registry.getTool("applications.launch");
        const auto reference = worldEntityReference(originalEntities.front());
        check(WorldToolDispatch::execute(legacyLaunchCommand, 4, originalEntities).at("status") == "failed",
              "A visible entity was dispatched using the retired JSON command syntax");
        check(verb && resolveWorldActionTarget(*verb, originalEntities, reference) == &originalEntities.front(),
              "Qualified entity reference failed to bind");
        auto duplicateNames = originalEntities;
        auto& duplicate = duplicateNames.emplace_back(originalEntities.front());
        duplicate.resource_id += "-other";
        check(!resolveWorldActionTarget(*verb, duplicateNames, "Test editor") &&
              resolveWorldActionTarget(*verb, duplicateNames, reference) == &duplicateNames.front(),
              "Duplicate names must require a qualified reference");
        auto duplicateState = page;
        projectResourceCatalogActions(duplicateState, {{"catalog", "software shelf"}}, pages, verbs, duplicateNames);
        const auto duplicateObservation = modelObservation(duplicateState);
        check(duplicateObservation.find("applications.launch " + reference) != std::string::npos &&
              duplicateObservation.find("applications.launch " + worldEntityReference(duplicate)) != std::string::npos &&
              duplicateObservation.find(launchCommand) == std::string::npos,
              "Model feedback lost the qualified commands for duplicate app names");
        check(details.at("resource_inspection").at("resource").at("runtime_id") == app.at("runtime_id"),
              "TextWorld inspection did not retain the structured runtime ID");
        const auto closed = catalogAction("inspect_entry", false);
        check(!closed.contains("resource_inspection") && closed.at("resource_actions") == json::array({"applications.list"}),
              "A closed catalog exposed an application entity or action");
        for (const auto& submitted : {launchCommand, legacyLaunchCommand}) {
            check(WorldToolDispatch::execute(submitted, 2, resourceCatalogEntities(pages))
                      .at("status") == "failed", "An out-of-scope launch reached the provider");
        }

        const auto aliasFile = folder / "application_aliases.json";
        const auto aliasTarget = folder / "test-catalog.exe";
        std::ofstream(aliasTarget).put('\n');
        auto aliases = json::object();
        const auto targetUtf8 = aliasTarget.u8string();
        const std::string target(targetUtf8.begin(), targetUtf8.end());
        for (unsigned index = 0; index < 25; ++index)
            aliases["test application " + std::to_string(index)] = target;
        std::ofstream(aliasFile) << json{{"version", 1}, {"aliases", std::move(aliases)}}.dump();
        check(registry.invoke("applications.refresh", "{}").at("status") == "completed", "Paged catalog refresh failed");
        const auto firstCatalogPage = catalogAction("open", true);
        const auto firstFeedback = modelObservation(firstCatalogPage);
        check(firstFeedback.find("Applications: 25 of 26") != std::string::npos &&
              firstFeedback.find("For more applications, use next software shelf") != std::string::npos,
              "Model catalog pagination lost the provider summary or authored catalog name");
        const auto lastCatalogPage = catalogAction("next", true);
        const auto lastFeedback = modelObservation(lastCatalogPage);
        check(lastFeedback.find("Applications: 1 of 26") != std::string::npos &&
              lastFeedback.find("For more applications") == std::string::npos,
              "The last catalog page reported the wrong count or offered another page");
        fs::remove(aliasFile);
        fs::remove(aliasTarget);
        check(registry.invoke("applications.refresh", "{}").at("status") == "completed", "Restoring the catalog failed");
    }
#ifdef GRIM_APPLICATION_TEXTWORLD_TESTS
    {
        using nlohmann::json;
        GRIM::WorldLab::TextWorldClient client;
        const auto request = [&](json body) {
            const auto operation = body.value("command", body.at("op").get<std::string>());
            check(client.begin(std::move(body)), "TextWorld application request was not accepted");
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(130);
            while (std::chrono::steady_clock::now() < deadline) {
                if (auto reply = client.poll()) {
                    if (!reply->value("ok", false)) throw std::runtime_error(operation + "\n" + reply->dump());
                    return reply->at("result").at("state");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            throw std::runtime_error("TextWorld application request timed out during " + operation);
        };
        const auto step = [&](const std::string& command) { return request({{"op", "step"}, {"command", command}}); };
        const json document{{"format", "grim-world"}, {"spawn", "room"},
            {"entities", json::array({
                {{"id", "room"}, {"name", "Applications"}, {"kind", "room"}},
                {{"id", "hall"}, {"name", "Hall"}, {"kind", "room"}},
                {{"id", "catalog"}, {"name", "software shelf"}, {"kind", "container"},
                 {"parent", "room"}, {"state", "closed"}, {"open_provider", "application_catalog"}}})},
            {"passages", json::array({{{"id", "east"}, {"from", "room"}, {"to", "hall"}, {"direction", "east"}}})}};
        const auto initial = request({{"op", "compile"}, {"document", document}});
        check(initial.at("resource_actions") == json::array({"applications.list", "applications.refresh software shelf"}),
              "Closed catalog advertised an entry action through the worker");
        check(step("applications.list").at("host_action").at("status") == "completed",
              "Worker rejected the bare application listing");
        check(step("applications.refresh software shelf").at("host_action").at("status") == "completed",
              "Visible catalog did not accept the bound refresh action");
        check(step(launchCommand).at("host_action").at("status") == "failed", "Worker launched a closed-catalog entity");
        const auto opened = step("open software shelf");
        check(opened.at("resource_actions") == json::array({"applications.inspect Test editor", launchCommand,
              "applications.list", "applications.refresh software shelf"}), "Native opening did not expose the launch action");
        check(step("applications.inspect Test editor").at("host_action").at("status") == "completed",
              "Visible application did not accept the bound inspect action");
        const auto launched = step(launchCommand);
        check(launched.at("host_action").at("status") == "completed" &&
              json::parse(launched.at("feedback").get<std::string>()).at("value").at("launch_requested") == true &&
              launched.at("moves") == opened.at("moves") && launched.at("facts") == opened.at("facts"),
              "Play did not launch the selected application through the registered provider");
        const auto input = GRIM::Environment::buildEnvironmentInferenceInput({},
            {{"ok", true}, {"result", {{"state", launched}}}});
        const auto modelText = input.reasoning_state.at("environment_context").get<std::string>();
        check(modelText.find("Application launch requested for Test editor.") != std::string::npos &&
              modelText.find(applicationId.get<std::string>()) == std::string::npos &&
              modelText.find("launch_target") == std::string::npos,
              "TextWorld transport did not preserve compact application feedback");
        check(step("go east").at("resource_actions") == json::array({"applications.list"}) &&
              step(launchCommand).at("host_action").at("status") == "failed", "Leaving the room retained launch access");
        step("go west");
        step("open software shelf");
        check(step("close software shelf").at("resource_actions") == json::array({"applications.list", "applications.refresh software shelf"}) &&
              step(legacyLaunchCommand).at("host_action").at("status") == "failed", "Closing the catalog retained launch access");
        const auto waitForReply = [&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (std::chrono::steady_clock::now() < deadline) {
                if (auto reply = client.poll()) return *reply;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            throw std::runtime_error("Timed out waiting for the application client");
        };
        const auto calls = [&] { return registry.getTool("applications.list")->usage_count; };
        const auto beforeReplay = calls();
        check(client.begin({{"op", "verify_solution"}, {"commands", {"  applications.list"}}}),
              "Could not start witness verification");
        const auto rejected = waitForReply();
        check(!rejected.at("ok").get<bool>() && rejected.at("error").get<std::string>().find("cannot be replayed") != std::string::npos &&
              calls() == beforeReplay, "Witness verification reached a provider or lost its routing error");
        check(client.submitCommand("applications.list", GRIM::MMO::ToolExecutionMode::Production),
              "Could not start an action before stop");
        const auto dispatchDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (calls() == beforeReplay && std::chrono::steady_clock::now() < dispatchDeadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        check(calls() == beforeReplay + 1, "The provider did not settle before stop");
        client.stop();
        const auto stopped = waitForReply().at("result");
        check(stopped.at("stopped") == true &&
              stopped.at("last_response").at("result").at("state").at("host_action").at("status") == "completed",
              "Stop discarded the provider receipt");
        std::cout << "TextWorld application verb passed through the real worker and fixture provider\n";
    }
    {
        using namespace GRIM::WorldLab;
        using nlohmann::json;
        auto providers = GRIM::MMO::ProviderRegistry::instance().snapshot().providers;
        GRIM::MMO::ProviderSnapshot terminal{{GRIM::MMO::ToolProviderType::Plugin,
            "Terminal Plugin", "terminal-room-fixture", ""}};
        terminal.resources.push_back({"working_directory", "filesystem.directory", "Working directory",
            {}, 1, {{"path", "C:/host-directory"}}});
        providers.push_back(std::move(terminal));
        LiveWorldSession live(std::move(providers));
        live.setToolExecutionMode(sandboxMode);
        const auto profile = folder / "sandbox-one" / "profile";
        live.startGoal("live-fixture",
            {{"source_id", "live-editor"}, {"goal", {{"target_state", "Find and start the editor"},
                {"success_criteria", json::array({{{"criterion", "Report directory and running status"}}})}}}}, profile);
        const auto step = [&](const std::string& command) {
            const auto action = live.submitCommand(command);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (live.actionPending() && std::chrono::steady_clock::now() < deadline) {
                live.pollAction();
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            const auto receipt = live.actionHistoryIndex(action);
            check(receipt.has_value(), "Live command lost its session receipt");
            return live.history().at(*receipt).state;
        };
        const auto initial = live.observation();
        check(initial.at("location_path") == "/" && initial.at("sandbox_profile") == "profile",
              "Live did not start the provider rooms with the selected profile");
        check(step("enter Terminal").at("location_path") == "/Terminal", "Live Terminal room was lost");
        const auto directory = step("examine Working directory");
        check(directory.at("resource_inspection").at("state").at("path") == "/profile" &&
              live.history().back().feedback.find("C:/host-directory") == std::string::npos,
              "Provider Sandbox examination did not return the staged directory");
        step("back");
        check(step("enter Application").at("location_path") == "/Application", "Live application room was lost");
        const auto contract = step("examine applications.list");
        check(contract.contains("tool_details") && !contract.contains("host_action"), "Reading a contract executed the provider");
        const auto listing = step("applications.list");
        const auto apps = listing.at("host_action").at("payload").at("value").at("applications");
        const auto editor = std::find_if(apps.begin(), apps.end(), [](const auto& app) { return app.at("name") == "Sample editor"; });
        check(editor != apps.end(), "Application discovery did not use the assigned profile");
        const auto args = json{{"resource_id", editor->at("resource_id")}, {"runtime_id", editor->at("runtime_id")}}.dump();
        const auto inspect = [&] {
            return step("applications.inspect " + args).at("host_action").at("payload")
                .at("value").at("application").at("state").at("running_state");
        };
        check(inspect() == "not_running", "Fresh profile inherited a previous simulated launch");
        check(step("applications.launch " + args).at("host_action").at("status") == "completed",
              "Shared episode did not dispatch the Sandbox launch");
        check(inspect() == "running", "Shared episode did not observe the simulated running status");
        const auto finishIndex = live.finishAttempt("/profile, Sample editor, running");
        const auto& attempt = live.history().at(finishIndex).state;
        check(attempt.at("location_path") == "/Application" && attempt.at("attempt_verdict") == "unverified",
              "Live attempt lost its actual final room or unverified verdict");
        std::cout << "Live provider rooms used the staged application profile through the shared command path\n";
    }
#endif
    check(registry.invoke("applications.refresh", "{}").at("status") == "completed", "Application refresh failed");
    check(registry.invoke("applications.inspect", "{}").at("status") == "failed", "Malformed inspect accepted");
    const auto aliasFile = folder / "application_aliases.json";
    std::ofstream(aliasFile) << "{}";
    check(registry.invoke("applications.refresh", "{}").at("status") == "completed", "Incomplete catalog refresh failed");
    const auto incomplete = GRIM::WorldLab::WorldToolDispatch::execute("applications.list", 1);
    const auto diagnostics = incomplete.at("payload").at("value").at("errors").at(0).at("message").get<std::string>();
    const auto modelFeedback = incomplete.at("model_feedback").get<std::string>();
    check(!diagnostics.empty() && modelFeedback.find("Discovery incomplete.") != std::string::npos &&
          modelFeedback.find(diagnostics) == std::string::npos, "Provider model feedback exposed backend diagnostics");
    const auto resourceFeedback = openCatalog().at("model_feedback").get<std::string>();
    check(resourceFeedback.find("Discovery incomplete.") != std::string::npos &&
          resourceFeedback.find(diagnostics) == std::string::npos, "Catalog resource feedback exposed backend diagnostics");
    fs::remove(aliasFile);
    PluginManager::shutdownBatch();
    // Start a new host lifecycle and launch using the matching application IDs.
    PluginManager::loadBatch(folder);
    const auto reloaded = openCatalog().at("entries").at(0);
    const auto reloadedTool = registry.getTool("applications.launch");
    check(reloadedTool && reloadedTool->provider.instance != originalTool->provider.instance, "Application DLL did not reload");
    check(reloaded.at("resource_id") == applicationId && reloaded.at("runtime_id") == app.at("runtime_id"),
          "Reload fixture did not retain matching application IDs");
    check(GRIM::WorldLab::WorldToolDispatch::execute(launchCommand, 3, originalEntities)
              .at("status") == "failed", "A launch selected in an old provider instance reached its replacement");
    check(registry.invoke("applications.launch", launchArgs.dump()).at("status") == "completed", "Matching application IDs failed after reload");
    PluginManager::shutdownBatch();
    fs::remove(folder / "application_plugin/application_plugin.dll");
    fs::remove(folder / "application_plugin/application_plugin.tools.json");
    fs::remove(folder / "application_plugin");
    for (const auto& group : GRIM::MMO::ProviderRegistry::instance().snapshot().providers)
        check(group.provider.name != "Application Plugin", "DLL removal retained the application provider");
    check(registry.toolCount() == baseline && !registry.isRegistered("open") && !registry.isRegistered("search"), "DLL removal retained application tools");
    std::cout << "Application plugin results, DLL-owned native handling, reload identity and removal tests passed\n";
}
