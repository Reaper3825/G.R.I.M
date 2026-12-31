#include "MMO/Core/Registries/ProviderRegistry.hpp"
#include "ui/world_lab/ui_live_world_view.hpp"
#include "ui/input/ui_input_router.hpp"
#include "core/input_parser.hpp"
#include <cstdlib>
#include <thread>
#include <iostream>
#include <cmath>

extern std::string renderedTestText;
extern Vec2 liveFixtureRoomLabel, liveFixtureTileLabel;

namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
void runLiveWorldUITests() {
    using namespace GRIM::MMO;
    {
        GRIM::WorldLab::OllamaTurnTrace turn;
        turn.requestBody = " {\r\n\"messages\" : [] }\n";
        turn.responseBody = "{\"message\":{\"thinking\":\"I should inspect the hub.\",\"content\":\"look\"}}\n";
        turn.httpStatus = 200;
        turn.resolvedCommand = turn.dispatchedCommand = "look";
        turn.actionId = 1;
        auto row = nlohmann::json::parse(turn.toJson(2).dump());
        check(row.at("turn") == 2 && row.at("request_body") == turn.requestBody &&
              row.at("response_body") == turn.responseBody && row.at("http_status") == 200 &&
              row.at("dispatched_command") == "look" && row.at("execute_span") == "<execute>\nlook\n</execute>\n" &&
              row.at("thinking") == "I should inspect the hub." &&
              row.at("combined_result") == "<think>\nI should inspect the hub.\n</think>\n<execute>\nlook\n</execute>\n",
              "Ollama trace altered the HTTP payload or lost its Execute span");

        turn.resolvedCommand = "reasoning\nlook";
        row = turn.toJson(2);
        check(row.contains("thinking") && !row.contains("execute_span") && !row.contains("combined_result"),
              "Multiline reasoning became a completed Execute span or lost its thinking");
        turn.resolvedCommand.reset();
        row = turn.toJson(2);
        check(row.contains("thinking") && !row.contains("execute_span") && !row.contains("combined_result"),
              "A reply without a command became an Execute span or lost its thinking");
        turn.resolvedCommand = "look";

        turn.responseBody.assign(1, static_cast<char>(0xff));
        turn.httpStatus = 503;
        turn.error = "Expected failure";
        turn.ignored = true;
        row = nlohmann::json::parse(turn.toJson(3).dump());
        check(!row.contains("response_body") && row.at("response_body_bytes") == nlohmann::json::array({255}) &&
              row.at("ignored_after_stop") == true && row.at("error") == "Expected failure" && !row.contains("execute_span"),
              "Ollama trace lost the malformed response or its failure status");

        GRIM::WorldLab::OllamaTurnTrace pending;
        pending.requestBody = turn.requestBody;
        pending.awaitingReply = true;
        row = pending.toJson(4);
        check(row.at("request_body") == pending.requestBody && row.at("awaiting_reply") == true &&
              !row.contains("http_status"), "An in-flight turn lost its request or reported an HTTP response early");
        pending.responseBody = R"({"message":{"thinking":"Still reasoning.","content":""},"done":false})";
        row = pending.toJson(4);
        check(row.at("thinking") == "Still reasoning." && !row.contains("execute_span") &&
              GRIM::WorldLab::formatModelTurn(row, {}, GRIM::WorldLab::TurnDetails::Outcome).find("Still reasoning.") != std::string::npos,
              "The in-flight model turn does not show streamed thinking");
    }
    const auto captureDirectory = std::filesystem::temp_directory_path() / GRIM::WorldLab::makeEnvironmentId();
    struct CaptureCleanup {
        std::filesystem::path directory;
        ~CaptureCleanup() { std::error_code ec; std::filesystem::remove_all(directory, ec); }
    } captureCleanup{captureDirectory};
    auto& registry = ProviderRegistry::instance();
    const ProviderDescriptor provider{ToolProviderType::Plugin, "Live UI fixture", "first", "fixture.dll"};
    check(registry.publishResourceFixture(provider), "UI fixture registration failed");
    UILiveWorldView* live = nullptr;
    auto feed = registry.subscribeProviderUpdates({provider}, [&](auto updates) {
        live->applyProviderUpdates(std::move(updates));
    });
    UILiveWorldView view(std::move(feed.initial), {}, captureDirectory);
    GRIM::WorldLab::GoalAccess access;
    access.registry = [] {
        return nlohmann::json{{"courses", nlohmann::json::array({
            {{"id", "navigation"}, {"name", "Navigation course"}, {"concept_block_ids", {"plain", "first", "arrival"}}},
            {{"id", "empty"}, {"name", "Empty course"}, {"concept_block_ids", nlohmann::json::array()}}
        })}};
    };
    access.byId = [](const std::string& id) {
        auto goal = id == "plain" ? nlohmann::json(nullptr) : GRIM::goalToJson({
            "Reach the fixture room.", {{"Arrive in the fixture room.", GRIM::EvidenceCondition{"at", "private-player", "private-room"}}},
            {{"Return through System Hub.", std::nullopt}}
        });
        return nlohmann::json{{"source_id", id}, {"name", "Block " + id},
            {"prompt", "Use the Live map for " + id + ".\nRead the room labels."}, {"goal", std::move(goal)}};
    };
    view.loadCourses(access);
    live = &view;
    auto& router = GRIM::UI::InputRouter::get();
    OverlayRenderer renderer;
    const PanelRect area{{0, 0}, {1000, 700}};
    auto frame = [&](const InputState& input) {
        registry.dispatchProviderUpdates();
        view.tickSession();
        router.beginFrame(); router.currentPanel = 91;
        view.update(input, 0, area, 91);
        renderedTestText.clear(); view.draw(renderer, area); router.endFrame();
    };
    auto click = [&](float x, float y) {
        InputState input; input.mousePos = {x, y}; input.mousePressed[0] = input.mouseDown[0] = true; frame(input);
        input.mousePressed[0] = input.mouseDown[0] = false; input.mouseReleased[0] = true; frame(input);
    };
    frame({});
    const auto topology = view.session().document().json();
    check(view.session().document().entities.size() == 2 &&
          renderedTestText.find("Live UI fixture") != std::string::npos, "Startup provider room not drawn");
    check(renderedTestText.find("Type a command, then press Enter") != std::string::npos,
          "Live command input was not shown");
    check(view.session().toolExecutionMode() == ToolExecutionMode::Production &&
          renderedTestText.find("Production mode") != std::string::npos, "Live did not show the default mode");
    click(790, 20);
    check(view.session().toolExecutionMode() == ToolExecutionMode::Sandbox &&
          renderedTestText.find("Sandbox mode") != std::string::npos, "Live toggle did not select Sandbox");
    click(790, 20);
    check(view.session().toolExecutionMode() == ToolExecutionMode::Production &&
          renderedTestText.find("Production mode") != std::string::npos, "Live toggle did not restore Production");
    const auto beforeTyping = view.session().history().size();
    click(20, 166);
    InputState typing;
    typing.textInput = "lo";
    frame(typing);
    check(view.session().history().size() == beforeTyping, "Typing submitted a Live command early");
    typing.textInput = "ok";
    typing.keyPressed[VK_RETURN] = true;
    frame(typing);
    check(view.session().history().size() == beforeTyping + 1 &&
          view.session().history().back().action == "look" &&
          renderedTestText.find("> look") != std::string::npos,
          "Enter failed to submit the complete typed Live command to the transcript");
    typing = {};
    typing.textInput = "  inventory  ";
    frame(typing);
    click(955, 166);
    check(view.session().history().size() == beforeTyping + 2 &&
          view.session().history().back().action == "inventory",
          "Submitting a Live command lost keyboard focus, or Send failed to submit the next command");
    click(955, 166);
    check(view.session().history().size() == beforeTyping + 2, "Send submitted an empty Live command");

    const auto originalLabel = liveFixtureRoomLabel;
    const float dividerX = 10 + (area.size.x - 20 - 12) * .45f + 6;
    InputState resize;
    resize.mousePos = {dividerX, 220}; resize.mousePressed[0] = resize.mouseDown[0] = true; frame(resize);
    resize.mousePressed[0] = false; resize.mousePos.x += 80; frame(resize);
    resize.mouseDown[0] = false; resize.mouseReleased[0] = true; frame(resize);
    click(950, 130); // Refit to the enlarged map viewport.
    check(std::abs(liveFixtureRoomLabel.x - originalLabel.x) > 1,
          "Live preview divider did not resize the map beside the viewer");
    InputState resetSplit;
    resetSplit.mousePos = {dividerX + 80, 220}; resetSplit.mousePressed[1] = resetSplit.mouseDown[1] = true; frame(resetSplit);
    frame({}); click(950, 130);
    check(std::abs(liveFixtureRoomLabel.x - originalLabel.x) < 1,
          "Live preview divider right-click did not restore its default split");
    ResourceDescriptor item, firstApp;
    item.kind = "application";
    for (int i = 0; i < 60; ++i) {
        item.resource_id = "app:" + std::to_string(i);
        item.name = "Fixture app " + std::to_string(i);
        item.runtime_id = i + 1;
        check(registry.resources().publishResource(provider.instance, item), "Fixture resource publication failed");
        if (i == 0) firstApp = item;
    }
    frame({});
    check(renderedTestText.find("Fixture app 0") == std::string::npos, "Unselected room leaked resources onto the map");
    click(liveFixtureRoomLabel.x + 2, liveFixtureRoomLabel.y + 2);
    check(view.session().location() == "system_hub" &&
          renderedTestText.find("Live UI fixture  (60 resources)") != std::string::npos &&
          renderedTestText.find("Fixture app 0") != std::string::npos, "Room click failed to preview its resource grid");
    const auto originalTile = liveFixtureTileLabel;
    const float resourceDividerY = 190 + (area.size.y - 216) * .60f - 6;
    InputState resizeResources;
    resizeResources.mousePos = {700, resourceDividerY};
    resizeResources.mousePressed[0] = resizeResources.mouseDown[0] = true; frame(resizeResources);
    resizeResources.mousePressed[0] = false; resizeResources.mousePos.y -= 60; frame(resizeResources);
    resizeResources.mouseDown[0] = false; resizeResources.mouseReleased[0] = true; frame(resizeResources);
    check(std::abs(liveFixtureTileLabel.y - (originalTile.y - 60)) < 1,
          "Resource divider did not enlarge the bottom viewer");
    InputState resetResources;
    resetResources.mousePos = {700, resourceDividerY - 60};
    resetResources.mousePressed[1] = resetResources.mouseDown[1] = true; frame(resetResources);
    frame({});
    check(std::abs(liveFixtureTileLabel.y - originalTile.y) < 1,
          "Resource divider right-click did not restore its default height");
    click(liveFixtureTileLabel.x + 2, liveFixtureTileLabel.y + 2);
    check(renderedTestText.find("\"kind\": \"application\"") != std::string::npos, "Grid tile failed to inspect previewed resource");
    auto cpu = firstApp;
    cpu.runtime_id = item.runtime_id + 1;
    cpu.kind = "system_info.snapshot";
    cpu.state = {{"format", "grim-system-info-resource"}, {"version", 1}, {"component", "cpu"},
        {"data", {{"cpu_cores", 12}}}, {"capture_time_ns", 123000000000LL}, {"stale", false}, {"error", nullptr}};
    registry.resources().removeResource(provider.instance, firstApp);
    check(registry.resources().publishResource(provider.instance, cpu), "Publish CPU tile fixture failed");
    frame({});
    click(liveFixtureTileLabel.x + 2, liveFixtureTileLabel.y + 2);
    check(renderedTestText.find("Logical cores: 12") != std::string::npos &&
          renderedTestText.find("Status: Current") != std::string::npos &&
          renderedTestText.find("\"cpu_cores\"") == std::string::npos,
          "Hardware tile showed raw JSON instead of readable inspection");
    const auto inspectionHistorySize = view.session().history().size();
    for (int refresh = 1; refresh <= 10; ++refresh) {
        cpu.state["capture_time_ns"] = 123000000000LL + refresh;
        check(registry.resources().publishResource(provider.instance, cpu), "Publish refreshed CPU reading failed");
        frame({});
        check(view.session().history().size() == inspectionHistorySize &&
              renderedTestText.find("Logical cores: 12") != std::string::npos &&
              renderedTestText.find("> Resources changed") == std::string::npos,
              "Live refresh duplicated resource history or replaced the inspection preview");
    }
    const auto path = view.session().providerPath(provider.instance);
    const auto actions = view.session().observation().at("admissible_commands").get<std::vector<std::string>>();
    const auto actionIndex = std::find(actions.begin(), actions.end(), "go " + path) - actions.begin();
    check(actionIndex < 7, "Navigation option outside visible test dropdown");
    click(100, 129);
    check(renderedTestText.find("go /Live-UI-fixture") != std::string::npos,
        "Expanded action menu did not draw navigation options");
    click(100, 144 + static_cast<float>(actionIndex + 1) * 25 + 12);
    check(view.session().location() != "system_hub", "Available action did not enter provider room");
    check(renderedTestText.find("Live UI fixture  (60 resources)") != std::string::npos, "Entered room grid missing");
    registry.resources().removeResource(provider.instance, item);
    frame({});
    check(renderedTestText.find("Live UI fixture  (59 resources)") != std::string::npos, "Grid missed resource removal");
    const auto identity = view.session().observation().at("session_id");
    const auto location = view.session().location();
    click(790, 20);
    check(view.session().toolExecutionMode() == ToolExecutionMode::Sandbox &&
          view.session().document().json() == topology && view.session().location() == location &&
          view.session().observation().at("session_id") == identity &&
          renderedTestText.find("Live UI fixture  (0 resources)") != std::string::npos,
          "Live Sandbox replaced the provider room or kept its Production resources");
    click(790, 20);
    check(view.session().toolExecutionMode() == ToolExecutionMode::Production &&
          view.session().location() == location &&
          renderedTestText.find("Live UI fixture  (59 resources)") != std::string::npos,
          "Live mode switch lost the current room or its Production resources");
    const auto history = view.session().history().size();
    view.hide();
    registry.retire(provider.name, provider.instance);
    registry.dispatchProviderUpdates(); // Host delivery continues without any view frames.
    check(view.session().document().json() == topology && view.session().location() != "system_hub" &&
          view.session().resourceCount() == 0, "Hidden retirement changed the room or left stale resources");
    frame({});
    check(renderedTestText.find("Live UI fixture  (0 resources)") != std::string::npos,
          "Resource grid was stale after a hidden update");
    check(view.session().history().size() > history && view.session().observation().at("session_id") == identity,
        "Live view lost session/history after hiding");

    click(100, 93);
    check(renderedTestText.find("Navigation course") != std::string::npos, "Live course list did not load from the registry");
    click(100, 170);
    check(renderedTestText.find("No Goals in this course") != std::string::npos, "Empty course did not show its Goal status");
    click(100, 93);
    click(100, 145);
    click(460, 93);
    check(renderedTestText.find("Block first") != std::string::npos && renderedTestText.find("Block arrival") != std::string::npos &&
          renderedTestText.find("Block plain") == std::string::npos, "Goal list did not filter the selected course's ConceptBlocks");
    click(460, 170);
    check(view.session().location() == location && !view.session().observation().contains("goal"),
          "Browsing Goals changed the current session");
    click(940, 93);
    const auto& entries = view.session().history();
    check(entries.size() == 1 && entries.front().action == "Start" && view.session().location() == "system_hub" &&
          entries.front().state.at("moves") == 0 && entries.front().state.at("course_id") == "navigation" &&
          entries.front().state.at("goal_source_id") == "arrival", "Starting the selected Goal did not seed a new run at the hub");
    check(renderedTestText.find("Reach the fixture room.") != std::string::npos &&
          renderedTestText.find("Arrive in the fixture room.") != std::string::npos &&
          renderedTestText.find("Return through System Hub.") != std::string::npos &&
          entries.front().state.at("goal").dump().find("private-player") == std::string::npos,
          "The Goal briefing lost visible requirements or captured private evidence");
    const std::string prompt = "Use the Live map for arrival.\nRead the room labels.";
    check(entries.front().state.at("prompt") == prompt &&
          renderedTestText.find("Use the Live map for arrival.") < renderedTestText.find("Reach the fixture room."),
          "The selected ConceptBlock prompt did not appear before the Goal briefing");
    auto sendCommand = [&](const std::string& command) {
        click(20, 166);
        InputState input;
        input.textInput = command;
        input.keyPressed[VK_RETURN] = true;
        frame(input);
    };
    sendCommand("go " + path);
    const auto providerState = view.session().observation();
    check(!providerState.contains("goal") && !providerState.contains("prompt"), "The hub briefing leaked into a provider room");
    check(renderedTestText.find("> go " + path + "\n") != std::string::npos &&
          entries.back().state.at("location_path") == path,
          "Live navigation lost its transcript entry or recorded destination");
    sendCommand("back");
    check(renderedTestText.find("> back\n") != std::string::npos &&
          renderedTestText.find("\nRoom: ") == std::string::npos &&
          entries.back().state.at("location_path") == "/",
          "The Live transcript added a room label or failed to record the return to the hub");
    check(entries.back().state.at("goal_source_id") == "arrival" &&
          entries.back().state.at("prompt") == prompt &&
          entries.back().feedback.find("Reach the fixture room.") != std::string::npos, "Returning to the hub lost the selected Goal");
    const auto captureSize = entries.size();
    click(930, 56);
    click(930, 56);
    check(renderedTestText.find("Capture saved to") != std::string::npos, "Live capture did not report its destination");
    check(entries.size() == captureSize, "Saving a capture changed live history");
    auto expected = nlohmann::json::array();
    for (const auto& entry : entries)
        expected.push_back({{"action", entry.action}, {"feedback", entry.feedback}, {"state", entry.state}});
    std::size_t captureCount = 0;
    for (const auto& capture : std::filesystem::directory_iterator(captureDirectory)) {
        check(capture.path().filename().string().starts_with("capture-") && capture.path().extension() == ".json",
              "Live capture did not use a JSON capture filename");
        check(GRIM::WorldLab::loadJsonFile(capture.path()) == expected, "Live capture lost or reordered history");
        ++captureCount;
    }
    check(captureCount == 2, "Saving twice did not keep both capture files");

    click(805, 56);
    check(renderedTestText.find("Select Sandbox mode before running Qwen.") != std::string::npos &&
          entries.size() == captureSize, "Qwen changed the session in Production mode");

    {
        using Json = nlohmann::json;
        using GRIM::WorldLab::TurnDetails;
        const auto request = [](const Json& input) {
            return Json{{"messages", Json::array({{{"role", "system"}, {"content", "Fixture instructions"}},
                                                  {{"role", "user"}, {"content", input.dump()}}})},
                        {"model", "fixture-model"}, {"format", {{"type", "object"}}}}.dump();
        };
        const auto reply = [](const std::string& choice, const std::string& value) {
            return Json{{"message", {{"content", Json{{"choice", choice}, {"value", value}}.dump()}}}}.dump();
        };
        const std::string filename = "capture-viewer-fixture.json";
        const auto tracePath = captureDirectory / ("ollama-" + filename);
        const auto worldPath = captureDirectory / filename;
        const auto firstRequest = request({{"current_location_path", "/"}, {"available_commands", {"go " + path}}});
        const auto secondRequest = request({{"current_location_path", path}, {"observation", "Visible directory"},
                                            {"goal", {{"success_criteria", Json::array({
                                                {{"criterion", "Arrive in the fixture room."}, {"status", "satisfied"}},
                                                {{"criterion", "Find the directory"}, {"status", "pending"}}
                                            })}}},
                                            {"next_requested_action", "Submit final answer"}, {"callable_tools", {"Submit final answer"}}});
        const Json trace{{"format", "grim-ollama-transport-trace"}, {"version", 1}, {"capture", filename},
                         {"turns", Json::array({{{"turn", 1}, {"request_body", firstRequest},
                                                {"http_status", 200}, {"dispatched_command", "go " + path},
                                                {"response_body", reply("go " + path, "")}},
                                               {{"turn", 2}, {"request_body", secondRequest},
                                                {"http_status", 200}, {"response_body", reply("Submit final answer", "I arrived.")}}})}};
        const Json state{{"location_path", path}, {"episode", {{"status", "active"}, {"coverage", "unverified"},
            {"requirements", Json::array({{{"text", "Find the directory"}, {"status", "unverified"}}})}}}};
        auto ending = state;
        ending["attempt_verdict"] = "failed";
        const auto world = Json::array({{{"action", "Model start"}, {"feedback", ""}, {"state", Json::object()}},
                                        {{"action", "Tools changed"}, {"feedback", ""}, {"state", Json::object()}},
                                        {{"action", "go " + path}, {"feedback", "Arrived in fixture"}, {"state", state}},
                                        {{"action", "Model answer"}, {"feedback", "I arrived."}, {"state", ending}}});
        GRIM::WorldLab::saveJsonFile(tracePath, trace);
        auto saved = GRIM::WorldLab::loadSavedModelTurns(tracePath);
        check(!saved.historyError.empty() && saved.turns.size() == 2, "A missing world capture hid the model trace");
        GRIM::WorldLab::saveJsonFile(worldPath, world);
        saved = GRIM::WorldLab::loadSavedModelTurns(tracePath);
        const auto outcome = GRIM::WorldLab::formatModelTurn(saved.turns.at(1), saved.history, TurnDetails::Outcome);
        const auto raw = GRIM::WorldLab::formatModelTurn(saved.turns.at(0), saved.history, TurnDetails::Raw);
        const auto input = GRIM::WorldLab::formatModelTurn(saved.turns.at(1), saved.history, TurnDetails::Input);
        check(saved.turns.at(0).at("world_history_index") == 2 && outcome.find("Attempt verdict\nfailed") != std::string::npos &&
              outcome.find("unverified | Find the directory") != std::string::npos,
              "Saved turns did not link the reply to the world action and verdict");
        check(raw.find(firstRequest) != std::string::npos && input.find("Current room path\n" + path) != std::string::npos &&
              input.find("Observation\nVisible directory") != std::string::npos && input.find("Fixture instructions") != std::string::npos &&
              input.find("satisfied | Arrive in the fixture room.") != std::string::npos &&
              input.find("pending | Find the directory") != std::string::npos,
              "Viewer lost the original or decoded model input");
        check(input.find("Response schema") == std::string::npos && raw.find("\"format\":{\"type\":\"object\"}") != std::string::npos,
              "The response schema must appear only in the raw request view");

        click(350, 20); // Model turns tab.
        check(renderedTestText.find("Current run") != std::string::npos, "Model turns tab did not open");
        click(520, 202); // Capture source dropdown.
        click(520, 254); // Saved trace, below Current run.
        check(renderedTestText.find("Visible directory") != std::string::npos, "Saved trace did not display model input");
        click(520, 230); // Turn picker.
        click(520, 285); // Turn 1, below Latest turn.
        check(renderedTestText.find("Turn 1") != std::string::npos && renderedTestText.find("Turn 2\n") == std::string::npos,
              "Turn picker did not switch to the earlier request");
        click(820, 230); // View selector.
        click(820, 285); // Reply and outcome.
        check(renderedTestText.find("Qwen's choice") != std::string::npos && entries.size() == captureSize,
              "Inspecting a turn lost its reply or changed Live history");
        click(230, 20); // Transcript tab.
        check(renderedTestText.find("> back") != std::string::npos, "Returning to the transcript lost the world history");
        std::filesystem::remove(tracePath);
        std::filesystem::remove(worldPath);
    }

    {
        using namespace GRIM::WorldLab;
        using Json = nlohmann::json;
        LiveWorldSession live({{provider}});
        live.setToolExecutionMode(GRIM::MMO::ToolExecutionMode::Sandbox);
        const auto destination = live.providerPath(provider.instance);
        const GRIM::ConceptBlockGoal goal{"Reach the fixture room.",
            {{"Arrive at the requested room.", GRIM::EvidenceCondition{"player_at", destination, {}}}}, {}};
        live.startGoal("fixture", {{"source_id", "scripted-qwen"}, {"goal", GRIM::goalToJson(goal)}});
        const auto manual = live.submitCommand("look");
        const auto replies = std::vector<std::string>{
            "response: \t",
            "missing.tool response: embedded",
            "go " + destination,
            "\n response: Arrived in " + destination
        };
        const auto next = std::make_shared<std::size_t>(0);
        LiveWorldModelRun scripted([replies, next](const std::string&) {
            return LiveWorldModelRun::TransportResponse{
                Json{{"message", {{"content", replies.at((*next)++)}}}}.dump(), {}, 200};
        });
        scripted.start(live);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (scripted.busy() && std::chrono::steady_clock::now() < deadline) {
            live.pollAction();
            scripted.tick(live);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto trace = scripted.transportTrace();
        check(!scripted.busy() && trace.size() == 4 && live.history().size() == 5 &&
              trace[0].at("observed_history_index") == *live.actionHistoryIndex(manual),
              ("The scripted model did not complete from the manual Live attempt. " + scripted.status() +
               " Turns " + std::to_string(trace.size()) + ", history " + std::to_string(live.history().size())).c_str());
        check(trace[0].contains("error") && !trace[0].contains("action_id") &&
              !trace[0].contains("attempt_history_index"),
              "An empty completion report should allow another reply");
        const auto request = Json::parse(trace[0].at("request_body").get<std::string>());
        const auto instruction = request.at("messages")[0].at("content").get<std::string>();
        check(request.at("think") == true && request.at("stream") == true && !request.contains("format") && instruction.find("response:") != std::string::npos,
              "Qwen was not instructed to use a plain-text completion prefix");
        const auto& rejection = live.history().at(trace[1].at("world_history_index").get<std::size_t>());
        check(rejection.state.at("action_status") == "rejected" &&
              rejection.state.at("action_id") == trace[1].at("action_id") &&
              !trace[1].contains("dispatched_command"),
              "A rejected command was lost or reported as dispatched");
        check(trace[2].at("dispatched_command") == "go " + destination &&
              trace[3].at("attempt_history_index") == live.history().size() - 1 &&
              live.history().back().feedback == "Arrived in " + destination &&
              live.history().back().state.at("attempt_verdict") == "passed" &&
              live.observation().at("location_path") == destination,
              "The model could not recover and finish through the manual world command path");

        live.startGoal("fixture", {{"source_id", "scripted-qwen"}, {"goal", GRIM::goalToJson(goal)}});
        LiveWorldModelRun atLimit([](const std::string&) {
            return LiveWorldModelRun::TransportResponse{
                Json{{"message", {{"content", "look"}}}}.dump(), {}, 200};
        });
        atLimit.start(live);
        const auto limitDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (atLimit.busy() && std::chrono::steady_clock::now() < limitDeadline) {
            live.pollAction();
            atLimit.tick(live);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto limitTrace = atLimit.transportTrace();
        check(!atLimit.busy() && limitTrace.size() == 13 && !limitTrace.back().contains("action_id") &&
              live.history().back().state.at("attempt_verdict") == "incomplete",
              "A plain-text command exceeded the World Lab action limit");
    }

    if (std::getenv("GRIM_QWEN_SMOKE")) {
        ResourceDescriptor directory;
        directory.resource_id = "working_directory";
        directory.kind = "filesystem.directory";
        directory.name = "Working directory";
        directory.runtime_id = 100;
        view.applyProviderUpdates({{provider.instance, std::nullopt, std::vector{directory}}});
        view.loadCourses({});
        click(790, 20);
        click(805, 56);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
        while (renderedTestText.find("Stop Qwen") != std::string::npos &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            frame({});
        }
        std::cout << "Qwen Live Sandbox transcript\n";
        for (const auto& entry : entries) std::cout << entry.action << " -> " << entry.feedback << '\n';
        const auto inspection = std::find_if(entries.begin(), entries.end(), [](const auto& entry) {
            return entry.action.starts_with("examine ") && entry.feedback.find("/profile") != std::string::npos;
        });
        check(std::count_if(entries.begin(), entries.end(), [](const auto& entry) {
            return entry.state.contains("resource_inspection");
        }) == 1, "Qwen re-inspected the fixed Sandbox working directory");
        check(entries.size() >= 5 && entries.front().state.at("goal_source_id") == "live-qwen-sandbox-demo" &&
              inspection != entries.end() &&
              entries.back().action == "Model answer" && entries.back().feedback.find("/profile") != std::string::npos &&
              view.session().location() == "system_hub",
              ("Qwen did not inspect the sandbox resource, return and report its path. UI: " + renderedTestText).c_str());
        click(930, 56);
        auto saved = false;
        for (const auto& capture : std::filesystem::directory_iterator(captureDirectory)) {
            const auto filename = capture.path().filename().string();
            if (!filename.starts_with("capture-")) continue;
            const auto data = GRIM::WorldLab::loadJsonFile(capture.path());
            if (data.size() != entries.size() || data.back().at("action") != "Model answer") continue;
            for (size_t i = 0; i < entries.size(); ++i) {
                check(data[i].at("action") == entries[i].action && data[i].at("feedback") == entries[i].feedback &&
                      data[i].at("state") == entries[i].state, "Qwen capture differed from the live transcript");
            }
            const auto trace = GRIM::WorldLab::loadJsonFile(captureDirectory / ("ollama-" + filename));
            const auto& turns = trace.at("turns");
            check(trace.at("capture") == filename && turns.size() == entries.size() - 1,
                  "Ollama trace did not cover the corresponding run");
            for (size_t i = 0; i < turns.size(); ++i) {
                const auto& turn = turns.at(i);
                const auto request = nlohmann::json::parse(turn.at("request_body").get<std::string>());
                const auto response = nlohmann::json::parse(turn.at("response_body").get<std::string>());
                check(turn.at("turn") == i + 1 && turn.at("http_status") == 200 &&
                      request.contains("messages") && request.contains("format") && response.contains("message"),
                      "Ollama trace lost the request or the raw reply");
                if (i + 1 < turns.size())
                    check(turn.at("dispatched_command") == entries.at(i + 1).action, "Ollama trace lost its World command");
            }
            saved = true;
        }
        check(saved, "Save capture did not save the Qwen run");
    }
    view.hide();

    std::cout << "Live world UI startup rooms, navigation, hidden updates and capture tests passed\n";
}
