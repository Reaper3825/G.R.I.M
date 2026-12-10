#include "core/plugin_manager.hpp"
#include "core/plugin_notifications.hpp"
#include "error_manager.hpp"
#include "helpers/grim_input.hpp"
#include "ui/ui_panel_service.hpp"
#include "ui/world_lab/live_world_turn.hpp"
#include "MMO/Core/Registries/ProviderRegistry.hpp"
#include <thread>
#include "ui/world_lab/world_tool_dispatch.hpp"
#include <fstream>
#include <iostream>

void logDebug(const std::string&, const std::string&) {}
void logError(const std::string&, const std::string& message) { std::cerr << message << '\n'; }
void publishPluginNotification(const std::string&, const std::string&) {}
std::string ErrorManager::getUserMessage(const std::string& code) { return code; }
namespace GRIMInput {
std::pair<std::string, std::string> parseInput(const std::string&) { return {}; }
}
namespace GRIM::UI {
void registerProviderPanelLease(GrimPluginHandle, const std::shared_ptr<ProviderPanelLease>&) {}
void retireProviderPanels(const std::shared_ptr<ProviderPanelLease>&) {}
PanelServiceRequest submitPanelRequest(GrimUIPanelOperation, const std::string&, uint64_t) {
    throw std::logic_error("Editor fixtures have no native UI");
}
}

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using namespace GRIM::MMO;
using namespace GRIM::WorldLab;

void check(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void write(const fs::path& path, std::string_view content) {
    std::ofstream output(path, std::ios::binary);
    output << content;
    check(static_cast<bool>(output), "Cannot write test data");
}

std::string bytes(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    check(static_cast<bool>(input), "Cannot read test data");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

Json point(int line, int column) { return {{"line", line}, {"column", column}}; }
Json range(int firstLine, int firstColumn, int lastLine, int lastColumn) {
    return {{"start", point(firstLine, firstColumn)}, {"end", point(lastLine, lastColumn)}};
}
}

int main(int argc, char** argv) try {
    check(argc == 2, "Pass the compiled plugin path");
    const auto root = fs::temp_directory_path() /
        ("grim-editor-test-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(GetTickCount64()));
    check(fs::create_directory(root), "Cannot create a private test directory");
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            PluginManager::shutdownBatch();
            std::error_code ignored;
            fs::remove_all(root, ignored);
        }
    } cleanup{root};

    const fs::path library(argv[1]);
    const auto deployed = root / "plugins/text_editor_plugin";
    fs::create_directories(deployed);
    fs::copy_file(library, deployed / library.filename());
    const auto manifest = fs::path(library).replace_extension(".tools.json");
    fs::copy_file(manifest, deployed / manifest.filename());
    const auto loaded = PluginManager::loadBatch(root / "plugins");
    check(loaded.plugins.size() == 1, "Expected one native provider");
    check(loaded.plugins.front().status == PluginLoadStatus::Loaded, loaded.plugins.front().detail);

    const auto source = root / "profile";
    fs::create_directories(source / "drives/D/sub");
    write(source / "file_list.json", "[]");
    const std::string original = "\xef\xbb\xbf" "aé\r\nlast\r\n";
    write(source / "drives/D/sub/notes.txt", original);
    write(source / "drives/D/binary.txt", std::string_view("a\0b", 3));
    write(source / "drives/D/long.txt", std::string(2047, 'x') + "é\r\nlast");
    write(source / "drives/D/many.txt", std::string(26, 'a'));
    LiveSandboxProfile profile(source);
    const auto sandbox = profile.drivesRoot();
    const auto sandboxPath = fs::u8path(sandbox);
    const auto mode = ToolExecutionMode::Sandbox;
    auto& registry = ToolRegistry::instance();
    uint64_t revision = 0;
    const auto roster = registry.getRegisteredTools(&revision, mode);
    const auto provider = roster.at(0).provider;
    check(roster.size() == 6 && provider.name == "Text Editor Plugin", "Sandbox editor roster is incomplete");
    const auto modelTools = registry.getModelTools();
    check(modelTools.size() == roster.size(), "Production and Sandbox editor rosters differ");
    for (size_t i = 0; i < roster.size(); ++i)
        check(modelTools[i].tool_id == roster[i].tool_id && modelTools[i].isWorldVerb(), "Editor tool is missing from Production");

    auto run = [&](std::string_view verb, Json arguments) {
        const auto command = std::string(verb) + ' ' + arguments.dump();
        return WorldToolDispatch::execute(command, 1, revision, {}, provider.instance, mode, sandbox);
    };
    auto success = [&](std::string_view verb, Json arguments) {
        const auto reply = run(verb, std::move(arguments));
        check(reply.at("status") == "completed", reply.dump());
        return Json::parse(reply.at("feedback").get<std::string>());
    };
    auto failure = [&](std::string_view verb, Json arguments, std::string_view message) {
        const auto reply = run(verb, std::move(arguments));
        check(reply.at("status") == "failed" && reply.at("message").get<std::string>().find(message) != std::string::npos,
              reply.dump());
    };

    {
        auto providers = ProviderRegistry::instance().snapshot().providers;
        ProviderSnapshot terminal{{ToolProviderType::Plugin, "Terminal Plugin", "terminal-fixture", ""}};
        terminal.resources.push_back({"working_directory", "filesystem.directory", "Working directory",
            {}, 1, {{"path", "C:/host-directory"}}});
        providers.push_back(std::move(terminal));
        providers.push_back({{ToolProviderType::Plugin, "Settings Plugin", "settings-fixture", ""}});
        LiveWorldSession live(std::move(providers));
        live.setToolExecutionMode(mode);
        const auto note = "D/lesson.txt";
        write(source / "drives" / note, "Draft. Original surroundings.\n");
        const GRIM::ConceptBlockGoal goal{"Edit the note and finish in Settings.",
            {{"Inspect the directory and report its path."}, {"Save the exact requested change."},
             {"Read back the saved line and finish in Settings."}}, {{"Use document operations and edit only the assigned note."}}};
        const Json expected{{"document", note}, {"expected_text", "Ready. Original surroundings.\n"},
            {"replacement", "Ready."},
            {"inspected_resource", "working_directory"}, {"final_path", "/Settings"}};
        const auto start = [&] {
            live.startGoal("fixture", {{"source_id", "editor-lesson"}, {"goal", GRIM::goalToJson(goal)}}, source, expected);
        };
        const auto submit = [&](const std::string& command) {
            const auto id = live.submitCommand(command);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (live.actionPending() && std::chrono::steady_clock::now() < deadline) {
                live.pollAction();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const auto index = live.actionHistoryIndex(id);
            check(index.has_value(), "Live command did not produce a receipt");
            return live.history()[*index].state;
        };
        const auto edit = [&](bool searchForRange) {
            Json arguments{{"document", note}};
            if (searchForRange) {
                const auto search = submit("editor.search {\"document\":\"D/lesson.txt\",\"query\":\"Draft.\"}");
                arguments["range"] = search.at("host_action").at("payload").at("matches").at(0);
                arguments["text"] = "Ready.";
            } else {
                const auto read = submit("editor.read {\"document\":\"D/lesson.txt\"}");
                arguments["revision"] = read.at("host_action").at("payload").at("revision");
                arguments["old"] = "Draft.";
                arguments["new"] = "Ready.";
            }
            check(submit("editor.replace " + arguments.dump())
                       .at("host_action").at("status") == "completed", "Live session did not perform the edit");
            const auto readback = submit("editor.read {\"document\":\"D/lesson.txt\"}");
            check(readback.at("host_action").at("payload").at("text") == expected.at("expected_text"),
                  "Live session did not read back the exact saved contents");
        };
        start();
        const auto first = submit("editor.read {\"document\":\"D/lesson.txt\"}");
        check(first.at("host_action").at("status") == "completed",
              "The first action could not call a known tool before inventory or navigation");
        for (const auto [searchForRange, leaveDestination] : {std::pair{true, false}, {false, false}, {true, true}}) {
            start();
            const auto input = buildLiveModelInput(live, 12);
            check(input.dump().find("editor.search") == std::string::npos && !input.contains("callable_tools") &&
                  liveReplySchema(true).dump().find("editor.search") == std::string::npos,
                  "The starting turn advertised provider tools or enumerated the registry in the schema");
            check(submit("go /Terminal").at("location_path") == "/Terminal" &&
                  submit("examine Working directory").at("resource_inspection").at("state").at("path") == "/profile",
                  "Room navigation and resource inspection did not use the active Live world");
            edit(searchForRange);
            check(submit("inventory").at("tool_catalog").at("tools").size() == roster.size(),
                  "Inventory and direct dispatch disagreed on Sandbox eligibility");
            submit("back");
            submit("enter Settings");
            if (leaveDestination) submit("back");
            const auto finish = live.finishAttempt("I saw /profile and saved Ready. I finished in /Settings.");
            check(live.history().at(finish).state.at("attempt_verdict") == (leaveDestination ? "failed" : "passed"),
                  "Live grading rejected a valid editing route or accepted the wrong final room");
        }
        start();
        check(submit("editor.search {bad").at("host_action").at("status") == "failed" &&
              submit("examine editor.search").contains("tool_details") && !live.actionUncertain(),
              "A rejected invocation blocked inspection or recovery");
        check(bytes(source / "drives" / note) == "Draft. Original surroundings.\n",
              "Live editing modified the source fixture");
    }

    constexpr auto document = "D/sub/notes.txt";
    const auto read = success("editor.read", {{"document", document}, {"start_line", 1}, {"end_line", 1}});
    check(read.at("text") == "aé\r\n" && read.at("total_lines") == 3 && read.at("next_offset").is_null(), read.dump());
    const auto found = success("editor.search", {{"document", document}, {"query", "é\r\nla"}});
    check(found.at("matches") == Json::array({range(1, 2, 2, 3)}) && found.at("revision") == read.at("revision"), found.dump());
    const auto inserted = success("editor.insert", {{"document", document}, {"position", point(1, 3)},
        {"text", "!"}, {"revision", read.at("revision")}});
    failure("editor.delete", {{"document", document}, {"range", range(1, 3, 2, 3)},
        {"revision", read.at("revision")}}, "file changed");
    failure("editor.insert", {{"document", document}, {"position", point(1, 5)}, {"text", "?"}}, "outside the line");
    failure("editor.delete", {{"document", document}, {"range", range(2, 3, 1, 3)}}, "precedes");
    success("editor.replace", {{"document", document}, {"range", range(2, 1, 2, 5)}, {"text", "done"},
        {"revision", inserted.at("revision")}});
    success("editor.delete", {{"document", document}, {"range", range(1, 3, 2, 1)}});
    const auto joined = success("editor.read", {{"document", document}});
    check(joined.at("text") == "aédone\r\n", joined.dump());
    success("editor.replace", {{"document", document}, {"revision", joined.at("revision")}, {"old", "done"}, {"new", "end"}});
    check(bytes(sandboxPath / document) == "\xef\xbb\xbf" "aéend\r\n", "A save lost the BOM, CRLF, or edited text");
    check(bytes(source / "drives" / document) == original, "Editing changed the original profile");

    success("editor.create", {{"document", "D/new.txt"}, {"text", ""}});
    success("editor.insert", {{"document", "D/new.txt"}, {"position", point(1, 1)}, {"text", "new"}});
    failure("editor.create", {{"document", "D/new.txt"}, {"text", "overwrite"}}, "already exists");
    check(bytes(sandboxPath / "D/new.txt") == "new", "Failed creation changed an existing file");
    failure("editor.read", {{"document", "D/../file_list.json"}}, "path components");
    failure("editor.read", {{"document", "C:/Windows/win.ini"}}, "drive-relative");
    failure("editor.read", {{"document", "D/binary.txt"}}, "plain UTF-8");
    check(CreateHardLinkW((sandboxPath / "D/linked.txt").c_str(), (source / "drives" / document).c_str(), nullptr),
          "Cannot create a hard-link fixture");
    failure("editor.read", {{"document", "D/linked.txt"}}, "unlinked text file");
    const auto first = success("editor.read", {{"document", "D/long.txt"}, {"start_line", 1}, {"end_line", 1}});
    check(first.at("next_offset") == 2047, "Read page split a UTF-8 character");
    const auto rest = success("editor.read", {{"document", "D/long.txt"}, {"start_line", 1}, {"end_line", 1},
        {"offset", first.at("next_offset")}});
    check(rest.at("text") == "é\r\n" && rest.at("next_offset").is_null(), rest.dump());
    failure("editor.read", {{"document", "D/long.txt"}, {"offset", 2050}}, "line break boundary");
    const auto many = success("editor.search", {{"document", "D/many.txt"}, {"query", "a"}});
    check(many.at("matches").size() == 25 && many.at("next_offset") == 25, many.dump());
    const auto last = success("editor.search", {{"document", "D/many.txt"}, {"query", "a"}, {"offset", many.at("next_offset")}});
    check(last.at("matches") == Json::array({range(1, 26, 1, 27)}) && last.at("next_offset").is_null(), last.dump());
    failure("editor.replace", {{"document", "D/many.txt"}, {"revision", many.at("revision")}, {"old", "a"}, {"new", "b"}},
        "more than once");
    for (const auto& entry : fs::recursive_directory_iterator(sandboxPath))
        check(entry.path().extension() != ".tmp", "A failed edit left a staging file behind");

    const auto local = root / "local.txt";
    const auto localPath = local.generic_u8string();
    const std::string absolute(localPath.begin(), localPath.end());
    const std::string dualMode = absolute.substr(0, 1) + absolute.substr(2);
    fs::create_directories((sandboxPath / fs::u8path(dualMode)).parent_path());
    write(sandboxPath / fs::u8path(dualMode), "staged");
    const auto localCall = [&](std::string_view verb, const Json& arguments) {
        const auto reply = registry.invoke(std::string(verb), arguments.dump());
        check(reply.at("status") == "completed", reply.dump());
        return reply.at("payload");
    };
    localCall("editor.create", {{"document", absolute}, {"text", "local"}});
    const auto localRead = localCall("editor.read", {{"document", dualMode}});
    check(localRead.at("text") == "local", "Production editor did not read the local file");
    localCall("editor.replace", {{"document", dualMode}, {"revision", localRead.at("revision")},
                               {"old", "local"}, {"new", "edited"}});
    check(bytes(local) == "edited" && success("editor.read", {{"document", dualMode}}).at("text") == "staged",
          "Production and Sandbox editor calls did not use independent files");
    std::cout << "Text Editor plugin registry, world dispatch, and Sandbox file tests passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
