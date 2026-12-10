#include "core/plugin_manager.hpp"
#include "ui/world_lab/live_world_session.hpp"
#ifdef GRIM_SANDBOX_TEXTWORLD_TESTS
#include "ui/world_lab/textworld_client.hpp"
#endif
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

void runTerminalPluginTests(const std::filesystem::path& pluginDirectory) {
    using namespace GRIM::MMO;
    using namespace GRIM::WorldLab;
    using namespace std::chrono_literals;
    namespace fs = std::filesystem;
    auto check = [](bool ok, const char* message) { if (!ok) throw std::runtime_error(message); };
    auto checkReply = [](const nlohmann::json& result) {
        if (result.at("status") != "completed") throw std::runtime_error(result.dump());
    };

    auto& registry = ToolRegistry::instance();
    const auto baseline = registry.toolCount();
    const auto fixture = fs::temp_directory_path() / ("grim-terminal-tests-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(fixture), "Cannot create terminal fixture");
    wchar_t* previous = nullptr;
    _wdupenv_s(&previous, nullptr, L"GRIM_SANDBOX_PROFILE");
    struct Cleanup {
        fs::path path;
        wchar_t* previous;
        ~Cleanup() {
            PluginManager::shutdownBatch();
            _wputenv_s(L"GRIM_SANDBOX_PROFILE", previous ? previous : L"");
            std::free(previous);
            std::error_code error;
            for (const auto* name : {"plugins/terminal_plugin/terminal_plugin.dll", "plugins/terminal_plugin/terminal_plugin.tools.json",
                    "plugins/terminal_plugin", "plugins", "profile/drives/D/sample.txt", "profile/file_list.json",
                    "profile/drives/D", "profile/drives", "profile"})
                fs::remove(path / name, error);
            fs::remove(path, error);
        }
    } cleanup{fixture, previous};
    const auto deployed = fixture / "plugins/terminal_plugin";
    fs::create_directories(deployed);
    for (const auto* name : {"terminal_plugin.dll", "terminal_plugin.tools.json"})
        fs::copy_file(pluginDirectory / name, deployed / name);
    const auto loaded = PluginManager::loadBatch(fixture / "plugins");
    for (const auto& plugin : loaded.plugins)
        if (plugin.status != PluginLoadStatus::Loaded) throw std::runtime_error(plugin.detail);
    check(registry.toolCount() == baseline + 1 && registry.getTool("terminal.exec").has_value(),
          "Terminal DLL did not register its command");
    check(registry.getTool("terminal.exec")->provider.name == "Terminal Plugin", "Terminal provider name is incorrect");
    for (const auto* retired : {"filesystem.ls", "filesystem.mkdir", "filesystem.rm", "ls", "mkdir", "rm"})
        check(!registry.isRegistered(retired), "A retired filesystem command is still registered");
    check(registry.getTool("terminal.exec")->isWorldVerb(), "Terminal exec is missing from Production model tools");
    const auto local = registry.invoke("terminal.exec", "printf 'from-production\\n'");
    checkReply(local);
    check(local.at("payload").at("stdout") == "from-production\n", "Production exec did not capture local output");
    const auto exited = registry.invoke("terminal.exec", "exit 124");
    check(exited.at("payload").at("exit_code") == 124 && exited.at("payload").at("timed_out") == false,
          "Production exec confused the shell exit code with a timeout");

#ifdef GRIM_SANDBOX_TEXTWORLD_TESTS
    const auto production = ToolExecutionMode::Production;
    const auto profile = fixture / "profile";
    fs::create_directories(profile / "drives/D");
    { std::ofstream(profile / "drives/D/sample.txt") << "source-profile\n"; }
    { std::ofstream(profile / "file_list.json") << "[]"; }
    _wputenv_s(L"GRIM_SANDBOX_PROFILE", profile.c_str());
    const auto sandbox = ToolExecutionMode::Sandbox;
    {
        LiveWorldSession live(ProviderRegistry::instance().snapshot().providers);
        const auto provider = registry.getTool("terminal.exec")->provider;
        check(live.providerPath(provider.instance) == "/Terminal", "Terminal provider room name is incorrect");
        live.submitCommand("go /Terminal");
        const auto topology = live.document().json();
        const auto start = live.observation();
        live.setToolExecutionMode(sandbox);
        const auto runLive = [&](const std::string& command) {
            live.submitCommand("terminal.exec " + command);
            const auto deadline = std::chrono::steady_clock::now() + 40s;
            while (live.actionPending() && std::chrono::steady_clock::now() < deadline) {
                live.pollAction();
                std::this_thread::sleep_for(10ms);
            }
            check(!live.actionPending(), "Live terminal action timed out");
            const auto& result = live.history().back();
            checkReply(result.state.at("host_action"));
            return result.feedback;
        };
        check(runLive("pwd; cat D/sample.txt").find("/profile\nsource-profile") != std::string::npos,
              "Live did not run in the Docker profile workspace");
        runLive("printf 'from-terminal\\n' > D/sample.txt");
        check(runLive("cat D/sample.txt") == "from-terminal\n", "The next Docker command lost the profile changes");
        check(runLive("printf '\\033[31mcoffer\\033[0m\\n'") == "coffer\n",
              "Coffer did not decode terminal formatting in command output");

        LiveSandboxProfile timeoutProfile;
        const auto timed = registry.invoke("terminal.exec", "sleep 20",
            {.mode = sandbox, .sandbox_root = timeoutProfile.drivesRoot()});
        check(timed.at("status") == "failed" && timed.at("payload").at("timed_out") == true,
              "Sandbox terminal did not bound command lifetime");
        live.setToolExecutionMode(production);
        check(live.document().json() == topology && live.location() == start.at("room_id").get_ref<const std::string&>() &&
              live.observation().at("resources") == start.at("resources"),
              "Terminal mode switch replaced the Live session or lost the Production data");
        std::ifstream source(profile / "drives/D/sample.txt");
        std::string line;
        std::getline(source, line);
        check(line == "source-profile", "Terminal action modified the source profile");
    }
    TextWorldClient textWorld;
    const auto request = [&](nlohmann::json body) {
        check(textWorld.begin(std::move(body), sandbox), "TextWorld terminal request did not start");
        const auto deadline = std::chrono::steady_clock::now() + 40s;
        do {
            if (const auto result = textWorld.poll()) {
                if (!result->value("ok", false)) throw std::runtime_error(result->dump());
                return result->at("result").at("state");
            }
            std::this_thread::sleep_for(20ms);
        } while (std::chrono::steady_clock::now() < deadline);
        throw std::runtime_error("TextWorld terminal request timed out");
    };
    request({{"op", "compile"}});
    auto response = request({{"op", "step"}, {"command", "terminal.exec cat D/sample.txt"}});
    checkReply(response.at("host_action"));
    check(response.at("feedback").get<std::string>().find("source-profile") != std::string::npos,
          "TextWorld terminal did not use its Docker profile data");
#endif
    std::cout << "Coffer terminal plugin tests passed\n";
}
