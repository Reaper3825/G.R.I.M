// Assert the compatibility contract through the real loader and result writer.
#include "core/plugin_manager.hpp"
#include "MMO/Core/Registries/ToolRegistry.hpp"
#include "ui/world_lab/world_tool_dispatch.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>

void runUtilityPluginTests(const std::filesystem::path& pluginDirectory) {
    namespace fs = std::filesystem;
    auto check = [](bool ok, const char* message) { if (!ok) throw std::runtime_error(message); };
    using namespace GRIM::MMO;
    auto& registry = ToolRegistry::instance();
    const auto baseline = registry.toolCount();
    const auto folder = fs::temp_directory_path() / ("grim-utility-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(folder), "Cannot create utility test folder");
    struct Cleanup {
        fs::path folder;
        ~Cleanup() {
            PluginManager::shutdownBatch();
            std::error_code error;
            fs::remove(folder / "utility_plugin/utility_plugin.dll", error);
            fs::remove(folder / "utility_plugin/utility_plugin.tools.json", error);
            fs::remove(folder / "utility_plugin", error);
            fs::remove(folder, error);
        }
    } cleanup{folder};
    fs::create_directory(folder / "utility_plugin");
    fs::copy_file(pluginDirectory / "utility_plugin.dll", folder / "utility_plugin/utility_plugin.dll");
    fs::copy_file(pluginDirectory / "utility_plugin.tools.json", folder / "utility_plugin/utility_plugin.tools.json");

    PluginManager::loadBatch(folder.string());
    check(registry.toolCount() == baseline + 2 && registry.isRegistered("clean") && registry.isRegistered("help"),
          "Utility plugin did not publish two world verbs");
    const std::string expectedHelp = "[Help] Available commands:\n"
        "- remember <key> <value>\n- recall <key>\n"
        "- pwd\n- cd <dir>\n- ls\n- mkdir <dir>\n- rm <file>\n"
        "- sysinfo\n- clean\n- help\n- voice\n- voice_stream\n";
    // Both original handlers ignore arguments. Compare every result field,
    // including voice/category/color, rather than only visible message text.
    for (const auto* args : {"", "ignored arguments"}) {
        const auto clean = registry.invoke("clean", args);
        check(clean.at("status") == "completed" && clean.at("message") == "[Utility] Console cleared." && clean.at("error_code") == "ERR_NONE" &&
              clean.at("category") == "routine" &&
              clean.at("payload").empty(),
              "clean result differs from original host handler");
        const auto help = registry.invoke("help", args);
        check(help.at("status") == "completed" && help.at("message") == expectedHelp && help.at("error_code") == "ERR_NONE" &&
              help.at("category") == "summary" &&
              help.at("payload").empty(),
              "help result differs from static help with retired entries removed");
    }
    const auto help = GRIM::WorldLab::WorldToolDispatch::execute("help", 1, registry.version());
    check(help.at("status") == "completed" &&
          nlohmann::json::parse(help.at("feedback").get<std::string>()).at("message") == expectedHelp,
          "World help did not include the provider's response");
    check(GRIM::WorldLab::WorldToolDispatch::execute("clean extra", 1, registry.version()).at("status") == "failed",
          "World dispatch accepted an argument for clean");
    PluginManager::shutdownBatch();
    fs::remove(folder / "utility_plugin/utility_plugin.dll");
    fs::remove(folder / "utility_plugin/utility_plugin.tools.json");
    fs::remove(folder / "utility_plugin");
    check(registry.toolCount() == baseline && !registry.isRegistered("clean") && !registry.isRegistered("help"),
          "Removing utility DLL retained registrations");
    std::cout << "Utility plugin result compatibility and folder removal tests passed\n";
}
