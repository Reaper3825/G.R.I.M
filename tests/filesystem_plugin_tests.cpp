// Real DLL -> PluginManager -> API -> ToolRegistry -> filesystem, in a private sandbox.
#include "core/plugin_manager.hpp"
#include "MMO/Core/Registries/ProviderRegistry.hpp"
#include "MMO/Core/Registries/ToolRegistry.hpp"
#include "MMO/Core/Descriptors/RegisteredResource.hpp"
#include "commands/command_result.hpp"
#ifdef GRIM_SANDBOX_TEXTWORLD_TESTS
#include "ui/world_lab/textworld_client.hpp"
#include <cstdlib>
#include <thread>
#endif
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

void runFilesystemPluginTests(const std::filesystem::path& pluginDirectory) {
    namespace fs = std::filesystem;
    auto check = [](bool ok, const char* message) { if (!ok) throw std::runtime_error(message); };
    auto& registry = GRIM::MMO::ToolRegistry::instance();
    const auto baseline = registry.toolCount();
    const auto processDirectory = fs::current_path();
    const auto directoryResource = [&] {
        for (const auto& group : GRIM::MMO::ProviderRegistry::instance().snapshot().providers)
            if (group.provider.name == "Filesystem Plugin")
                for (const auto& resource : group.resources)
                    if (resource.resource_id == "working_directory")
                        return GRIM::MMO::RegisteredResource{resource, group.provider};
        return GRIM::MMO::RegisteredResource{};
    };
    const auto utf8 = [](const fs::path& path) { const auto text = path.u8string(); return std::string(text.begin(), text.end()); };

    const auto sandbox = fs::temp_directory_path() / ("grim-filesystem-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(sandbox), "Cannot create private filesystem test directory");
    struct Cleanup {
        fs::path path;
        fs::path originalDirectory;
        ~Cleanup() {
            PluginManager::shutdownBatch();
            std::error_code error;
            fs::current_path(originalDirectory, error);
            // Only known fixture paths are removed. No recursive cleanup.
            for (const auto* name : {"plugins/filesystem_plugin/filesystem_plugin.dll", "plugins/filesystem_plugin/filesystem_plugin.tools.json", "sample.txt", "new folder", "nonempty/keep.txt", "nonempty", "plugins/filesystem_plugin", "plugins",
                "profile/drives/C/sample.txt", "profile/drives/C/session folder", "profile/drives/C",
                "profile/drives", "profile/file_list.json", "profile"})
                fs::remove(path / name, error);
            fs::remove(path, error);
        }
    } cleanup{sandbox, processDirectory};
    fs::current_path(sandbox);
    const auto baseDirectory = fs::current_path();
    fs::create_directories(sandbox / "plugins/filesystem_plugin");
    const auto deployed = sandbox / "plugins/filesystem_plugin/filesystem_plugin.dll";
    fs::copy_file(pluginDirectory / "filesystem_plugin.dll", deployed);
    fs::copy_file(pluginDirectory / "filesystem_plugin.tools.json", deployed.parent_path() / "filesystem_plugin.tools.json");
    PluginManager::loadBatch((sandbox / "plugins").string());
    check(registry.toolCount() == baseline + 3, "Filesystem DLL did not register exactly three tools");
    check(!registry.isRegistered("cd") && !registry.isRegistered("pwd"), "Retired navigation tools registered");
    for (const auto* id : {"ls", "mkdir", "rm"}) {
        const auto tool = registry.getTool(id);
        check(tool && tool->provider.type == GRIM::MMO::ToolProviderType::Plugin &&
              tool->provider.name == "Filesystem Plugin" && fs::path(tool->provider.path) == deployed,
              "Filesystem tool has incorrect provider ownership");
        check(!tool->usage.empty(),
              "Filesystem tool metadata incomplete");
        const bool informational = std::string(id) == "ls";
        check(tool->is_informational == informational && tool->needs_confirmation != informational &&
              tool->parameters.size() == (informational ? 0 : 1), "Filesystem parameter/policy metadata incorrect");
    }
    const auto invoke = [&](const char* id, const std::string& args = "") { return registry.invoke(id, args); };
    const auto initialResource = directoryResource();
    check(initialResource.kind == "filesystem.directory" && initialResource.runtime_id == 1 &&
          initialResource.state.at("path") == utf8(baseDirectory), "Initial working directory resource missing");
    const auto initialRevision = GRIM::MMO::ProviderRegistry::instance().resources().version();
    check(invoke("mkdir", "\"new folder\"").at("status") == "completed" && fs::is_directory(sandbox / "new folder"), "Quoted mkdir failed");
    check(invoke("mkdir", "new folder").at("status") == "failed", "Duplicate mkdir succeeded");
    check(invoke("mkdir", "missing/child").at("status") == "failed", "mkdir created missing parents");
    { std::ofstream file(sandbox / "sample.txt"); file << "fixture"; }
    check(invoke("ls").at("message").get_ref<const std::string&>().find("sample.txt") != std::string::npos, "ls omitted file");
    for (const auto* id : {"mkdir", "rm"})
        check(invoke(id).at("error_code") == "ERR_FS_NO_ARGUMENT", "Missing argument not rejected");
    check(invoke("rm", std::string("bad\0path", 8)).at("error_code") == "ERR_FS_INVALID_PATH", "NUL path accepted");
    fs::create_directory(sandbox / "nonempty");
    { std::ofstream file(sandbox / "nonempty/keep.txt"); file << "keep"; }
    check(invoke("rm", "nonempty").at("status") == "failed" && fs::exists(sandbox / "nonempty/keep.txt"), "rm removed nonempty directory");
    check(invoke("rm", "sample.txt").at("status") == "completed" && !fs::exists(sandbox / "sample.txt"), "rm file failed");
    check(invoke("rm", "new folder").at("status") == "completed" && !fs::exists(sandbox / "new folder"), "rm empty directory failed");
    check(invoke("rm", "missing").at("error_code") == "ERR_FS_NOT_FOUND", "Missing rm path not reported");
    check(fs::current_path() == baseDirectory &&
          GRIM::MMO::ProviderRegistry::instance().resources().version() == initialRevision,
          "Filesystem tools changed the working directory or published resources");
    const auto profile = sandbox / "profile";
    const auto drives = profile / "drives";
    fs::create_directories(drives / "C");
    { std::ofstream(drives / "C/sample.txt") << "profile fixture"; }
    const auto scoped = [&](const char* tool, const char* args) {
        return registry.invoke(tool, args, {.mode = GRIM::MMO::ToolExecutionMode::Sandbox,
            .sandbox_root = utf8(drives)});
    };
    const auto count = registry.getTool("filesystem.ls")->usage_count;
    check(scoped("filesystem.ls", "C:/").at("message").get<std::string>().find("sample.txt") != std::string::npos,
          "Sandbox listing did not use the profile drive");
    check(registry.getTool("filesystem.ls")->usage_count == count, "Sandbox changed production tool statistics");
    check(scoped("filesystem.mkdir", "C:/session folder").at("status") == "completed" &&
          fs::is_directory(drives / "C/session folder") && !fs::exists(sandbox / "session folder"),
          "Sandbox mkdir escaped the profile drive");
    check(scoped("filesystem.rm", "C:\\session folder").at("status") == "completed" &&
          !fs::exists(drives / "C/session folder"), "Sandbox rm did not resolve a Windows drive path");
    for (const auto* path : {"../../outside", "C:/../outside", "//host/share", "C:/sample.txt:stream", "C:/NUL.txt"})
        check(scoped("filesystem.rm", path).at("error_code") == "ERR_FS_INVALID_PATH",
              "Sandbox accepted a path outside the profile file tree");
#ifdef GRIM_SANDBOX_TEXTWORLD_TESTS
    { std::ofstream(profile / "file_list.json") << "[]"; }
    wchar_t* previous = nullptr;
    _wdupenv_s(&previous, nullptr, L"GRIM_SANDBOX_PROFILE");
    struct RestoreProfile {
        wchar_t* value;
        ~RestoreProfile() {
            _wputenv_s(L"GRIM_SANDBOX_PROFILE", value ? value : L"");
            std::free(value);
        }
    } restore{previous};
    _wputenv_s(L"GRIM_SANDBOX_PROFILE", profile.c_str());
    GRIM::WorldLab::TextWorldClient client;
    const auto request = [&](nlohmann::json body) {
        check(client.begin(std::move(body), GRIM::MMO::ToolExecutionMode::Sandbox), "Sandbox client was busy");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(125);
        while (std::chrono::steady_clock::now() < deadline) {
            if (const auto response = client.poll()) {
                if (!response->value("ok", false)) throw std::runtime_error(response->dump());
                return response->at("result").at("state");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        throw std::runtime_error("Sandbox TextWorld request timed out");
    };
    const auto initial = request({{"op", "compile"}});
    check(initial.at("room_id") == "profile", "Sandbox client did not compile the profile");
    const auto drive = request({{"op", "step"}, {"command", "enter C"}});
    check(drive.at("location_path") == "/C" &&
          drive.at("description").get<std::string>().find("sample txt") != std::string::npos,
          "Sandbox world did not project the file under its drive");
    const auto listing = request({{"op", "step"}, {"command", "filesystem.ls C:/"}});
    check(listing.at("host_action").at("status") == "completed" &&
          listing.at("feedback").get<std::string>().find("sample.txt") != std::string::npos,
          "Sandbox client did not list the physical profile copy");
    check(request({{"op", "step"}, {"command", "filesystem.rm C:/sample.txt"}}).at("host_action").at("status") == "completed",
          "Sandbox client did not dispatch rm");
    const auto after = request({{"op", "step"}, {"command", "filesystem.ls C:/"}});
    check(after.at("host_action").at("status") == "completed" &&
          after.at("feedback").get<std::string>().find("sample.txt") == std::string::npos &&
          fs::is_regular_file(drives / "C/sample.txt"), "Sandbox write affected the source profile or was not visible");
    request({{"op", "compile"}});
    const auto rebuiltDrive = request({{"op", "step"}, {"command", "enter C"}});
    check(rebuiltDrive.at("description").get<std::string>().find("sample txt") == std::string::npos,
          "Sandbox recompile did not use the modified profile copy");
    std::cout << "Sandbox TextWorld client, profile projection, and scoped filesystem dispatch passed\n";
#endif
    PluginManager::shutdownBatch();
    // A bad DLL leaves no entry during startup.
    { std::ofstream invalid(deployed, std::ios::binary | std::ios::trunc); invalid << "invalid native library"; }
    PluginManager::loadBatch(sandbox / "plugins");
    check(registry.toolCount() == baseline && directoryResource().resource_id.empty() &&
          invoke("ls").at("error_code") == "ERR_UNKNOWN_CMD",
          "Failed native load retained filesystem tools or resources");
    PluginManager::shutdownBatch();
    // A fresh DLL instance publishes its own directory.
    fs::copy_file(pluginDirectory / "filesystem_plugin.dll", deployed, fs::copy_options::overwrite_existing);
    PluginManager::loadBatch(sandbox / "plugins");
    check(directoryResource().provider.instance != initialResource.provider.instance &&
          directoryResource().state.at("path") == utf8(baseDirectory) &&
          invoke("ls").at("status") == "completed", "Reload retained old generation or lost the replacement resource");
    PluginManager::shutdownBatch();
    fs::remove(deployed);
    fs::remove(deployed.parent_path() / "filesystem_plugin.tools.json");
    fs::remove(deployed.parent_path());
    check(registry.toolCount() == baseline && directoryResource().resource_id.empty(), "Removing filesystem plugin folder retained tools/resources");
    check(invoke("ls").at("error_code") == "ERR_UNKNOWN_CMD", "Removed filesystem tool still executable");
    std::cout << "Filesystem plugin operations, directory resources, failed replacement, reload and removal tests passed\n";
}
