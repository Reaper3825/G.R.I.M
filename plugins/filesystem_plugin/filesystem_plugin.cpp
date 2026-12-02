#include <string_view>
#include <stdexcept>
// Filesystem provider owns operations and captures its base directory at load.
#include "core/plugin_api.hpp"
#include "core/plugin_tool_result.hpp"
#include "core/plugin_resource_reply.hpp"
#include <algorithm>
#include <cctype>
#ifdef _WIN32
#include <Windows.h>
#endif
#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
enum Operation { Ls, Mkdir, Rm };
struct Provider;
struct OperationContext { Provider* provider; Operation operation; };
struct Provider {
    const fs::path currentDirectory = fs::current_path();
    OperationContext operations[3] = {{this, Ls}, {this, Mkdir}, {this, Rm}};
    nlohmann::json resources() const {
        const auto path = currentDirectory.u8string();
        return nlohmann::json::array({{
            {"resource_id", "working_directory"}, {"kind", "filesystem.directory"},
            {"name", "Working directory"}, {"runtime_id", uint64_t{1}},
            {"state", {{"format", "grim-filesystem-directory"}, {"version", 1},
                {"path", std::string(path.begin(), path.end())}, {"scope", "provider"}}}
        }});
    }
};
std::unique_ptr<Provider> provider;

GrimToolReply filesystemReply(bool success, std::string_view message, const char* error = "ERR_NONE") {
    return grim::toolReply(success, message, error, success ? "routine" : "error");
}

// Map Windows drive paths to directories inside the session's private drive tree.
fs::path scopedPath(const fs::path& root, std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    if (path.size() >= 3 && path[1] == ':' && path[2] == '/' &&
        ((path.front() >= 'A' && path.front() <= 'Z') || (path.front() >= 'a' && path.front() <= 'z'))) {
        path.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(path.front())));
        path.erase(1, 1);
    }
    if (path.starts_with('/')) throw std::invalid_argument("Use a profile-relative path or a Windows drive path");

    auto resolved = root;
    const fs::path relative(std::u8string(path.begin(), path.end()));
    if (relative.has_root_path()) throw std::invalid_argument("Invalid profile path");
    for (const auto& part : relative) {
        const auto bytes = part.u8string();
        const std::string name(bytes.begin(), bytes.end());
        if (name.empty()) continue;
        if (name.find_first_of(":<>|?*\"") != std::string::npos || name.back() == '.' || name.back() == ' ' ||
            std::any_of(name.begin(), name.end(), [](unsigned char c) { return c < 32; }))
            throw std::invalid_argument("Invalid profile path component");
        auto stem = name.substr(0, name.find('.'));
        std::transform(stem.begin(), stem.end(), stem.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        if (stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL" ||
            ((stem.starts_with("COM") || stem.starts_with("LPT")) && stem.size() == 4 &&
             std::isdigit(static_cast<unsigned char>(stem[3]))))
            throw std::invalid_argument("Invalid profile path component");
        resolved /= part;
        if (fs::is_symlink(fs::symlink_status(resolved)))
            throw std::invalid_argument("Profile links cannot be traversed");
#ifdef _WIN32
        const auto attributes = GetFileAttributesW(resolved.c_str());
        if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT))
            throw std::invalid_argument("Profile links cannot be traversed");
#endif
    }
    return resolved;
}

GrimToolReply execute(const GrimToolCall* call, const OperationContext& context, const fs::path& sandboxRoot) {
    if (!call || call->struct_size != sizeof(*call) ||
        (!call->arguments && call->arguments_size)) return {GRIM_ERROR_INVALID_PARAM};
    const std::string argument(call->arguments ? call->arguments : "", call->arguments_size);
    const auto op = context.operation;
    const bool sandbox = !sandboxRoot.empty();
    const auto& currentDirectory = sandbox ? sandboxRoot : context.provider->currentDirectory;
    try {
        // A single raw path may contain spaces. Optional enclosing double quotes
        // are accepted; no shell expansion, flags, or multiple-path parsing.
        auto pathText = argument;
        if (pathText.size() >= 2 && pathText.front() == '"' && pathText.back() == '"')
            pathText = pathText.substr(1, pathText.size() - 2);
        if (pathText.find('\0') != std::string::npos)
            return filesystemReply(false, "[FS] Path contains a NUL byte", "ERR_FS_INVALID_PATH");
        if (op == Ls) {
            std::vector<std::string> names;
            if (sandbox && !fs::is_directory(sandboxRoot))
                return filesystemReply(false, "[FS] Sandbox profile is unavailable", "ERR_FS_IO");
            const auto directory = sandbox ? scopedPath(sandboxRoot, pathText) : currentDirectory;
            for (const auto& entry : fs::directory_iterator(directory))
                if (sandbox) {
                    const auto name = entry.path().filename().u8string();
                    names.emplace_back(name.begin(), name.end());
                } else names.push_back(entry.path().filename().string());
            std::sort(names.begin(), names.end());
            std::string message = "[FS] Contents:\n";
            for (const auto& name : names) message += " - " + name + "\n";
            return filesystemReply(true, message);
        }
        if (pathText.empty()) return filesystemReply(false,
            "[FS] A path argument is required", "ERR_FS_NO_ARGUMENT");
        if (sandbox && !fs::is_directory(sandboxRoot))
            return filesystemReply(false, "[FS] Sandbox profile is unavailable", "ERR_FS_IO");
        const auto path = sandbox ? scopedPath(sandboxRoot, pathText) : currentDirectory / fs::path(pathText);
        if (sandbox && path.parent_path() == sandboxRoot)
            return filesystemReply(false, "[FS] Choose a path inside a profile drive", "ERR_FS_INVALID_PATH");
        const auto relative = sandbox ? path.lexically_relative(sandboxRoot).generic_u8string() : std::u8string{};
        const auto reportedPath = sandbox ? std::string(relative.begin(), relative.end()) : path.string();
        if (op == Mkdir) {
            if (!fs::create_directory(path)) return filesystemReply(false,
                "[FS] Failed to create directory: " + reportedPath, "ERR_FS_CREATE_FAILED");
            return filesystemReply(true, "[FS] Directory created: " + reportedPath);
        }
        // remove() deletes a file, symlink, or empty directory; never recursively.
        if (!fs::remove(path)) return filesystemReply(false,
            "[FS] File not found: " + pathText, "ERR_FS_NOT_FOUND");
        return filesystemReply(true, "[FS] Removed: " + reportedPath);
    } catch (const fs::filesystem_error& error) {
        return filesystemReply(false, sandbox ? "[FS] Profile filesystem operation failed" :
                               std::string("[FS] ") + error.what(), "ERR_FS_IO");
    } catch (const std::exception& error) {
        return filesystemReply(false, std::string("[FS] ") + error.what(), "ERR_FS_INVALID_PATH");
    }
}

GrimToolReply dispatch(std::string_view id, const GrimToolCall* request, const fs::path& sandboxRoot = {}) {
    if (!provider) return {GRIM_ERROR_INVALID_PARAM};
    if (id == "ls") return execute(request, provider->operations[Ls], sandboxRoot);
    if (id == "mkdir") return execute(request, provider->operations[Mkdir], sandboxRoot);
    if (id == "rm") return execute(request, provider->operations[Rm], sandboxRoot);
    return {GRIM_ERROR_NOT_FOUND};
}
}

extern "C" PLUGIN_EXPORT GrimResult grim_plugin_init(const GrimPluginAPI* table, GrimPluginHandle instance) {
    const grim::PluginHost api{table, instance};
    if (!api || (api->api_version >> 16) != GRIM_API_VERSION_MAJOR || api->api_version < GRIM_API_VERSION)
        return GRIM_ERROR_API_VERSION_MISMATCH;
    try {
        provider = std::make_unique<Provider>();
        return GRIM_OK;
    } catch (...) { return GRIM_ERROR_UNKNOWN; }
}

extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_tool(
    const char* tool_id, const GrimToolCall* request) {
    if (!tool_id) return {GRIM_ERROR_INVALID_PARAM};
    return dispatch(tool_id, request);
}

extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_sandbox_tool(
    const char* tool_id, const GrimToolCall* request, const char* data_root) {
    if (!tool_id || !data_root || !*data_root) return {GRIM_ERROR_INVALID_PARAM};
    const std::string_view bytes(data_root);
    const fs::path root(std::u8string(bytes.begin(), bytes.end()));
    if (!root.is_absolute()) return {GRIM_ERROR_INVALID_PARAM};
    return dispatch(tool_id, request, root);
}

extern "C" PLUGIN_EXPORT GrimResourceReply grim_plugin_read_resources(const GrimResourceQuery* query) noexcept {
    if (!grim::isResourceSnapshot(query) || !provider) return {GRIM_ERROR_UNSUPPORTED};
    try { return grim::resourceReply(provider->resources()); }
    catch (...) { return {GRIM_ERROR_UNKNOWN}; }
}

extern "C" PLUGIN_EXPORT void grim_plugin_shutdown() { provider.reset(); }
