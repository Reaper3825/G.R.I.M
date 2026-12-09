#include "core/plugin_api.hpp"
#include "core/plugin_resource_reply.hpp"
#include "core/plugin_tool_result.hpp"
#include "terminal_process.hpp"
#include "terminal_notices.hpp"
#include <coffer/coffer.h>
#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <memory>

namespace GRIM::Terminal {
namespace {
using namespace std::chrono_literals;
namespace fs = std::filesystem;
using Json = nlohmann::json;
fs::path productionDirectory;

GrimToolReply failure(std::string_view message, const char* code = "ERR_TERMINAL") {
    return grim::toolReply(false, message, code, "error");
}

std::string utf8Text(const std::string& bytes) {
    return Json::parse(Json(bytes).dump(-1, ' ', false, Json::error_handler_t::replace)).get<std::string>();
}

// Interpret terminal escape sequences in bounded command output. Control
// strings for clipboard and graphics are excluded from the text result.
std::string commandOutput(const std::string& bytes, bool& truncated) {
    if (bytes.find('\x1b') == std::string::npos) return utf8Text(bytes);
    std::string vt;
    bool inControlString = false;
    for (size_t i = 0; i < bytes.size(); ++i) {
        const char byte = bytes[i];
        const char next = i + 1 < bytes.size() ? bytes[i + 1] : '\0';
        if (inControlString) {
            if (byte == '\x1b' && next == '\\') {
                inControlString = false;
                ++i;
            } else if (byte == '\a' || byte == '\x18' || byte == '\x1a') {
                inControlString = false;
            }
            continue;
        }
        if (byte == '\x1b' && next && std::string_view("]P_X^").find(next) != std::string_view::npos) {
            inControlString = true;
            ++i;
            continue;
        }
        if (byte == '\n' && (vt.empty() || vt.back() != '\r')) vt += '\r';
        vt += byte;
    }
    const auto lines = 1 + static_cast<int>(std::count(vt.begin(), vt.end(), '\n'));
    CfrConfig config{};
    config.rows = std::min(128, lines);
    config.cols = 512;
    config.cell_w_px = 8;
    config.cell_h_px = 16;
    config.scrollback = 0;
    truncated |= lines > config.rows;
    size_t width = 0;
    for (const char byte : vt) {
        if (byte == '\r' || byte == '\n') width = 0;
        else truncated |= ++width > static_cast<size_t>(config.cols);
    }
    const std::unique_ptr<CfrTerm, decltype(&cfr_free)> engine(cfr_new(&config), cfr_free);
    if (!engine) throw std::runtime_error("Cannot initialize Coffer output decoder");
    cfr_input_write(engine.get(), reinterpret_cast<const uint8_t*>(vt.data()), vt.size());

    std::string result;
    std::string line(4 * config.cols + 1, '\0');
    for (int row = 0; row < config.rows; ++row) {
        const auto count = cfr_row_text(engine.get(), row, line.data(), line.size());
        if (row) result += '\n';
        result.append(line.data(), count);
    }
    return result;
}

ProcessResult runSandbox(std::string_view command, const char* dataRoot) {
    const auto root = fs::path(utf16(dataRoot));
    if (!root.is_absolute() || !fs::is_directory(root) ||
        root.native().find_first_of(L",\"\r\n") != std::wstring::npos)
        throw std::invalid_argument("Sandbox requires a private, mountable profile drive directory");

    static std::atomic_uint64_t sequence{0};
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto name = L"grim-terminal-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                      std::to_wstring(nonce) + L"-" + std::to_wstring(++sequence);
    const auto docker = dockerExecutable();
    const auto mount = L"type=bind,source=" + root.native() + L",target=/profile";
    // Each bounded command has its own lifetime. All commands in the same
    // GRIM Sandbox still share its profile copy through the mount.
    const std::vector<std::wstring> args{docker, L"run", L"--rm", L"--pull", L"never",
        L"--network", L"none", L"--read-only", L"--cap-drop", L"ALL",
        L"--security-opt", L"no-new-privileges", L"--pids-limit", L"128",
        L"--memory", L"256m", L"--cpus", L"1", L"--user", L"10001:10001",
        L"--tmpfs", L"/tmp:rw,nosuid,nodev,size=32m", L"--mount", mount,
        L"--workdir", L"/profile", L"--env", L"HOME=/tmp",
        L"--entrypoint", L"/usr/bin/timeout", L"--name", name,
        L"grim-textworld:1.7.0", L"-k", L"1s", L"10s", L"/bin/sh", L"-c", utf16(command)};

    auto result = run(args, 25s);
    if (result.timedOut) {
        // The CLI's process job and the container have separate lifetimes.
        try { (void)run({docker, L"rm", L"--force", name}, 8s); }
        catch (...) { /* Host-side cleanup is best effort if the daemon stopped responding. */ }
    }
    result.timedOut |= result.exitCode == 124 || result.exitCode == 137;
    return result;
}

GrimToolReply execute(const GrimToolCall* call, const char* dataRoot) {
    if (!call || call->struct_size != sizeof(GrimToolCall) || !call->arguments ||
        !call->arguments_size || call->arguments_size > 16 * 1024)
        return failure("Enter one shell command", "ERR_TERMINAL_INPUT");
    const std::string_view command(call->arguments, call->arguments_size);
    if (command.find_first_of("\r\n\0", 0, 3) != std::string_view::npos)
        return failure("Enter one shell command", "ERR_TERMINAL_INPUT");

    auto result = dataRoot ? runSandbox(command, dataRoot) :
        run({localShellExecutable(), L"-c", utf16(command)}, 10s, productionDirectory.c_str());
    auto output = commandOutput(result.out, result.truncated);
    auto error = commandOutput(result.err, result.truncated);
    std::string feedback = output;
    if (!error.empty()) {
        if (!feedback.empty() && feedback.back() != '\n') feedback += '\n';
        feedback += error;
    }
    const bool ok = !result.timedOut && result.exitCode == 0;
    if (feedback.empty() || !ok) {
        if (!feedback.empty() && feedback.back() != '\n') feedback += '\n';
        feedback += result.timedOut ? "Terminal command timed out" : "Exit " + std::to_string(result.exitCode);
    }
    Json payload{{"stdout", std::move(output)}, {"stderr", std::move(error)}, {"exit_code", result.exitCode},
                 {"timed_out", result.timedOut}, {"truncated", result.truncated}};
    return grim::toolReply(ok, feedback, ok ? "ERR_NONE" : "ERR_TERMINAL_EXEC",
                           ok ? "routine" : "error", std::move(payload));
}

GrimToolReply dispatch(const char* id, const GrimToolCall* call, const char* dataRoot) {
    if (!id || std::string_view(id) != "exec") return {GRIM_ERROR_INVALID_PARAM};
    try { return execute(call, dataRoot); }
    catch (const std::exception& error) { return failure(error.what()); }
}
}
}

extern "C" PLUGIN_EXPORT GrimResult grim_plugin_init(const GrimPluginAPI* table, GrimPluginHandle instance) {
    const grim::PluginHost api{table, instance};
    if (!api || api->api_version < GRIM_API_VERSION || (api->api_version >> 16) != GRIM_API_VERSION_MAJOR)
        return GRIM_ERROR_API_VERSION_MISMATCH;
    try {
        GRIM::Terminal::productionDirectory = std::filesystem::current_path();
        return GRIM_OK;
    } catch (...) { return GRIM_ERROR_UNKNOWN; }
}

extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_tool(const char* id, const GrimToolCall* call) {
    return GRIM::Terminal::dispatch(id, call, nullptr);
}

extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_sandbox_tool(
    const char* id, const GrimToolCall* call, const char* dataRoot) {
    if (!dataRoot || !*dataRoot) return {GRIM_ERROR_INVALID_PARAM};
    return GRIM::Terminal::dispatch(id, call, dataRoot);
}

extern "C" PLUGIN_EXPORT GrimResourceReply grim_plugin_read_resources(const GrimResourceQuery* query) noexcept {
    if (!grim::isResourceSnapshot(query)) return {GRIM_ERROR_UNSUPPORTED};
    try {
        const auto path = GRIM::Terminal::productionDirectory.u8string();
        return grim::resourceReply(nlohmann::json::array({{
            {"resource_id", "working_directory"}, {"kind", "filesystem.directory"},
            {"name", "Working directory"}, {"runtime_id", uint64_t{1}},
            {"state", {{"format", "grim-filesystem-directory"}, {"version", 1},
                       {"path", std::string(path.begin(), path.end())}, {"scope", "provider"}}}
        }}));
    } catch (...) { return {GRIM_ERROR_UNKNOWN}; }
}

extern "C" PLUGIN_EXPORT const char* grim_plugin_third_party_notices() noexcept {
    return kTerminalThirdPartyNotices;
}

extern "C" PLUGIN_EXPORT void grim_plugin_shutdown() {}
