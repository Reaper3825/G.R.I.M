#include "ollama_server_manager.hpp"
#include "logger.hpp"

#include <cpr/cpr.h>
#include <nlohmann/json.hpp>
#include <chrono>
#include <string>
#include <thread>

#ifdef _WIN32
#include "core/grim_platform.h"
#include <algorithm>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>
#endif

namespace GRIM {
namespace {

bool serverReady() {
    try {
        // Listing installed models checks the API without loading any of them.
        const auto response = cpr::Get(
            cpr::Url{std::string(localOllamaUrl) + "/api/tags"},
            cpr::Timeout{500}, cpr::Proxies{{"http", ""}}, cpr::Redirect{false});
        if (response.status_code != 200) return false;
        const auto body = nlohmann::json::parse(response.text, nullptr, false);
        return body.is_object() && body.contains("models") && body.at("models").is_array();
    } catch (...) {
        return false;
    }
}

#ifdef _WIN32
using namespace std::chrono_literals;
namespace fs = std::filesystem;

struct CloseWindowsHandle {
    void operator()(HANDLE handle) const { CloseHandle(handle); }
};
using OwnedHandle = std::unique_ptr<void, CloseWindowsHandle>;

std::wstring environmentValue(const wchar_t* name) {
    const DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
    if (size == 0) return {};
    std::wstring value(size, L'\0');
    const DWORD length = GetEnvironmentVariableW(name, value.data(), size);
    if (length >= size) return {};
    value.resize(length);
    return value;
}

fs::path findExecutable() {
    const auto configured = environmentValue(L"GRIM_OLLAMA_EXECUTABLE");
    if (!configured.empty()) {
        const fs::path path(configured);
        if (!path.is_absolute() || !fs::is_regular_file(path)) {
            throw std::runtime_error("GRIM_OLLAMA_EXECUTABLE must point to an existing absolute ollama.exe path.");
        }
        return path;
    }

    const auto path = environmentValue(L"PATH");
    if (!path.empty()) {
        std::wstring found(32768, L'\0');
        const DWORD length = SearchPathW(path.c_str(), L"ollama.exe", nullptr,
                                         static_cast<DWORD>(found.size()), found.data(), nullptr);
        if (length > 0 && length < found.size()) {
            found.resize(length);
            return fs::path(found);
        }
    }

    const auto localAppData = environmentValue(L"LOCALAPPDATA");
    if (!localAppData.empty()) {
        const auto installed = fs::path(localAppData) / "Programs" / "Ollama" / "ollama.exe";
        if (fs::is_regular_file(installed)) return installed;
    }
    return {};
}

std::wstring serverEnvironment() {
    // Pin the managed server to the same endpoint as the World Lab client.
    // Inherit all other settings, including the user's model storage location.
    std::unique_ptr<wchar_t, decltype(&FreeEnvironmentStringsW)> inherited(
        GetEnvironmentStringsW(), FreeEnvironmentStringsW);
    if (!inherited) throw std::runtime_error("Could not read the environment for Ollama.");

    constexpr std::wstring_view hostVariable = L"OLLAMA_HOST=";
    std::vector<std::wstring> entries;
    for (const wchar_t* entry = inherited.get(); *entry;) {
        std::wstring value(entry);
        entry += value.size() + 1;
        if (_wcsnicmp(value.c_str(), hostVariable.data(), hostVariable.size()) != 0) {
            entries.push_back(std::move(value));
        }
    }
    const std::string_view host = std::string_view(localOllamaUrl).substr(7);
    entries.push_back(std::wstring(hostVariable) + std::wstring(host.begin(), host.end()));
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
    });

    std::wstring block;
    for (const auto& entry : entries) {
        block.append(entry);
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    return block;
}

class OllamaServerManager {
public:
    ~OllamaServerManager() { shutdown(); }

    bool start() {
        if (serverReady()) {
            LOG_DEBUG("OllamaServer", "Ollama API is already available at " + std::string(localOllamaUrl));
            return true;
        }
        shutdown();

        guard_.reset(CreateMutexW(nullptr, FALSE, L"Local\\GRIM.Ollama.11434"));
        const DWORD guardStatus = GetLastError();
        if (!guard_) {
            LOG_ERROR("OllamaServer", "Could not create the launch guard: " + std::to_string(guardStatus));
            return false;
        }
        if (guardStatus == ERROR_ALREADY_EXISTS) {
            guard_.reset();
            if (waitForServer()) {
                LOG_DEBUG("OllamaServer", "Reusing Ollama started by another GRIM host.");
                return true;
            }
            LOG_ERROR("OllamaServer", "Another GRIM host is starting Ollama, but its API did not become ready.");
            return false;
        }
        if (serverReady()) {
            guard_.reset();
            LOG_DEBUG("OllamaServer", "Reusing an existing Ollama API.");
            return true;
        }

        const auto executable = findExecutable();
        if (executable.empty()) {
            LOG_ERROR("OllamaServer", "ollama.exe was not found. Install Ollama or set GRIM_OLLAMA_EXECUTABLE.");
            shutdown();
            return false;
        }
        if (launch(executable) && waitForServer()) {
            LOG_DEBUG("OllamaServer", "Managed Ollama API ready at " + std::string(localOllamaUrl));
            return true;
        }

        LOG_ERROR("OllamaServer", "Managed Ollama did not become ready at " + std::string(localOllamaUrl));
        shutdown();
        return false;
    }

    void shutdown() {
        // Closing the job terminates only the server tree GRIM created.
        job_.reset();
        if (process_) {
            const DWORD result = WaitForSingleObject(process_.get(), 2000);
            if (result != WAIT_OBJECT_0) {
                LOG_ERROR("OllamaServer", "Could not confirm managed Ollama process exit.");
            }
            process_.reset();
        }
        guard_.reset();
    }

private:
    bool launch(const fs::path& executable) {
        job_.reset(CreateJobObjectW(nullptr, nullptr));
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!job_ || !SetInformationJobObject(job_.get(), JobObjectExtendedLimitInformation,
                                               &limits, sizeof(limits))) {
            LOG_ERROR("OllamaServer", "Could not create the server process job: " + std::to_string(GetLastError()));
            return false;
        }

        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        SIZE_T attributeBytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attributeBytes);
        std::vector<unsigned char> attributes(attributeBytes);
        startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
        if (!attributeBytes || !InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &attributeBytes)) {
            LOG_ERROR("OllamaServer", "Could not prepare the server process attributes.");
            return false;
        }
        const std::unique_ptr<std::remove_pointer_t<LPPROC_THREAD_ATTRIBUTE_LIST>,
                              decltype(&DeleteProcThreadAttributeList)> attributeList(
            startup.lpAttributeList, DeleteProcThreadAttributeList);
        HANDLE job = job_.get();
        if (!UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST,
                                       &job, sizeof(job), nullptr, nullptr)) {
            LOG_ERROR("OllamaServer", "Could not assign server process ownership: " + std::to_string(GetLastError()));
            return false;
        }

        std::wstring command = L"\"" + executable.wstring() + L"\" serve";
        auto environment = serverEnvironment();
        PROCESS_INFORMATION child{};
        LOG_DEBUG("OllamaServer", "Starting ollama serve.");
        if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, FALSE,
                            CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                            environment.data(), nullptr, &startup.StartupInfo, &child)) {
            LOG_ERROR("OllamaServer", "Could not launch Ollama: " + std::to_string(GetLastError()));
            return false;
        }
        CloseHandle(child.hThread);
        process_.reset(child.hProcess);
        LOG_DEBUG("OllamaServer", "Ollama process started (PID: " + std::to_string(child.dwProcessId) + ")");
        return true;
    }

    bool waitForServer() const {
        const auto deadline = std::chrono::steady_clock::now() + 15s;
        do {
            if (process_ && WaitForSingleObject(process_.get(), 0) != WAIT_TIMEOUT) {
                DWORD exitCode = 0;
                if (GetExitCodeProcess(process_.get(), &exitCode)) {
                    LOG_ERROR("OllamaServer", "Ollama exited during startup: " + std::to_string(exitCode));
                }
                return false;
            }
            if (serverReady()) return true;
            std::this_thread::sleep_for(200ms);
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    OwnedHandle guard_, job_, process_;
};

OllamaServerManager server;
#endif

} // namespace

bool startOllamaServer() {
#ifdef _WIN32
    try {
        return server.start();
    } catch (const std::exception& error) {
        LOG_ERROR("OllamaServer", error.what());
        server.shutdown();
        return false;
    }
#else
    if (serverReady()) return true;
    LOG_ERROR("OllamaServer", "Managed Ollama startup is supported on Windows; no local Ollama API was found.");
    return false;
#endif
}

void stopOllamaServer() {
#ifdef _WIN32
    server.shutdown();
#endif
}

} // namespace GRIM
