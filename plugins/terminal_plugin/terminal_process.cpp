#include "terminal_process.hpp"
#include <Windows.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <thread>

namespace GRIM::Terminal {
namespace {
using namespace std::chrono_literals;

class Handle {
public:
    Handle() = default;
    explicit Handle(HANDLE value) : value_(value) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { reset(); }
    HANDLE get() const { return value_; }
    HANDLE* put() { reset(); return &value_; }
    void reset(HANDLE value = nullptr) noexcept {
        if (value_ && value_ != INVALID_HANDLE_VALUE) CloseHandle(value_);
        value_ = value;
    }
private:
    HANDLE value_ = nullptr;
};

std::wstring quote(const std::wstring& value) {
    std::wstring result = L"\"";
    size_t slashes = 0;
    for (auto c : value) {
        if (c == L'\\') {
            ++slashes;
            continue;
        }
        result.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        slashes = 0;
        result += c;
    }
    result.append(slashes * 2, L'\\');
    return result + L'"';
}

void require(BOOL ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string(message) + " (Windows error " + std::to_string(GetLastError()) + ")");
}

std::string drain(HANDLE handle) {
    constexpr size_t limit = 64 * 1024;
    std::string result;
    std::array<char, 4096> buffer;
    DWORD available = 0, read = 0;
    while (result.size() < limit &&
           PeekNamedPipe(handle, nullptr, 0, nullptr, &available, nullptr) && available) {
        const auto count = static_cast<DWORD>(std::min({size_t(available), buffer.size(), limit - result.size()}));
        if (!ReadFile(handle, buffer.data(), count, &read, nullptr) || !read) break;
        result.append(buffer.data(), read);
    }
    return result;
}

class Attributes {
public:
    Attributes() {
        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
        buffer_.resize(bytes);
        value_ = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buffer_.data());
        require(InitializeProcThreadAttributeList(value_, 1, 0, &bytes), "Cannot initialize terminal process attributes");
    }
    ~Attributes() { DeleteProcThreadAttributeList(value_); }
    LPPROC_THREAD_ATTRIBUTE_LIST get() const { return value_; }
private:
    std::vector<std::byte> buffer_;
    LPPROC_THREAD_ATTRIBUTE_LIST value_;
};

class Process {
public:
    Process(const std::vector<std::wstring>& arguments, const wchar_t* directory) {
        Handle childOutput, childError;
        SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
        require(CreatePipe(output_.put(), childOutput.put(), &inherit, 0), "Cannot create terminal output pipe");
        require(CreatePipe(error_.put(), childError.put(), &inherit, 0), "Cannot create terminal error pipe");
        require(SetHandleInformation(output_.get(), HANDLE_FLAG_INHERIT, 0), "Cannot protect output pipe");
        require(SetHandleInformation(error_.get(), HANDLE_FLAG_INHERIT, 0), "Cannot protect error pipe");
        Handle childInput(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                      &inherit, OPEN_EXISTING, 0, nullptr));
        require(childInput.get() != INVALID_HANDLE_VALUE, "Cannot open NUL for terminal input");
        HANDLE inherited[]{childInput.get(), childOutput.get(), childError.get()};
        Attributes attributes;
        require(UpdateProcThreadAttribute(attributes.get(), 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                          inherited, sizeof(inherited), nullptr, nullptr), "Cannot configure terminal pipes");
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = inherited[0];
        startup.StartupInfo.hStdOutput = inherited[1];
        startup.StartupInfo.hStdError = inherited[2];
        startup.lpAttributeList = attributes.get();

        job_.reset(CreateJobObjectW(nullptr, nullptr));
        require(job_.get() != nullptr, "Cannot create terminal process job");
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        require(SetInformationJobObject(job_.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)),
                "Cannot configure terminal process lifetime");

        std::wstring line;
        for (const auto& argument : arguments) {
            if (!line.empty()) line += L' ';
            line += quote(argument);
        }
        PROCESS_INFORMATION child{};
        require(CreateProcessW(arguments.at(0).c_str(), line.data(), nullptr, nullptr, TRUE,
                               EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_NO_WINDOW,
                               nullptr, directory, &startup.StartupInfo, &child), "Cannot launch terminal process");
        process_.reset(child.hProcess);
        Handle thread(child.hThread);
        if (!AssignProcessToJobObject(job_.get(), process_.get())) {
            TerminateProcess(process_.get(), 1);
            throw std::runtime_error("Cannot place terminal process in its lifetime job");
        }
        if (ResumeThread(thread.get()) == DWORD(-1)) throw std::runtime_error("Cannot start terminal process");
    }

    std::optional<int> exitCode() const {
        if (WaitForSingleObject(process_.get(), 0) != WAIT_OBJECT_0) return std::nullopt;
        DWORD code = 0;
        require(GetExitCodeProcess(process_.get(), &code), "Cannot read terminal exit code");
        return static_cast<int>(code);
    }
    std::string readOutput() const { return drain(output_.get()); }
    std::string readError() const { return drain(error_.get()); }

private:
    Handle job_, process_, output_, error_;
};
}

ProcessResult run(const std::vector<std::wstring>& arguments, std::chrono::milliseconds timeout,
                  const wchar_t* directory) {
    Process process(arguments, directory);
    ProcessResult result;
    constexpr size_t streamLimit = 32 * 1024;
    const auto append = [&](std::string& target, const std::string& bytes) {
        const auto count = std::min(streamLimit - target.size(), bytes.size());
        target.append(bytes, 0, count);
        result.truncated |= count != bytes.size();
    };
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
        append(result.out, process.readOutput());
        append(result.err, process.readError());
        if (const auto exit = process.exitCode()) {
            result.exitCode = *exit;
            append(result.out, process.readOutput());
            append(result.err, process.readError());
            return result;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            result.timedOut = true;
            return result;
        }
        std::this_thread::sleep_for(10ms);
    }
}

std::wstring utf16(std::string_view text) {
    if (text.empty()) return {};
    const auto length = static_cast<int>(text.size());
    const int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), length, nullptr, 0);
    if (!count) throw std::invalid_argument("Terminal input must be valid UTF-8");
    std::wstring result(count, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), length, result.data(), count);
    return result;
}

std::wstring dockerExecutable() {
    wchar_t path[32768]{};
    const DWORD length = GetEnvironmentVariableW(L"ProgramFiles", path, static_cast<DWORD>(std::size(path)));
    const auto installed = std::filesystem::path(length && length < std::size(path) ? path : L"C:\\Program Files") /
                           L"Docker/Docker/resources/bin/docker.exe";
    if (std::filesystem::is_regular_file(installed)) return installed.wstring();
    const auto found = SearchPathW(nullptr, L"docker.exe", nullptr, static_cast<DWORD>(std::size(path)), path, nullptr);
    if (found && found < std::size(path)) return path;
    throw std::runtime_error("Docker Desktop is required for the Sandbox terminal");
}

std::wstring localShellExecutable() {
    wchar_t path[32768]{};
    const DWORD length = GetEnvironmentVariableW(L"ProgramFiles", path, static_cast<DWORD>(std::size(path)));
    const auto installed = std::filesystem::path(length && length < std::size(path) ? path : L"C:\\Program Files") /
                           L"Git/bin/sh.exe";
    if (std::filesystem::is_regular_file(installed)) return installed.wstring();

    wchar_t search[32768]{};
    const DWORD searchLength = GetEnvironmentVariableW(L"PATH", search, static_cast<DWORD>(std::size(search)));
    if (searchLength && searchLength < std::size(search)) {
        const auto git = SearchPathW(search, L"git.exe", nullptr, static_cast<DWORD>(std::size(path)), path, nullptr);
        if (git && git < std::size(path)) {
            const auto shell = std::filesystem::path(path).parent_path().parent_path() / L"bin/sh.exe";
            if (std::filesystem::is_regular_file(shell)) return shell.wstring();
        }
        const auto shell = SearchPathW(search, L"sh.exe", nullptr, static_cast<DWORD>(std::size(path)), path, nullptr);
        if (shell && shell < std::size(path)) return path;
    }
    throw std::runtime_error("A local POSIX shell is required. Use Git for Windows or make sh.exe available on PATH.");
}
}
