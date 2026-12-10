#pragma once
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string_view>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace GRIM::WorldLab {
inline std::filesystem::path configuredSandboxProfile() {
#ifdef _WIN32
    wchar_t* path = nullptr;
    _wdupenv_s(&path, nullptr, L"GRIM_SANDBOX_PROFILE");
    const std::unique_ptr<wchar_t, decltype(&std::free)> configured(path, std::free);
    if (configured && *configured.get()) return std::filesystem::path(configured.get());
    return std::filesystem::path(L"D:/GRIM-Sandbox-PCs/win_computer_000007");
#else
    if (const auto path = std::getenv("GRIM_SANDBOX_PROFILE"); path && *path) return std::filesystem::path(path);
    throw std::runtime_error("Set GRIM_SANDBOX_PROFILE to an extracted PC profile directory");
#endif
}

inline void copySandboxProfile(const std::filesystem::path& destination,
                               const std::filesystem::path& selectedProfile = {}) {
    namespace fs = std::filesystem;
    const auto source = fs::canonical(selectedProfile.empty() ? configuredSandboxProfile() : selectedProfile);
    for (auto parent = fs::canonical(destination.parent_path()); ; parent = parent.parent_path()) {
        if (fs::equivalent(parent, source))
            throw std::runtime_error("Sandbox session directory must be outside the source profile");
        if (parent == parent.root_path()) break;
    }
    if (!fs::is_directory(source / "drives") || !fs::is_regular_file(source / "file_list.json"))
        throw std::runtime_error("Sandbox profile needs drives/ and file_list.json");
    if (!fs::create_directory(destination))
        throw std::runtime_error("Sandbox profile destination already exists");
    for (const auto& entry : fs::recursive_directory_iterator(source)) {
#ifdef _WIN32
        const auto attributes = GetFileAttributesW(entry.path().c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_REPARSE_POINT))
            throw std::runtime_error("Sandbox profiles must contain regular directories and files");
#endif
        const auto target = destination / entry.path().lexically_relative(source);
        const auto status = entry.symlink_status();
        if (fs::is_directory(status)) fs::create_directory(target);
        else if (fs::is_regular_file(status)) fs::copy_file(entry.path(), target);
        else throw std::runtime_error("Sandbox profiles must contain regular directories and files");
    }
}

// Live actions hold a shared lease so a pending command keeps its selected data
// even if the user changes modes. The first action stages the copy off the UI thread.
class LiveSandboxProfile {
public:
    explicit LiveSandboxProfile(std::filesystem::path source = {}) : source_(std::move(source)) {}
    LiveSandboxProfile(const LiveSandboxProfile&) = delete;
    LiveSandboxProfile& operator=(const LiveSandboxProfile&) = delete;
    ~LiveSandboxProfile() { removeCopy(); }

    std::string drivesRoot() {
        if (directory_.empty()) {
            namespace fs = std::filesystem;
            static std::atomic_uint64_t sequence{0};
            const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto directory = fs::canonical(fs::temp_directory_path()) /
                ("grim-live-sandbox-" + std::to_string(nonce) + "-" + std::to_string(++sequence));
            if (!fs::create_directory(directory))
                throw std::runtime_error("Cannot create Live Sandbox session directory");
            directory_ = directory;
            try {
                copySandboxProfile(directory_ / "profile", source_);
            } catch (...) {
                removeCopy();
                throw;
            }
        }
        const auto path = (directory_ / "profile" / "drives").u8string();
        return {path.begin(), path.end()};
    }

    bool matchesFile(const std::string& document, std::string_view expected) const {
        namespace fs = std::filesystem;
        if (directory_.empty() || document.size() < 3 || document[1] != '/' ||
            document.find_first_of("\\:") != std::string::npos)
            return false;
        const auto root = directory_ / "profile" / "drives";
        auto file = root;
        std::error_code error;
        const auto relative = fs::path(std::u8string(document.begin(), document.end()));
        if (relative.has_root_path()) return false;
        for (const auto& part : relative) {
            if (part.empty() || part == "." || part == "..") return false;
            file /= part;
#ifdef _WIN32
            const auto attributes = GetFileAttributesW(file.c_str());
            if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_REPARSE_POINT))
                return false;
#else
            if (fs::is_symlink(fs::symlink_status(file, error)) || error) return false;
#endif
        }
        if (!fs::is_regular_file(file, error) || fs::file_size(file, error) != expected.size() || error)
            return false;
        std::ifstream input(file, std::ios::binary);
        std::string contents(expected.size(), '\0');
        input.read(contents.data(), contents.size());
        return input.good() && contents == expected && input.peek() == std::char_traits<char>::eof();
    }

private:
    void removeCopy() noexcept {
        if (directory_.empty()) return;
        std::error_code error;
        std::filesystem::remove_all(directory_, error);
        directory_.clear();
    }
    std::filesystem::path source_, directory_;
};
}
