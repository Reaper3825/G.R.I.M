#pragma once
#include "MMO/Core/ToolExecutionMode.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include <optional>

namespace GRIM::WorldLab {
struct ProviderSandbox {
    std::filesystem::path profile;
    std::vector<std::string> providers;
};

// Single-flight asynchronous worker. All Docker waits and filesystem transport
// happen off the UI thread. No image builds, pulls, or package installation.
class TextWorldClient {
public:
    TextWorldClient();
    explicit TextWorldClient(ProviderSandbox sandbox);
    ~TextWorldClient();
    TextWorldClient(const TextWorldClient&) = delete;
    TextWorldClient& operator=(const TextWorldClient&) = delete;
    bool begin(nlohmann::json request, MMO::ToolExecutionMode mode = MMO::ToolExecutionMode::Production);
    bool busy() const;
    std::optional<nlohmann::json> poll();
    void stop();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
