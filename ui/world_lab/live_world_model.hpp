#pragma once
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace GRIM::Environment {
class EnvironmentSession;
}

namespace GRIM::WorldLab {
class LiveWorldSession;

struct LiveWorldActionMenu {
    static LiveWorldActionMenu fromObservation(const nlohmann::json& observation);

    std::vector<std::string> commands;
    std::vector<std::string> templates;
};

struct OllamaTurnTrace {
    std::string requestBody, responseBody, transportError, error;
    std::optional<std::string> resolvedCommand, dispatchedCommand;
    long httpStatus = 0;
    bool ignored = false;

    nlohmann::json toJson(std::size_t turn) const;
};

// Drives an EnvironmentSession and reflects its observations in the Live panel.
class LiveWorldModelRun {
public:
    bool running() const { return running_; }
    bool busy() const;
    const std::string& status() const { return status_; }
    void clearStatus() { status_.clear(); }
    void clearTransportTrace() { transportTrace_.clear(); }
    nlohmann::json transportTrace() const;
    const std::optional<LiveWorldActionMenu>& turnMenu() const { return turnMenu_; }
    void start(LiveWorldSession& session);
    void stop();
    void tick(LiveWorldSession& session);

private:
    void requestTurn();
    void finishAttempt(LiveWorldSession& session, std::optional<std::string> answer);
    void releaseEnvironment();
    void finish(std::string status);

    std::future<std::shared_ptr<Environment::EnvironmentSession>> startup_;
    std::shared_ptr<Environment::EnvironmentSession> environment_;
    std::future<OllamaTurnTrace> turn_;
    std::future<nlohmann::json> action_;
    std::vector<OllamaTurnTrace> transportTrace_;
    std::optional<LiveWorldActionMenu> turnMenu_;
    std::string status_, prompt_, pendingCommand_;
    bool running_ = false;
};
}

