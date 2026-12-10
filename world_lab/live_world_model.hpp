#pragma once
#include <future>
#include <functional>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <utility>
#include <nlohmann/json.hpp>

namespace GRIM::WorldLab {
class LiveWorldSession;

struct OllamaTurnTrace {
    std::string requestBody, responseBody, transportError, error;
    std::optional<std::string> resolvedCommand, dispatchedCommand;
    std::optional<std::size_t> observedHistoryIndex, worldHistoryIndex, attemptHistoryIndex;
    std::optional<uint64_t> actionId;
    long httpStatus = 0;
    bool ignored = false;
    bool awaitingReply = false;

    nlohmann::json toJson(std::size_t turn) const;
};

// Translates model replies into actions on the active host-owned Live session.
class LiveWorldModelRun {
public:
    struct TransportResponse {
        std::string body, error;
        long status = 0;
    };
    using Transport = std::function<TransportResponse(const std::string&)>;
    explicit LiveWorldModelRun(Transport transport = postOllama) : transport_(std::move(transport)) {}
    bool running() const { return running_; }
    bool busy() const;
    const std::string& status() const { return status_; }
    void clearStatus() { status_.clear(); }
    void clearTransportTrace() { transportTrace_.clear(); ++traceRevision_; }
    nlohmann::json transportTrace() const;
    const std::vector<OllamaTurnTrace>& turns() const { return transportTrace_; }
    std::size_t traceRevision() const { return traceRevision_; }
    void start(LiveWorldSession& session);
    void stop();
    void tick(LiveWorldSession& session);

private:
    static TransportResponse postOllama(const std::string& body);
    void requestTurn(const LiveWorldSession& session);
    void receiveReply(bool ignored);
    void finishAttempt(LiveWorldSession& session, std::optional<std::string> answer);
    void finish(std::string status);

    Transport transport_;
    std::future<TransportResponse> turn_;
    std::optional<uint64_t> pendingAction_;
    std::vector<OllamaTurnTrace> transportTrace_;
    std::size_t traceRevision_ = 0;
    std::string status_;
    std::string turnFeedback_;
    bool running_ = false, finishing_ = false;
};
}

