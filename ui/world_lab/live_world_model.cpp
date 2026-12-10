#include "live_world_model.hpp"
#include "live_world_turn.hpp"

#include <algorithm>
#include <chrono>
#include <cpr/cpr.h>
#include <stdexcept>
#include <utility>
#include <thread>

namespace GRIM::WorldLab {
namespace {
using nlohmann::json;
constexpr auto model = "qwen3.5:9b-q4_K_M";
constexpr std::size_t maxActions = 12;

template<class F>
auto runAsync(F work) {
    std::packaged_task<std::invoke_result_t<F>()> task(std::move(work));
    auto result = task.get_future();
    std::thread(std::move(task)).detach();
    return result;
}

template<class T>
bool ready(const std::future<T>& work) {
    return work.valid() && work.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

std::string ollamaRequestBody(const nlohmann::ordered_json& input) {
    constexpr auto instruction =
        "You operate in GRIM World Lab. Pursue the Goal within its constraints. "
        "Use the current observation, location, and action results to track progress. "
        "Return one JSON object with operation and text. For act, put one world command in text. "
        "The world_commands are suggestions. You may submit a known active tool ID followed by its arguments. "
        "Use inventory to discover tools or examine followed by a tool ID for its contract. "
        "Use finish to submit a brief report grounded in observed results and identify unmet requirements. "
        "Finish when the requested state has been reached or further progress is unavailable.";
    const json body = {
        {"model", model}, {"think", false}, {"stream", false},
        {"format", liveReplySchema(input.at("remaining_actions") != 0)},
        {"options", {{"temperature", 0}, {"num_ctx", 8192}, {"num_predict", 1024}}},
        {"messages", json::array({
            {{"role", "system"}, {"content", instruction}},
            {{"role", "user"}, {"content", input.dump(-1, ' ', false, json::error_handler_t::replace)}}
        })}
    };
    return body.dump();
}

json readOllamaReply(const OllamaTurnTrace& trace) {
    if (!trace.transportError.empty())
        throw std::runtime_error("Ollama at 127.0.0.1:11434: " + trace.transportError);
    const auto response = json::parse(trace.responseBody, nullptr, false);
    if (trace.httpStatus != 200) {
        const auto detail = response.is_object() ? response.value("error", std::string{}) : std::string{};
        throw std::runtime_error("Ollama HTTP " + std::to_string(trace.httpStatus) + ": " + detail);
    }
    if (!response.is_object())
        throw std::runtime_error("Ollama returned an incomplete turn.");
    if (response.value("done_reason", std::string{}) == "length")
        throw std::runtime_error("Ollama reached its output token limit before finishing the turn.");
    return json::parse(response.at("message").at("content").get<std::string>());
}

}

LiveWorldModelRun::TransportResponse LiveWorldModelRun::postOllama(const std::string& body) {
    try {
        auto result = cpr::Post(
            cpr::Url{"http://127.0.0.1:11434/api/chat"}, cpr::Header{{"Content-Type", "application/json"}},
            cpr::Body{body}, cpr::ConnectTimeout{3000}, cpr::Timeout{60000},
            cpr::Proxies{{"http", ""}}, cpr::Redirect{false});
        return {std::move(result.text), result.error ? std::move(result.error.message) : std::string{}, result.status_code};
    } catch (const std::exception& error) {
        return {{}, error.what(), 0};
    }
}

nlohmann::json OllamaTurnTrace::toJson(std::size_t turn) const {
    json record{{"turn", turn}, {"request_body", requestBody}};
    if (awaitingReply) {
        record["awaiting_reply"] = true;
    } else {
        record["http_status"] = httpStatus;
        // Invalid UTF-8 must not make the capture fail or replace response bytes.
        try {
            record["response_body"] = responseBody;
            (void)record.at("response_body").dump();
        } catch (const json::type_error&) {
            record.erase("response_body");
            record["response_body_bytes"] = std::vector<unsigned char>(responseBody.begin(), responseBody.end());
        }
    }
    if (resolvedCommand) record["resolved_command"] = *resolvedCommand;
    if (dispatchedCommand) record["dispatched_command"] = *dispatchedCommand;
    if (actionId) record["action_id"] = *actionId;
    if (observedHistoryIndex) record["observed_history_index"] = *observedHistoryIndex;
    if (worldHistoryIndex) record["world_history_index"] = *worldHistoryIndex;
    if (attemptHistoryIndex) record["attempt_history_index"] = *attemptHistoryIndex;
    if (!transportError.empty()) record["transport_error"] = transportError;
    if (!error.empty()) record["error"] = error;
    if (ignored) record["ignored_after_stop"] = true;
    return record;
}

nlohmann::json LiveWorldModelRun::transportTrace() const {
    auto turns = json::array();
    for (std::size_t i = 0; i < transportTrace_.size(); ++i)
        turns.push_back(transportTrace_[i].toJson(i + 1));
    return turns;
}

bool LiveWorldModelRun::busy() const {
    return running_ || finishing_ || pendingAction_.has_value() || turn_.valid();
}

void LiveWorldModelRun::start(LiveWorldSession& session) {
    if (busy() || session.actionPending())
        throw std::runtime_error("Wait for the previous model or world action to finish.");
    if (session.toolExecutionMode() != MMO::ToolExecutionMode::Sandbox)
        throw std::runtime_error("Select Sandbox mode before running Qwen.");
    if (!session.hasGoal() || session.attemptClosed() || session.actionUncertain())
        throw std::runtime_error("Start a Live Goal before running Qwen.");
    clearTransportTrace();
    turnFeedback_.clear();
    running_ = true;
    status_ = "Qwen is preparing its first turn...";
}

void LiveWorldModelRun::finish(std::string status) {
    running_ = false;
    status_ = std::move(status);
}

void LiveWorldModelRun::stop() {
    if (running_) {
        finishing_ = true;
        finish("Qwen run stopped.");
    }
}

void LiveWorldModelRun::finishAttempt(LiveWorldSession& session, std::optional<std::string> answer) {
    const auto index = session.finishAttempt(answer, status_);
    if (!transportTrace_.empty()) {
        transportTrace_.back().attemptHistoryIndex = index;
        ++traceRevision_;
    }
    finishing_ = false;
    if (answer) {
        const auto& verdict = session.history()[index].state.at("attempt_verdict");
        finish("Qwen Goal attempt " + verdict.get<std::string>() + ".");
    }
}

void LiveWorldModelRun::requestTurn(const LiveWorldSession& session) {
    const auto used = transportTrace_.size();
    auto input = buildLiveModelInput(session, used < maxActions ? maxActions - used : 0);
    if (!turnFeedback_.empty()) input["turn_feedback"] = std::exchange(turnFeedback_, {});
    auto body = ollamaRequestBody(input);
    auto& trace = transportTrace_.emplace_back();
    trace.requestBody = body;
    trace.awaitingReply = true;
    trace.observedHistoryIndex = session.history().size() - 1;
    ++traceRevision_;
    try {
        turn_ = runAsync([transport = transport_, body = std::move(body)] { return transport(body); });
    } catch (const std::exception& error) {
        trace.awaitingReply = false;
        trace.transportError = error.what();
        throw;
    }
    status_ = "Qwen is choosing the next step...";
}

void LiveWorldModelRun::receiveReply(bool ignored) {
    auto& trace = transportTrace_.back();
    trace.awaitingReply = false;
    ++traceRevision_;
    auto response = turn_.get();
    trace.httpStatus = response.status;
    trace.responseBody = std::move(response.body);
    trace.transportError = std::move(response.error);
    trace.ignored = ignored;
}

void LiveWorldModelRun::tick(LiveWorldSession& session) {
    if (!busy()) return;
    try {
        if (pendingAction_) {
            const auto index = session.actionHistoryIndex(*pendingAction_);
            if (!index) return;
            auto& trace = transportTrace_.back();
            trace.worldHistoryIndex = index;
            const auto& receipt = session.history()[*index];
            if (receipt.state.value("action_status", "") != "rejected")
                trace.dispatchedCommand = receipt.action;
            pendingAction_.reset();
            ++traceRevision_;
            if (session.actionUncertain()) {
                finishing_ = true;
                finish("Qwen stopped because the last action's outcome is unknown.");
            }
        }
        if (!running_) {
            if (ready(turn_)) receiveReply(true);
            if (finishing_) finishAttempt(session, std::nullopt);
            return;
        }
        if (!turn_.valid()) return requestTurn(session);
        if (!ready(turn_)) return;

        receiveReply(false);
        auto& trace = transportTrace_.back();
        const auto reply = readOllamaReply(trace);
        if (!reply.is_object() || reply.size() != 2 || !reply.contains("operation") ||
            !reply.at("operation").is_string() || !reply.contains("text") || !reply.at("text").is_string())
            throw std::runtime_error("Qwen must return one operation with text.");
        const auto& operation = reply.at("operation").get_ref<const std::string&>();
        const auto& content = reply.at("text").get_ref<const std::string&>();
        if (operation == "finish" && content.find_first_not_of(" \t\r\n") != std::string::npos) {
            finishAttempt(session, content);
            return;
        }
        if (transportTrace_.size() > maxActions)
            throw std::runtime_error("Qwen did not submit an answer at the action limit.");
        if (operation != "act") {
            turnFeedback_ = trace.error = "Use act with one command or finish with a nonempty answer.";
            ++traceRevision_;
            return;
        }

        trace.resolvedCommand = content;
        pendingAction_ = session.submitCommand(content);
        trace.actionId = pendingAction_;
        status_ = "Waiting for the world action...";
        ++traceRevision_;
    } catch (const std::exception& error) {
        if (!transportTrace_.empty()) {
            transportTrace_.back().error = error.what();
            ++traceRevision_;
        }
        finish(std::string("Qwen stopped: ") + error.what());
        if (!session.attemptClosed() && !session.actionPending()) {
            try {
                finishAttempt(session, std::nullopt);
            } catch (const std::exception& outcomeError) {
                status_ += " Could not record the attempt: " + std::string(outcomeError.what());
            }
        }
        finishing_ = false;
    }
}
}
