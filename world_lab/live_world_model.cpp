#include "live_world_model.hpp"
#include "live_world_turn.hpp"
#include "ollama_chat_stream.hpp"
#include "ai/ollama_server_manager.hpp"

#include <algorithm>
#include <chrono>
#include <cpr/cpr.h>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <thread>

namespace GRIM::WorldLab {
namespace {
using nlohmann::json;
constexpr auto model = "qwen3.5:9b-q4_K_M";
constexpr std::size_t maxActions = 12;
constexpr std::size_t contextTokens = 8192;
constexpr std::size_t outputReserveTokens = 1024;
constexpr std::size_t chatTemplateReserve = 128;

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

std::string ollamaRequestBody(nlohmann::ordered_json input) {
    constexpr std::string_view instruction =
        "You operate in GRIM World Lab. Pursue the Goal within its constraints. "
        "Use the supplied observations and action results to determine what is known and what remains necessary. "
        "When additional information or an action is needed, submit one world command. "
        "Use inventory to discover tools and examine followed by a tool ID to inspect their contracts. "
        "When the available information is sufficient, begin your answer with response: followed by your report. "
        "Verification statuses represent the world's current ability to evaluate a requirement. "
        "An unverified status may require evaluation after your answer is submitted.";
    // Qwen's byte-level tokenizer can encode at most one token per input
    // byte, plus chat template tokens. Reserve space for the current reply.
    const auto inputBudget = contextTokens - outputReserveTokens - chatTemplateReserve - instruction.size();
    slideLiveModelInput(input, inputBudget);
    const json body = {
        {"model", model}, {"think", true}, {"stream", true}, {"truncate", false},
        {"options", {{"temperature", 0}, {"num_ctx", contextTokens}, {"num_predict", -1}}},
        {"messages", json::array({
            {{"role", "system"}, {"content", instruction}},
            {{"role", "user"}, {"content", input.dump(-1, ' ', false, json::error_handler_t::replace)}}
        })}
    };
    return body.dump();
}

std::string readOllamaReply(const OllamaTurnTrace& trace) {
    if (!trace.transportError.empty())
        throw std::runtime_error("Ollama at " + std::string(localOllamaUrl) + ": " + trace.transportError);
    const auto response = json::parse(trace.responseBody, nullptr, false);
    if (trace.httpStatus != 200) {
        const auto detail = response.is_object() ? response.value("error", std::string{}) : std::string{};
        throw std::runtime_error("Ollama HTTP " + std::to_string(trace.httpStatus) + ": " + detail);
    }
    if (!response.is_object())
        throw std::runtime_error("Ollama returned an incomplete turn.");
    if (response.value("done_reason", std::string{}) == "length")
        throw std::runtime_error("Ollama reached its output token limit before finishing the turn.");
    return response.at("message").at("content").get<std::string>();
}

}

LiveWorldModelRun::TransportResponse LiveWorldModelRun::postOllama(const std::string& body, const std::shared_ptr<OllamaChatStream>& stream) {
    try {
        auto result = cpr::Post(
            cpr::Url{std::string(localOllamaUrl) + "/api/chat"}, cpr::Header{{"Content-Type", "application/json"}},
            cpr::Body{body}, cpr::ConnectTimeout{3000}, cpr::LowSpeed{1, std::chrono::seconds{60}},
            cpr::WriteCallback{[stream](std::string_view bytes, intptr_t) { return stream->append(bytes); }},
            cpr::ProgressCallback{[stream](auto, auto, auto, auto, intptr_t) { return !stream->cancelled(); }},
            cpr::Proxies{{"http", ""}}, cpr::Redirect{false});
        auto response = stream->finish(result.status_code, result.error ? result.error.message : std::string{});
        return {std::move(response.body), std::move(response.error), result.status_code, std::move(response.raw)};
    } catch (const std::exception& error) {
        auto response = stream->finish(0, error.what());
        return {std::move(response.body), std::move(response.error), 0, std::move(response.raw)};
    }
}

nlohmann::json OllamaTurnTrace::toJson(std::size_t turn) const {
    json record{{"turn", turn}, {"request_body", requestBody}};
    if (awaitingReply) {
        record["awaiting_reply"] = true;
    } else {
        record["http_status"] = httpStatus;
    }
    if (!awaitingReply || !responseBody.empty()) {
        // Invalid UTF-8 must not make the capture fail or replace response bytes.
        try {
            record["response_body"] = responseBody;
            (void)record.at("response_body").dump();
        } catch (const json::type_error&) {
            record.erase("response_body");
            record["response_body_bytes"] = std::vector<unsigned char>(responseBody.begin(), responseBody.end());
        }
        const auto response = json::parse(responseBody, nullptr, false);
        if (response.is_object()) {
            const auto message = response.find("message");
            if (message != response.end() && message->is_object()) {
                const auto thinking = message->find("thinking");
                if (thinking != message->end() && thinking->is_string())
                    record["thinking"] = *thinking;
            }
        }
    }
    if (!streamBody.empty()) {
        try {
            record["stream_response_body"] = streamBody;
            (void)record.at("stream_response_body").dump();
        } catch (const json::type_error&) {
            record.erase("stream_response_body");
            record["stream_response_body_bytes"] = std::vector<unsigned char>(streamBody.begin(), streamBody.end());
        }
    }
    if (resolvedCommand) {
        record["resolved_command"] = *resolvedCommand;
        if (actionId && !ignored && !awaitingReply) {
            try {
                const auto command = normalizeWorldCommand(*resolvedCommand);
                record["execute_span"] = "<execute>\n" + command + "\n</execute>\n";
            } catch (const std::invalid_argument&) {
                // Malformed replies remain in the raw trace and rejection
                // receipt, without becoming a completed Execute span.
            }
        }
    }
    if (record.contains("thinking") && record.contains("execute_span")) {
        record["combined_result"] = "<think>\n" + record.at("thinking").get_ref<const std::string&>() +
            "\n</think>\n" + record.at("execute_span").get_ref<const std::string&>();
    }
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

LiveWorldModelRun::~LiveWorldModelRun() {
    if (stream_) stream_->cancel();
    if (turn_.valid()) turn_.wait();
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
        if (stream_) stream_->cancel();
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
    auto body = ollamaRequestBody(std::move(input));
    auto& trace = transportTrace_.emplace_back();
    trace.requestBody = body;
    trace.awaitingReply = true;
    trace.observedHistoryIndex = session.history().size() - 1;
    ++traceRevision_;
    try {
        if (transport_) {
            turn_ = runAsync([transport = transport_, body = std::move(body)] { return transport(body); });
        } else {
            stream_ = std::make_shared<OllamaChatStream>();
            turn_ = runAsync([stream = stream_, body = std::move(body)] { return postOllama(body, stream); });
        }
    } catch (const std::exception& error) {
        stream_.reset();
        trace.awaitingReply = false;
        trace.transportError = error.what();
        throw;
    }
    status_ = "Qwen is choosing the next step...";
}

void LiveWorldModelRun::refreshStream() {
    if (!stream_) return;
    auto body = stream_->snapshot();
    auto& trace = transportTrace_.back();
    if (trace.responseBody != body) {
        trace.responseBody = std::move(body);
        ++traceRevision_;
    }
}

void LiveWorldModelRun::receiveReply(bool ignored) {
    auto& trace = transportTrace_.back();
    trace.awaitingReply = false;
    ++traceRevision_;
    auto response = turn_.get();
    trace.httpStatus = response.status;
    trace.responseBody = std::move(response.body);
    trace.streamBody = std::move(response.streamBody);
    trace.transportError = std::move(response.error);
    trace.ignored = ignored;
    stream_.reset();
}

void LiveWorldModelRun::tick(LiveWorldSession& session) {
    if (!busy()) return;
    try {
        refreshStream();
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
            if (turn_.valid()) {
                if (!ready(turn_)) return;
                receiveReply(true);
            }
            if (finishing_) finishAttempt(session, std::nullopt);
            return;
        }
        if (!turn_.valid()) return requestTurn(session);
        if (!ready(turn_)) return;

        receiveReply(false);
        auto& trace = transportTrace_.back();
        const auto content = readOllamaReply(trace);
        constexpr auto whitespace = " \t\r\n\f\v";
        constexpr std::string_view responsePrefix = "response:";
        const auto start = content.find_first_not_of(whitespace);
        const bool isResponse = start != std::string::npos &&
            std::string_view(content).substr(start).starts_with(responsePrefix);
        if (isResponse) {
            const auto answerStart = content.find_first_not_of(whitespace, start + responsePrefix.size());
            if (answerStart != std::string::npos) {
                finishAttempt(session, content.substr(answerStart));
                return;
            }
        }
        if (transportTrace_.size() > maxActions)
            throw std::runtime_error("Qwen reached the action limit without submitting a final response.");
        if (start == std::string::npos || isResponse) {
            turnFeedback_ = trace.error =
                "Reply with one world command. For a completed Goal, start with response: and include your report.";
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
