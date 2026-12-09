#include "live_world_model.hpp"
#include "live_world_session.hpp"
#include "resources/models/GRIM-text/Shared/Environment/EnvironmentInput.hpp"
#include "resources/models/GRIM-text/Shared/Environment/EnvironmentObservation.hpp"
#include "resources/models/GRIM-text/Shared/Environment/EnvironmentSession.hpp"

#include <algorithm>
#include <chrono>
#include <cpr/cpr.h>
#include <stdexcept>
#include <thread>

namespace GRIM::WorldLab {
namespace {
using nlohmann::json;
constexpr auto model = "qwen3.5:9b-q4_K_M";
constexpr auto submitAnswer = "Submit final answer";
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

const json& stateOf(const json& response) {
    return response.at("result").at("state");
}

std::string visibleFeedback(const json& state) {
    if (const auto result = state.find("model_feedback"); result != state.end() && result->is_string())
        return result->get<std::string>();
    const auto feedback = state.value("feedback", std::string{});
    return state.contains("host_action") ? feedback :
        Environment::cleanEnvironmentObservation(feedback, state.value("location_path", std::string{}));
}

std::string observationKind(const json& state) {
    if (state.contains("host_action")) return "tool_result";
    if (state.contains("tool_details")) return "tool_contract";
    if (state.contains("tool_catalog")) return "tool_catalog";
    if (state.contains("resource_inspection")) return "resource_inspection";
    return "world_observation";
}

json responseSchema(const json& commands, const json& templates) {
    const auto form = [](const json& choices, json value) {
        return json{{"type", "object"},
                    {"properties", {{"choice", {{"type", "string"}, {"enum", choices}}}, {"value", std::move(value)}}},
                    {"required", {"choice", "value"}}, {"additionalProperties", false}};
    };
    auto alternatives = json::array();
    if (!commands.empty())
        alternatives.push_back(form(commands, {{"type", "string"}, {"enum", {""}}}));
    auto withValue = form(templates, {{"type", "string"}, {"minLength", 1}});
    if (alternatives.empty()) return withValue;
    alternatives.push_back(std::move(withValue));
    return {{"oneOf", std::move(alternatives)}};
}

std::string ollamaRequestBody(const json& input) {
    const std::string instruction =
        "Play the GRIM World Lab goal using actual observations. The current_location_path identifies the room "
        "you are in. A launch request acknowledges the request only. Inspect the same app ID after requesting "
        "a launch to verify its running status. Use documentation only for learning how a tool is called. "
        "Gather the requested observations before answering. Report what actually happened if you "
        "cannot finish. Move back through System Hub when switching between provider rooms. "
        "Copy a choice exactly as shown. For an available command, use an empty value. "
        "Inspecting a tool reads its contract. For a command template, use the full template as your choice "
        "and put only the argument in value. To submit, choose Submit final answer and write your observations in value.";
    const json body = {
        {"model", model}, {"think", false}, {"stream", false},
        {"format", responseSchema(input.at("available_commands"), input.at("value_command_templates"))},
        {"options", {{"temperature", 0}, {"num_ctx", 8192}, {"num_predict", 256}}},
        {"messages", json::array({
            {{"role", "system"}, {"content", instruction}},
            {{"role", "user"}, {"content", input.dump(-1, ' ', false, json::error_handler_t::replace)}}
        })}
    };
    return body.dump();
}

OllamaTurnTrace postOllama(std::string body) {
    OllamaTurnTrace trace;
    trace.requestBody = std::move(body);
    try {
        auto result = cpr::Post(
            cpr::Url{"http://127.0.0.1:11434/api/chat"}, cpr::Header{{"Content-Type", "application/json"}},
            cpr::Body{trace.requestBody}, cpr::ConnectTimeout{3000}, cpr::Timeout{60000},
            cpr::Proxies{{"http", ""}}, cpr::Redirect{false});
        trace.httpStatus = result.status_code;
        trace.responseBody = std::move(result.text);
        if (result.error) trace.transportError = std::move(result.error.message);
    } catch (const std::exception& error) {
        trace.transportError = error.what();
    }
    return trace;
}

json readOllamaReply(const OllamaTurnTrace& trace) {
    if (!trace.transportError.empty())
        throw std::runtime_error("Ollama at 127.0.0.1:11434: " + trace.transportError);
    const auto response = json::parse(trace.responseBody, nullptr, false);
    if (trace.httpStatus != 200) {
        const auto detail = response.is_object() ? response.value("error", std::string{}) : std::string{};
        throw std::runtime_error("Ollama HTTP " + std::to_string(trace.httpStatus) + ": " + detail);
    }
    if (!response.is_object() || response.value("done_reason", std::string{}) == "length")
        throw std::runtime_error("Ollama returned an incomplete turn.");
    return json::parse(response.at("message").at("content").get<std::string>());
}

std::string resolveCommand(const std::string& choice, const std::string& value, const LiveWorldActionMenu& menu) {
    if (value.empty()) {
        if (std::find(menu.commands.begin(), menu.commands.end(), choice) != menu.commands.end()) return choice;
    } else if (value.find_first_not_of(" \t") != std::string::npos &&
               std::find(menu.templates.begin(), menu.templates.end(), choice) != menu.templates.end()) {
        return std::string(worldVerbId(choice)) + ' ' + value;
    }
    return {};
}
}

LiveWorldActionMenu LiveWorldActionMenu::fromObservation(const nlohmann::json& observation) {
    return {observation.at("admissible_commands").get<std::vector<std::string>>(),
            observation.value("world_action_templates", std::vector<std::string>{})};
}

nlohmann::json OllamaTurnTrace::toJson(std::size_t turn) const {
    json record{{"turn", turn}, {"request_body", requestBody}, {"http_status", httpStatus}};
    // Invalid UTF-8 must not make the capture fail or replace response bytes.
    try {
        record["response_body"] = responseBody;
        (void)record.at("response_body").dump();
    } catch (const json::type_error&) {
        record.erase("response_body");
        record["response_body_bytes"] = std::vector<unsigned char>(responseBody.begin(), responseBody.end());
    }
    if (resolvedCommand) record["resolved_command"] = *resolvedCommand;
    if (dispatchedCommand) record["dispatched_command"] = *dispatchedCommand;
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
    return running_ || startup_.valid() || action_.valid() || turn_.valid();
}

void LiveWorldModelRun::start(LiveWorldSession& session) {
    if (busy() || session.actionPending())
        throw std::runtime_error("Wait for the previous model or world action to finish.");
    if (session.toolExecutionMode() != MMO::ToolExecutionMode::Sandbox)
        throw std::runtime_error("Select Sandbox mode before running Qwen.");
    if (session.history().size() != 1 || !session.history().front().state.contains("goal"))
        throw std::runtime_error("Start a fresh Live Goal before running Qwen.");
    auto run = session.modelEnvironment();
    prompt_ = std::move(run.prompt);
    clearTransportTrace();
    startup_ = runAsync([run = std::move(run)]() mutable {
        ScheduledGoal assignment{std::move(run.courseId), run.document.environmentId,
            std::move(run.sourceId), std::move(run.goal)};
        return std::shared_ptr<Environment::EnvironmentSession>(Environment::prepareProviderSandboxSession(
            std::move(assignment), std::move(run.document), std::move(run.sandbox)));
    });
    running_ = true;
    status_ = "Preparing the TextWorld Sandbox...";
}

void LiveWorldModelRun::finish(std::string status) {
    running_ = false;
    turnMenu_.reset();
    status_ = std::move(status);
}

void LiveWorldModelRun::stop() {
    if (running_) finish("Qwen run stopped.");
}

void LiveWorldModelRun::releaseEnvironment() {
    if (environment_) runAsync([owner = std::move(environment_)] { });
}

void LiveWorldModelRun::finishAttempt(LiveWorldSession& session, std::optional<std::string> answer) {
    if (!environment_) return;
    environment_->finishExternalAttempt(answer);
    const auto& attempt = *environment_->taskEpisode().attempts[0];
    const bool passed = attempt.grade.verdict == Episodes::GradeVerdict::Passed;
    auto state = stateOf(attempt.environment_snapshot);
    state["attempt_verdict"] = passed ? "passed" : "failed";
    state["attempt_end"] = answer ? "answer_submitted" : "incomplete";
    if (answer) {
        session.recordModelObservation("Model answer", std::move(*answer), std::move(state));
        finish(passed ? "Qwen's Goal attempt passed." : "Qwen's Goal attempt did not pass.");
    } else {
        session.recordModelObservation("Model stopped", status_, std::move(state));
    }
    releaseEnvironment();
}

void LiveWorldModelRun::requestTurn() {
    const auto& attempt = environment_->taskEpisode();
    const auto& state = stateOf(attempt.latest_environment_response);
    const auto remaining = maxActions - attempt.actions.size();
    auto menu = remaining && !state.at("done").get<bool>() ? LiveWorldActionMenu::fromObservation(state)
                                                          : LiveWorldActionMenu{};
    menu.templates.push_back(submitAnswer);
    auto visibleResponse = attempt.latest_environment_response;
    // The choices below already carry the exact current menu, including its terminal/budget gating.
    auto& visibleState = visibleResponse.at("result").at("state");
    visibleState.erase("resource_actions");
    visibleState.erase("world_action_templates");
    const auto projected = Environment::buildEnvironmentInferenceInput(*attempt.goal, visibleResponse, prompt_);
    auto history = json::array();
    for (const auto& action : attempt.actions) {
        const auto& observation = stateOf(action.response);
        history.push_back({{"command", action.command}, {"kind", observationKind(observation)},
                           {"feedback", visibleFeedback(observation).substr(0, 1200)},
                           {"resulting_location_path", observation.at("location_path")}});
    }
    json input = {
        {"prompt", projected.prompt},
        {"goal", projected.reasoning_state.at("goal")},
        {"current_location_path", state.at("location_path")},
        {"observation", projected.reasoning_state.at("environment_context")},
        {"action_results", std::move(history)},
        {"remaining_actions", remaining},
        {"available_commands", menu.commands},
        {"value_command_templates", menu.templates}
    };
    turn_ = runAsync([body = ollamaRequestBody(input)]() mutable { return postOllama(std::move(body)); });
    turnMenu_ = std::move(menu);
    status_ = "Qwen is choosing the next step...";
}

void LiveWorldModelRun::tick(LiveWorldSession& session) {
    OllamaTurnTrace* currentTrace = nullptr;
    try {
        if (startup_.valid()) {
            if (!ready(startup_)) return;
            environment_ = startup_.get();
            auto state = stateOf(environment_->initialResponse());
            session.recordModelObservation("Model start", model, std::move(state));
        }
        if (action_.valid()) {
            if (!ready(action_)) return;
            currentTrace = &transportTrace_.back();
            auto response = action_.get();
            currentTrace->dispatchedCommand = pendingCommand_;
            auto state = stateOf(response);
            const auto feedback = visibleFeedback(state);
            session.recordModelObservation(std::exchange(pendingCommand_, std::string{}), feedback, std::move(state));
            currentTrace = nullptr;
        }
        if (!running_) {
            if (ready(turn_)) {
                auto trace = turn_.get();
                trace.ignored = true;
                transportTrace_.push_back(std::move(trace));
            }
            return finishAttempt(session, std::nullopt);
        }
        if (!turn_.valid()) return requestTurn();
        if (!ready(turn_)) return;

        transportTrace_.push_back(turn_.get());
        currentTrace = &transportTrace_.back();
        const auto reply = readOllamaReply(*currentTrace);
        const auto choice = reply.at("choice").get<std::string>();
        const auto value = reply.at("value").get<std::string>();
        if (reply.size() != 2 || choice.empty())
            throw std::runtime_error("Qwen must choose a command or submit an answer.");
        if (choice == submitAnswer) return finishAttempt(session, value);

        const auto command = resolveCommand(choice, value, turnMenu_.value());
        if (command.empty() || command.size() > 512 || command.find_first_of("\r\n\0", 0, 3) != std::string::npos) {
            session.recordModelCommandRejection(reply.dump(-1, ' ', true).substr(0, 512));
            throw std::runtime_error("Qwen proposed a command outside the available actions.");
        }
        turnMenu_.reset();
        pendingCommand_ = command;
        currentTrace->resolvedCommand = command;
        const auto position = environment_->actions().size() + 1;
        action_ = runAsync([owner = environment_, position, command] {
            return owner->submitCommand(position, command);
        });
        status_ = "Waiting for TextWorld: " + command;
    } catch (const std::exception& error) {
        if (currentTrace) currentTrace->error = error.what();
        finish(std::string("Qwen stopped: ") + error.what());
        if (environment_) {
            try {
                const auto& episode = environment_->taskEpisode();
                if (episode.state == Episodes::EpisodeState::InfrastructureInvalid) {
                    auto state = stateOf(environment_->latestResponse());
                    state["attempt_verdict"] = "infrastructure_invalid";
                    if (!episode.actions.empty()) {
                        const auto& receipt = episode.actions.back();
                        state["unresolved_action"] = {{"command", receipt.command}, {"status", receipt.status},
                            {"response", receipt.response}, {"error", receipt.error}};
                    }
                    session.recordModelObservation("Model stopped", status_, std::move(state));
                } else if (episode.state == Episodes::EpisodeState::Collecting) {
                    finishAttempt(session, std::nullopt);
                }
            } catch (const std::exception&) {
                // Retain the original stop reason when an invalid response also cannot be mirrored.
            }
        }
        releaseEnvironment();
        pendingCommand_.clear();
    }
}
}
