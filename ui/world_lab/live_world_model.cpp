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
    auto valueChoices = json::array();
    for (const auto& entry : templates) {
        const auto& text = entry.get_ref<const std::string&>();
        if (text != submitAnswer) valueChoices.push_back(worldVerbId(text));
    }
    auto alternatives = json::array();
    if (!commands.empty()) alternatives.push_back(form(commands, {{"type", "string"}, {"enum", {""}}}));
    if (!valueChoices.empty()) alternatives.push_back(form(valueChoices, {{"type", {"object", "string"}}}));
    alternatives.push_back(form(json::array({submitAnswer}), {{"type", "string"}, {"minLength", 1}}));
    if (alternatives.size() == 1) return std::move(alternatives.front());
    return {{"oneOf", std::move(alternatives)}};
}

std::string ollamaRequestBody(const nlohmann::ordered_json& input) {
    constexpr auto instruction =
        "You operate in GRIM World Lab. Pursue the supplied Goal within its constraints. "
        "Use the task prompt to understand the request. Use current_location_path as your current room and "
        "use observation and action_results to verify progress against the Goal's success criteria.\n\n"
        "On each turn, return one JSON object with choice and value. "
        "For an entry in world_commands, copy the full command into choice and set value to an empty string. "
        "For an entry in callable_tools, put the tool ID in choice and pass its arguments in value as a JSON object "
        "or text, following the tool's documented format. Use available inspection commands to learn tool requirements when needed.\n\n"
        "Choose Submit final answer when the success criteria are met or you cannot make further progress. "
        "Put a brief report in value based on the observed results, including any unmet requirements.";
    const json body = {
        {"model", model}, {"think", false}, {"stream", false},
        {"format", responseSchema(input.at("world_commands"), input.at("callable_tools"))},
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

std::string resolveCommand(const std::string& choice, const std::string& value, const LiveWorldActionMenu& menu) {
    if (value.empty()) {
        if (std::find(menu.commands.begin(), menu.commands.end(), choice) != menu.commands.end()) return choice;
    } else if (value.find_first_not_of(" \t") != std::string::npos &&
               std::any_of(menu.templates.begin(), menu.templates.end(), [&](const auto& entry) {
                   return entry != submitAnswer && worldVerbId(entry) == choice;
               })) {
        return choice + ' ' + value;
    }
    return {};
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

LiveWorldActionMenu LiveWorldActionMenu::fromObservation(const nlohmann::json& observation) {
    return {observation.at("admissible_commands").get<std::vector<std::string>>(),
            observation.value("world_action_templates", std::vector<std::string>{})};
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
    if (!transportTrace_.empty()) {
        transportTrace_.back().attemptHistoryIndex = session.history().size() - 1;
        ++traceRevision_;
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
        if (observation.contains("tool_details") || observation.contains("tool_catalog"))
            std::erase(menu.commands, action.command);
        history.push_back({{"command", action.command}, {"kind", observationKind(observation)},
                           {"feedback", visibleFeedback(observation).substr(0, 1200)},
                           {"resulting_location_path", observation.at("location_path")}});
        if (const auto receipt = observation.find("host_action"); receipt != observation.end())
            history.back()["status"] = receipt->value("status", std::string{});
    }
    nlohmann::ordered_json input = nlohmann::ordered_json::object();
    input["world_commands"] = menu.commands;
    input["action_results"] = std::move(history);
    input["current_location_path"] = state.at("location_path");
    input["goal"] = projected.reasoning_state.at("goal");
    auto& criteria = input["goal"]["success_criteria"];
    for (auto& criterion : criteria)
        criterion["status"] = "pending";
    const auto& episode = state.at("episode");
    if (const auto checks = episode.find("requirements"); checks != episode.end()) {
        for (const auto& check : *checks) {
            if (check.at("collection") != "success_criteria" || check.at("status") != "satisfied") continue;
            const auto index = check.at("index").get<std::size_t>();
            criteria.at(index)["status"] = "satisfied";
        }
    }
    input["observation"] = projected.reasoning_state.at("environment_context");
    input["prompt"] = projected.prompt;
    input["remaining_actions"] = remaining;
    input["callable_tools"] = menu.templates;
    auto body = ollamaRequestBody(input);
    auto& trace = transportTrace_.emplace_back();
    trace.requestBody = body;
    trace.awaitingReply = true;
    ++traceRevision_;
    try {
        turn_ = runAsync([body = std::move(body)] { return postOllama(body); });
    } catch (const std::exception& error) {
        trace.awaitingReply = false;
        trace.transportError = error.what();
        throw;
    }
    turnMenu_ = std::move(menu);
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
            currentTrace->worldHistoryIndex = session.history().size() - 1;
            ++traceRevision_;
            currentTrace = nullptr;
        }
        if (!running_) {
            if (ready(turn_)) {
                currentTrace = &transportTrace_.back();
                receiveReply(true);
            }
            return finishAttempt(session, std::nullopt);
        }
        if (!turn_.valid()) return requestTurn();
        if (!ready(turn_)) return;

        currentTrace = &transportTrace_.back();
        receiveReply(false);
        const auto reply = readOllamaReply(*currentTrace);
        const auto choice = reply.at("choice").get<std::string>();
        const auto& value = reply.at("value");
        if (reply.size() != 2 || choice.empty() || (!value.is_string() && !value.is_object()))
            throw std::runtime_error("Qwen must choose a command or submit an answer.");
        if (choice == submitAnswer) {
            if (!value.is_string() || value.get_ref<const std::string&>().find_first_not_of(" \t\r\n") == std::string::npos)
                throw std::runtime_error("Qwen must submit a nonempty text answer.");
            return finishAttempt(session, value.get<std::string>());
        }

        const auto command = resolveCommand(choice, value.is_object() ? value.dump() : value.get<std::string>(),
                                            turnMenu_.value());
        if (command.empty() || command.size() > 512 || command.find_first_of("\r\n\0", 0, 3) != std::string::npos) {
            session.recordModelCommandRejection(reply.dump(-1, ' ', true).substr(0, 512));
            currentTrace->worldHistoryIndex = session.history().size() - 1;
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
        if (currentTrace) {
            currentTrace->error = error.what();
            ++traceRevision_;
        }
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
                    if (!transportTrace_.empty()) {
                        transportTrace_.back().attemptHistoryIndex = session.history().size() - 1;
                        ++traceRevision_;
                    }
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
