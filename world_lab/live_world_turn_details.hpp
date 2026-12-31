#pragma once
#include "live_world_session.hpp"
#include <iterator>
#include <string_view>

namespace GRIM::WorldLab {
enum class TurnDetails { Input, Outcome, Raw };

struct SavedModelTurns {
    nlohmann::json turns = nlohmann::json::array();
    std::vector<LiveWorldSession::Entry> history;
    std::string historyError;
};

inline SavedModelTurns loadSavedModelTurns(const std::filesystem::path& tracePath) {
    const auto trace = loadJsonFile(tracePath);
    if (trace.value("format", std::string{}) != "grim-ollama-transport-trace" || trace.value("version", 0) != 1 ||
        !trace.at("turns").is_array())
        throw std::runtime_error("Unsupported Ollama capture format.");
    SavedModelTurns saved;
    saved.turns = trace.at("turns");
    for (std::size_t i = 0; i < saved.turns.size(); ++i) {
        const auto& turn = saved.turns[i];
        if (!turn.is_object() || turn.at("turn") != i + 1 || !turn.at("request_body").is_string())
            throw std::runtime_error("Invalid Ollama capture turn.");
    }
    try {
        const auto filename = tracePath.filename().string();
        if (!filename.starts_with("ollama-capture-") || trace.at("capture") != filename.substr(7))
            throw std::runtime_error("The world capture name does not match the Ollama trace.");
        const auto history = loadJsonFile(tracePath.parent_path() / filename.substr(7));
        if (!history.is_array()) throw std::runtime_error("Invalid world capture.");
        for (const auto& entry : history) {
            if (!entry.at("state").is_object()) throw std::runtime_error("Invalid world capture state.");
            saved.history.push_back({entry.at("action").get<std::string>(), entry.at("feedback").get<std::string>(), entry.at("state")});
        }
    } catch (const std::exception& error) {
        saved.history.clear();
        saved.historyError = "World capture unavailable. " + std::string(error.what());
        return saved;
    }

    // Early version-1 traces lacked explicit links. Match recorded commands in order after Model start.
    const auto start = std::find_if(saved.history.begin(), saved.history.end(), [](const auto& entry) {
        return entry.action == "Model start";
    });
    if (start == saved.history.end() || saved.turns.empty()) return saved;
    auto next = std::next(start);
    const auto endpoint = std::find_if(next, saved.history.end(), [](const auto& entry) {
        return (entry.action == "Model answer" || entry.action == "Model stopped") && entry.state.contains("attempt_verdict");
    });
    for (auto& turn : saved.turns) {
        const auto command = turn.find("dispatched_command");
        if (command == turn.end() || !command->is_string()) continue;
        const auto match = std::find_if(next, endpoint, [&](const auto& entry) {
            return entry.action == command->get_ref<const std::string&>() && entry.state.contains("episode");
        });
        if (match == endpoint) break;
        if (!turn.contains("world_history_index")) turn["world_history_index"] = match - saved.history.begin();
        next = std::next(match);
    }
    if (endpoint != saved.history.end() && !saved.turns.back().contains("attempt_history_index"))
        saved.turns.back()["attempt_history_index"] = endpoint - saved.history.begin();
    return saved;
}

inline std::string formatModelTurn(const nlohmann::json& turn, const std::vector<LiveWorldSession::Entry>& history,
                                   TurnDetails details, const std::string& historyError = {}) {
    using Json = nlohmann::ordered_json;
    const auto asText = [](const auto& value) -> std::string {
        if (value.is_string()) return value.template get<std::string>();
        return value.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
    };
    std::string text;
    const auto section = [&](std::string_view title, const std::string& body) {
        if (!text.empty()) text += "\n\n";
        text += title;
        text += '\n';
        text += body;
    };
    const auto field = [&](const auto& object, const char* key, std::string_view label) {
        if (const auto it = object.find(key); it != object.end()) section(label, asText(*it));
    };
    const auto& requestBody = turn.at("request_body").get_ref<const std::string&>();
    const auto responseBody = turn.value("response_body", std::string{});
    if (details == TurnDetails::Raw) {
        section("HTTP request body", requestBody);
        if (turn.contains("awaiting_reply")) section("HTTP response", "Receiving Ollama's reply.");
        if (turn.contains("stream_response_body") || turn.contains("stream_response_body_bytes")) {
            field(turn, "stream_response_body", "HTTP response stream");
            field(turn, "stream_response_body_bytes", "HTTP response stream bytes (invalid UTF-8)");
            field(turn, "response_body", "Assembled Ollama reply");
        } else field(turn, "response_body", "HTTP response body");
        field(turn, "response_body_bytes", "HTTP response bytes (invalid UTF-8)");
        field(turn, "transport_error", "Transport error");
        return text;
    }

    if (details == TurnDetails::Input) {
        const auto request = Json::parse(requestBody, nullptr, false);
        if (!request.is_object()) return "Cannot decode the Ollama request. Open Raw JSON to inspect the original body.";
        std::vector<std::string> instructions;
        for (const auto& message : request.value("messages", Json::array())) {
            if (!message.is_object()) continue;
            const auto role = message.value("role", std::string{});
            const auto content = message.find("content");
            if (content == message.end()) continue;
            if (role == "system") {
                instructions.push_back(asText(*content));
                continue;
            }
            const auto input = role == "user" && content->is_string()
                ? Json::parse(content->get_ref<const std::string&>(), nullptr, false) : Json{};
            if (!input.is_object()) {
                section(role.empty() ? "Message" : role, asText(*content));
                continue;
            }
            field(input, "current_location_path", "Current room path");
            field(input, "observation", "Observation");
            for (const auto& [key, value] : input.items()) {
                if (key == "current_location_path" || key == "observation") continue;
                if (key == "action_results" && value.is_array()) {
                    std::string actions;
                    for (const auto& action : value) {
                        if (!actions.empty()) actions += "\n\n";
                        actions += "> " + action.at("command").get<std::string>();
                        actions += "\nRoom " + action.at("resulting_location_path").get<std::string>();
                        actions += " | " + action.at("kind").get<std::string>();
                        if (const auto status = action.find("status"); status != action.end()) actions += " | " + asText(*status);
                        actions += '\n' + action.at("feedback").get<std::string>();
                    }
                    section("Action history sent to Qwen", actions.empty() ? "No prior actions." : actions);
                    continue;
                }
                if (key == "goal" && value.is_object()) {
                    field(value, "target_state", "Goal target");
                    const auto showRequirements = [&](const char* list, const char* item, const char* label) {
                        std::string requirements;
                        for (const auto& entry : value.value(list, Json::array())) {
                            if (!requirements.empty()) requirements += '\n';
                            requirements += "- ";
                            if (const auto status = entry.find("status"); status != entry.end())
                                requirements += asText(*status) + " | ";
                            requirements += asText(entry.at(item));
                        }
                        if (!requirements.empty()) section(label, requirements);
                    };
                    showRequirements("success_criteria", "criterion", "Success criteria");
                    showRequirements("constraints", "constraint", "Constraints");
                    continue;
                }
                static constexpr std::pair<std::string_view, std::string_view> labels[] = {
                    {"world_commands", "World commands"}, {"available_commands", "World commands"},
                    {"callable_tools", "Callable tools and answer"}, {"value_command_templates", "Callable tools and answer"},
                    {"prompt", "Task prompt"}, {"remaining_actions", "Remaining actions"},
                    {"omitted_action_results", "Older action results omitted"},
                    {"next_requested_action", "Next requested action"}, {"next_requested_editor_tool", "Next requested editor tool"}
                };
                const auto label = std::find_if(std::begin(labels), std::end(labels), [&](const auto& entry) { return entry.first == key; });
                section(label == std::end(labels) ? std::string_view(key) : label->second, asText(value));
            }
        }
        for (const auto& instruction : instructions) section("System instructions", instruction);
        field(request, "model", "Model");
        return text;
    }

    if (turn.contains("awaiting_reply")) section("Ollama", "Receiving reply.");
    field(turn, "http_status", "HTTP status");
    const auto response = Json::parse(responseBody, nullptr, false);
    if (response.is_object()) {
        if (turn.contains("thinking")) field(turn, "thinking", "Qwen's thinking");
        else if (const auto message = response.find("message"); message != response.end() && message->is_object())
            field(*message, "thinking", "Qwen's thinking");
        if (const auto message = response.find("message"); message != response.end() && message->contains("content")) {
            const auto content = message->find("content");
            const auto reply = content->is_string() ? Json::parse(content->get_ref<const std::string&>(), nullptr, false) : Json{};
            if (reply.is_object() && reply.contains("choice") && reply.contains("value")) {
                field(reply, "choice", "Qwen's choice");
                field(reply, "value", "Qwen's value");
            } else if (reply.is_object() && reply.contains("operation") && reply.contains("text")) {
                field(reply, "operation", "Qwen's operation");
                field(reply, "text", "Qwen's text");
            } else section("Qwen's reply", asText(*content));
        }
        field(response, "error", "Ollama error");
        field(response, "done_reason", "Ollama stop reason");
        field(response, "prompt_eval_count", "Prompt tokens reported by Ollama");
        field(response, "eval_count", "Output tokens reported by Ollama");
    } else if (!responseBody.empty() || turn.contains("response_body_bytes")) section("Ollama reply", "Open Raw JSON to inspect the undecodable reply.");
    field(turn, "observed_history_index", "Observed history index");
    field(turn, "action_id", "Session action ID");
    field(turn, "resolved_command", "Submitted command");
    field(turn, "execute_span", "Captured Execute span");
    field(turn, "combined_result", "Combined thinking and Execute");
    field(turn, "dispatched_command", "Dispatched command");
    field(turn, "transport_error", "Transport error");
    field(turn, "error", "Run error");
    if (turn.contains("ignored_after_stop")) section("Ollama reply", "Ignored after Stop Qwen.");
    if (turn.contains("resolved_command") && !turn.contains("dispatched_command") && !turn.contains("error"))
        section("World result", "Waiting for TextWorld.");
    const auto linkedEntry = [&](const char* key, std::string_view label) {
        const auto it = turn.find(key);
        if (it == turn.end() || !it->is_number_integer()) return;
        const auto index = it->get<std::size_t>();
        if (index >= history.size()) return;
        const auto& entry = history[index];
        section(label, entry.action + '\n' + entry.feedback);
        field(entry.state, "location_path", "Resulting room");
        field(entry.state, "action_status", "World action status");
        if (const auto receipt = entry.state.find("host_action"); receipt != entry.state.end())
            field(*receipt, "status", "Host action status");
        if (const auto unresolved = entry.state.find("unresolved_action"); unresolved != entry.state.end()) {
            field(*unresolved, "status", "Unresolved action status");
            field(*unresolved, "error", "Unresolved action error");
        }
        field(entry.state, "attempt_verdict", "Attempt verdict");
        field(entry.state, "attempt_end", "Attempt end");
        if (const auto episode = entry.state.find("episode"); episode != entry.state.end()) {
            field(*episode, "status", "World episode status");
            field(*episode, "coverage", "Evidence coverage");
            if (const auto requirements = episode->find("requirements"); requirements != episode->end() && requirements->is_array()) {
                std::string checks;
                for (const auto& check : *requirements) {
                    if (!check.is_object()) continue;
                    if (!checks.empty()) checks += '\n';
                    checks += check.value("status", std::string{}) + " | " + check.value("text", std::string{});
                }
                if (!checks.empty()) section("Evaluator checks", checks);
            }
        }
    };
    linkedEntry("world_history_index", "World result");
    linkedEntry("attempt_history_index", "Attempt result");
    if (!historyError.empty()) section("World capture", historyError);
    return text;
}
}
