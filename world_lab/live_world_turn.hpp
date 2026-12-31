#pragma once
#include "live_world_session.hpp"

namespace GRIM::WorldLab {

// Bound the serialized model input while preserving a contiguous suffix of
// action receipts. The session retains the complete history used for grading.
inline void slideLiveModelInput(nlohmann::ordered_json& input, std::size_t byteBudget) {
    const auto serializedSize = [&] {
        return input.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).size();
    };
    std::size_t omitted = 0;
    while (serializedSize() > byteBudget && input.at("action_results").size() > 1) {
        auto& history = input.at("action_results");
        history.erase(history.begin());
        input["omitted_action_results"] = ++omitted;
    }
    if (serializedSize() > byteBudget)
        throw std::runtime_error("Live Goal, current observation and latest action exceed the Qwen input window.");
}

inline nlohmann::ordered_json buildLiveModelInput(const LiveWorldSession& session,
                                                  std::size_t remainingActions) {
    const auto state = session.observation();
    auto commands = state.at("admissible_commands").get<std::vector<std::string>>();
    for (const auto& action : state.at("resource_actions")) {
        std::erase(commands, action.get<std::string>());
    }
    if (!remainingActions) commands.clear();

    auto history = nlohmann::json::array();
    const auto observation = session.document().find(session.location())->description;
    for (const auto& entry : session.history()) {
        if (!entry.state.contains("action_id")) continue;
        const auto& state = entry.state;
        const auto receipt = state.find("host_action");
        std::string kind = "world_observation";
        auto status = state.value("action_status", std::string("completed"));
        if (receipt != state.end()) {
            kind = "tool_result";
            status = receipt->at("status").get<std::string>();
        } else if (state.contains("tool_details")) kind = "tool_contract";
        else if (state.contains("tool_catalog")) kind = "tool_catalog";
        else if (state.contains("resource_inspection")) kind = "resource_inspection";
        history.push_back({{"command", entry.action}, {"kind", kind}, {"status", status},
            {"feedback", entry.feedback.substr(0, 2400)}, {"resulting_location_path", state.at("location_path")}});
    }

    auto goal = session.visibleGoal();
    const auto progress = session.goalProgress();
    for (const auto& check : progress.at("requirements")) {
        const auto collection = check.at("collection").get<std::string>();
        const auto index = check.at("index").get<std::size_t>();
        goal[collection][index]["status"] = check.at("status");
    }
    return {{"current_location_path", state.at("location_path")}, {"observation", std::move(observation)},
            {"prompt", session.taskPrompt()}, {"goal", std::move(goal)}, {"action_results", std::move(history)},
            {"world_commands", std::move(commands)}, {"remaining_actions", remainingActions}};
}

}
