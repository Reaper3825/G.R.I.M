#pragma once

#include "../Goal/GoalContract.hpp"
#include <string>

namespace GRIM::Environment {

struct EnvironmentInferenceInput {
    std::string prompt; // Authored task only; observation is environment_context.
    nlohmann::json reasoning_state;
    std::string episode_status; // Host control state; not included in model input.
};

// Project player-visible text, world verb commands, and Goal requirement text.
// Verifier facts, evidence, the engine command list, and host envelopes stay private.
EnvironmentInferenceInput buildEnvironmentInferenceInput(
    const ConceptBlockGoal& goal, const nlohmann::json& response);

// Initial attempt only: supply the authored task separately from observation.
EnvironmentInferenceInput buildEnvironmentInferenceInput(
    const ConceptBlockGoal& goal, const nlohmann::json& response,
    const std::string& task_prompt);

} // namespace GRIM::Environment
