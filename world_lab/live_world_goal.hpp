#pragma once
#include "resources/models/GRIM-text/Shared/Goal/GoalContract.hpp"
#include "sandbox_profile.hpp"
#include <algorithm>
#include <optional>

namespace GRIM::WorldLab {

struct LiveEditChecks {
    std::string document, expectedText, finalPath, inspectedResource, savedLine;
    static std::optional<LiveEditChecks> fromManifest(const nlohmann::json& review) {
        if (!review.contains("expected_text")) return std::nullopt;
        return LiveEditChecks{review.at("document").get<std::string>(), review.at("expected_text").get<std::string>(),
            review.at("final_path").get<std::string>(), review.at("inspected_resource").get<std::string>(),
            review.value("replacement", review.value("inserted_line", ""))};
    }
};

struct LiveEditEvidence {
    std::string inspectedPath, savedRevision;
    bool expectedReadback = false;
    bool allowedActions = true;
};

template<class History>
LiveEditEvidence collectLiveEditEvidence(const History& history, const LiveEditChecks& checks) {
    LiveEditEvidence evidence;
    for (const auto& entry : history) {
        if (!entry.state.contains("action_id")) continue;
        if (const auto inspection = entry.state.find("resource_inspection"); inspection != entry.state.end() &&
            checks.inspectedResource == inspection->value("resource_id", ""))
            evidence.inspectedPath = inspection->at("state").value("path", "");
        const auto receipt = entry.state.find("host_action");
        if (receipt == entry.state.end() || receipt->at("status") != "completed") continue;
        if (!receipt->value("tool_id", std::string{}).starts_with("editor.")) evidence.allowedActions = false;
        for (const auto& effect : receipt->value("effects", nlohmann::json::array())) {
            if (effect.value("type", "") != "file_written") continue;
            if (effect.value("path", "") != checks.document) {
                evidence.allowedActions = false;
                continue;
            }
            evidence.savedRevision = effect.value("revision", "");
            evidence.expectedReadback = false;
        }
        const auto payload = receipt->value("payload", nlohmann::json::object());
        if (!evidence.savedRevision.empty() && payload.is_object() && payload.contains("text") &&
            payload.value("document", "") == checks.document &&
            payload.value("revision", "") == evidence.savedRevision && payload.at("text") == checks.expectedText)
            evidence.expectedReadback = true;
    }
    return evidence;
}

template<class History>
nlohmann::json evaluateLiveGoal(const ConceptBlockGoal& goal, const std::optional<LiveEditChecks>& checks,
                                const std::string& roomId, const std::string& locationPath, const History& history,
                                const LiveSandboxProfile* profile,
                                const std::optional<std::string>& answer = std::nullopt) {
    using Json = nlohmann::json;
    auto requirements = Json::array();
    const bool editGoal = profile && checks && goal.success_criteria.size() == 3 && goal.constraints.size() == 1;
    std::optional<LiveEditEvidence> edit;
    if (editGoal) edit = collectLiveEditEvidence(history, *checks);

    const auto checkEvidence = [&](const auto& condition, bool constraint) -> std::optional<bool> {
        if (!condition || !condition->target.empty()) return std::nullopt;
        if (condition->predicate == "player_at") {
            if (locationPath == condition->subject || roomId == condition->subject) return true;
            return constraint && std::any_of(history.begin(), history.end(), [&](const auto& entry) {
                return entry.state.value("location_path", "") == condition->subject ||
                       entry.state.value("room_id", "") == condition->subject;
            });
        }
        if (condition->predicate == "file_written") {
            for (const auto& entry : history) {
                const auto receipt = entry.state.find("host_action");
                if (receipt == entry.state.end() || receipt->at("status") != "completed") continue;
                for (const auto& effect : receipt->value("effects", Json::array())) {
                    if (effect.value("type", "") == "file_written" && effect.value("path", "") == condition->subject)
                        return true;
                }
            }
            return false;
        }
        return std::nullopt;
    };

    bool coverage = !goal.success_criteria.empty();
    bool satisfied = true;
    bool violated = false;
    const auto recordCheck = [&](const char* collection, size_t index, const std::string& text,
                                 std::optional<bool> result, bool constraint) {
        coverage &= result.has_value();
        if (constraint) violated |= result.value_or(false);
        else satisfied &= result.value_or(false);
        requirements.push_back({{"collection", collection}, {"index", index}, {"text", text},
            {"status", !result ? "unverified" : *result ? "satisfied" : "unsatisfied"}});
    };
    for (size_t i = 0; i < goal.success_criteria.size(); ++i) {
        const auto& criterion = goal.success_criteria[i];
        auto result = checkEvidence(criterion.evidence, false);
        if (edit && !criterion.evidence) {
            switch (i) {
            case 0:
                result = !edit->inspectedPath.empty() && (!answer || answer->find(edit->inspectedPath) != std::string::npos);
                break;
            case 1:
                result = edit->expectedReadback && (!answer || profile->matchesFile(checks->document, checks->expectedText));
                break;
            case 2:
                result = edit->expectedReadback && checks->finalPath == locationPath &&
                    (!answer || (!checks->savedLine.empty() && answer->find(checks->savedLine) != std::string::npos));
                break;
            }
        }
        recordCheck("success_criteria", i, criterion.criterion, result, false);
    }
    for (size_t i = 0; i < goal.constraints.size(); ++i) {
        const auto& constraint = goal.constraints[i];
        auto result = checkEvidence(constraint.evidence, true);
        if (edit && !constraint.evidence) result = !edit->allowedActions;
        recordCheck("constraints", i, constraint.constraint, result, true);
    }
    return {{"status", !answer ? "active" : violated ? "failed" : !coverage ? "unverified" :
                        satisfied ? "succeeded" : "failed"},
            {"coverage", coverage ? "complete" : "unverified"}, {"requirements", std::move(requirements)}};
}
}
