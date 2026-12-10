#include "EnvironmentSession.hpp"
#include "world_lab/world_command.hpp"

#include "../UnigramByte/SequenceLocalAtomTable.hpp"

#include <stdexcept>
#include <utility>

namespace GRIM::Environment {

nlohmann::json EnvironmentSession::submitCommand(std::size_t position, const std::string& text) {
    const auto command = WorldLab::normalizeWorldCommand(text);
    for (const auto& previous : episode_.actions) {
        if (previous.action_close_position != position) continue;
        if (previous.command != command)
            throw std::logic_error("Execute boundary was already used for a different command");
        if (previous.status == "completed") return previous.response;
        throw std::runtime_error("Execute submission has unresolved completion; inspect before continuing");
    }
    if (!episode_.actions.empty() && (episode_.actions.back().status != "completed" ||
            position <= episode_.actions.back().action_close_position))
        throw std::logic_error("Cannot submit after an unresolved or older Execute boundary");
    if (episode_.state != Episodes::EpisodeState::Collecting)
        throw std::logic_error("Cannot act after the Goal attempt has ended");
    const auto& prior = episode_.latest_environment_response.at("result").at("state");
    if (prior.at("done").get<bool>()) throw std::invalid_argument("Environment is terminal; submit the Goal attempt with Answer");
    const auto identity = prior.at("episode").at("identity");
    episode_.actions.push_back({position, command, "pending", {}, {}});
    auto& action = episode_.actions.back();
    try {
        action.response = backend_.submit_command(command);
        if (!action.response.value("ok", false))
            throw std::runtime_error(action.response.value("error", std::string("Environment step failed")));
        const auto& state = action.response.at("result").at("state");
        const auto status = state.at("episode").at("status").get<std::string>();
        if ((status != "active" && status != "succeeded" && status != "failed" && status != "stopped") ||
            state.at("done").get<bool>() != (status != "active") ||
            state.at("episode").at("identity") != identity)
            throw std::runtime_error("Environment step returned a mismatched episode");
        episode_.latest_environment_response = action.response;
        if (state.contains("host_action") && state.at("host_action").at("status") == "unknown")
            throw std::runtime_error("Host action completion is unknown; inspect before continuing");
        action.status = "completed";
        return action.response;
    } catch (const std::exception& error) {
        action.status = "unknown";
        invalidateAttempt();
        action.error = error.what();
        throw;
    }
}

void EnvironmentSession::finishAttempt(const GeneratedSequence& sequence, std::size_t prompt_tokens,
    Episodes::AttemptEndReason reason, std::optional<std::size_t> answer_close_begin) {
    using namespace Episodes;
    if (sequence.token_origins.size() != sequence.token_ids.size() ||
        prompt_tokens > sequence.token_ids.size() ||
        (reason == AttemptEndReason::AnswerClosed) != answer_close_begin.has_value() ||
        (answer_close_begin && (*answer_close_begin < prompt_tokens ||
                               *answer_close_begin >= sequence.token_ids.size())))
        throw std::invalid_argument("Invalid Goal attempt boundaries");

    auto attempt = beginAttemptRecord(reason);
    attempt.token_begin = prompt_tokens;
    attempt.token_end = sequence.token_ids.size();
    attempt.answer_close_begin = answer_close_begin;
    // Sampling segments exclude observations; their offsets remain absolute.
    for (std::size_t p = prompt_tokens; p < sequence.token_origins.size();) {
        if (sequence.token_origins[p] != TokenOrigin::SampledAction) { ++p; continue; }
        const auto begin = p++;
        while (p < sequence.token_origins.size() && sequence.token_origins[p] == TokenOrigin::SampledAction) ++p;
        attempt.segments.push_back({begin, p, p == sequence.token_ids.size()
            ? SegmentEndReason::AttemptEnded : SegmentEndReason::ToolPause});
    }
    auto snapshot = sequence;
    if (snapshot.context_local_atom_table)
        snapshot.context_local_atom_table = std::make_shared<Tokenizer::SequenceLocalAtomTable>(
            *snapshot.context_local_atom_table);
    commitAttempt(std::move(attempt), std::move(snapshot));
}

Episodes::AttemptRecord EnvironmentSession::beginAttemptRecord(Episodes::AttemptEndReason reason) const {
    using namespace Episodes;
    if (episode_.state != EpisodeState::Collecting || episode_.attempts[0])
        throw std::logic_error("Goal attempt is already submitted or invalid");
    if (!episode_.actions.empty() && episode_.actions.back().status != "completed")
        throw std::logic_error("Cannot grade an unresolved environment action");
    AttemptRecord attempt;
    attempt.end_reason = reason;
    attempt.environment_snapshot = episode_.latest_environment_response;
    const auto& world = attempt.environment_snapshot.at("result").at("state").at("episode");
    const bool submitted = reason == AttemptEndReason::AnswerClosed;
    attempt.grade.verdict = submitted && world.at("status") == "succeeded"
        ? GradeVerdict::Passed : GradeVerdict::Failed;
    if (world.contains("requirements")) {
        for (const auto& check : world.at("requirements")) {
            const auto collection = check.at("collection").get<std::string>();
            const auto status = check.at("status").get<std::string>();
            const bool passed = (collection == "success_criteria" && status == "satisfied") ||
                                (collection == "constraints" && status == "unsatisfied");
            attempt.grade.checks.push_back({collection + "/" + std::to_string(check.at("index").get<int>()),
                passed ? CheckStatus::Passed : CheckStatus::Failed, status});
        }
    }
    return attempt;
}

void EnvironmentSession::commitAttempt(Episodes::AttemptRecord attempt, std::optional<GeneratedSequence> sequence) {
    using namespace Episodes;
    auto committed = std::make_shared<const AttemptRecord>(std::move(attempt));
    const bool passed = committed->grade.verdict == GradeVerdict::Passed;
    if (sequence) episode_.sequence = std::move(*sequence);
    episode_.attempts[0] = std::move(committed);
    episode_.state = passed ? EpisodeState::Complete : EpisodeState::AttemptSubmitted;
}

namespace {
Episodes::TaskEpisode makeEpisode(const ScheduledGoal& assignment) {
    if (assignment.course_id.empty() || assignment.concept_block_id.empty())
        throw std::runtime_error("Environment preparation: example identity is empty");
    Episodes::TaskEpisode episode;
    episode.task_id = assignment.concept_block_id;
    episode.task_family = assignment.course_id;
    episode.goal_origin = Episodes::GoalOrigin::Supplied;
    episode.goal = std::make_shared<const ConceptBlockGoal>(assignment.goal);
    return episode;
}

nlohmann::json startExample(const EnvironmentSession::Backend& backend, const ScheduledGoal& assignment) {
    auto response = backend.start_example(assignment);
    if (!response.value("ok", false))
        throw std::runtime_error("Environment preparation: " +
            response.value("error", std::string("episode startup failed")));
    const auto& result = response.at("result");
    const auto& state = result.at("state");
    const auto& episode = state.at("episode");
    const auto status = episode.at("status").get<std::string>();
    if (status != "active" && status != "succeeded" && status != "failed" && status != "stopped")
        throw std::runtime_error("Environment preparation: invalid episode status");
    const auto& identity = episode.at("identity");
    if (identity.at("source_id") != assignment.concept_block_id ||
        identity.at("environment") != result.at("environment_id") ||
        result.at("environment_id").get<std::string>().empty() ||
        state.at("done").get<bool>() != (status != "active"))
        throw std::runtime_error("Environment preparation: initial episode identity/status mismatch");
    return response;
}
} // namespace

EnvironmentSession::EnvironmentSession(std::vector<ScheduledGoal> schedule, Backend backend)
    : schedule_(std::move(schedule)), backend_(std::move(backend)), episode_(makeEpisode(currentAssignment())) {}

bool EnvironmentSession::advanceExample() {
    if (transition_failed_)
        throw std::logic_error("Example transition is unresolved; inspect before continuing");
    if (schedule_complete_) return false;
    if (!episode_.attempts[0] || episode_.state == Episodes::EpisodeState::InfrastructureInvalid)
        throw std::logic_error("Cannot advance an unfinished or infrastructure-invalid example");
    if (position_ + 1 == schedule_.size()) {
        schedule_complete_ = true;
        return false;
    }
    const auto& next = schedule_.at(position_ + 1);
    auto next_episode = makeEpisode(next);
    // Reserve history before asking the world to advance.
    if (previous_episodes_.size() == previous_episodes_.capacity())
        previous_episodes_.reserve(previous_episodes_.capacity() ? previous_episodes_.capacity() * 2 : 1);
    const bool same_environment = next.environment_id == currentAssignment().environment_id;
    try {
        auto response = startExample(backend_, next);
        if (same_environment && response.at("result").at("environment_id") !=
                episode_.initial_environment_response.at("result").at("environment_id"))
            throw std::runtime_error("Environment preparation: environment identity changed between examples");
        next_episode.initial_environment_response = response;
        next_episode.latest_environment_response = std::move(response);
    } catch (...) {
        transition_failed_ = true;
        throw;
    }
    previous_episodes_.push_back(std::move(episode_));
    episode_ = std::move(next_episode);
    ++position_;
    return true;
}

std::unique_ptr<EnvironmentSession> prepareEnvironmentSession(
    std::vector<ScheduledGoal> schedule, EnvironmentSession::Backend backend) {
    if (schedule.empty()) throw std::runtime_error("Environment preparation: Goal schedule is empty");
    if (!backend.start_example || !backend.submit_command)
        throw std::logic_error("Environment preparation requires a world backend");
    auto candidate = std::unique_ptr<EnvironmentSession>(
        new EnvironmentSession(std::move(schedule), std::move(backend)));
    auto response = startExample(candidate->backend_, candidate->currentAssignment());
    candidate->episode_.initial_environment_response = response;
    candidate->episode_.latest_environment_response = std::move(response);
    return candidate;
}

} // namespace GRIM::Environment
