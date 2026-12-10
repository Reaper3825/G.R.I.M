#pragma once

#include "../DataLoader/ConceptBlockCorpusReader.hpp"
#include "../Episode/TaskEpisode.hpp"
#include <functional>

#include <memory>

namespace GRIM::Environment {

// Host-side episode state owned by an environment runner. The shared
// TaskEpisode holds the frozen Goal, trajectory, receipts, and attempt records.
// Full responses are private host data, not a model-visible observation feed.
class EnvironmentSession {
public:
    struct Backend {
        // Both operations return settled response envelopes. The caller owns the world.
        std::function<nlohmann::json(const ScheduledGoal&)> start_example;
        std::function<nlohmann::json(const std::string&)> submit_command;
    };

    const ScheduledGoal& currentAssignment() const { return schedule_.at(position_); }
    const std::vector<ScheduledGoal>& schedule() const { return schedule_; }
    std::size_t position() const { return position_; }
    const Episodes::TaskEpisode& taskEpisode() const { return episode_; }
    const nlohmann::json& latestResponse() const { return episode_.latest_environment_response; }
    const nlohmann::json& initialResponse() const { return episode_.initial_environment_response; }
    const std::vector<Episodes::EnvironmentAction>& actions() const { return episode_.actions; }
    // Boundary positions identify submissions within this episode's trajectory.
    // Repeated completed submissions return their recorded response. An uncertain
    // submission is never retried, and blocks further actions pending inspection.
    nlohmann::json submitCommand(std::size_t execute_close_position, const std::string& command);
    // Answer submits the Goal attempt, never a command. EOS/limits commit an
    // incomplete failed attempt. Grading reads the frozen host response only.
    void finishAttempt(const GeneratedSequence& sequence, std::size_t prompt_tokens,
        Episodes::AttemptEndReason reason, std::optional<std::size_t> answer_close_begin = {});
    void invalidateAttempt() { episode_.state = Episodes::EpisodeState::InfrastructureInvalid; }
    // Advance in the loader's authored/configured example order, retaining course
    // identity. The backend prepares each example's initial world observation.
    bool advanceExample();
    bool scheduleComplete() const { return schedule_complete_; }
    const std::vector<Episodes::TaskEpisode>& previousEpisodes() const { return previous_episodes_; }

private:
    EnvironmentSession(std::vector<ScheduledGoal> schedule, Backend backend);
    Episodes::AttemptRecord beginAttemptRecord(Episodes::AttemptEndReason reason) const;
    void commitAttempt(Episodes::AttemptRecord attempt, std::optional<GeneratedSequence> sequence = std::nullopt);
    friend std::unique_ptr<EnvironmentSession> prepareEnvironmentSession(
        std::vector<ScheduledGoal>, Backend);
    std::vector<ScheduledGoal> schedule_;
    std::size_t position_ = 0;
    Backend backend_;
    Episodes::TaskEpisode episode_;
    std::vector<Episodes::TaskEpisode> previous_episodes_;
    bool schedule_complete_ = false;
    bool transition_failed_ = false;
};

// Publish an episode owner after the backend confirms the first assignment.
std::unique_ptr<EnvironmentSession> prepareEnvironmentSession(
    std::vector<ScheduledGoal> schedule, EnvironmentSession::Backend backend);

} // namespace GRIM::Environment
