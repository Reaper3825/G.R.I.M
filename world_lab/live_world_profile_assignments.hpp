#pragma once
#include "world_document.hpp"

namespace GRIM::WorldLab {
// Profile assignments are host metadata. The model sees the profile's observations.
struct LiveGoalAssignment {
    std::filesystem::path profile;
    nlohmann::json reviewChecks = nlohmann::json::object();
};

inline LiveGoalAssignment liveGoalAssignment(const std::filesystem::path& manifest,
                                                     const std::string& sourceId) {
    namespace fs = std::filesystem;
    if (manifest.empty() || !fs::exists(manifest)) return {};
    const auto document = loadJsonFile(manifest);
    if (document.at("format") != "grim-live-environment-goal-batch" || document.at("version") != 1 ||
        !document.at("assignments").is_array())
        throw std::runtime_error("Invalid Live Sandbox profile manifest");

    for (const auto& assignment : document.at("assignments")) {
        if (assignment.at("source_id") != sourceId) continue;
        auto checks = assignment.value("review_checks", nlohmann::json::object());
        if (!assignment.contains("profile")) return {{}, std::move(checks)};
        const auto text = assignment.at("profile").get<std::string>();
        const fs::path relative(std::u8string(text.begin(), text.end()));
        if (relative.parent_path() != "profiles" || relative.filename().empty() ||
            relative.filename() == "." || relative.filename() == "..")
            throw std::runtime_error("Live Sandbox assignment must name a profile in the manifest's profiles directory");
        const auto batch = fs::canonical(manifest).parent_path();
        const auto profiles = batch / "profiles";
        std::error_code error;
        const auto source = fs::canonical(batch / relative, error);
        if (error || source.parent_path() != profiles || !fs::is_directory(source / "drives") ||
            !fs::is_regular_file(source / "file_list.json") ||
            !fs::is_regular_file(source / "applications.json"))
            throw std::runtime_error("Invalid or incomplete assigned Live Sandbox profile: " + text);
        return {source, std::move(checks)};
    }
    return {};
}
}
