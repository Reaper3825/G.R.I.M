#pragma once
#include "world_document.hpp"
#include "resources/models/GRIM-text/Shared/Goal/GoalContract.hpp"
#include <functional>
#include <optional>
#include <future>

namespace GRIM::WorldLab {
struct PreviewTokenResult {
    std::optional<int> count;
    std::string error;
};
struct GoalAccess {
    std::function<std::vector<nlohmann::json>(const std::string&)> list;
    // Registry metadata and exact ID lookup avoid the Goal search result limit.
    std::function<nlohmann::json()> registry;
    std::function<nlohmann::json(const std::string&)> byId;
    std::function<std::string(const nlohmann::json&)> renderInput;
    std::function<std::future<PreviewTokenResult>(std::string)> countPreviewTokens;
};
} // namespace GRIM::WorldLab
