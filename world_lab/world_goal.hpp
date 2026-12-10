#pragma once
#include "world_document.hpp"
#include "resources/models/GRIM-text/Shared/Goal/GoalContract.hpp"
#include <functional>

namespace GRIM::WorldLab {
struct GoalAccess {
    // Registry metadata and exact ID lookup avoid the Goal search result limit.
    std::function<nlohmann::json()> registry;
    std::function<nlohmann::json(const std::string&)> byId;
};
} // namespace GRIM::WorldLab
