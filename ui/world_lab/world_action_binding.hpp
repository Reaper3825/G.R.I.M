#pragma once
#include "MMO/Core/Descriptors/RegisteredResource.hpp"
#include "MMO/Core/Descriptors/RegisteredTool.hpp"
#include <cctype>
#include <map>
#include <set>
#include <span>
#include <string_view>

namespace GRIM::WorldLab {

inline std::string foldResourceName(std::string name) {
    for (auto& ch : name) if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
    return name;
}

inline std::string worldEntityReference(const MMO::RegisteredResource& entity) {
    return entity.resource_id + '@' + std::to_string(entity.runtime_id);
}

struct BoundWorldAction {
    const MMO::RegisteredResource* entity;
    std::string target;
};

inline std::vector<BoundWorldAction> bindWorldActions(const MMO::RegisteredTool& verb,
    std::span<const MMO::RegisteredResource> entities) {
    if (verb.usage_type != MMO::ToolUsage::Model || !verb.resource_binding) return {};

    std::vector<BoundWorldAction> actions;
    const auto& binding = *verb.resource_binding;
    std::map<std::string, size_t> names;
    std::set<std::string> references;
    for (const auto& entity : entities) {
        if ((!binding.across_providers && entity.provider.instance != verb.provider.instance) ||
            entity.kind != binding.kind || !entity.runtime_id ||
            !entity.resource_id.starts_with(binding.id_prefix) || entity.resource_id.size() <= binding.id_prefix.size()) continue;
        auto reference = worldEntityReference(entity);
        if (!references.insert(foldResourceName(reference)).second) continue;
        ++names[foldResourceName(entity.name)];
        actions.push_back({&entity, std::move(reference)});
    }
    for (auto& action : actions) {
        const auto& name = action.entity->name;
        const auto folded = foldResourceName(name);
        if (!name.empty() && !name.starts_with('{') && name.find_first_of("\r\n\0", 0, 3) == std::string::npos &&
            !std::isspace(static_cast<unsigned char>(name.front())) &&
            !std::isspace(static_cast<unsigned char>(name.back())) && verb.tool_id.size() + 1 + name.size() <= 512 &&
            names.at(folded) == 1 && !references.contains(folded)) action.target = name;
    }
    return actions;
}

inline nlohmann::json worldActionArguments(const MMO::ToolResourceBinding& binding,
    const MMO::RegisteredResource& entity) {
    if (binding.id_argument.empty()) return nlohmann::json::object();
    return {{binding.id_argument, entity.resource_id.substr(binding.id_prefix.size())},
            {binding.runtime_argument, entity.runtime_id}};
}

inline const MMO::RegisteredResource* resolveWorldActionTarget(const MMO::RegisteredTool& verb,
    std::span<const MMO::RegisteredResource> entities, std::string_view target) {
    const auto actions = bindWorldActions(verb, entities);
    const auto folded = foldResourceName(std::string(target));
    for (const auto& action : actions)
        if (foldResourceName(action.target) == folded ||
            foldResourceName(worldEntityReference(*action.entity)) == folded) return action.entity;

    return nullptr;
}

inline std::vector<std::string> worldActionCommands(std::span<const MMO::RegisteredTool> verbs,
    std::span<const MMO::RegisteredResource> entities, std::string_view resourceId = {}) {
    std::vector<std::string> commands;
    for (const auto& verb : verbs) {
        for (const auto& action : bindWorldActions(verb, entities)) {
            if (!resourceId.empty() && action.entity->resource_id != resourceId) continue;
            auto command = verb.tool_id + ' ' + action.target;
            if (command.size() <= 512) commands.push_back(std::move(command));
        }
    }
    return commands;
}

} // namespace GRIM::WorldLab
