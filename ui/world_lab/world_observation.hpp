#pragma once
#include "world_application_feedback.hpp"
#include "world_resource_actions.hpp"
#include <map>
#include <set>
#include <nlohmann/json.hpp>

namespace GRIM::WorldLab {
struct AuthoredResourceReference {
    std::string kind, key, name;
};

inline std::map<std::string, AuthoredResourceReference> authoredResourceBindings(const nlohmann::json& document) {
    std::map<std::string, AuthoredResourceReference> bindings;
    for (const auto& entity : document.at("entities")) {
        const auto name = entity.at("name").get<std::string>();
        const auto id = entity.at("id").get<std::string>();
        if (const auto binding = entity.find("resource_binding"); binding != entity.end()) {
            bindings.emplace(id, AuthoredResourceReference{binding->at("type").get<std::string>(),
                binding->at("key").get<std::string>(), name});
        } else if (entity.value("open_provider", std::string{}) == applicationCatalogId) {
            bindings.emplace(id, AuthoredResourceReference{applicationCatalogKind, applicationCatalogId, name});
        }
    }
    return bindings;
}

inline std::vector<MMO::RegisteredResource> resolveAuthoredResources(nlohmann::json& state,
    const std::map<std::string, AuthoredResourceReference>& bindings) {
    const auto visible = state.value("visible_authored_resources", std::vector<std::string>{});
    state.erase("visible_authored_resources");
    if (visible.empty()) return {};

    const auto snapshot = MMO::ProviderRegistry::instance().snapshot();
    std::vector<MMO::RegisteredResource> entities;
    for (const auto& id : visible) {
        const auto binding = bindings.find(id);
        if (binding == bindings.end()) continue;
        const auto& reference = binding->second;
        const auto suffix = ':' + reference.key;
        std::optional<MMO::RegisteredResource> selected;
        bool ambiguous = false;
        for (const auto& group : snapshot.providers) {
            for (const auto& resource : group.resources) {
                if (resource.kind != reference.kind || (resource.resource_id != reference.key &&
                    (reference.key.find(':') != std::string::npos || !resource.resource_id.ends_with(suffix)))) continue;
                if (selected) { ambiguous = true; break; }
                selected = MMO::RegisteredResource{resource, group.provider};
            }
            if (ambiguous) break;
        }
        if (!selected || ambiguous) continue;
        selected->name = reference.name;
        entities.push_back(std::move(*selected));
    }
    return entities;
}

inline bool sameWorldResource(const MMO::RegisteredResource& a, const MMO::RegisteredResource& b) {
    return a.provider.instance == b.provider.instance && a.resource_id == b.resource_id &&
        a.runtime_id == b.runtime_id && a.kind == b.kind;
}

inline void discardChangedCatalogPages(std::map<std::string, nlohmann::json>& pages) {
    std::erase_if(pages, [](const auto& item) {
        return !catalogPageCurrent(item.second, applicationProviderName);
    });
}

inline std::vector<MMO::RegisteredResource> resourceCatalogEntities(
    const std::map<std::string, nlohmann::json>& pages) {
    std::vector<MMO::RegisteredResource> entities;
    for (const auto& [_, page] : pages) {
        const MMO::ProviderDescriptor provider{.name = applicationProviderName,
            .instance = page.at("provider_instance").get<std::string>()};
        appendCatalogEntities(entities, page, provider);
    }
    std::set<std::pair<std::string, std::string>> identities;
    std::erase_if(entities, [&](const auto& entity) {
        return !identities.emplace(entity.provider.instance, worldEntityReference(entity)).second;
    });
    return entities;
}

// Only the worker's native catalog actions supply scope. Entry identity comes
// from the page this client previously obtained from the host.
inline nlohmann::json resolveResourceCatalogObservation(nlohmann::json& state,
    const std::set<std::string>& bindings, std::map<std::string, nlohmann::json>& pages) {
    auto visible = state.value("open_resource_catalogs", nlohmann::json::object());
    state.erase("open_resource_catalogs");
    std::erase_if(pages, [&](const auto& item) {
        return !bindings.contains(item.first) || !visible.contains(item.first);
    });
    discardChangedCatalogPages(pages);

    if (state.contains("observation_request") &&
        state.at("observation_request").at("provider") == applicationCatalogId) {
        const auto request = state.at("observation_request");
        state.erase("observation_request");
        const auto entity = request.at("entity_id").get<std::string>();
        const auto operation = request.at("action").get<std::string>();
        const bool inScope = bindings.contains(entity) && visible.contains(entity);
        WorldResourceResult result{{}, "Open the catalog and select an entry from its current page."};
        WorldResourceAction action{.operation = GRIM_RESOURCE_INSPECT,
            .provider = applicationProviderName, .target = applicationCatalogId};
        if (operation == "inspect_catalog" && bindings.contains(entity)) {
            result = performWorldAction(action);
        } else if (operation == "open" && inScope) {
            action.operation = GRIM_RESOURCE_OPEN;
            result = performWorldAction(action);
        } else if (inScope) {
            if (const auto page = pages.find(entity); page != pages.end()) {
                action.instance = page->second.at("provider_instance").get<std::string>();
                if (operation == "next" && !page->second.at("next_offset").is_null()) {
                    action.operation = GRIM_RESOURCE_OPEN;
                    action.runtime = page->second.at("resource").at("runtime_id").get<uint64_t>();
                    action.offset = page->second.at("next_offset").get<size_t>();
                    result = performWorldAction(action);
                } else if (operation == "inspect_entry") {
                    if (const auto entry = catalogEntry(page->second, request.at("entry").get<std::string>())) {
                        action.target = entry->first;
                        action.runtime = entry->second;
                        action.parent = applicationCatalogId;
                        result = performWorldAction(action);
                    }
                }
            }
        }
        if (result.data.is_object()) {
            result.data["entity_id"] = entity;
            if (action.operation == GRIM_RESOURCE_OPEN) {
                const auto& name = visible.at(entity).get_ref<const std::string&>();
                state["model_feedback"] = modelApplicationCatalogFeedback(result.data, name);
                appendCatalogPageGuidance(result, name);
                pages.insert_or_assign(entity, result.data);
                state["resource_catalog"] = std::move(result.data);
            } else {
                if (const auto feedback = result.data.find("model_feedback"); feedback != result.data.end() && feedback->is_string())
                    state["model_feedback"] = *feedback;
                else state["model_feedback"] = modelApplicationCatalogFeedback(result.data, {});
                state["resource_inspection"] = std::move(result.data);
            }
        } else {
            if (operation == "open" || operation == "next") pages.erase(entity);
            state["observation_error"] = "Resource unavailable";
        }
        if (state.contains("location_path"))
            result.feedback += "\n\nLOCATION: " + state.at("location_path").get<std::string>();
        state["feedback"] = std::move(result.feedback);
    }

    return visible;
}

inline void applyHostActionObservation(nlohmann::json& state, nlohmann::json action) {
    state["feedback"] = std::move(action.at("feedback"));
    state.erase("model_feedback");
    if (const auto found = action.find("model_feedback"); found != action.end()) {
        state["model_feedback"] = std::move(*found);
        action.erase(found);
    }
    action.erase("feedback");
    action.erase("message");
    state["host_action"] = std::move(action);
}

inline void projectResourceCatalogActions(nlohmann::json& state, const nlohmann::json& visible,
    const std::map<std::string, nlohmann::json>& pages, std::span<const MMO::RegisteredTool> verbs,
    std::span<const MMO::RegisteredResource> entities) {
    auto& commands = state.at("admissible_commands");
    for (const auto& [entity, page] : pages) {
        const auto name = visible.at(entity).get<std::string>();
        appendCatalogCommands(commands, page, name);
    }
    auto actions = state.value("done", false) ? std::vector<std::string>{} : worldActionCommands(verbs, entities);
    for (const auto& action : actions) commands.push_back(action);
    if (!state.value("done", false)) {
        const auto templates = worldValueActionUsages(verbs);
        if (!templates.empty()) state["world_action_templates"] = templates;
    }
    state["resource_entities"] = nlohmann::json::array();
    for (const auto& entity : entities) state["resource_entities"].push_back(entity);
    state["resource_actions"] = std::move(actions);
}

// Adapt the existing TextWorld catalog messages to the host actions.
inline void resolveToolCatalogObservation(nlohmann::json& state,
    std::optional<std::span<const MMO::ToolDescriptor>> tools = std::nullopt,
    MMO::ToolExecutionMode mode = MMO::ToolExecutionMode::Production) {
    if (!state.contains("observation_request")) return;
    const auto request = state.at("observation_request");
    state.erase("observation_request");
    const auto& provider = request.at("provider");
    const bool inspect = provider == "tool_details";
    if (!inspect && provider != "tool_catalog") {
        state["feedback"] = "Observation provider unavailable.";
        state["observation_error"] = "Unknown host observation provider";
        return;
    }

    const auto toolId = inspect ? request.at("tool_id").get<std::string>() : std::string{};
    auto result = performWorldAction(WorldToolCatalogAction{
        .operation = inspect ? GRIM_RESOURCE_INSPECT : GRIM_RESOURCE_OPEN, .liveTools = tools,
        .toolId = toolId, .mode = mode});
    if (result.data.is_object()) {
        result.data["entity_id"] = request.at("entity_id");
        state[inspect ? "tool_details" : "tool_catalog"] = std::move(result.data);
    } else {
        state["observation_error"] = "Tool unavailable";
    }
    if (state.contains("location_path"))
        result.feedback += (inspect ? "\n\nLOCATION: " : "\nLOCATION: ") +
            state.at("location_path").get<std::string>();
    state["feedback"] = std::move(result.feedback);
}
}
