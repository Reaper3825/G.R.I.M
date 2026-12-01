#pragma once
#include "MMO/Core/Registries/ToolRegistry.hpp"
#include "world_resource_actions.hpp"
#include <map>
#include <set>
#include <nlohmann/json.hpp>
#include <sstream>

namespace GRIM::WorldLab {
// Only the worker's native catalog actions supply scope. Entry identity comes
// from the page this client previously obtained from the host.
inline void resolveResourceCatalogObservation(nlohmann::json& state,
    const std::set<std::string>& bindings, std::map<std::string, nlohmann::json>& pages) {
    const auto visible = state.value("open_resource_catalogs", nlohmann::json::object());
    state.erase("open_resource_catalogs");
    std::erase_if(pages, [&](const auto& item) { return !visible.contains(item.first); });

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
                pages.insert_or_assign(entity, result.data);
                state["resource_catalog"] = std::move(result.data);
            } else {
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

    for (const auto& [entity, page] : pages)
        appendCatalogCommands(state.at("admissible_commands"), page, visible.at(entity).get<std::string>(), "examine");
}

// Shared host projection for tool catalog opening and entry inspection.
inline void resolveHostObservation(nlohmann::json& response) {
    if (!response.value("ok", false) || !response.contains("result")) return;
    auto& result = response.at("result");
    if (!result.contains("state")) return;
    auto& state = result.at("state");
    if (!state.contains("observation_request")) return;
    const auto request = state.at("observation_request");
    state.erase("observation_request");
    if (request.at("provider") == "tool_details") {
        const auto id = request.at("tool_id").get<std::string>();
        const auto tool = MMO::ToolRegistry::instance().getTool(id);
        std::ostringstream text;
        if (!tool || tool->tool_id != id || tool->usage_type != MMO::ToolUsage::Model) {
            text << "This tool is no longer available in the catalog.";
            state["observation_error"] = "Tool unavailable";
        } else {
            auto parameters = nlohmann::json::array();
            text << tool->tool_id << '\n' << tool->description << "\n\nTool usage: " << tool->usage;
            if (tool->argument_format == "json")
                text << "\nCall format: " << tool->tool_id << " followed by a JSON arguments object.";
            if (!tool->parameters.empty()) text << "\n\nArguments:";
            for (const auto& parameter : tool->parameters) {
                parameters.push_back({{"name", parameter.name}, {"type", parameter.type},
                    {"description", parameter.description}, {"required", parameter.required}});
                text << "\n" << parameter.name << (parameter.required ? " (required): " : " (optional): ")
                     << parameter.description;
            }
            state["tool_details"] = {{"entity_id", request.at("entity_id")}, {"tool_id", tool->tool_id},
                {"description", tool->description}, {"usage", tool->usage}, {"parameters", std::move(parameters)}};
        }
        if (state.contains("location_path")) text << "\n\nLOCATION: " << state.at("location_path").get<std::string>();
        state["feedback"] = text.str();
        return;
    }
    if (request.at("provider") != "tool_catalog") {
        state["feedback"] = "Observation provider unavailable.";
        state["observation_error"] = "Unknown host observation provider";
        return;
    }
    auto entries = nlohmann::json::array();
    std::ostringstream text;
    text << "Tool catalog:\n";
    for (const auto& tool : MMO::ToolRegistry::instance().getModelTools()) {
        const auto summary = tool.short_description.empty()
            ? "Short description unavailable for this registered tool" : tool.short_description;
        entries.push_back({{"tool_id", tool.tool_id},
            {"name", tool.display_name.empty() ? tool.tool_id : tool.display_name},
            {"short_description", summary}});
        text << tool.tool_id << " - " << summary << '\n';
    }
    if (entries.empty()) text << "No model tools are currently available.\n";
    state["tool_catalog"] = {{"entity_id", request.at("entity_id")}, {"tools", std::move(entries)}};
    if (state.contains("location_path")) text << "\nLOCATION: " << state.at("location_path").get<std::string>();
    state["feedback"] = text.str();
}
}
