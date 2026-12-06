#pragma once
#include "world_action_binding.hpp"
#include "MMO/Core/Registries/ProviderRegistry.hpp"
#include <algorithm>
#include <optional>
#include <span>
#include <sstream>
#include <string_view>
#include <utility>

namespace GRIM::WorldLab {

inline constexpr auto applicationCatalogKind = "application.catalog";
inline constexpr auto applicationCatalogId = "application_catalog";
inline constexpr auto applicationProviderName = "Application Plugin";

struct WorldResourceAction {
    GrimResourceOperation operation;
    std::string provider;
    std::string instance;
    std::string target;
    std::string parent;
    uint64_t runtime = 0;
    size_t offset = 0;
};

struct WorldResourceResult {
    nlohmann::json data;
    std::string feedback;
};

inline WorldResourceResult performWorldAction(const WorldResourceAction& action) {
    constexpr auto unavailable = "This resource is unavailable or has changed. Reopen the catalog.";
    try {
        const GrimResourceQuery query{.operation = action.operation, .resource_id = action.target.c_str(),
            .parent_id = action.parent.empty() ? nullptr : action.parent.c_str(),
            .runtime_id = action.runtime, .offset = action.offset};
        auto result = MMO::ProviderRegistry::instance().resources().read(action.provider, action.instance, query);
        if (!result.is_object()) return {{}, unavailable};
        auto resource = result.at("resource").get<MMO::ResourceDescriptor>();
        if (resource.resource_id != action.target || resource.parent_id != action.parent ||
            (action.runtime && resource.runtime_id != action.runtime)) return {{}, unavailable};
        if (action.operation == GRIM_RESOURCE_OPEN) result["offset"] = action.offset;

        const auto providerFeedback = result.value("model_feedback", std::string{});
        std::ostringstream feedback;
        feedback << (providerFeedback.empty() ? resource.name : providerFeedback);
        if (resource.kind == applicationCatalogKind) {
            const auto total = resource.state.at("total").get<size_t>();
            feedback << "\nDiscovered applications: " << total;
            if (!resource.state.value("complete", true)) {
                feedback << "\nDiscovery incomplete.";
                for (const auto& error : resource.state.at("errors")) {
                    feedback << "\n- " << error.at("backend").get<std::string>() << ": "
                             << error.at("message").get<std::string>();
                    if (error.value("retained_previous", false)) feedback << " (showing previous results)";
                }
            }
            if (action.operation == GRIM_RESOURCE_OPEN) {
                const auto& entries = result.at("entries");
                if (!entries.is_array()) return {{}, unavailable};
                for (const auto& entry : entries)
                    feedback << '\n' << entry.at("name").get<std::string>() << " ("
                             << entry.at("resource_id").get<std::string>() << ')';
            } else {
                feedback << "\nOpen the catalog to browse applications.";
            }
        } else if (resource.kind == "application") {
            feedback << "\nApplication ID (resource_id): " << resource.resource_id
                     << "\nRuntime ID (runtime_id): " << resource.runtime_id;
            const auto sources = resource.state.value("sources", std::vector<std::string>{});
            if (!sources.empty()) {
                feedback << "\nDiscovered by: " << sources.front();
                for (size_t i = 1; i < sources.size(); ++i) feedback << ", " << sources[i];
            }
            if (providerFeedback.empty()) feedback << "\nRunning status: " << resource.state.value("running_state", "unknown");
        } else {
            feedback << '\n' << resource.state.dump(2);
        }
        return {std::move(result), feedback.str()};
    } catch (const std::exception&) {
        return {{}, unavailable};
    }
}

struct WorldToolCatalogAction {
    GrimResourceOperation operation;
    // A supplied scope is the live session's snapshot. TextWorld reads the registry.
    std::optional<std::span<const MMO::ToolDescriptor>> liveTools;
    std::string_view toolId;
    std::string_view heading = "Tool catalog";
    MMO::ToolExecutionMode mode = MMO::ToolExecutionMode::Production;
};

inline WorldResourceResult inspectWorldTool(const MMO::ToolDescriptor& tool) {
    const auto type = *tool.worldArgumentType();
    const auto usage = tool.resource_binding ? tool.tool_id + " <" + tool.resource_binding->kind + '>' : tool.usage;
    std::ostringstream feedback;
    feedback << tool.tool_id << '\n' << tool.description << "\n\nWorld action: " << usage;
    if (type == MMO::WorldArgumentType::Value && tool.argument_format == "json" && !tool.argument_schema_json.empty())
        feedback << "\nJSON argument schema: " << tool.argument_schema_json;
    for (const auto& precondition : tool.preconditions) feedback << "\nRequires: " << precondition;
    if (tool.needs_confirmation) feedback << "\nTool policy calls for user confirmation.";
    nlohmann::json data{{"tool_id", tool.tool_id}, {"description", tool.description}, {"usage", usage},
        {"world_argument_type", MMO::worldArgumentTypeName(type)}, {"needs_confirmation", tool.needs_confirmation},
        {"preconditions", tool.preconditions}};
    if (tool.resource_binding) data["target_kind"] = tool.resource_binding->kind;
    if (tool.world_value_optional) data["world_value_optional"] = true;
    return {std::move(data), feedback.str()};
}

inline WorldResourceResult performWorldAction(const WorldToolCatalogAction& action) {
    if (action.operation == GRIM_RESOURCE_OPEN) {
        const auto registered = action.liveTools ? std::vector<MMO::ToolDescriptor>{}
                                                 : MMO::ToolRegistry::instance().getModelTools();
        const auto tools = action.liveTools.value_or(std::span<const MMO::ToolDescriptor>(registered));
        auto entries = nlohmann::json::array();
        std::ostringstream feedback;
        feedback << action.heading << ":\n";
        for (const auto& tool : tools) {
            if (!worldVerbForMode(tool, action.mode)) continue;
            const auto& summary = tool.short_description.empty()
                ? (action.liveTools ? tool.description : "Short description unavailable for this registered tool")
                : tool.short_description;
            entries.push_back({{"tool_id", tool.tool_id},
                {"name", tool.display_name.empty() ? tool.tool_id : tool.display_name},
                {"short_description", summary}});
            feedback << (tool.worldArgumentType() == MMO::WorldArgumentType::Value ? tool.usage : tool.tool_id)
                     << " - " << summary << '\n';
        }
        if (entries.empty()) {
            feedback << (action.mode == MMO::ToolExecutionMode::Sandbox
                ? "No Sandbox tools are currently available.\n" : "No model tools are currently available.\n");
        }
        return {{{"tools", std::move(entries)}}, feedback.str()};
    }

    constexpr auto unavailable = "This tool is no longer available in the catalog.";
    if (action.operation != GRIM_RESOURCE_INSPECT) return {{}, unavailable};
    if (action.liveTools) {
        const auto tool = std::find_if(action.liveTools->begin(), action.liveTools->end(), [&](const auto& item) {
            return item.tool_id == action.toolId && worldVerbForMode(item, action.mode);
        });
        if (tool == action.liveTools->end()) return {{}, unavailable};
        return inspectWorldTool(*tool);
    }

    const auto tool = MMO::ToolRegistry::instance().getTool(std::string(action.toolId));
    if (!tool || tool->tool_id != action.toolId || !tool->isWorldVerb())
        return {{}, unavailable};
    return inspectWorldTool(*tool);
}

inline std::optional<std::pair<std::string, uint64_t>> catalogEntry(const nlohmann::json& page,
                                                                    const std::string& key) {
    if (!page.is_object()) return {};
    const auto name = foldResourceName(key);
    std::optional<std::pair<std::string, uint64_t>> match;
    for (const auto& entry : page.at("entries")) {
        const auto id = entry.at("resource_id").get<std::string>();
        const auto runtime = entry.at("runtime_id").get<uint64_t>();
        if (foldResourceName(id) == name) return std::pair{id, runtime};
        if (foldResourceName(entry.at("name").get<std::string>()) != name) continue;
        if (match) {
            // A canonical ID can still disambiguate entries later in the page.
            match->second = 0;
        } else {
            match = std::pair{id, runtime};
        }
    }
    return match && match->second ? match : std::nullopt;
}

inline void appendCatalogEntities(std::vector<MMO::RegisteredResource>& entities,
                                  const nlohmann::json& page, const MMO::ProviderDescriptor& provider) {
    if (!page.is_object() || page.at("provider_instance") != provider.instance) return;
    const auto parent = page.at("resource").at("resource_id").get<std::string>();
    for (const auto& entry : page.at("entries")) {
        MMO::ResourceDescriptor resource;
        resource.kind = entry.value("kind", std::string{});
        if (resource.kind.empty()) continue;
        resource.resource_id = entry.at("resource_id").get<std::string>();
        resource.name = entry.at("name").get<std::string>();
        resource.parent_id = parent;
        resource.runtime_id = entry.at("runtime_id").get<uint64_t>();
        entities.push_back({std::move(resource), provider});
    }
}

inline bool catalogPageCurrent(const nlohmann::json& page, const std::string& provider) {
    const auto& root = page.at("resource");
    const auto id = root.at("resource_id").get<std::string>();
    const GrimResourceQuery query{.operation = GRIM_RESOURCE_OPEN, .resource_id = id.c_str(),
        .runtime_id = root.at("runtime_id").get<uint64_t>(), .offset = page.at("offset").get<size_t>()};
    try {
        const auto current = MMO::ProviderRegistry::instance().resources().read(
            provider, page.at("provider_instance").get<std::string>(), query);
        return current.is_object() && current.at("entries") == page.at("entries") &&
            current.at("next_offset") == page.at("next_offset");
    } catch (const std::exception&) {
        return false;
    }
}

inline std::string catalogInspectCommand(const nlohmann::json& entry, const std::string& name,
                                         std::string_view inspectVerb) {
    return std::string(inspectVerb) + " " + entry.at("resource_id").get<std::string>() + " in " + name;
}

inline void appendCatalogPageGuidance(WorldResourceResult& result, const std::string& name,
                                      std::string_view inspectVerb) {
    if (!result.data.is_object()) return;
    const auto& entries = result.data.at("entries");
    if (!entries.empty()) {
        const auto command = catalogInspectCommand(entries.front(), name, inspectVerb);
        if (command.size() <= 512) result.feedback += "\n\nTo inspect an entry, use " + command;
    }
    if (!result.data.at("next_offset").is_null()) result.feedback += "\nFor more applications, use next " + name;
}

inline void appendCatalogCommands(nlohmann::json& commands, const nlohmann::json& page,
                                  const std::string& name, std::string_view inspectVerb) {
    if (!page.is_object()) return;
    for (const auto& entry : page.at("entries")) {
        auto command = catalogInspectCommand(entry, name, inspectVerb);
        if (command.size() <= 512) commands.push_back(std::move(command));
    }
    if (!page.at("next_offset").is_null()) commands.push_back("next " + name);
}

} // namespace GRIM::WorldLab
