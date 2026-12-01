#pragma once
#include "MMO/Core/Registries/ProviderRegistry.hpp"
#include <optional>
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

        std::ostringstream feedback;
        feedback << resource.name;
        if (action.operation == GRIM_RESOURCE_OPEN) {
            const auto& entries = result.at("entries");
            if (!entries.is_array()) return {{}, unavailable};
            feedback << " (" << result.at("total") << " entries)";
            if (!resource.state.value("complete", true))
                feedback << "\nDiscovery incomplete: " << resource.state.at("errors").dump();
            for (const auto& entry : entries)
                feedback << '\n' << entry.at("name").get<std::string>() << " ("
                         << entry.at("resource_id").get<std::string>() << ')';
            if (!result.at("next_offset").is_null()) feedback << "\nMore entries are available.";
        } else {
            feedback << '\n' << resource.state.dump(2);
        }
        return {std::move(result), feedback.str()};
    } catch (const std::exception&) {
        return {{}, unavailable};
    }
}

inline std::string foldCatalogName(std::string name) {
    for (auto& ch : name) if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
    return name;
}

inline std::optional<std::pair<std::string, uint64_t>> catalogEntry(const nlohmann::json& page,
                                                                    const std::string& key) {
    if (!page.is_object()) return {};
    const auto name = foldCatalogName(key);
    std::optional<std::pair<std::string, uint64_t>> match;
    for (const auto& entry : page.at("entries")) {
        const auto id = entry.at("resource_id").get<std::string>();
        const auto runtime = entry.at("runtime_id").get<uint64_t>();
        if (foldCatalogName(id) == name) return std::pair{id, runtime};
        if (foldCatalogName(entry.at("name").get<std::string>()) != name) continue;
        if (match) {
            // A canonical ID can still disambiguate entries later in the page.
            match->second = 0;
        } else {
            match = std::pair{id, runtime};
        }
    }
    return match && match->second ? match : std::nullopt;
}

inline void appendCatalogCommands(nlohmann::json& commands, const nlohmann::json& page,
                                  const std::string& name, std::string_view inspectVerb) {
    if (!page.is_object()) return;
    for (const auto& entry : page.at("entries")) {
        auto command = std::string(inspectVerb) + " " + entry.at("resource_id").get<std::string>() + " in " + name;
        if (command.size() <= 512) commands.push_back(std::move(command));
    }
    if (!page.at("next_offset").is_null()) commands.push_back("next " + name);
}

} // namespace GRIM::WorldLab
