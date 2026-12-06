// Tool metadata shared by registration, discovery, and policy consumers.
// Independent of ToolRegistry and host/plugin execution interfaces.
#pragma once

#include <cstdint>
#include <cctype>
#include <optional>
#include <string>
#include <vector>

namespace GRIM::MMO {

// Intended consumer, independent of effects and provider.
enum class ToolUsage : uint32_t {
    Debug = 0,  // Developer diagnostics and manual inspection.
    Model = 1,  // Capabilities exposed to the model.
    System = 2, // Host-controlled operations.
    Ignore = 3  // Retained registration excluded from model discovery.
};
constexpr bool validToolUsage(ToolUsage usage) {
    return usage == ToolUsage::Debug || usage == ToolUsage::Model ||
           usage == ToolUsage::System || usage == ToolUsage::Ignore;
}
constexpr const char* toolUsageName(ToolUsage usage) {
    switch (usage) {
        case ToolUsage::Debug: return "Debug";
        case ToolUsage::Model: return "Model";
        case ToolUsage::System: return "System";
        case ToolUsage::Ignore: return "Ignore";
    }
    return "Unknown";
}

// =========================================================
// ToolParameter — describes one parameter of a tool
// =========================================================
struct ToolParameter {
    std::string name;
    std::string type;           // "string", "file", "app", "number", "path", "url", etc.
    std::string description;
    bool        required = false;
};

// Binds one world entity to the handler's JSON identity arguments.
struct ToolResourceBinding {
    std::string kind;
    std::string id_argument;
    std::string runtime_argument;
    std::string id_prefix;
    bool across_providers = false;
};

enum class WorldArgumentType { None, Value, Entity };

constexpr const char* worldArgumentTypeName(WorldArgumentType type) {
    switch (type) {
        case WorldArgumentType::None: return "none";
        case WorldArgumentType::Value: return "value";
        case WorldArgumentType::Entity: return "entity";
    }
    return "unknown";
}

// =========================================================
// ToolDescriptor — the canonical per-tool record
//
// Fields from MMO plan Section "Unified ToolRegistry":
//   tool_id, display_name, version,
//   description, usage, category,
//   needs_confirmation, argument_schema, preconditions,
//   aliases, keywords, capability_tags, success_stats.
// =========================================================
struct ToolDescriptor {
    // Identity
    std::string           tool_id;          // stable canonical identifier
    std::string           display_name;
    std::string           version;          // semver or monotonic counter

    // Documentation
    std::string           description;
    std::string           short_description; // Authored 5-12 word catalog summary; empty for legacy tools.
    std::string           usage; // Model-facing action label/template, independent of usage_type.
    std::optional<ToolResourceBinding> resource_binding;
    std::optional<WorldArgumentType> world_argument_type;
    bool world_value_optional = false;
    std::optional<std::string> sandbox_usage; // Empty disables the tool in Sandbox; a template supplies JSON/value arguments.
    std::string           category;         // "action", "information", "system", "ui"

    // Policy
    ToolUsage             usage_type = ToolUsage::Model;
    bool                  needs_confirmation = false;
    bool                  is_informational   = true;

    // Arguments
    std::string argument_format = "raw_text";
    std::string argument_schema_json;
    std::vector<ToolParameter> parameters;
    std::vector<std::string>   preconditions;

    // Lookup and discovery
    std::vector<std::string> aliases;
    std::vector<std::string> keywords;
    std::vector<std::string> capability_tags;

    // Stats
    int                   usage_count   = 0;
    int                   success_count = 0;
    int                   failure_count = 0;
    float                 success_rate  = 1.0f;

    // Existing resource bindings already opt the tool into the world.
    std::optional<WorldArgumentType> worldArgumentType() const {
        if (world_argument_type) return world_argument_type;
        if (resource_binding) return WorldArgumentType::Entity;
        return std::nullopt;
    }

    bool isWorldVerb() const {
        return usage_type == ToolUsage::Model && worldArgumentType().has_value();
    }
};

inline bool validWorldVerb(const ToolDescriptor& tool) {
    const auto type = tool.worldArgumentType();
    if (tool.sandbox_usage && !tool.sandbox_usage->empty()) {
        const auto& usage = *tool.sandbox_usage;
        if (!type || !usage.starts_with(tool.tool_id + ' ') || usage.size() > 512 ||
            usage.find_first_not_of(" \t", tool.tool_id.size() + 1) == std::string::npos ||
            usage.find_first_of("\r\n\0", 0, 3) != std::string::npos) return false;
    }
    if (tool.world_value_optional && type != WorldArgumentType::Value) return false;
    if (!type) return true;
    if (tool.tool_id.empty() || tool.tool_id.find_first_of(" \t\r\n\v\f") != std::string::npos ||
        tool.tool_id.find('\0') != std::string::npos) return false;
    if (*type == WorldArgumentType::None || *type == WorldArgumentType::Value) {
        if (tool.resource_binding || (tool.argument_format != "raw_text" && tool.argument_format != "json")) return false;
        if (*type == WorldArgumentType::None) return true;
        const auto prefix = tool.tool_id + ' ';
        return tool.usage.compare(0, prefix.size(), prefix) == 0 && tool.usage.size() <= 512 &&
            tool.usage.find_first_not_of(" \t", prefix.size()) != std::string::npos &&
            tool.usage.find_first_of("\r\n\0", 0, 3) == std::string::npos;
    }
    if (*type != WorldArgumentType::Entity || !tool.resource_binding) return false;

    const auto& target = *tool.resource_binding;
    const auto validText = [](const std::string& value) {
        return value.size() <= 256 && value.find_first_of("\r\n\0", 0, 3) == std::string::npos;
    };
    if (tool.argument_format != "json" || target.kind.empty() || !validText(target.kind)) return false;
    if (target.id_argument.empty())
        return target.runtime_argument.empty() && target.id_prefix.empty() && !target.across_providers;
    return !target.runtime_argument.empty() && target.id_argument != target.runtime_argument &&
        validText(target.id_argument) && validText(target.runtime_argument) && validText(target.id_prefix);
}

inline bool validToolShortDescription(const std::string& text) {
    if (text.empty()) return true; // Legacy and third-party metadata may omit it.
    if (text.size() > 512 || text.find_first_of("\r\n\0", 0, 3) != std::string::npos) return false;
    size_t words = 0;
    bool inWord = false;
    for (unsigned char c : text) {
        if (std::isspace(c)) inWord = false;
        else if (!inWord) { ++words; inWord = true; }
    }
    return words >= 5 && words <= 12;
}

} // namespace GRIM::MMO
