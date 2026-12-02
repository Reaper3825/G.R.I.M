#pragma once
#include "world_action_binding.hpp"
#include "MMO/Core/Registries/ToolRegistry.hpp"
#include "MMO/Core/ToolResultJson.hpp"

namespace GRIM::WorldLab {
class WorldToolDispatch {
public:
    static nlohmann::json execute(const std::string& command, uint64_t actionId,
                                  uint64_t revision, std::span<const MMO::RegisteredResource> entities = {},
                                  std::string_view providerInstance = {}) {
        auto& registry = MMO::ToolRegistry::instance();
        nlohmann::json output = {{"action_id", actionId}, {"status", "failed"},
                                 {"feedback", MMO::formatToolResult(nullptr)},
                                 {"message", "Enter one resource action of at most 512 bytes."}};
        if (command.empty() || command.size() > 512 ||
            command.find_first_of("\r\n\0", 0, 3) != std::string::npos)
            return output;

        const auto space = command.find(' ');
        const auto id = command.substr(0, space);
        output["tool_id"] = id;
        const auto tool = registry.getTool(id);
        if (!tool || tool->tool_id != id || tool->usage_type != MMO::ToolUsage::Model || !tool->resource_binding ||
            (!providerInstance.empty() && tool->provider.instance != providerInstance)) {
            output["message"] = "The registered resource verb is unavailable.";
            return output;
        }

        const auto start = space == std::string::npos ? space : command.find_first_not_of(' ', space);
        const auto targetText = start == std::string::npos ? std::string_view{} : std::string_view(command).substr(start);
        const auto* target = resolveWorldActionTarget(*tool, entities, targetText);
        if (!target) {
            constexpr auto unavailable = "Target is unavailable or ambiguous. Choose an available action on a visible resource.";
            output["message"] = unavailable;
            output["feedback"] = MMO::formatToolResult(nlohmann::json{{"error", unavailable}});
            return output;
        }

        const auto result = registry.invoke(id, worldActionArguments(*tool->resource_binding, *target).dump(),
            {.expected_registry_version = revision, .require_canonical_model = true, .wait_for_completion = true});
        output["status"] = result.at("status");
        const auto message = result.find("message");
        output["message"] = message != result.end() && message->is_string() ? *message : nlohmann::json("");
        output["feedback"] = MMO::formatToolResult(result.at("payload"));
        return output;
    }
};
}
