#pragma once
#include "world_action_binding.hpp"
#include "world_tool_feedback.hpp"
#include "MMO/Core/Registries/ToolRegistry.hpp"

namespace GRIM::WorldLab {
class WorldToolDispatch {
public:
    static std::vector<MMO::RegisteredTool> roster(MMO::ToolExecutionMode mode) {
        auto tools = MMO::ToolRegistry::instance().getRegisteredTools(mode);
        std::erase_if(tools, [mode](const auto& tool) { return !worldVerbForMode(tool, mode); });
        return tools;
    }

    static nlohmann::json execute(const std::string& command, uint64_t actionId,
                                  std::span<const MMO::RegisteredResource> entities = {},
                                  std::string_view providerInstance = {},
                                  MMO::ToolExecutionMode mode = MMO::ToolExecutionMode::Production,
                                  const std::string& sandboxRoot = {}) {
        if (command.empty() || command.size() > 512 ||
            command.find_first_of("\r\n\0", 0, 3) != std::string::npos)
            return {{"action_id", actionId}, {"status", "failed"},
                    {"feedback", "Enter one world action of at most 512 bytes."}};

        const std::string id(worldVerbId(command));
        const auto start = command.find_first_not_of(" \t", id.size());
        const auto argument = start == std::string::npos ? std::string_view{} : std::string_view(command).substr(start);
        const auto bind = [&](const MMO::RegisteredTool& tool, std::string& arguments) -> std::string {
            if (!worldVerbForMode(tool, mode) ||
                (!providerInstance.empty() && tool.provider.instance != providerInstance)) {
                return "The registered world verb is unavailable.";
            }
            const auto type = *tool.worldArgumentType();
            switch (type) {
                case MMO::WorldArgumentType::None:
                    if (!argument.empty()) return worldToolUsageFeedback("This verb takes no argument.", tool.tool_id);
                    [[fallthrough]];
                case MMO::WorldArgumentType::Value:
                    if (argument.empty()) {
                        if (type == MMO::WorldArgumentType::Value && !tool.world_value_optional)
                            return worldToolUsageFeedback("This verb requires a value.", tool.tool_id);
                        if (tool.argument_format == "json") arguments = "{}";
                    } else {
                        if (tool.argument_format == "json" && !nlohmann::json::accept(argument))
                            return worldToolUsageFeedback("Enter a valid JSON value for this verb.", tool.tool_id);
                        arguments = argument;
                    }
                    break;
                case MMO::WorldArgumentType::Entity: {
                    const auto* target = resolveWorldActionTarget(tool, entities, argument, mode);
                    if (!target) return "Target is unavailable or ambiguous. Choose an available action on a visible resource.";
                    arguments = worldActionArguments(*tool.resource_binding, *target).dump();
                    break;
                }
            }
            return {};
        };
        const auto result = MMO::ToolRegistry::instance().invokeBound(id, bind,
            {.mode = mode, .require_canonical_model = true, .wait_for_completion = true, .sandbox_root = sandboxRoot});
        const auto& status = result.at("status");
        const auto& payload = result.at("payload");
        nlohmann::json output = {{"action_id", actionId}, {"tool_id", id}, {"status", status},
                                 {"feedback", worldToolFeedback(result)}};
        if (status == "completed") {
            output["payload"] = payload;
            if (mode == MMO::ToolExecutionMode::Sandbox) {
                if (const auto effects = result.find("effects"); effects != result.end())
                    output["effects"] = *effects;
            }
        }
        return output;
    }
};
}
