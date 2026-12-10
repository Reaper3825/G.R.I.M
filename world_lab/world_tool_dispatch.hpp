#pragma once
#include "world_action_binding.hpp"
#include "world_application_feedback.hpp"
#include "MMO/Core/Registries/ToolRegistry.hpp"
#include "MMO/Core/ToolResultJson.hpp"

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
        auto& registry = MMO::ToolRegistry::instance();
        nlohmann::json output = {{"action_id", actionId}, {"status", "failed"},
                                 {"feedback", MMO::formatToolResult(nullptr)},
                                 {"message", "Enter one world action of at most 512 bytes."}};
        if (command.empty() || command.size() > 512 ||
            command.find_first_of("\r\n\0", 0, 3) != std::string::npos)
            return output;

        const std::string id(worldVerbId(command));
        output["tool_id"] = id;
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
                    if (!argument.empty()) return "This verb takes no argument.";
                    [[fallthrough]];
                case MMO::WorldArgumentType::Value:
                    if (argument.empty()) {
                        if (type == MMO::WorldArgumentType::Value && !tool.world_value_optional)
                            return "This verb requires a value.";
                        if (tool.argument_format == "json") arguments = "{}";
                    } else {
                        if (tool.argument_format == "json" && !nlohmann::json::accept(argument))
                            return "Enter a valid JSON value for this verb.";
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
        const auto result = registry.invokeBound(id, bind,
            {.mode = mode, .require_canonical_model = true, .wait_for_completion = true, .sandbox_root = sandboxRoot});
        output["status"] = result.at("status");
        if (mode == MMO::ToolExecutionMode::Sandbox && output.at("status") == "completed") {
            if (const auto effects = result.find("effects"); effects != result.end())
                output["effects"] = *effects;
        }
        const auto message = result.find("message");
        output["message"] = message != result.end() && message->is_string() ? *message : nlohmann::json("");
        const auto& payload = result.at("payload");
        if (output.at("status") == "completed") output["payload"] = payload;
        const auto error = result.find("error_code");
        if (error != result.end() && *error == "ERR_TOOL_ARGUMENT_BINDING")
            output["feedback"] = MMO::formatToolResult(nlohmann::json{{"error", output["message"]}});
        else
            output["feedback"] = payload.empty() && output["message"] != ""
                ? MMO::formatToolResult(nlohmann::json{{"message", output["message"]}})
                : MMO::formatToolResult(payload);
        if (const auto feedback = result.find("model_feedback"); feedback != result.end() && feedback->is_string())
            output["model_feedback"] = *feedback;
        else if (auto modelFeedback = modelApplicationToolFeedback(payload))
            output["model_feedback"] = std::move(*modelFeedback);
        return output;
    }
};
}
