#pragma once
#include "textworld_commands.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace GRIM::WorldLab {

inline const std::string& worldToolFeedback(const nlohmann::json& result) {
    const auto message = result.find("message");
    if (message == result.end() || !message->is_string() || message->get_ref<const std::string&>().empty())
        throw std::runtime_error("Tool result requires a nonempty feedback message.");
    return message->get_ref<const std::string&>();
}

inline std::string worldToolUsageFeedback(std::string message, std::string_view toolId) {
    return message + "\nUse " + TextWorldCommands::live().format("examine/resource", {toolId}) + " for usage.";
}

} // namespace GRIM::WorldLab
