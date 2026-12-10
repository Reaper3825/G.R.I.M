#pragma once
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace GRIM::WorldLab {

inline const std::string& worldToolFeedback(const nlohmann::json& result) {
    const auto message = result.find("message");
    if (message == result.end() || !message->is_string() || message->get_ref<const std::string&>().empty())
        throw std::runtime_error("Tool result requires a nonempty feedback message.");
    return message->get_ref<const std::string&>();
}

} // namespace GRIM::WorldLab
