#pragma once
#include <stdexcept>
#include <string>
#include <string_view>

namespace GRIM::WorldLab {
inline std::string_view worldVerbId(std::string_view command) {
    return command.substr(0, command.find_first_of(" \t"));
}

inline std::string normalizeWorldCommand(std::string_view input) {
    constexpr auto whitespace = " \t\r\n\f\v";
    const auto first = input.find_first_not_of(whitespace);
    if (first == std::string_view::npos)
        throw std::invalid_argument("Enter a world command.");
    const auto command = input.substr(first, input.find_last_not_of(whitespace) - first + 1);
    if (command.size() > 512 || command.find_first_of("\r\n\0", 0, 3) != std::string_view::npos)
        throw std::invalid_argument("Enter one world command of at most 512 bytes.");
    return std::string(command);
}
}
