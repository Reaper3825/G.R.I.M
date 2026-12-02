#pragma once
#include <cstdint>

namespace GRIM::MMO {

// Per-invocation data context.
enum class ToolExecutionMode : std::uint8_t {
    Production = 0,
    Sandbox = 1,
};

} // namespace GRIM::MMO
