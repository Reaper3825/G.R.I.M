#pragma once
#include "ProviderDescriptor.hpp"
#include "ToolDescriptor.hpp"

namespace GRIM::MMO {
// Host inspection view of a registered tool and its provider.
struct RegisteredTool : ToolDescriptor {
    ProviderDescriptor provider;
};
}
