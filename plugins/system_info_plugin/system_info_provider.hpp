#pragma once
#include "core/plugin_api.hpp"
#include "MMO/Core/HardwareInventoryJson.hpp"
#include "MMO/Core/Descriptors/ResourceDescriptor.hpp"
#include <vector>
#include <functional>
#include <mutex>

namespace GRIM::SystemInfo {
// Implemented inside the plugin; no dependency on the host startup detector or audio service.
MMO::HardwareInventory detectNativeHardware();
struct UnknownDetectionFailure {};
class Provider {
public:
    using Detector = std::function<MMO::HardwareInventory()>;
    explicit Provider(grim::PluginHost api, Detector detector = detectNativeHardware)
        : api_(api), detector_(std::move(detector)) {}
    // Returns this attempt and retains last-good data on probe failure.
    nlohmann::json refresh();
    MMO::HardwareInventory detectHardware();
    nlohmann::json resources();
private:
    grim::PluginHost api_;
    Detector detector_;
    std::mutex mutex_;
    nlohmann::json lastHardware_ = nullptr;
    std::vector<MMO::ResourceDescriptor> resources_;
};
}
