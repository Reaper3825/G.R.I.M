#pragma once
#include "plugin_api.hpp"
#include <algorithm>
#include <new>
#include <nlohmann/json.hpp>

namespace grim {

// Allocate and release within the same provider module.
inline GrimResourceReply resourceReply(const nlohmann::json& value) noexcept {
    try {
        const auto text = value.dump();
        auto* bytes = new char[text.size()];
        std::copy(text.begin(), text.end(), bytes);
        return {GRIM_OK, bytes, text.size(), [](const char* data) noexcept { delete[] data; }};
    } catch (const std::bad_alloc&) {
        return {GRIM_ERROR_OUT_OF_MEMORY};
    } catch (...) {
        return {GRIM_ERROR_INVALID_PARAM};
    }
}

inline bool isResourceSnapshot(const GrimResourceQuery* query) {
    return query && query->struct_size == sizeof(*query) && query->operation == GRIM_RESOURCE_SNAPSHOT;
}

inline void resourcesChanged(PluginHost host) {
    if (host->resources_changed) host->resources_changed(host.instance());
}

} // namespace grim
