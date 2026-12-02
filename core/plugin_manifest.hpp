#pragma once

#include "plugin_api.hpp"
#include "../MMO/Core/Descriptors/ProviderDescriptor.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

namespace PluginAPI {

inline bool validToolName(std::string_view name, bool allowNested = false) {
    if (name.empty() || name.size() > 128) return false;
    bool start = true;
    for (const char c : name) {
        if (allowNested && c == '.' && !start) { start = true; continue; }
        if (!(c >= 'a' && c <= 'z') && (start || !((c >= '0' && c <= '9') || c == '_'))) return false;
        start = false;
    }
    return !start;
}

inline GRIM::MMO::ProviderDescriptor readManifestProvider(
    const nlohmann::json& manifest, const std::string& sourcePath) {
    const auto& schema = manifest.at("schema_version");
    if (!schema.is_number_integer() || schema != 2)
        throw std::invalid_argument("Unsupported plugin manifest schema version");
    const auto& abi = manifest.at("api_version");
    if (!abi.is_number_integer() || abi < (GRIM_API_VERSION_MAJOR << 16) || abi > GRIM_API_VERSION)
        throw std::invalid_argument("Plugin API version mismatch");

    GRIM::MMO::ProviderDescriptor provider;
    provider.name = manifest.at("provider").get<std::string>();
    provider.version = manifest.at("version").get<std::string>();
    provider.tool_namespace = manifest.at("tool_namespace").get<std::string>();
    if (!validToolName(provider.tool_namespace)) throw std::invalid_argument("Invalid tool namespace");
    for (const auto* field : {&provider.name, &provider.version}) {
        if (field->empty() || field->size() > 65536 || field->find('\0') != std::string::npos)
            throw std::invalid_argument("Invalid plugin identity");
    }
    provider.path = sourcePath;
    provider.api_version = abi.get<uint32_t>();
    return provider;
}

} // namespace PluginAPI
