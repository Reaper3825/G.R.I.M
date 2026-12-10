#pragma once

#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>

namespace GRIM::WorldLab {

inline std::string modelApplicationPage(const nlohmann::json& entries, const nlohmann::json& summary) {
    auto feedback = "Applications: " + std::to_string(entries.size()) + " of " + summary.at("total").dump();
    if (!summary.value("complete", true)) feedback += "\nDiscovery incomplete.";
    for (const auto& entry : entries) feedback += '\n' + entry.at("name").get<std::string>();
    return feedback;
}

inline std::string modelApplicationDetails(const nlohmann::json& application) {
    return application.at("name").get<std::string>() + "\nRunning status: " +
        application.at("state").value("running_state", "unknown");
}

inline std::string modelApplicationCatalogFeedback(const nlohmann::json& result, std::string_view catalogName) {
    const auto& resource = result.at("resource");
    if (resource.at("kind") == "application") return modelApplicationDetails(resource);

    auto feedback = resource.at("name").get<std::string>() + '\n';
    const auto& summary = resource.at("state");
    if (const auto entries = result.find("entries"); entries != result.end()) {
        feedback += modelApplicationPage(*entries, summary);
        if (!result.at("next_offset").is_null()) feedback += "\nFor more applications, use next " + std::string(catalogName);
    } else {
        feedback += "Discovered applications: " + summary.at("total").dump();
        if (!summary.value("complete", true)) feedback += "\nDiscovery incomplete.";
        feedback += "\nOpen the catalog to browse applications.";
    }
    return feedback;
}

inline std::optional<std::string> modelApplicationToolFeedback(const nlohmann::json& payload) {
    const auto format = payload.find("format");
    if (format == payload.end() || *format != "grim-application-result") return std::nullopt;
    try {
        if (!payload.value("success", false)) return payload.value("error", "Application operation failed.");

        const auto& value = payload.at("value");
        if (const auto entries = value.find("applications"); entries != value.end()) {
            auto feedback = modelApplicationPage(*entries, value);
            if (!value.at("next_offset").is_null())
                feedback += "\nFor more applications, use applications.list " +
                    nlohmann::json{{"offset", value.at("next_offset")}}.dump();
            return feedback;
        }
        const auto& application = value.at("application");
        if (value.value("launch_requested", false))
            return "Application launch requested for " + application.at("name").get<std::string>() + '.';
        return modelApplicationDetails(application);
    } catch (const nlohmann::json::exception&) {
        return "Application result details are unavailable.";
    }
}

} // namespace GRIM::WorldLab
