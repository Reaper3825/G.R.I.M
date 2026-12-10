#include "core/plugin_tool_result.hpp"
#include "application_tools.hpp"
#include <nlohmann/json.hpp>
#include <string>

GrimToolReply dispatchApplicationTool(std::string_view id, const GrimToolCall* call,
    GRIM::Applications::Catalog& catalog, bool sandbox) {
    if (id != "list" && id != "refresh" && id != "inspect" && id != "launch")
        return {GRIM_ERROR_NOT_FOUND};
    const std::string operation(id);
    try {
        if (!call || call->arguments_size > 65536 || (call->arguments_size && !call->arguments))
            throw std::invalid_argument("Invalid application arguments");
        const auto args = nlohmann::json::parse(std::string(call->arguments ? call->arguments : "", call->arguments_size));
        auto payload = nlohmann::json{{"format", "grim-application-result"}, {"version", 2},
            {"success", true}, {"value", catalog.request(operation, args)}};
        std::string feedback;
        if (operation == "list" || operation == "refresh") {
            const auto& catalog = payload.at("value");
            feedback = "Applications: " + std::to_string(catalog.at("applications").size()) + " of " + catalog.at("total").dump();
            if (!catalog.at("complete").get<bool>()) feedback += "\nDiscovery incomplete.";
            for (const auto& app : catalog.at("applications")) {
                feedback += '\n' + app.at("name").get<std::string>();
                if (sandbox) {
                    if (app.at("state").at("availability") == "unavailable") feedback += " (unavailable)";
                    const nlohmann::json identity{{"resource_id", app.at("resource_id")}, {"runtime_id", app.at("runtime_id")}};
                    feedback += " " + identity.dump();
                }
            }
            if (!catalog.at("next_offset").is_null())
                feedback += "\nFor more applications, use applications.list " +
                    nlohmann::json{{"offset", catalog.at("next_offset")}}.dump();
        } else {
            const auto& application = payload.at("value").at("application");
            if (operation == "launch") {
                feedback = "Application launch requested for " + application.at("name").get<std::string>() + '.';
            } else {
                feedback = GRIM::Applications::applicationStatusFeedback(application);
            }
        }
        return grim::toolReply(true, feedback, "ERR_NONE", "application", std::move(payload));
    } catch (const std::exception& e) {
        return grim::toolReply(false, e.what(), "ERR_APPLICATION_SERVICE", "error",
            {{"format", "grim-application-result"}, {"version", 2}, {"success", false}, {"error", e.what()}});
    }
}
