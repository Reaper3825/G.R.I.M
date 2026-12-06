#include "core/plugin_tool_result.hpp"
#include "application_tools.hpp"
#include <nlohmann/json.hpp>
#include <string>

GrimToolReply dispatchApplicationTool(std::string_view id, const GrimToolCall* call,
    GRIM::Applications::Catalog& catalog, bool sandbox) {
    if (id != "list" && id != "refresh" && id != "inspect" && id != "launch")
        return {GRIM_ERROR_NOT_FOUND};
    const std::string operation(id);
    bool success = false;
    std::string message;
    std::string feedback;
    auto payload = nlohmann::json::object();
    try {
        if (!call || call->arguments_size > 65536 || (call->arguments_size && !call->arguments))
            throw std::invalid_argument("Invalid application arguments");
        const auto args = nlohmann::json::parse(std::string(call->arguments ? call->arguments : "", call->arguments_size));
        payload = nlohmann::json{{"format", "grim-application-result"}, {"version", 2},
            {"success", true}, {"value", catalog.request(operation, args)}};
        success = payload.at("success").get<bool>();
        if (!success) message = payload.value("error", "Application operation failed");
        else if (operation == "list" || operation == "refresh") {
            const auto& catalog = payload.at("value");
            message = "Applications: " + std::to_string(catalog.at("applications").size()) + " of " + catalog.at("total").dump();
            feedback = message;
            if (!catalog.at("next_offset").is_null()) message += "; next applications.list offset: " + catalog.at("next_offset").dump();
            if (!catalog.at("complete").get<bool>()) message += " (discovery incomplete; see backend errors)";
            if (!catalog.at("complete").get<bool>()) feedback += "\nDiscovery incomplete.";
            for (const auto& app : catalog.at("applications")) {
                message += "\n" + app.at("name").get<std::string>() + " (" + app.at("resource_id").get<std::string>() + ")";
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
            if (sandbox) message = feedback;
        } else {
            const auto& application = payload.at("value").at("application");
            if (operation == "launch") {
                message = "Application launch requested.";
                feedback = "Application launch requested for " + application.at("name").get<std::string>() + '.';
            } else {
                feedback = message = GRIM::Applications::applicationStatusFeedback(application);
            }
        }
    } catch (const std::exception& e) {
        success = false; message = e.what(); feedback.clear();
        payload = nlohmann::json{{"format", "grim-application-result"}, {"version", 2},
            {"success", false}, {"error", message}};
    }
    auto result = GRIM::MMO::makeToolResult(success, message, success ? "ERR_NONE" : "ERR_APPLICATION_SERVICE",
        success ? "application" : "error", std::move(payload));
    result["model_feedback"] = feedback.empty() ? message : feedback;
    return grim::toolReply(result);
}
