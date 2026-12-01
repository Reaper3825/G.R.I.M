#pragma once
#include "core/plugin_resource_reply.hpp"
#include "scheduling_service.hpp"
#include <chrono>
namespace grim::scheduling {
class Provider {
    static constexpr auto pollInterval = std::chrono::seconds(1);
    grim::PluginHost api;
    SchedulingService service;
    std::mutex operationMutex;
    std::chrono::steady_clock::time_point nextPoll;
    nlohmann::json resourceSnapshot = nlohmann::json::array();
    void updateResources(bool initial = false) {
        auto state = nlohmann::json{{"items",nlohmann::json::array()},{"ready",false}};
        auto delivery = nlohmann::json{{"persistent",true},{"active",!initial},{"unload_policy","suspend_until_reload"}};
        if (!initial) {
            try {
                const auto snapshot = service.resourceState();
                state = {{"items", snapshot.at("items")}, {"total",snapshot.at("total")}, {"ready",true}};
                delivery["last_poll_utc_ms"] = snapshot.at("last_poll_utc_ms");
                delivery["error"] = snapshot.at("delivery_error");
            } catch (const std::exception& e) { state["error"] = e.what(); }
        }
        resourceSnapshot = nlohmann::json::array({
            {{"resource_id","items"},{"kind","schedule.state"},{"name","Scheduled items"},{"runtime_id",uint64_t{1}},{"state",state}},
            {{"resource_id","delivery"},{"kind","schedule.state"},{"name","Schedule delivery"},{"runtime_id",uint64_t{1}},{"state",delivery}}
        });
        grim::resourcesChanged(api);
    }
    static void tick(double, double, void* value) noexcept {
        auto& provider = *static_cast<Provider*>(value);
        const auto now = std::chrono::steady_clock::now();
        if (now < provider.nextPoll) return;
        provider.nextPoll = now + pollInterval;
        try { provider.poll(scheduleNow()); }
        catch (...) {} // Provider reports storage errors in its status/resources on the next successful poll.
    }
public:
    explicit Provider(grim::PluginHost value, std::filesystem::path path = {}) : api(value), service(std::move(path)) {}
    void prepare() {
        // Storage and delivery start at the first poll.
        updateResources(true);
        nextPoll = std::chrono::steady_clock::now() + pollInterval;
        if (api->subscribe_system_tick(api.instance(), tick, this) != GRIM_OK)
            throw std::runtime_error("Cannot subscribe to system ticks for schedule polling");
    }
    nlohmann::json execute(const std::string& op,const nlohmann::json& args,int64_t now = scheduleNow()) {
        std::lock_guard lock(operationMutex);
        auto result = service.execute(op,args,now);
        try { updateResources(); } catch (const std::exception& e) { result["resource_error"] = e.what(); }
        return result;
    }
    nlohmann::json resources() {
        std::lock_guard lock(operationMutex);
        return resourceSnapshot;
    }
    void poll(int64_t now) {
        std::lock_guard lock(operationMutex);
        for (const auto& text : service.takeDue(now)) api->show_notification(api.instance(),"Schedule",text.c_str());
        updateResources();
    }
};
}
