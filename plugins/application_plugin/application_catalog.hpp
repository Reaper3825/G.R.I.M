#pragma once
#include "MMO/Core/Descriptors/ResourceDescriptor.hpp"
#include "core/plugin_api.hpp"
#include <vector>
#include <functional>
#include <mutex>
#include <map>
#include <algorithm>
#include <filesystem>

namespace GRIM::Applications {
struct Application {
    std::string identityNamespace, nativeId, name;
    std::string launchKind, launchTarget, icon;
    bool available = true;
    bool operator==(const Application&) const = default;
};
// Backends are plugin-owned. A failed scan must throw: its last good snapshot is retained.
struct Backend {
    std::string name;
    std::function<std::vector<Application>()> discover;
};
using Launcher = std::function<void(const Application&)>;
enum class Availability { Available, Unavailable, Unknown };
enum class RunningState { Running, NotRunning, Unknown };
enum class LaunchOutcome { NotRequested, Requested, Failed };
struct ApplicationStatus {
    Availability availability = Availability::Available;
    RunningState running = RunningState::Unknown;
};
using StatusProbe = std::function<ApplicationStatus(const Application&)>;
using AliasSource = std::function<std::map<std::string, std::string>()>;
std::vector<Backend> systemBackends(AliasSource aliases);
Backend nativeBackend();
Backend portableBackend();
std::vector<Application> scanPortableDirectories(const std::vector<std::filesystem::path>& roots);
void launchNative(const Application& application);
#ifdef _WIN32
ApplicationStatus inspectNative(const Application& application);
#endif
std::string applicationStatusFeedback(const nlohmann::json& application);

// Plugin-owned state. The framework receives copied resource descriptions only.
class Catalog {
public:
    Catalog(std::vector<Backend> backends, Launcher launcher, StatusProbe probe = {});
    nlohmann::json resources(const GrimResourceQuery& query);
    nlohmann::json request(const std::string& operation, const nlohmann::json& arguments);
private:
    struct Entry {
        Application app;
        std::vector<std::string> sources;
        uint64_t runtime = 0;
        LaunchOutcome launch = LaunchOutcome::NotRequested;
    };
    nlohmann::json refresh();
    nlohmann::json snapshot(size_t offset = 0, size_t limit = 25) const;
    MMO::ResourceDescriptor resource(const std::string& id, const Entry& entry, bool inspect = false) const;
    ApplicationStatus inspectStatus(const Entry& entry) const;
    std::vector<Backend> backends_;
    Launcher launcher_;
    StatusProbe probe_;
    std::mutex mutex_;
    std::mutex refreshMutex_;
    std::map<std::string, std::vector<Application>> backendSnapshots_;
    std::map<std::string, Entry> entries_;
    nlohmann::json errors_ = nlohmann::json::array();
};
}
