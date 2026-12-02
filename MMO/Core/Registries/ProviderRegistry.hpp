#pragma once
#include "ProviderRegistrySnapshot.hpp"
#include "ResourceRegistry.hpp"
#include "ToolRegistry.hpp"
#include "../../../core/plugin_api.hpp"
#include "../../../ui/ui_panel_service.hpp"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>
#include <unordered_map>

namespace PluginAPI { class ProviderBatch; }
class PluginManager;

namespace GRIM::MMO {

class ProviderRegistry {
public:
    struct CallGate {
        enum class State { Initializing, Ready, Stopping };
        class ActiveCall {
        public:
            enum class Kind { HostService, Dispatch };
            explicit ActiveCall(CallGate& gate, Kind kind = Kind::HostService);
            ~ActiveCall();
            ActiveCall(const ActiveCall&) = delete;
            ActiveCall& operator=(const ActiveCall&) = delete;
            explicit operator bool() const { return entered_; }

        private:
            CallGate& gate_;
            bool entered_ = false;
        };

        std::mutex mutex;
        std::condition_variable idle;
        State state = State::Initializing;
        size_t active = 0;
    };
    struct NativeState {
        explicit NativeState(const ProviderDescriptor& descriptor) : identity(descriptor) {}
        const ProviderDescriptor& identity;
        std::unique_ptr<void, void (*)(void*)> module{nullptr, +[](void*) {}};
        void (*shutdown)() = nullptr;
        GrimToolDispatch dispatch = nullptr;
        GrimSandboxToolDispatch dispatchSandbox = nullptr;
        GrimResourceRead readResources = nullptr;
        std::atomic_bool resourcesDirty{false};
        std::mutex resourceRefreshMutex;
        GrimPluginHandle handle = 0;
        CallGate gate;
        std::shared_ptr<GRIM::UI::ProviderPanelLease> panelLease = std::make_shared<GRIM::UI::ProviderPanelLease>();
        std::mutex panelRequestsMutex;
        std::unordered_map<uint64_t, GRIM::UI::PanelServiceRequest> panelRequests;
        GrimSystemTickCallback tick = nullptr;
        void* tickData = nullptr;

        nlohmann::json invokeTool(const std::string& localId, const std::string& arguments,
                                  bool waitForCompletion, const std::string& sandboxRoot);
        nlohmann::json queryResources(const GrimResourceQuery& query, bool initializing = false);
    };
    std::shared_ptr<NativeState> nativeProvider(GrimPluginHandle handle) const;
    std::vector<std::shared_ptr<NativeState>> readyNativeProviders() const;

    static ProviderRegistry& instance();
    ToolRegistry& tools() { return tools_; }
    ResourceRegistry& resources() { return resources_; }

#ifdef GRIM_PROVIDER_REGISTRY_TESTS
    bool publishResourceFixture(const ProviderDescriptor&);
    void retire(const std::string& provider, const std::string& instance);
#endif

    ProviderRegistrySnapshot snapshot() const;
    std::vector<ProviderDescriptor> startupProviders() const;

    struct UpdateSubscription;
    using UpdateSink = std::function<void(std::vector<ProviderUpdate>)>;
    struct ProviderUpdates {
        std::vector<ProviderSnapshot> initial;
        std::shared_ptr<UpdateSubscription> subscription;
    };

    // Connect and dispatch on the UI thread. The initial copy and subscription
    // are established together under the registry mutex.
    ProviderUpdates subscribeProviderUpdates(const std::vector<ProviderDescriptor>& providers, UpdateSink sink);
    void dispatchProviderUpdates();

private:
    friend class ToolRegistry;
    friend class ResourceRegistry;
    friend class ::PluginAPI::ProviderBatch;
    friend class ::PluginManager;
    ProviderRegistry() = default;

    struct ProviderRecord {
        std::shared_ptr<const ProviderDescriptor> descriptor;
        std::unordered_map<std::string, std::shared_ptr<ToolRegistry::Entry>> tools;
        ResourceRegistry::Collection resources;
        ResourceRegistry::Collection nativeResources;
        std::optional<NativeState> native;
        bool published = false;
    };
    using Record = std::shared_ptr<ProviderRecord>;
    void publishPrepared(const std::vector<Record>& records, bool startup = false);
    void markProviderUpdatedLocked(const ProviderRecord& provider, bool tools, bool resources);
    static std::vector<ToolDescriptor> copyTools(const ProviderRecord& provider);
    static std::vector<ResourceDescriptor> copyResources(const ProviderRecord& provider);
    void prepareResourceSnapshot(ProviderRecord& provider);
    void unpublishPrepared(const std::vector<Record>& records);
    void validateNativeCandidateLocked(const ProviderRecord& candidate) const;
    static void prepareTools(ProviderRecord& record, std::vector<ToolDescriptor> descriptors);
    Record findProviderLocked(const ProviderDescriptor& provider) const;
    ProviderRecord* findProviderByInstanceLocked(const std::string& instance) const;

    // Protects publication, provider records and both registries' state.
    mutable std::mutex mutex_;
    std::map<std::string, Record> records_;
    ToolRegistry tools_{*this};
    ResourceRegistry resources_{*this};
    std::vector<ProviderDescriptor> startupProviders_;
    std::vector<std::weak_ptr<UpdateSubscription>> updateSubscriptions_;
    std::atomic_bool providerUpdatesPending_{false};
    GrimPluginHandle nextHandle_ = 1;
};

} // namespace GRIM::MMO
