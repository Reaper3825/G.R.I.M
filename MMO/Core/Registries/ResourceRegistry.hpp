#pragma once

#include "../Descriptors/ResourceDescriptor.hpp"
#include "../../../core/plugin_api.hpp"
#include <map>
#include <optional>
#include <vector>

namespace GRIM::MMO {

struct ProviderDescriptor;
class ProviderRegistry;

// Resource collections belong to their provider generation and use its registry lock.
class ResourceRegistry {
public:
    ResourceRegistry(const ResourceRegistry&) = delete;
    ResourceRegistry& operator=(const ResourceRegistry&) = delete;

    // Host-owned resources, such as native UI panel projections.
    bool publishResource(const std::string& instance, const ResourceDescriptor& resource);
    void removeResource(const std::string& instance, const ResourceDescriptor& resource);

    // Returns a copy ordered by resource ID for a published generation.
    std::vector<ResourceDescriptor> getResources(const std::string& instance) const;
    // Resource revisions are independent of tool selection revisions.
    uint64_t version() const;
    // Empty instance selects the current generation for an authored binding.
    nlohmann::json read(const std::string& provider, const std::string& instance,
                        const GrimResourceQuery& query) const;

private:
    friend class ProviderRegistry;
    explicit ResourceRegistry(ProviderRegistry& providers) : providers_(providers) {}

    using Collection = std::map<std::string, ResourceDescriptor>;
    static Collection decodeSnapshot(const nlohmann::json& value);
    static bool fitsHostResources(const Collection& native, const Collection& host);
    void refreshSnapshots() const;
    void advanceVersionLocked();

    ProviderRegistry& providers_;
    uint64_t version_ = 0;
};

} // namespace GRIM::MMO
