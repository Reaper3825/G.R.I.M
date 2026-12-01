#include "ResourceRegistry.hpp"
#include "ProviderRegistry.hpp"
#include <stdexcept>

namespace GRIM::MMO {
namespace {

constexpr std::size_t maxProviderResources = 10000;

bool validResourceText(const std::string& value) {
    return !value.empty() && value.size() <= 256 &&
        value.find_first_of("\r\n\0", 0, 3) == std::string::npos;
}

bool validResource(const ResourceDescriptor& resource) {
    return validResourceText(resource.resource_id) && validResourceText(resource.name) &&
        validResourceText(resource.kind) &&
        (resource.parent_id.empty() || validResourceText(resource.parent_id)) &&
        resource.runtime_id && resource.state.is_object();
}

} // namespace

bool ResourceRegistry::publishResource(const std::string& instance, const ResourceDescriptor& resource) {
    if (!validResource(resource) || !resource.parent_id.empty())
        throw std::invalid_argument("Invalid host resource");
    std::lock_guard lock(providers_.mutex_);
    auto* owner = providers_.findProviderByInstanceLocked(instance);
    if (!owner || owner->nativeResources.contains(resource.resource_id)) return false;

    auto& resources = owner->resources;
    const auto existing = resources.find(resource.resource_id);
    if (existing != resources.end()) {
        if (existing->second.kind != resource.kind) return false;
        if (existing->second == resource) return true;
    } else if (resources.size() + owner->nativeResources.size() >= maxProviderResources) {
        return false;
    }
    resources.insert_or_assign(resource.resource_id, resource);
    if (owner->published) {
        advanceVersionLocked();
        providers_.markProviderUpdatedLocked(*owner, false, true);
    }
    return true;
}

void ResourceRegistry::removeResource(const std::string& instance, const ResourceDescriptor& resource) {
    std::lock_guard lock(providers_.mutex_);
    auto* owner = providers_.findProviderByInstanceLocked(instance);
    if (!owner) return;

    auto& resources = owner->resources;
    const auto existing = resources.find(resource.resource_id);
    if (existing == resources.end() || existing->second.runtime_id != resource.runtime_id) return;
    resources.erase(existing);
    if (owner->published) {
        advanceVersionLocked();
        providers_.markProviderUpdatedLocked(*owner, false, true);
    }
}

std::vector<ResourceDescriptor> ResourceRegistry::getResources(const std::string& instance) const {
    refreshSnapshots();
    std::lock_guard lock(providers_.mutex_);
    const auto* owner = providers_.findProviderByInstanceLocked(instance);
    if (!owner || !owner->published) return {};
    return ProviderRegistry::copyResources(*owner);
}

uint64_t ResourceRegistry::version() const {
    refreshSnapshots();
    std::lock_guard lock(providers_.mutex_);
    return version_;
}

nlohmann::json ResourceRegistry::read(const std::string& provider, const std::string& instance,
                                     const GrimResourceQuery& query) const {
    ProviderRegistry::Record owner;
    {
        std::lock_guard lock(providers_.mutex_);
        const auto found = providers_.records_.find(provider);
        if (found == providers_.records_.end() || !found->second->published ||
            (!instance.empty() && found->second->descriptor->instance != instance) ||
            !found->second->native || !found->second->native->readResources) return nullptr;
        owner = found->second;
    }
    auto response = owner->native->queryResources(query);
    {
        std::lock_guard lock(providers_.mutex_);
        if (!owner->published) return nullptr;
    }
    if (response.is_object()) response["provider_instance"] = owner->descriptor->instance;
    return response;
}

ResourceRegistry::Collection ResourceRegistry::decodeSnapshot(const nlohmann::json& value) {
    if (!value.is_array() || value.size() > maxProviderResources)
        throw std::invalid_argument("Invalid provider resource snapshot");
    Collection resources;
    for (const auto& item : value) {
        auto resource = item.get<ResourceDescriptor>();
        if (!validResource(resource) || !resources.try_emplace(resource.resource_id, std::move(resource)).second)
            throw std::invalid_argument("Invalid or duplicate provider resource");
    }
    for (const auto& [id, resource] : resources) {
        if (resource.parent_id.empty()) continue;
        const auto parent = resources.find(resource.parent_id);
        if (parent == resources.end() || !parent->second.parent_id.empty())
            throw std::invalid_argument("Resource attachment must reference a root in the same snapshot");
    }
    return resources;
}

bool ResourceRegistry::fitsHostResources(const Collection& native, const Collection& host) {
    if (native.size() + host.size() > maxProviderResources) return false;
    for (const auto& [id, resource] : host)
        if (native.contains(id)) return false;
    return true;
}

void ResourceRegistry::refreshSnapshots() const {
    for (const auto& native : providers_.readyNativeProviders()) {
        if (!native->resourcesDirty) continue;
        std::lock_guard refreshLock(native->resourceRefreshMutex);
        if (!native->resourcesDirty.exchange(false)) continue;
        try {
            auto next = decodeSnapshot(native->queryResources({}));
            std::lock_guard lock(providers_.mutex_);
            const auto owner = providers_.findProviderLocked(native->identity);
            if (!owner || !owner->published || next == owner->nativeResources ||
                !fitsHostResources(next, owner->resources)) continue;
            owner->nativeResources.swap(next);
            providers_.resources_.advanceVersionLocked();
            providers_.markProviderUpdatedLocked(*owner, false, true);
        } catch (...) {
            // Keep the last good discovery snapshot. Later invalidations can retry.
        }
    }
}

void ResourceRegistry::advanceVersionLocked() {
    ++version_;
}

} // namespace GRIM::MMO
