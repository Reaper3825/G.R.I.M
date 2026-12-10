#include "ToolRegistry.hpp"
#include "ProviderRegistry.hpp"
#include "../ToolResultJson.hpp"
#include <algorithm>
#include <stdexcept>

namespace GRIM::MMO {
namespace {
bool sandboxEnabled(const ToolDescriptor& tool) {
    return tool.worldArgumentType().has_value() && (!tool.sandbox_usage || !tool.sandbox_usage->empty());
}

ToolDescriptor sandboxTool(ToolDescriptor tool) {
    if (tool.sandbox_usage) {
        tool.usage = *tool.sandbox_usage;
        tool.world_argument_type = WorldArgumentType::Value;
        tool.resource_binding.reset();
    }
    return tool;
}
}

ToolRegistry& ToolRegistry::instance() {
    return ProviderRegistry::instance().tools();
}

bool ToolRegistry::buildAliases(const ToolIndex& entries, Aliases& aliases) {
    for (const auto& [id, entry] : entries) {
        auto add = [&](const std::string& alias) {
            if (alias.empty()) return false;
            if (alias == id) return true;
            if (entries.count(alias)) return false;
            const auto [it, inserted] = aliases.emplace(alias, id);
            return inserted || it->second == id;
        };
        for (const auto& alias : entry->descriptor.aliases) if (!add(alias)) return false;
        const auto& display = entry->descriptor.display_name;
        if (!display.empty() && !add(display)) return false;
    }
    return true;
}

std::string ToolRegistry::resolveLocked(const std::string& name) const {
    if (tool_index_.count(name)) return name;
    const auto it = alias_index_.find(name);
    return it == alias_index_.end() ? std::string{} : it->second;
}

bool ToolRegistry::updateMetadata(const ToolDescriptor& descriptor, const ProviderDescriptor& owner) {
    if (!validToolUsage(descriptor.usage_type)) return false;
    if (!validWorldVerb(descriptor)) return false;
    if (!validToolShortDescription(descriptor.short_description)) return false;
    std::vector<ToolRegistryListener*> listeners;
    {
        std::lock_guard<std::mutex> lock(providers_.mutex_);
        const auto it = tool_index_.find(descriptor.tool_id);
        if (it == tool_index_.end() || *it->second->provider != owner) return false;
        Entry updated = *it->second;
        const auto& previous = it->second->descriptor;
        updated.descriptor = descriptor;
        updated.descriptor.usage_count = previous.usage_count;
        updated.descriptor.success_count = previous.success_count;
        updated.descriptor.failure_count = previous.failure_count;
        updated.descriptor.success_rate = previous.success_rate;
        auto candidate = tool_index_;
        candidate[descriptor.tool_id] = &updated;
        Aliases aliases;
        if (!buildAliases(candidate, aliases)) return false;
        listeners = listeners_;
        // Keep this registration identity so an in-flight call retains its stats.
        it->second->descriptor = std::move(updated.descriptor);
        alias_index_.swap(aliases);
        providers_.markProviderUpdatedLocked(*providers_.records_.at(owner.name), true, false);
    }
    for (auto* listener : listeners) listener->onToolUpdated(descriptor.tool_id);
    return true;
}

bool ToolRegistry::unregisterTool(const std::string& id, const std::string& provider, const std::string& instance) {
    std::vector<ToolRegistryListener*> listeners;
    {
        std::lock_guard<std::mutex> lock(providers_.mutex_);
        const auto it = tool_index_.find(id);
        if (it == tool_index_.end()) return false;
        const auto& descriptor = *it->second->provider;
        if (descriptor.name != provider || descriptor.instance != instance) return false;
        listeners = listeners_;
        const auto& owner = providers_.records_.at(provider);
        tool_index_.erase(it);
        owner->tools.erase(id);
        providers_.markProviderUpdatedLocked(*owner, true, false);
        for (auto alias = alias_index_.begin(); alias != alias_index_.end();) {
            if (alias->second == id) alias = alias_index_.erase(alias);
            else ++alias;
        }
    }
    for (auto* listener : listeners) listener->onToolUnregistered(id);
    return true;
}

nlohmann::json ToolRegistry::invoke(const std::string& name, const std::string& arguments,
                                    const ToolInvocationOptions& options) {
    return invokeSelected(name, arguments, options, nullptr);
}

nlohmann::json ToolRegistry::invokeBound(const std::string& name, const ArgumentBinder& bind,
                                         const ToolInvocationOptions& options) {
    return invokeSelected(name, {}, options, &bind);
}

nlohmann::json ToolRegistry::invokeSelected(const std::string& name, const std::string& arguments,
                                            const ToolInvocationOptions& options, const ArgumentBinder* bind) {
    const bool sandbox = options.mode == ToolExecutionMode::Sandbox;
    switch (options.mode) {
        case ToolExecutionMode::Production:
            break;
        case ToolExecutionMode::Sandbox:
            if (options.sandbox_root.empty())
                return makeToolResult(false, "Sandbox tool execution requires an active profile session", "ERR_TOOL_SANDBOX_SESSION_REQUIRED", "");
            break;
        default:
            return makeToolResult(false, "Invalid tool execution mode", "ERR_TOOL_EXECUTION_MODE", "");
    }
    ProviderRegistry::Record owner;
    std::shared_ptr<Entry> entry;
    std::optional<RegisteredTool> bindingTool;
    std::string id;
    {
        std::lock_guard<std::mutex> lock(providers_.mutex_);
        id = resolveLocked(name);
        if (id.empty()) return makeToolResult(false, "Unknown command: " + name, "ERR_UNKNOWN_CMD", "");
        const auto* indexed = tool_index_.at(id);
        owner = providers_.records_.at(indexed->provider->name);
        entry = owner->tools.at(id);
        if (sandbox) {
            if (id != name || !owner->native || !owner->native->dispatchSandbox || !sandboxEnabled(entry->descriptor))
                return makeToolResult(false, "Tool is unavailable in this Sandbox", "ERR_TOOL_SANDBOX_UNAVAILABLE", "");
        } else if (options.require_canonical_model && (id != name || entry->descriptor.usage_type != ToolUsage::Model)) {
            return makeToolResult(false, "Canonical Model tool required", "ERR_TOOL_NOT_MODEL", "");
        }
        if (bind) {
            bindingTool = RegisteredTool{sandbox ? sandboxTool(entry->descriptor) : entry->descriptor,
                                         *entry->provider};
        }
    }
    nlohmann::json result;
    try {
        std::string boundArguments;
        if (bind) {
            const auto error = (*bind)(*bindingTool, boundArguments);
            if (!error.empty()) return makeToolResult(false, error, "ERR_TOOL_ARGUMENT_BINDING", "");
        }
        result = owner->native->invokeTool(entry->local_id, bind ? boundArguments : arguments,
                                          options.wait_for_completion,
                                          sandbox ? options.sandbox_root : std::string{});
    } catch (const std::exception& error) {
        result = makeToolResult(false, "[Error] Exception while running command: " + name + ": " + error.what(),
                                "ERR_CMD_EXCEPTION", "");
    } catch (...) {
        result = makeToolResult(false, "[Error] Exception while running command: " + name,
                                "ERR_CMD_EXCEPTION", "");
    }
    if (sandbox) return result;
    const auto status = result.find("status");
    const bool succeeded = status != result.end() && *status == "completed";
    {
        std::lock_guard<std::mutex> lock(providers_.mutex_);
        const auto it = tool_index_.find(id);
        if (it != tool_index_.end() && it->second == entry.get()) {
            auto& stats = entry->descriptor;
            ++stats.usage_count;
            if (succeeded) ++stats.success_count;
            else ++stats.failure_count;
            stats.success_rate = static_cast<float>(stats.success_count) / (stats.success_count + stats.failure_count);
            providers_.markProviderUpdatedLocked(*owner, true, false);
        }
    }
    return result;
}

std::optional<RegisteredTool> ToolRegistry::getTool(const std::string& name, ToolExecutionMode mode) const {
    std::lock_guard<std::mutex> lock(providers_.mutex_);
    const auto id = resolveLocked(name);
    if (id.empty()) return std::nullopt;
    const auto& entry = *tool_index_.at(id);
    if (mode == ToolExecutionMode::Sandbox) {
        const auto& owner = providers_.records_.at(entry.provider->name);
        if (id != name || !owner->native || !owner->native->dispatchSandbox || !sandboxEnabled(entry.descriptor))
            return std::nullopt;
        return RegisteredTool{sandboxTool(entry.descriptor), *entry.provider};
    }
    return RegisteredTool{entry.descriptor, *entry.provider};
}

std::vector<ToolDescriptor> ToolRegistry::getAllTools() const {
    std::lock_guard<std::mutex> lock(providers_.mutex_);
    std::vector<ToolDescriptor> result;
    for (const auto& [id, entry] : tool_index_) result.push_back(entry->descriptor);
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.tool_id < b.tool_id;
    });
    return result;
}

std::vector<RegisteredTool> ToolRegistry::getRegisteredTools(ToolExecutionMode mode) const {
    std::lock_guard lock(providers_.mutex_);
    std::vector<RegisteredTool> result;
    for (const auto& [id, entry] : tool_index_) {
        if (mode == ToolExecutionMode::Sandbox) {
            const auto& owner = providers_.records_.at(entry->provider->name);
            if (!owner->native || !owner->native->dispatchSandbox || !sandboxEnabled(entry->descriptor)) continue;
            result.push_back({sandboxTool(entry->descriptor), *entry->provider});
        } else {
            result.push_back({entry->descriptor, *entry->provider});
        }
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.tool_id < b.tool_id;
    });
    return result;
}

std::vector<ToolDescriptor> ToolRegistry::getModelTools() const {
    auto result = getAllTools();
    std::erase_if(result, [](const auto& tool) {
        return tool.usage_type != ToolUsage::Model;
    });
    return result;
}
std::vector<ToolDescriptor> ToolRegistry::getByCategory(const std::string& category) const {
    auto result = getAllTools();
    std::erase_if(result, [&](const auto& tool) { return tool.category != category; });
    return result;
}
std::vector<ToolDescriptor> ToolRegistry::getByCapabilityTag(const std::string& tag) const {
    auto result = getAllTools();
    std::erase_if(result, [&](const auto& tool) { return std::find(tool.capability_tags.begin(), tool.capability_tags.end(), tag) == tool.capability_tags.end(); });
    return result;
}
std::vector<ToolDescriptor> ToolRegistry::getActionTools() const {
    auto result = getAllTools();
    std::erase_if(result, [](const auto& tool) { return tool.is_informational; });
    return result;
}
std::vector<ToolDescriptor> ToolRegistry::getInformationalTools() const {
    auto result = getAllTools();
    std::erase_if(result, [](const auto& tool) { return !tool.is_informational; });
    return result;
}
std::vector<std::string> ToolRegistry::getCategories() const {
    std::vector<std::string> result;
    for (const auto& tool : getAllTools()) result.push_back(tool.category);
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}
bool ToolRegistry::isRegistered(const std::string& name) const {
    std::lock_guard<std::mutex> lock(providers_.mutex_);
    return !resolveLocked(name).empty();
}
bool ToolRegistry::isExecutable(const std::string& name) const {
    return isRegistered(name);
}
size_t ToolRegistry::toolCount() const {
    std::lock_guard<std::mutex> lock(providers_.mutex_);
    return tool_index_.size();
}
std::optional<std::string> ToolRegistry::resolveAlias(const std::string& name) const {
    std::lock_guard<std::mutex> lock(providers_.mutex_);
    const auto id = resolveLocked(name);
    if (id.empty()) return std::nullopt;
    return id;
}


void ToolRegistry::addListener(ToolRegistryListener* listener) {
    std::lock_guard<std::mutex> lock(providers_.mutex_);
    listeners_.push_back(listener);
}
void ToolRegistry::removeListener(ToolRegistryListener* listener) {
    std::lock_guard<std::mutex> lock(providers_.mutex_);
    std::erase(listeners_, listener);
}
} // namespace GRIM::MMO
