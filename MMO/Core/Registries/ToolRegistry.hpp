// Global lookup and dispatch for provider-owned tools.
#pragma once
#include "../Descriptors/RegisteredTool.hpp"
#include "../ToolExecutionMode.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>

namespace GRIM::MMO {

class ProviderRegistry;

struct ToolInvocationOptions {
    ToolExecutionMode mode = ToolExecutionMode::Production;
    bool require_canonical_model = false;
    bool wait_for_completion = false;
    std::string sandbox_root;
};

struct ToolRegistryListener {
    virtual ~ToolRegistryListener() = default;
    virtual void onToolRegistered(const std::string& tool_id) = 0;
    virtual void onToolUnregistered(const std::string& tool_id) = 0;
    virtual void onToolUpdated(const std::string& tool_id) = 0;
};

class ToolRegistry {
public:
    static ToolRegistry& instance();

    // Update documentation/policy without losing the callable or execution stats.
    // An inspection copy may update only the provider generation it came from.
    bool updateMetadata(const ToolDescriptor& descriptor, const ProviderDescriptor& owner);
    bool updateMetadata(const RegisteredTool& tool) { return updateMetadata(tool, tool.provider); }
    bool unregisterTool(const std::string& tool_id, const std::string& provider,
                        const std::string& instance);

    // Explicit selected-tool execution. Does not infer intent or run policy gates.
    // Handlers run outside the registry mutex and can query/register other tools.
    // Sandbox requires a session root and a provider with an explicit scoped handler.
    // Returns the canonical JSON result with an object-valued payload.
    nlohmann::json invoke(const std::string& name, const std::string& arguments,
                          const ToolInvocationOptions& options = {});
    // Bind arguments against the selected handler's metadata outside the registry lock.
    // The binder returns an error message if it cannot prepare the arguments.
    using ArgumentBinder = std::function<std::string(const RegisteredTool&, std::string&)>;
    nlohmann::json invokeBound(const std::string& name, const ArgumentBinder& bind,
                               const ToolInvocationOptions& options);
    bool isExecutable(const std::string& tool_id) const;

    std::optional<RegisteredTool> getTool(const std::string& tool_id,
        ToolExecutionMode mode = ToolExecutionMode::Production) const;
    // Snapshots and their filtered subsets are ordered alphabetically by tool ID.
    std::vector<ToolDescriptor> getAllTools() const;
    std::vector<RegisteredTool> getRegisteredTools(ToolExecutionMode mode = ToolExecutionMode::Production) const;
    // Loaded tools explicitly classified for model use. Host discovery is unfiltered.
    std::vector<ToolDescriptor> getModelTools() const;
    std::vector<ToolDescriptor> getByCategory(const std::string& category) const;
    std::vector<ToolDescriptor> getByCapabilityTag(const std::string& tag) const;
    std::vector<ToolDescriptor> getActionTools() const;
    std::vector<ToolDescriptor> getInformationalTools() const;
    std::vector<std::string> getCategories() const;
    bool isRegistered(const std::string& tool_id) const;
    size_t toolCount() const;
    std::optional<std::string> resolveAlias(const std::string& alias) const;
    void addListener(ToolRegistryListener* listener);
    void removeListener(ToolRegistryListener* listener);

private:
    friend class ProviderRegistry;
    explicit ToolRegistry(ProviderRegistry& providers) : providers_(providers) {}
    ToolRegistry(const ToolRegistry&) = delete;
    ToolRegistry& operator=(const ToolRegistry&) = delete;
    struct Entry {
        ToolDescriptor descriptor;
        std::shared_ptr<const ProviderDescriptor> provider;
        std::string local_id;
    };
    using ToolIndex = std::unordered_map<std::string, Entry*>;
    using Aliases = std::unordered_map<std::string, std::string>;
    static bool buildAliases(const ToolIndex& entries, Aliases& aliases);
    std::string resolveLocked(const std::string& name) const;
    nlohmann::json invokeSelected(const std::string& name, const std::string& arguments,
                                  const ToolInvocationOptions& options, const ArgumentBinder* bind);
    ProviderRegistry& providers_;
    ToolIndex tool_index_; // Non-owning. Provider records retain the entries.
    Aliases alias_index_;
    std::vector<ToolRegistryListener*> listeners_;
};
} // namespace GRIM::MMO
