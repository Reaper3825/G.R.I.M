#pragma once
#include "live_world_navigation.hpp"
#include "world_card_layout.hpp"
#include "world_document.hpp"
#include "resources/models/GRIM-text/Shared/Goal/GoalContract.hpp"
#include "MMO/Core/Registries/ProviderRegistrySnapshot.hpp"
#include "MMO/Core/Descriptors/ToolDescriptorJson.hpp"
#include "resource_inspection.hpp"
#include "sandbox_profile.hpp"
#include "world_resource_actions.hpp"
#include "world_tool_dispatch.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <sstream>
#include <thread>

namespace GRIM::WorldLab {
inline std::string providerRoomName(std::string name) {
    // Presentation only: never change plugin ownership or generation identity.
    const auto original = name;
    if (name.size() > 7) {
        const auto start = name.size() - 6;
        auto suffix = name.substr(start);
        for (auto& c : suffix) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (suffix == "plugin" && (name[start - 1] == ' ' || name[start - 1] == '-' || name[start - 1] == '_')) {
            name.resize(start - 1);
            while (!name.empty() && (name.back() == ' ' || name.back() == '-' || name.back() == '_')) name.pop_back();
        }
    }
    return name.empty() ? original : name;
}

// A persistent manual live session, independent of compiled TextWorld episodes.
class LiveWorldSession {
public:
    struct Entry { std::string action, feedback; nlohmann::json state; };
    explicit LiveWorldSession(std::vector<MMO::ProviderSnapshot> providers,
                              const std::filesystem::path& navigationPath = {}) {
        buildRooms(std::move(providers));
        record("Start", describeRoomObjects());
        if (!navigationPath.empty()) {
            try {
                if (!navigationPath.parent_path().empty())
                    std::filesystem::create_directories(navigationPath.parent_path());
                saveJsonFile(navigationPath, navigationJson(navigation()));
            } catch (const std::exception& error) {
                navigationPersistenceError_ = error.what();
            }
        }
    }

    const Document& document() const { return document_; }
    const std::string& location() const { return location_; }
    const std::vector<Entry>& history() const { return history_; }
    const std::string& navigationPersistenceError() const { return navigationPersistenceError_; }
    bool actionPending() const { return pendingAction_.has_value(); }
    void startGoal(const std::string& courseId, const nlohmann::json& selection) {
        if (actionPending()) throw std::runtime_error("Wait for the current action before starting a Goal");
        auto profile = inSandbox() ? std::make_shared<LiveSandboxProfile>() : nullptr;
        const auto sourceId = selection.at("source_id").get<std::string>();
        auto prompt = selection.value("prompt", std::string{});
        auto goal = goalFromJson(selection.at("goal"));
        auto description = selection.value("name", sourceId);
        if (description.empty()) description = sourceId;
        if (!prompt.empty()) description = "Prompt\n" + prompt + "\n\nGoal\n" + description;
        if (!goal.target_state.empty()) description += "\n" + goal.target_state;
        if (!goal.success_criteria.empty()) description += "\n\nSuccess criteria";
        for (auto& criterion : goal.success_criteria) {
            description += "\n- " + criterion.criterion;
            criterion.evidence.reset();
        }
        if (!goal.constraints.empty()) description += "\n\nConstraints";
        for (auto& constraint : goal.constraints) {
            description += "\n- " + constraint.constraint;
            constraint.evidence.reset();
        }

        hubGoal_ = HubGoal{courseId, sourceId, std::move(prompt), std::move(description), goalToJson(goal)};
        sandboxProfile_ = std::move(profile);
        location_ = document_.spawn;
        moves_ = 0;
        catalogOpen_ = false;
        resourceInspection_ = nullptr;
        openResourceCatalog_ = nullptr;
        history_.clear();
        record("Start", describeRoomObjects());
    }
    MMO::ToolExecutionMode toolExecutionMode() const { return toolExecutionMode_; }
    void setToolExecutionMode(MMO::ToolExecutionMode mode) {
        if (mode == toolExecutionMode_) return;
        sandboxProfile_ = mode == MMO::ToolExecutionMode::Sandbox ? std::make_shared<LiveSandboxProfile>() : nullptr;
        toolExecutionMode_ = mode;
        resourceInspection_ = nullptr;
        openResourceCatalog_ = nullptr;
        record(inSandbox() ? "Sandbox mode" : "Production mode", describeRoomObjects());
    }

    bool pollAction() {
        if (!pendingAction_ || pendingAction_->result.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return false;
        auto completed = std::move(*pendingAction_);
        pendingAction_.reset();
        try {
            auto receipt = completed.result.get();
            if (!catalogPageVisible()) openResourceCatalog_ = nullptr;
            auto feedback = receipt.at("message").get<std::string>();
            if (feedback.empty()) feedback = receipt.at("feedback").get<std::string>();
            if (receipt.at("status") == "failed") feedback = "Action rejected: " + feedback;
            else if (receipt.at("status") == "unknown") feedback = "Action outcome unknown: " + feedback;
            auto state = observation();
            state["host_action"] = std::move(receipt);
            history_.push_back({std::move(completed.command), std::move(feedback), std::move(state)});
        } catch (const std::exception& error) {
            record(completed.command, std::string("Action failed: ") + error.what());
        }
        return true;
    }

    const MMO::ProviderSnapshot* providerInRoom(const std::string& room) const {
        const auto found = providerIdsByRoom_.find(room);
        return found == providerIdsByRoom_.end() ? nullptr : &providers_.at(found->second).contents;
    }
    const std::vector<MMO::ResourceDescriptor>& resourcesInRoom(const std::string& room) const {
        static const std::vector<MMO::ResourceDescriptor> empty;
        const auto* group = providerInRoom(room);
        if (!group) return empty;
        if (!inSandbox()) return group->resources;

        // Keep the provider room and substitute its published working directory data.
        static const std::vector<MMO::ResourceDescriptor> directory = {{
            "working_directory", "filesystem.directory", "Working directory", {}, 1,
            {{"format", "grim-filesystem-directory"}, {"version", 1}, {"path", "/profile"}, {"scope", "sandbox"}}
        }};
        return std::any_of(group->resources.begin(), group->resources.end(), [](const auto& resource) {
            return resource.resource_id == "working_directory" && resource.kind == "filesystem.directory";
        }) ? directory : empty;
    }
    std::string providerPath(const std::string& providerId) const {
        return document_.roomPath(providers_.at(providerId).roomId);
    }
    std::size_t resourceCount() const {
        std::size_t count = 0;
        for (const auto& [id, provider] : providers_) count += resourcesInRoom(provider.roomId).size();
        return count;
    }
    LiveNavigationSnapshot navigation() const {
        LiveNavigationSnapshot result{document_.environmentId, document_.spawn, {}};
        for (const auto& path : document_.paths) {
            LiveNavigationRoom room{path.id, path.parent, document_.find(path.id)->name,
                                    document_.roomPath(path.id), {}};
            if (const auto* provider = providerInRoom(path.id)) room.provider = provider->provider;
            result.rooms.push_back(std::move(room));
        }
        return result;
    }

    void applyUpdates(std::vector<MMO::ProviderUpdate> updates) {
        std::optional<nlohmann::json> previousCatalog;
        std::string resourceChanges;
        for (auto& update : updates) {
            const auto provider = providers_.find(update.providerId);
            if (provider == providers_.end()) continue;
            auto& contents = provider->second.contents;
            if (update.tools) {
                if (!previousCatalog) previousCatalog = readToolCatalog().data;
                contents.tools = std::move(*update.tools);
            }
            if (update.resources) {
                if (!inSandbox() && provider->second.roomId == location_) {
                    if (openResourceCatalog_.is_object() &&
                        std::none_of(update.resources->begin(), update.resources->end(), [&](const auto& resource) {
                            return resource.kind == applicationCatalogKind &&
                                   resource.resource_id == openResourceCatalog_.at("resource").at("resource_id").get_ref<const std::string&>() &&
                                   resource.runtime_id == openResourceCatalog_.at("resource").at("runtime_id").get<uint64_t>();
                        })) openResourceCatalog_ = nullptr;
                    resourceChanges += describeResourceChanges(contents.resources, *update.resources);
                    if (!resourceInspection_.is_null() &&
                        std::none_of(update.resources->begin(), update.resources->end(), [&](const auto& resource) {
                            return nlohmann::json(MMO::RegisteredResource{resource, contents.provider}) == resourceInspection_;
                        })) {
                        resourceInspection_ = nullptr;
                    }
                }
                contents.resources = std::move(*update.resources);
            }
        }
        if (previousCatalog) {
            const auto catalog = readToolCatalog();
            if (*previousCatalog != catalog.data)
                record("Tools changed", catalogOpen_ ? catalog.feedback : describeRoomTools());
        }
        if (!resourceChanges.empty()) record("Resources changed", resourceChanges);
    }
    void command(const std::string& command) {
        if (pendingAction_) {
            record(command, "A world action is still running.");
            return;
        }
        resourceInspection_ = nullptr;
        try {
            if (!catalogPageVisible()) openResourceCatalog_ = nullptr;
            if (command == "look" || command == "resources") record(command, describeRoomObjects());
            else if (command == "tools") record(command, describeRoomTools());
            else if (command == "inventory") record(command, "You are carrying: Tool catalog (tool_catalog). Use open tool_catalog to read it.");
            else if (command == "open tool_catalog") {
                catalogOpen_ = true; record(command, readToolCatalog().feedback);
            } else if (command == "close tool_catalog") {
                catalogOpen_ = false; record(command, "Tool catalog closed.");
            }
            else if (command == "back" || command.starts_with("go ")) {
                move(command == "back" ? "/" : command.substr(3));
                openResourceCatalog_ = nullptr;
                ++moves_; record(command, describeRoomObjects());
            } else if (resourceCatalogCommand(command)) {
                return;
            } else if (command.starts_with("inspect-resource ")) {
                const auto id = command.substr(17);
                for (const auto& r : resourcesHere()) if (r.parent_id.empty() && r.resource_id == id) {
                    inspectResource(command, r); return;
                }
                throw std::runtime_error("Resource is unavailable in the current provider room");
            } else if (command.starts_with("inspect ")) {
                const auto id = command.substr(8);
                const auto& resources = resourcesHere();
                const auto tools = inspectableTools();
                const MMO::ResourceDescriptor* selected = nullptr;
                for (const auto& resource : resources)
                    if (resource.parent_id.empty() &&
                        (folded(resource.resource_id) == folded(id) || folded(resource.name) == folded(id))) {
                        if (selected) throw std::runtime_error("Ambiguous object; use inspect-resource <resource_id>");
                        selected = &resource;
                    }
                const auto tool = performWorldAction(WorldToolCatalogAction{
                    .operation = GRIM_RESOURCE_INSPECT, .liveTools = std::span{tools}, .toolId = id,
                    .mode = toolExecutionMode_});
                if (selected && tool.data.is_object())
                    throw std::runtime_error("Object/tool name collision; use inspect-resource <resource_id> for the object");
                if (selected) { inspectResource(command, *selected); return; }
                if (tool.data.is_object()) {
                    record(command, tool.feedback); return;
                }
                throw std::runtime_error("Object or tool unavailable here; open tool_catalog to inspect tools across providers");
            } else if (!startResourceAction(command)) {
                throw std::runtime_error("Choose an available action or open tool_catalog to browse registered verbs");
            }
        } catch (const std::exception& error) { record(command, std::string("Action rejected: ") + error.what()); }
    }
    nlohmann::json observation() const {
        auto commands = nlohmann::json::array({"look", "tools", "resources", "inventory", "open tool_catalog"});
        if (catalogOpen_) commands.push_back("close tool_catalog");
        if (location_ != "system_hub") commands.push_back("back");
        else for (const auto& room : navigation().rooms)
            if (!room.parentId.empty()) commands.push_back("go " + room.path);
        auto tools = nlohmann::json::array();
        for (const auto& t : toolsHere()) {
            tools.push_back(t);
        }
        const auto inspectable = inspectableTools();
        for (const auto& t : inspectable) commands.push_back("inspect " + t.tool_id);
        const auto* group = providerInRoom(location_);
        auto resources = nlohmann::json::array();
        const bool catalogVisible = catalogPageVisible();
        auto entities = visibleResources(catalogVisible);
        for (const auto& r : resourcesHere()) {
            if (!r.parent_id.empty()) continue;
            if (r.kind == applicationCatalogKind) {
                commands.push_back("open " + r.resource_id);
                if (catalogVisible && openResourceCatalog_.at("resource").at("resource_id") == r.resource_id) {
                    commands.push_back("close " + r.resource_id);
                    appendCatalogCommands(commands, openResourceCatalog_, r.resource_id, "inspect");
                }
            }
            resources.push_back(MMO::RegisteredResource{r, group->provider}); commands.push_back("inspect-resource " + r.resource_id);
            bool collision = false;
            for (const auto& tool : inspectable) collision |= tool.tool_id == r.resource_id;
            for (const auto& other : resourcesHere())
                collision |= other.resource_id != r.resource_id &&
                    (folded(other.resource_id) == folded(r.resource_id) || folded(other.name) == folded(r.resource_id));
            if (!collision) commands.push_back("inspect " + r.resource_id);
        }
        const auto verbs = worldVerbs();
        auto resourceActions = worldActionCommands(verbs, entities, {}, toolExecutionMode_);
        if (!pendingAction_) for (const auto& action : resourceActions) commands.push_back(action);
        auto state = nlohmann::json{{"room_id", location_}, {"location_path", document_.roomPath(location_)},
            {"session_id", document_.environmentId}, {"moves", moves_}, {"resources", resources},
            {"facts", nlohmann::json::array()}, {"tools", tools}, {"admissible_commands", commands}};
        if (hubGoal_ && location_ == document_.spawn) {
            state["course_id"] = hubGoal_->courseId;
            state["goal_source_id"] = hubGoal_->sourceId;
            state["goal"] = hubGoal_->goal;
            if (!hubGoal_->prompt.empty()) state["prompt"] = hubGoal_->prompt;
        }
        state["inventory"] = nlohmann::json::array({{
            {"entity_id", "tool_catalog"}, {"name", "Tool catalog"}, {"kind", "container"},
            {"state", catalogOpen_ ? "open" : "closed"}, {"open_provider", "tool_catalog"}}});
        if (catalogOpen_) {
            auto catalog = readToolCatalog().data;
            catalog["entity_id"] = "tool_catalog";
            state["tool_catalog"] = std::move(catalog);
        }
        if (catalogVisible) state["resource_catalog"] = openResourceCatalog_;
        state["resource_actions"] = std::move(resourceActions);
        const auto templates = pendingAction_ ? std::vector<std::string>{} : worldValueActionUsages(verbs, toolExecutionMode_);
        if (!templates.empty()) state["world_action_templates"] = templates;
        state["resource_entities"] = std::move(entities);
        if (!resourceInspection_.is_null()) state["resource_inspection"] = resourceInspection_;
        return state;
    }
private:
    struct HubGoal {
        std::string courseId, sourceId, prompt, description;
        nlohmann::json goal;
    };
    bool inSandbox() const { return toolExecutionMode_ == MMO::ToolExecutionMode::Sandbox; }
    std::string describeRoomObjects() const {
        if (hubGoal_ && location_ == document_.spawn) return hubGoal_->description;
        std::string objects;
        for (const auto& resource : resourcesHere()) {
            if (!resource.parent_id.empty()) continue;
            if (!objects.empty()) objects += '\n';
            objects += resource.name + " (" + resource.resource_id + ")";
        }
        return objects.empty() ? "No objects in this room." : objects;
    }

    struct ProviderRoom {
        std::string roomId;
        MMO::ProviderSnapshot contents;
    };

    void buildRooms(std::vector<MMO::ProviderSnapshot> providers) {
        if (providers.size() > 9999) throw std::runtime_error("Live world room limit reached");
        std::sort(providers.begin(), providers.end(), [](const auto& a, const auto& b) {
            return a.provider.name < b.provider.name;
        });
        document_.title = "Live System World";
        document_.spawn = "system_hub";
        document_.entities.push_back({"system_hub", "System Hub", "room", "", "The hub connects the startup provider rooms."});
        document_.layout.push_back({"system_hub", 80, 80});
        document_.paths.push_back({"system_hub", "", ""});
        const double count = static_cast<double>(providers.size());
        const double radius = count > 1 ? std::max(160.0, 75 / std::sin(std::numbers::pi / count)) : 80.0;
        std::set<std::string> paths;
        for (std::size_t index = 0; index < providers.size(); ++index) {
            auto& provider = providers[index];
            const auto id = provider.provider.instance;
            if (id.empty() || providers_.contains(id)) throw std::runtime_error("Duplicate or empty startup provider ID");
            const auto room = "provider_" + std::to_string(index + 1);
            const auto name = providerRoomName(provider.provider.name);
            const auto base = roomSegment(name);
            auto segment = base;
            for (std::size_t suffix = 2; !paths.insert(segment).second; ++suffix)
                segment = base + "-" + std::to_string(suffix);
            const double angle = -std::numbers::pi / 2 + 2 * std::numbers::pi * index / count;
            document_.entities.push_back({room, name.substr(0, 256), "room", "", "A live provider room."});
            document_.layout.push_back({room, 80 + static_cast<float>(radius * std::cos(angle)),
                                             80 + static_cast<float>(radius * std::sin(angle))});
            document_.paths.push_back({room, "system_hub", std::move(segment)});
            providerIdsByRoom_.emplace(room, id);
            providers_.emplace(id, ProviderRoom{room, std::move(provider)});
        }
        CardLayout::separate(document_);
        document_.validate();
    }

    static std::string roomSegment(const std::string& name) {
        std::string segment;
        for (unsigned char c : name) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_' || c == '-') segment += static_cast<char>(c);
            else if (!segment.empty() && segment.back() != '-') segment += '-';
        }
        segment.resize(std::min<std::size_t>(segment.size(), 48));
        while (!segment.empty() && segment.back() == '-') segment.pop_back();
        return segment.empty() ? "provider" : segment;
    }

    void move(const std::string& path) {
        std::string target;
        if (path.starts_with('/')) {
            for (const auto& room : document_.paths)
                if (document_.roomPath(room.id) == path) target = room.id;
        } else {
            for (const auto& [id, provider] : providers_) {
                const auto& name = provider.contents.provider.name;
                if (name != path && providerRoomName(name) != path) continue;
                if (!target.empty()) throw std::runtime_error("Provider name is ambiguous; use its listed room path");
                target = provider.roomId;
            }
        }
        if (target.empty()) throw std::runtime_error("Unknown room");
        if (target == location_) return;
        if (target != "system_hub" && location_ != "system_hub")
            throw std::runtime_error("Return to System Hub before entering another provider room");
        location_ = std::move(target);
    }

    std::vector<MMO::ToolDescriptor> toolsHere() const {
        std::vector<MMO::ToolDescriptor> result;
        if (const auto* group = providerInRoom(location_)) {
            for (const auto& tool : worldVerbs())
                if (tool.provider.instance == group->provider.instance) result.push_back(tool);
        }
        return result;
    }
    std::vector<MMO::RegisteredTool> worldVerbs(uint64_t* revision = nullptr) const {
        const auto& registry = MMO::ToolRegistry::instance();
        if (inSandbox()) {
            auto verbs = registry.getRegisteredTools(revision, toolExecutionMode_);
            std::erase_if(verbs, [&](const auto& tool) { return !providers_.contains(tool.provider.instance); });
            return verbs;
        }
        if (revision) *revision = registry.version();
        std::vector<MMO::RegisteredTool> verbs;
        for (const auto& [_, room] : providers_) {
            for (const auto& tool : room.contents.tools)
                if (tool.isWorldVerb())
                    verbs.push_back({tool, room.contents.provider});
        }
        std::sort(verbs.begin(), verbs.end(), [](const auto& a, const auto& b) { return a.tool_id < b.tool_id; });
        return verbs;
    }

    bool catalogPageVisible() const {
        const auto* group = providerInRoom(location_);
        // Keep the displayed page while a provider action may hold its catalog lock.
        return !inSandbox() && group && openResourceCatalog_.is_object() &&
            (pendingAction_ || catalogPageCurrent(openResourceCatalog_, group->provider.name));
    }

    std::vector<MMO::RegisteredResource> visibleResources(bool includeCatalog) const {
        std::vector<MMO::RegisteredResource> entities;
        if (const auto* group = providerInRoom(location_)) {
            for (const auto& resource : resourcesHere())
                if (resource.parent_id.empty()) entities.push_back({resource, group->provider});
            if (includeCatalog) appendCatalogEntities(entities, openResourceCatalog_, group->provider);
        }
        return entities;
    }

    bool startResourceAction(const std::string& command) {
        const auto id = worldVerbId(command);
        uint64_t revision = 0;
        const auto verbs = worldVerbs(&revision);
        const auto verb = std::find_if(verbs.begin(), verbs.end(), [&](const auto& item) { return item.tool_id == id; });
        if (verb == verbs.end()) return false;

        std::packaged_task<nlohmann::json()> dispatch([command, actionId = ++nextActionId_, revision,
            provider = verb->provider.instance, entities = visibleResources(openResourceCatalog_.is_object()),
            mode = toolExecutionMode_, profile = sandboxProfile_] {
            const auto root = profile ? profile->drivesRoot() : std::string{};
            return WorldToolDispatch::execute(command, actionId, revision, entities, provider, mode, root);
        });
        // The worker owns its inputs. Closing Live never blocks the UI thread on a panel request.
        PendingAction pending{command, dispatch.get_future()};
        std::thread(std::move(dispatch)).detach();
        pendingAction_.emplace(std::move(pending));
        return true;
    }

    void appendResourceActions(std::string& feedback, std::span<const MMO::RegisteredResource> entities,
                           std::string_view resourceId = {}) const {
        auto verbs = worldVerbs();
        std::erase_if(verbs, [](const auto& verb) { return verb.worldArgumentType() != MMO::WorldArgumentType::Entity; });
        const auto actions = worldActionCommands(verbs, entities, resourceId, toolExecutionMode_);
        if (actions.empty()) return;
        feedback += "\n\nAvailable resource actions";
        for (const auto& action : actions) feedback += '\n' + action;
    }
    const std::vector<MMO::ResourceDescriptor>& resourcesHere() const {
        return resourcesInRoom(location_);
    }

    std::string describeResourceChanges(const std::vector<MMO::ResourceDescriptor>& before,
                                        const std::vector<MMO::ResourceDescriptor>& after) const {
        const auto* group = providerInRoom(location_);
        if (!group) return {};
        std::map<std::string, const MMO::ResourceDescriptor*> previous, current;
        for (const auto& resource : before)
            if (resource.parent_id.empty()) previous.emplace(resource.resource_id, &resource);
        for (const auto& resource : after)
            if (resource.parent_id.empty()) current.emplace(resource.resource_id, &resource);
        std::ostringstream text;
        const auto line = [&](const char* change, const MMO::ResourceDescriptor& resource) {
            text << change << ": " << providerRoomName(group->provider.name) << " / " << resource.name
                 << " (" << resource.resource_id << ")\n";
        };
        for (const auto& [id, resource] : current) {
            const auto old = previous.find(id);
            if (old == previous.end()) line("Added", *resource);
            else {
                const auto& p = *old->second;
                // Frame-level state changes refresh the projection without adding history.
                if (p.runtime_id != resource->runtime_id || p.name != resource->name ||
                    p.kind != resource->kind || p.parent_id != resource->parent_id)
                    line("Updated", *resource);
            }
        }
        for (const auto& [id, resource] : previous)
            if (!current.count(id)) line("Removed", *resource);
        return text.str();
    }
    static std::string folded(std::string value) {
        for (auto& c : value) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        return value;
    }
    bool resourceCatalogCommand(const std::string& command) {
        const auto split = command.find(' ');
        if (split == std::string::npos) return false;
        const auto verb = command.substr(0, split);
        if (verb != "open" && verb != "close" && verb != "next" && verb != "inspect") return false;
        const auto argument = command.substr(split + 1);
        const auto scope = verb == "inspect" ? folded(argument).rfind(" in ") : std::string::npos;
        if (verb == "inspect" && scope == std::string::npos) return false;
        const auto target = folded(scope == std::string::npos ? argument : argument.substr(scope + 4));
        for (const auto& root : resourcesHere()) {
            if (root.kind != applicationCatalogKind ||
                (folded(root.resource_id) != target && folded(root.name) != target)) continue;
            const auto& provider = providerInRoom(location_)->provider;
            if (verb == "close") {
                openResourceCatalog_ = nullptr;
                record(command, root.name + " closed.");
                return true;
            }
            if (verb == "inspect") {
                const auto entry = catalogEntry(openResourceCatalog_, argument.substr(0, scope));
                if (!entry) throw std::runtime_error("Open the catalog and select an entry from its current page");
                auto result = performWorldAction({GRIM_RESOURCE_INSPECT, provider.name,
                    openResourceCatalog_.at("provider_instance").get<std::string>(),
                    entry->first, root.resource_id, entry->second});
                if (result.data.is_object()) {
                    resourceInspection_ = MMO::RegisteredResource{
                        result.data.at("resource").get<MMO::ResourceDescriptor>(), provider};
                    std::vector<MMO::RegisteredResource> entities;
                    appendCatalogEntities(entities, openResourceCatalog_, provider);
                    appendResourceActions(result.feedback, entities, entry->first);
                }
                record(command, result.feedback);
                return true;
            }
            size_t offset = 0;
            if (verb == "next") {
                if (!openResourceCatalog_.is_object() || openResourceCatalog_.at("next_offset").is_null())
                    throw std::runtime_error("No next page in this catalog");
                offset = openResourceCatalog_.at("next_offset").get<size_t>();
            }
            auto result = performWorldAction({GRIM_RESOURCE_OPEN, provider.name, provider.instance,
                root.resource_id, {}, root.runtime_id, offset});
            appendCatalogPageGuidance(result, root.resource_id, "inspect");
            std::vector<MMO::RegisteredResource> entities;
            appendCatalogEntities(entities, result.data, provider);
            appendResourceActions(result.feedback, entities);
            openResourceCatalog_ = std::move(result.data);
            record(command, result.feedback);
            return true;
        }
        return false;
    }
    void inspectResource(const std::string& command, const MMO::ResourceDescriptor& resource) {
        const auto* group = providerInRoom(location_);
        if (resource.kind == applicationCatalogKind) {
            const auto result = performWorldAction({GRIM_RESOURCE_INSPECT, group->provider.name,
                group->provider.instance, resource.resource_id, {}, resource.runtime_id});
            if (result.data.is_object()) {
                resourceInspection_ = MMO::RegisteredResource{
                    result.data.at("resource").get<MMO::ResourceDescriptor>(), group->provider};
            }
            record(command, result.feedback);
            return;
        }
        const MMO::RegisteredResource registered{resource, group->provider};
        resourceInspection_ = registered;
        auto feedback = resourceInspectionFeedback(registered);
        std::vector<MMO::RegisteredResource> entities;
        for (const auto& candidate : resourcesHere())
            if (candidate.parent_id.empty()) entities.push_back({candidate, group->provider});
        appendResourceActions(feedback, entities, resource.resource_id);
        record(command, feedback);
    }
    std::vector<MMO::ToolDescriptor> inspectableTools() const {
        return catalogOpen_ ? catalogModelTools() : toolsHere();
    }
    std::vector<MMO::ToolDescriptor> catalogModelTools() const {
        std::vector<MMO::ToolDescriptor> result;
        for (const auto& tool : worldVerbs()) result.push_back(tool);
        return result;
    }
    WorldResourceResult readToolCatalog() const {
        const auto tools = catalogModelTools();
        auto result = performWorldAction(WorldToolCatalogAction{
            .operation = GRIM_RESOURCE_OPEN, .liveTools = std::span{tools}, .mode = toolExecutionMode_});
        result.feedback += "Use inspect <tool_id> for its contract.\n";
        return result;
    }
    std::string describeRoomTools() const {
        const auto tools = toolsHere();
        return performWorldAction(WorldToolCatalogAction{
            .operation = GRIM_RESOURCE_OPEN, .liveTools = std::span{tools},
            .heading = inSandbox() ? "Sandbox tools in this room" : "Model tools in this room",
            .mode = toolExecutionMode_}).feedback;
    }
    void record(const std::string& action, const std::string& feedback) {
        history_.push_back({action, feedback, observation()});
    }
    Document document_;
    std::map<std::string, ProviderRoom> providers_;
    std::map<std::string, std::string> providerIdsByRoom_;
    std::string location_ = "system_hub";
    std::string navigationPersistenceError_;
    uint64_t moves_ = 0;
    uint64_t nextActionId_ = 0;
    MMO::ToolExecutionMode toolExecutionMode_ = MMO::ToolExecutionMode::Production;
    std::shared_ptr<LiveSandboxProfile> sandboxProfile_;
    struct PendingAction {
        std::string command;
        std::future<nlohmann::json> result;
    };
    std::optional<PendingAction> pendingAction_;
    bool catalogOpen_ = false;
    nlohmann::json resourceInspection_ = nullptr;
    nlohmann::json openResourceCatalog_ = nullptr;
    std::optional<HubGoal> hubGoal_;
    std::vector<Entry> history_;
};
}
