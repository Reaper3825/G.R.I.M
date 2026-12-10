#include "world_document.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <fstream>
#include <random>
#include <iomanip>
#include <sstream>
#include <cctype>
#include <set>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace GRIM::WorldLab {
std::string makeEnvironmentId() {
    std::random_device random;
    std::ostringstream out;out << "env-" << std::hex << std::setfill('0');
    for(int i=0;i<4;++i)out << std::setw(8) << static_cast<uint32_t>(random());
    return out.str();
}
namespace {
void require(bool ok, const std::string& message) { if (!ok) throw std::runtime_error(message); }
bool room(const Entity* e) { return e && e->kind == "room"; }
bool holder(const Entity* e) { return e && (e->kind == "room" || e->kind == "container" || e->kind == "supporter"); }
std::string allocate(Document& d) {
    for (;;) {
        require(d.nextId < 1000000000, "Entity ID limit reached");
        auto id = "e" + std::to_string(d.nextId++);
        if (!d.find(id) && std::none_of(d.passages.begin(), d.passages.end(), [&](const auto& p){ return p.id == id; })) return id;
    }
}
}
namespace {
std::uint32_t metadataVersion(const nlohmann::json& j) {
    const auto& value=j.at("version");
    require(value.is_number_integer() && value > 0 && value <= UINT32_MAX,
            "Metadata version must be a positive uint32 integer");
    return value.get<std::uint32_t>();
}
bool metadataText(const std::string& value) {
    return !value.empty() && value.size()<=256 && value.find_first_of("\r\n\0",0,3)==std::string::npos;
}
}
void to_json(nlohmann::json& j,const Entity& e) {
    j={{"id",e.id},{"name",e.name},{"kind",e.kind},{"parent",e.parent},{"description",e.description},{"state",e.state}};
    if(!e.openProvider.empty())j["open_provider"]=e.openProvider;
    if(e.pluginBinding) {
        const auto& b=*e.pluginBinding;
        j["plugin_binding"]={{"provider_name",b.providerName},{"contract",b.contract},{"version",b.version}};
    }
    if(e.resourceBinding)j["resource_binding"]={{"type",e.resourceBinding->type},{"key",e.resourceBinding->key}};
    if(e.assetSource) {
        const auto& b=*e.assetSource;
        j["asset_source"]={{"asset_id",b.assetId},{"entity_id",b.entityId},{"version",b.version}};
    }
    if(e.initialState)j["initial_state"]=*e.initialState;
}
void from_json(const nlohmann::json& j,Entity& e) {
    require(!j.contains("examine_provider"),"Use open_provider on a container for catalog observations");
    Entity candidate{j.at("id"),j.at("name"),j.at("kind"),j.at("parent"),j.at("description"),j.at("state"),j.value("open_provider",std::string{})};
    if(j.contains("plugin_binding")) {
        const auto& b=j.at("plugin_binding");
        candidate.pluginBinding=PluginBinding{b.at("provider_name").get<std::string>(),b.at("contract").get<std::string>(),metadataVersion(b)};
    }
    if(j.contains("resource_binding")) {
        const auto& b=j.at("resource_binding");
        candidate.resourceBinding=ResourceBinding{b.at("type").get<std::string>(),b.at("key").get<std::string>()};
    }
    if(j.contains("asset_source")) {
        const auto& b=j.at("asset_source");
        candidate.assetSource=AssetSource{b.at("asset_id").get<std::string>(),b.at("entity_id").get<std::string>(),metadataVersion(b)};
    }
    if(j.contains("initial_state"))candidate.initialState=j.at("initial_state");
    e=std::move(candidate);
}
std::string opposite(const std::string& d) {
    if (d == "north") return "south";
    if (d == "south") return "north";
    if (d == "east") return "west";
    if (d == "west") return "east";
    throw std::runtime_error("Unknown compass direction: " + d);
}
const Entity* Document::find(const std::string& id) const {
    auto it = std::find_if(entities.begin(), entities.end(), [&](const auto& e){return e.id == id;});
    return it == entities.end() ? nullptr : &*it;
}
Entity* Document::find(const std::string& id) { return const_cast<Entity*>(static_cast<const Document*>(this)->find(id)); }
const RoomLayout* Document::position(const std::string& id) const {
    auto it = std::find_if(layout.begin(), layout.end(), [&](const auto& p){return p.id == id;});
    return it == layout.end() ? nullptr : &*it;
}
std::string Document::addRoom(float x, float y) {
    auto id = allocate(*this);
    entities.push_back({id, "Room " + std::to_string(layout.size()+1), "room", "", ""});
    layout.push_back({id,x,y});
    if(!paths.empty()) {
        const auto root=std::find_if(paths.begin(),paths.end(),[](const auto& p){return p.parent.empty();});
        paths.push_back({id,root->id,id});
    }
    if (spawn.empty()) spawn = id;
    return id;
}
std::string Document::addObject(const std::string& parent, const std::string& kind) {
    require(holder(find(parent)), "Select a room, container, or supporter first");
    require(kind == "object" || kind == "key" || kind == "container" || kind == "supporter" || kind == "food", "Unsupported object kind");
    auto id = allocate(*this);
    entities.push_back({id, "New " + kind, kind, parent, ""});
    return id;
}
std::string Document::connect(const std::string& from, const std::string& to, const std::string& direction) {
    require(paths.empty(), "Path worlds use room addresses instead of compass passages");
    require(room(find(from)) && room(find(to)) && from != to, "Connect two different rooms");
    const auto reverse = opposite(direction);
    for (const auto& p : passages) {
        require(!((p.from == from && p.direction == direction) || (p.to == from && opposite(p.direction) == direction)), "That exit is already connected");
        require(!((p.from == to && p.direction == reverse) || (p.to == to && opposite(p.direction) == reverse)), "The destination exit is already connected");
        require(!((p.from == from && p.to == to) || (p.from == to && p.to == from)), "These rooms are already connected");
    }
    auto id = allocate(*this); passages.push_back({id,from,to,direction}); return id;
}
void Document::moveRoom(const std::string& id, float x, float y) {
    for (auto& p : layout) if (p.id == id) { p.x=x; p.y=y; return; }
    throw std::runtime_error("Room no longer exists");
}
void Document::enablePathNavigation(const std::string& root) {
    require(room(find(root)),"Choose a root room first");
    require(passages.empty(),"Remove compass passages before enabling path navigation");
    if(!paths.empty())return;
    for(const auto& e:entities)if(e.kind=="room")paths.push_back({e.id,e.id==root?"":root,e.id==root?"":e.id});
}
std::string Document::roomPath(const std::string& id) const {
    std::vector<std::string> segments;std::set<std::string> seen;
    auto node=id;
    while(!node.empty()) {
        require(seen.insert(node).second,"Navigation cycle");
        const auto p=std::find_if(paths.begin(),paths.end(),[&](const auto& p){return p.id==node;});
        require(p!=paths.end(),"Missing navigation room");
        if(!p->parent.empty())segments.push_back(p->segment);
        node=p->parent;
    }
    std::string result;
    for(auto it=segments.rbegin();it!=segments.rend();++it)result+="/"+*it;
    return result.empty()?"/":result;
}
void Document::setRoomPath(const std::string& id,const std::string& path) {
    require(!path.empty() && path.front()=='/' && path.size()<=509,"Enter an absolute room path (509 bytes max)");
    auto entry=std::find_if(paths.begin(),paths.end(),[&](const auto& p){return p.id==id;});
    require(entry!=paths.end(),"Enable path navigation first");
    if(path==roomPath(id))return;
    require(!entry->parent.empty() && path!="/","The root address is fixed at /");
    const auto slash=path.find_last_of('/');
    const auto parentPath=slash==0?"/":path.substr(0,slash);
    std::string parent;
    for(const auto& p:paths)if(roomPath(p.id)==parentPath){parent=p.id;break;}
    require(!parent.empty(),"Parent room path does not exist");
    auto candidate=*this;
    auto& changed=candidate.paths[static_cast<size_t>(entry-paths.begin())];
    changed.parent=parent;changed.segment=path.substr(slash+1);
    candidate.validate();*this=std::move(candidate);
}
void Document::erase(const std::string& id) {
    std::set<std::string> removed{id};
    bool changed;
    do {
        changed=false;
        for(const auto& p:paths)if(removed.count(p.parent))changed|=removed.insert(p.id).second;
        for(const auto& e:entities)if(removed.count(e.parent))changed|=removed.insert(e.id).second;
    } while(changed);
    paths.erase(std::remove_if(paths.begin(),paths.end(),[&](const auto& p){return removed.count(p.id);}),paths.end());
    entities.erase(std::remove_if(entities.begin(),entities.end(),[&](const auto& e){return removed.count(e.id);}),entities.end());
    layout.erase(std::remove_if(layout.begin(),layout.end(),[&](const auto& p){return removed.count(p.id);}),layout.end());
    for (const auto& p : passages) if (removed.count(p.from) || removed.count(p.to)) removed.insert(p.id);
    passages.erase(std::remove_if(passages.begin(),passages.end(),[&](const auto& p){return removed.count(p.id)||removed.count(p.from)||removed.count(p.to);}),passages.end());
    for (auto& p : passages) if (removed.count(p.key)) { p.key.clear(); if(p.doorState=="locked")p.doorState="closed"; }
    if (removed.count(spawn)) spawn = layout.empty() ? "" : layout.front().id;
}
void Document::validate() const {
    require(!environmentId.empty() && environmentId.size()<=128 &&
        std::all_of(environmentId.begin(),environmentId.end(),[](unsigned char c){return std::isalnum(c) || c=='-' || c=='_';}),"Invalid environment ID");
    require(!title.empty() && title.size() <= 256, "World title must contain 1-256 bytes");
    require(entities.size() <= 10000 && passages.size() <= 20000, "World is too large");
    require(nextId > 0 && nextId < 1000000000, "Invalid next ID");
    std::set<std::string> ids, positions;
    std::set<std::pair<std::string,std::string>> exits, pairs;
    for (const auto& e : entities) {
        require(!e.id.empty() && e.id.size() <= 128 && ids.insert(e.id).second, "Duplicate or invalid entity ID");
        require(!e.name.empty() && e.name.size() <= 256 && e.description.size() <= 16384, "Invalid name or description: " + e.id);
        require(e.openProvider.empty() ||
                ((e.openProvider == "tool_catalog" || e.openProvider == "application_catalog") &&
                 e.kind == "container"), "Invalid open provider: " + e.id);
        require(e.kind=="room" || e.kind=="object" || e.kind=="key" || e.kind=="container" || e.kind=="supporter" || e.kind=="food", "Unsupported kind: " + e.kind);
        require(e.state=="open" || e.state=="closed", "Invalid container state");
        if(e.pluginBinding) {
            const auto& b=*e.pluginBinding;
            require(e.kind=="room" && metadataText(b.providerName) && metadataText(b.contract) && b.version>0,
                    "Invalid room plugin binding: " + e.id);
        }
        if(e.resourceBinding) {
            const auto& b=*e.resourceBinding;
            require(e.kind!="room" && metadataText(b.type) && metadataText(b.key),"Invalid object resource binding: " + e.id);
        }
        if(e.assetSource) {
            const auto& b=*e.assetSource;
            require(metadataText(b.assetId) && metadataText(b.entityId) && b.version>0,"Invalid asset provenance: " + e.id);
        }
        require(!e.initialState || e.initialState->is_object(),"Initial state metadata must be an object: " + e.id);
        if(e.kind=="room") require(e.parent.empty(), "Rooms cannot have a parent");
        else {
            require(holder(find(e.parent)), "Object has no valid location: " + e.name);
            std::set<std::string> chain{e.id};
            auto p = find(e.parent);
            while(p) { require(chain.insert(p->id).second, "Containment cycle: " + e.name); p=find(p->parent); }
        }
    }
    for(const auto& p:layout) {
        require(room(find(p.id)) && positions.insert(p.id).second, "Invalid or duplicate room layout");
        require(std::isfinite(p.x) && std::isfinite(p.y) && std::abs(p.x)<=1e6f && std::abs(p.y)<=1e6f, "Room position is out of range");
    }
    for(const auto& e:entities) if(e.kind=="room") require(positions.count(e.id)!=0, "Room has no layout");
    if(!paths.empty()) {
        require(passages.empty(),"Path worlds cannot contain compass passages");
        std::set<std::string> pathIds,addresses;size_t roots=0;
        for(const auto& p:paths) {
            require(room(find(p.id)) && pathIds.insert(p.id).second,"Invalid or duplicate navigation room");
            if(p.parent.empty()){++roots;require(p.segment.empty(),"Root segment must be empty");}
            else {
                require(room(find(p.parent)),"Missing navigation parent");
                require(!p.segment.empty() && p.segment.size()<=80 && std::all_of(p.segment.begin(),p.segment.end(),[](unsigned char c){
                    return (c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9') || c=='_' || c=='-';
                }),"Path segments use 1-80 ASCII letters, digits, underscores or hyphens");
            }
        }
        require(roots==1,"Path navigation requires exactly one root");
        require(pathIds.size()==positions.size(),"Every room needs a navigation entry");
        for(const auto& p:paths){const auto address=roomPath(p.id);require(address.size()<=509 && addresses.insert(address).second,"Duplicate or oversized room path");}
    }
    require(layout.empty() ? spawn.empty() : room(find(spawn)), "Player start must be a room");
    for(const auto& p:passages) {
        require(!p.id.empty() && p.id.size()<=128 && ids.insert(p.id).second, "Duplicate or invalid passage ID");
        require(room(find(p.from)) && room(find(p.to)) && p.from!=p.to, "Invalid passage endpoints");
        require(exits.insert({p.from,p.direction}).second && exits.insert({p.to,opposite(p.direction)}).second, "Multiple passages use the same exit");
        require(pairs.insert({std::min(p.from,p.to),std::max(p.from,p.to)}).second, "Duplicate room connection");
        require(p.doorName.size()<=80, "Door name exceeds 80 bytes");
        require(p.doorState=="open" || p.doorState=="closed" || p.doorState=="locked", "Invalid door state");
        require(p.key.empty() || (find(p.key) && find(p.key)->kind=="key"), "Door must reference a key");
        require(p.doorName.empty() ? (p.key.empty() && p.doorState=="open") : (p.doorState!="locked" || !p.key.empty()), "Locked doors need a name and matching key");
    }
}
nlohmann::json Document::json() const {
    nlohmann::json j={{"format","grim-world"},{"title",title},{"spawn",spawn},{"next_id",nextId},
        {"entities",nlohmann::json::array()},{"passages",nlohmann::json::array()},{"editor",{{"rooms",nlohmann::json::array()}}}};
    j["environment_id"]=environmentId;
    if(!paths.empty()) {
        j["navigation"]={{"mode","path"},{"rooms",nlohmann::json::array()}};
        for(const auto& p:paths)j["navigation"]["rooms"].push_back({{"id",p.id},{"parent",p.parent},{"segment",p.segment}});
    }
    for(const auto& e:entities)j["entities"].push_back(e);
    for(const auto& p:passages) j["passages"].push_back({{"id",p.id},{"from",p.from},{"to",p.to},{"direction",p.direction},{"door_name",p.doorName},{"door_state",p.doorState},{"key",p.key}});
    for(const auto& p:layout) j["editor"]["rooms"].push_back({{"id",p.id},{"x",p.x},{"y",p.y}});
    return j;
}
nlohmann::json Document::gameJson() const {
    auto j=json();
    for(const auto* field:{"editor","next_id","title","environment_id"})j.erase(field);
    return j;
}
Document Document::parse(const nlohmann::json& j) {
    require(j.at("format")=="grim-world","Unsupported world file format");
    Document d;
    d.environmentId=j.at("environment_id").get<std::string>();
    for(const auto* field:{"objective","solution","win_conditions","fail_conditions"})
        require(!j.contains(field),"Worlds store Goals and solutions separately");
    d.title=j.at("title").get<std::string>(); d.spawn=j.at("spawn").get<std::string>();
    require(j.at("next_id").is_number_integer(),"Invalid next ID");
    const auto next=j.at("next_id").get<int64_t>(); require(next>0 && next<1000000000,"Invalid next ID"); d.nextId=static_cast<unsigned>(next);
    require(j.at("entities").is_array() && j.at("passages").is_array() && j.at("editor").at("rooms").is_array(), "Expected world arrays");
    for(const auto& e:j.at("entities")) {
        d.entities.push_back(e.get<Entity>());
    }
    for(const auto& p:j.at("passages")) d.passages.push_back({p.at("id"),p.at("from"),p.at("to"),p.at("direction"),p.value("door_name",std::string{}),p.value("door_state",std::string{"open"}),p.value("key",std::string{})});
    for(const auto& p:j.at("editor").at("rooms")) d.layout.push_back({p.at("id"),p.at("x"),p.at("y")});
    if(j.contains("navigation")) {
        const auto& navigation=j.at("navigation");
        require(navigation.at("mode")=="path" && navigation.at("rooms").is_array() && !navigation.at("rooms").empty(),"Invalid path navigation");
        for(const auto& p:navigation.at("rooms"))d.paths.push_back({p.at("id"),p.at("parent"),p.at("segment")});
    }
    d.validate(); return d;
}
Document Document::initial() { Document d; auto id=d.addRoom(80,80); d.find(id)->name="Starting room"; return d; }
Editor::Editor():current_(Document::initial()) {}
void Editor::reset(const Document& document) {document.validate();current_=document;undo_.clear();redo_.clear();saved_=current_.json();}
bool Editor::change(const std::function<void(Document&)>& operation) {
    auto candidate=current_; operation(candidate); candidate.validate();
    if(candidate.json()==current_.json()) return false;
    undo_.push_back(current_); if(undo_.size()>100) undo_.erase(undo_.begin());
    current_=std::move(candidate); redo_.clear(); return true;
}
bool Editor::undo() { if(undo_.empty()) return false; redo_.push_back(current_); current_=std::move(undo_.back()); undo_.pop_back(); return true; }
bool Editor::redo() { if(redo_.empty()) return false; undo_.push_back(current_); current_=std::move(redo_.back()); redo_.pop_back(); return true; }
bool Editor::dirty() const { return current_.json()!=saved_; }
void Editor::save(const std::filesystem::path& path) {
    current_.validate(); const auto serialized=current_.json();
    saveJsonFile(path,serialized);saved_=serialized;
}
void saveJsonFile(const std::filesystem::path& path,const nlohmann::json& serialized) {
    require(!path.empty(),"Enter a world file path");
    // Write alongside the destination, then replace atomically. Never truncate the old save.
    // An exclusively created staging directory avoids clobbering an unrelated
    // .tmp file or another editor's in-progress save.
    auto staging=path;
    staging += ".saving-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    require(std::filesystem::create_directory(staging),"Cannot create save staging directory");
    const auto temp=staging/"world.json";
    struct Cleanup {
        std::filesystem::path file, directory;
        ~Cleanup(){std::error_code ec;std::filesystem::remove(file,ec);std::filesystem::remove(directory,ec);}
    } cleanup{temp,staging};
    { std::ofstream out(temp,std::ios::binary|std::ios::trunc);
      if (!out) {
          const auto utf8 = temp.u8string();
          throw std::runtime_error("Cannot open save file: " +
              std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size()));
      }
      out << serialized.dump(2) << '\n'; out.close(); require(bool(out),"Failed to write world file"); }
#ifdef _WIN32
    if(!MoveFileExW(temp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) {
        const auto error=GetLastError();
        throw std::runtime_error("Cannot replace world file (Windows error " + std::to_string(error) + ")");
    }
#else
    std::filesystem::rename(temp,path);
#endif
}
nlohmann::json loadJsonFile(const std::filesystem::path& path) {
    require(std::filesystem::file_size(path)<=16*1024*1024,"World file exceeds 16 MB");
    std::ifstream in(path,std::ios::binary); require(bool(in),"Cannot open world file");
    nlohmann::json j; in >> j; in >> std::ws;
    require(in.eof(),"Unexpected trailing data in world file");
    return j;
}
void Editor::load(const std::filesystem::path& path) {
    const auto source=loadJsonFile(path);
    auto candidate=Document::parse(source);
    change([&](Document& d){d=candidate;}); saved_=candidate.json();
}
void Editor::newWorld() { change([](Document& d){d=Document::initial();}); saved_=nullptr; }
void Editor::copyWorld() { change([](Document& d){d.environmentId=makeEnvironmentId();});markUnsaved(); }
}
