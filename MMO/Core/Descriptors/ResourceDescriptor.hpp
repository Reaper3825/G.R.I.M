#pragma once
#include <cstdint>
#include <string>
#include <stdexcept>
#include <nlohmann/json.hpp>

namespace GRIM::MMO {
// Resource IDs are scoped to a provider generation. Runtime IDs distinguish live bindings.
struct ResourceDescriptor {
    std::string resource_id, kind, name;
    std::string parent_id; // Optional parent within this provider generation.
    uint64_t runtime_id = 0;
    nlohmann::json state = nlohmann::json::object();
    bool operator==(const ResourceDescriptor&) const = default;
};
inline void to_json(nlohmann::json& j, const ResourceDescriptor& r) {
    j = {{"resource_id", r.resource_id}, {"kind", r.kind}, {"name", r.name},
         {"parent_id", r.parent_id}, {"runtime_id", r.runtime_id},
         {"state", r.state}};
}

inline void from_json(const nlohmann::json& j, ResourceDescriptor& r) {
    j.at("resource_id").get_to(r.resource_id);
    j.at("kind").get_to(r.kind);
    j.at("name").get_to(r.name);
    r.parent_id = j.value("parent_id", std::string{});
    if (!j.at("runtime_id").is_number_unsigned()) throw std::invalid_argument("Invalid resource runtime ID");
    j.at("runtime_id").get_to(r.runtime_id);
    r.state = j.at("state");
}
}
