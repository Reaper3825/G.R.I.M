#pragma once
#include "world_document.hpp"
#include "resources/models/GRIM-text/Shared/Goal/GoalContract.hpp"
#include <sstream>
#include <iomanip>
#include <optional>
#include <future>

namespace GRIM::WorldLab {
struct PreviewTokenResult {
    std::optional<int> count;
    std::string error;
};
struct GoalAccess {
    std::function<std::vector<nlohmann::json>(const std::string&)> list;
    // Registry metadata and exact ID lookup avoid the Goal search result limit.
    std::function<nlohmann::json()> registry;
    std::function<nlohmann::json(const std::string&)> byId;
    std::function<std::string(const nlohmann::json&)> renderInput;
    std::function<std::future<PreviewTokenResult>(std::string)> countPreviewTokens;
};
inline std::string recordKey(const std::string& text) {
    uint64_t hash=14695981039346656037ull;
    for(unsigned char c:text){hash^=c;hash*=1099511628211ull;}
    std::ostringstream out;out<<std::hex<<hash;return out.str();
}
inline nlohmann::json readEpisodeRecord(const std::filesystem::path& path) {
    auto value=loadJsonFile(path);
    if(value.at("format")!="grim-episode" || value.at("version")!=1)throw std::runtime_error("Unsupported episode record");
    (void)goalFromJson(value.at("selection").at("goal"));
    if(!value.at("commands").is_array() || value.at("commands").size()>1000)throw std::runtime_error("Invalid recorded commands");
    for(const auto& command:value.at("commands")) {
        const auto text=command.get<std::string>();
        if(text.empty() || text.size()>512 || text.find_first_of("\r\n\0",0,3)!=std::string::npos)throw std::runtime_error("Invalid recorded command");
    }
    return value;
}
} // namespace GRIM::WorldLab
