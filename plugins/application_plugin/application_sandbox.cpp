#include "application_sandbox.hpp"
#include <fstream>
#include <set>

namespace GRIM::Applications {
namespace {
namespace fs = std::filesystem;
std::mutex catalogsMutex;
std::map<fs::path, std::shared_ptr<Catalog>> catalogs;

std::vector<Application> readApplications(const fs::path& manifest) {
    if (!fs::exists(manifest)) return {};
    if (!fs::is_regular_file(manifest) || fs::file_size(manifest) > 1024 * 1024)
        throw std::runtime_error("Invalid Sandbox application manifest");
    std::ifstream stream(manifest, std::ios::binary);
    const auto data = nlohmann::json::parse(stream);
    const auto& entries = data.at("applications");
    if (data.at("version") != 1 || !entries.is_array() || entries.size() > 1000)
        throw std::runtime_error("Invalid Sandbox application manifest");
    std::set<std::string> seen;
    std::vector<Application> applications;
    for (const auto& entry : entries) {
        auto id = entry.at("id").get<std::string>();
        auto name = entry.at("name").get<std::string>();
        if (id.empty() || id.size() > 128 || id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789._-") != std::string::npos ||
            !seen.insert(id).second || name.empty() || name.size() > 256 || name.find_first_of("\r\n\0", 0, 3) != std::string::npos)
            throw std::runtime_error("Invalid or duplicate Sandbox application identity");
        applications.push_back({"sandbox.profile", id, std::move(name), "simulated", id, "", entry.value("available", true)});
    }
    return applications;
}
}

std::shared_ptr<Catalog> sandboxCatalog(std::string_view drivesRoot) {
    const fs::path supplied{std::u8string(drivesRoot.begin(), drivesRoot.end())};
    if (!supplied.is_absolute()) throw std::runtime_error("Sandbox application catalog requires a staged profile");
    const auto root = fs::canonical(supplied);
    if (root.filename() != "drives" || root.parent_path().filename() != "profile" || !fs::is_directory(root))
        throw std::runtime_error("Sandbox application catalog requires a staged profile drive directory");

    std::lock_guard lock(catalogsMutex);
    std::erase_if(catalogs, [](const auto& item) {
        std::error_code error;
        return !fs::exists(item.first, error) && !error;
    });
    if (const auto existing = catalogs.find(root); existing != catalogs.end()) return existing->second;

    auto applications = readApplications(root.parent_path() / "applications.json");
    auto running = std::make_shared<std::set<std::string>>();
    std::vector<Backend> backends{{"sandbox-profile", [applications = std::move(applications)] { return applications; }}};
    auto catalog = std::make_shared<Catalog>(std::move(backends),
        [running](const Application& app) { running->insert(app.nativeId); },
        [running](const Application& app) {
            return ApplicationStatus{Availability::Available,
                running->contains(app.nativeId) ? RunningState::Running : RunningState::NotRunning};
        });
    catalog->request("refresh", nlohmann::json::object());
    catalogs.emplace(root, catalog);
    return catalog;
}

void clearSandboxCatalogs() {
    std::lock_guard lock(catalogsMutex);
    catalogs.clear();
}
}
