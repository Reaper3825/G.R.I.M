#include "plugins/application_plugin/application_catalog.hpp"
#include "commands/command_result.hpp"
#include <iostream>
#include <set>
#include <windows.h>
int main() try {
    using namespace GRIM::Applications;
    wchar_t executable[32768];
    const auto length = GetModuleFileNameW(nullptr, executable, static_cast<DWORD>(std::size(executable)));
    if (!length || length == std::size(executable)) throw std::runtime_error("Cannot resolve smoke test executable");
    const auto target = std::filesystem::path(std::wstring_view(executable, length)).u8string();
    const auto running = inspectNative({"test", "smoke", "Smoke test", "file", {target.begin(), target.end()}, ""});
    if (running.availability != Availability::Available || running.running != RunningState::Running)
        throw std::runtime_error("Native inspection did not confirm the smoke test process");
    const auto backend = GRIM::Applications::nativeBackend();
    const auto apps = backend.discover();
    std::set<std::string> identities;
    for (const auto& app : apps) {
        if (app.nativeId.empty() || app.name.empty() || app.launchTarget.empty()) throw std::runtime_error("Incomplete application record");
        identities.insert(app.identityNamespace + ":" + app.nativeId);
    }
    GRIM::Applications::Catalog catalog({{backend.name, [&] { return apps; }}},
        [](const auto&) { throw std::runtime_error("Smoke test must never launch applications"); });
    auto page = catalog.request("refresh", nlohmann::json::object());
    if (!page.at("complete").get<bool>() || page.at("total") != identities.size() || catalog.resources({}).at(0).at("state").at("total") != identities.size())
        throw std::runtime_error("Native discovery failed catalog resource read");
    for (;;) {
        if (page.dump().size() > 60000) throw std::runtime_error("Native catalog page too large");
        if (page.at("next_offset").is_null()) break;
        page = catalog.request("list", {{"offset", page.at("next_offset")}});
    }
    std::cout << backend.name << ": " << apps.size() << " application records, " << identities.size() << " distinct identities; no applications launched\n";
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
