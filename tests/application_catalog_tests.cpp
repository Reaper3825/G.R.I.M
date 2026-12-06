#include "plugins/application_plugin/application_catalog.hpp"
#include "commands/command_result.hpp"
#include <iostream>
#include <set>

using namespace GRIM::Applications;
using Json = nlohmann::json;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void rejects(F fn) { bool threw = false; try { fn(); } catch (const std::exception&) { threw = true; } check(threw, "Expected rejection"); }
int main() try {
    Application first{"fixture", "a", "Same display name", "fixture", "first", ""};
    Application second{"fixture", "b", "Same display name", "fixture", "second", ""};
    std::vector<Application> primary{first, second}, secondary{first};
    bool fail = false; int launches = 0;
    Catalog catalog({{"primary", [&] { if (fail) throw std::runtime_error("offline"); return primary; }},
        {"secondary", [&] { return secondary; }}}, [&](const Application& app) { check(app.nativeId == "a", "Wrong launch target"); ++launches; });
    auto state = catalog.request("refresh", Json::object());
    check(state.at("complete") && state.at("applications").size() == 2, "dedup by identity, not name");
    Json selected;
    for (const auto& a : state.at("applications")) if (a.at("state").at("native_id") == "a") selected = a;
    check(selected.at("state").at("sources").size() == 2, "missing provenance");
    check(!selected.contains("operations"), "Application resource retained operations metadata");
    const auto id = selected.at("resource_id");
    const auto runtime = selected.at("runtime_id");
    Json launch{{"resource_id", id}, {"runtime_id", runtime}};
    const auto before = catalog.request("inspect", launch).at("application").at("state");
    check(before.at("availability") == "available" && before.at("launch_outcome") == "not_requested" &&
          before.at("running_state") == "unknown", "Initial production application status is incorrect");
    const auto resource = catalog.resources({});
    catalog.request("refresh", Json::object());
    check(catalog.resources({}) == resource, "unchanged refresh churned resources");
    catalog.request("launch", launch); check(launches == 1, "launch not dispatched");
    catalog.request("refresh", Json::object());
    const auto after = catalog.request("inspect", launch).at("application").at("state");
    check(after.at("launch_outcome") == "requested" && after.at("running_state") == "unknown",
          "Refresh forgot the launch or treated the request as a running process");
    rejects([&] { catalog.request("launch", {{"resource_id", id}}); });
    primary[0].launchTarget = "changed";
    catalog.request("refresh", Json::object());
    rejects([&] { catalog.request("launch", launch); });
    check(launches == 1, "stale launch reached OS");
    fail = true; secondary.clear();
    state = catalog.request("refresh", Json::object());
    check(!state.at("complete").get<bool>() && state.at("applications").size() == 2, "failure erased last good results");
    fail = false; primary.clear();
    check(catalog.request("refresh", Json::object()).at("applications").empty(), "successful removal stale");
    primary = {first};
    state = catalog.request("refresh", Json::object());
    check(state.at("applications").at(0).at("resource_id") == id && state.at("applications").at(0).at("runtime_id") != runtime,
          "recreated identity/generation incorrect");
    primary.clear();
    for (int i = 0; i < 180; ++i) primary.push_back({"fixture", std::to_string(i), "Application " + std::to_string(i), "fixture", "target", ""});
    Catalog paged({{"many", [&] { return primary; }}}, [](const auto&) {});
    auto page = paged.request("refresh", Json::object());
    check(page.at("applications").size() == 25 && page.at("total") == 180, "default pagination missing");
    std::set<std::string> observed;
    for (;;) {
        check(page.dump().size() < 65536, "catalog page exceeds plugin result bound");
        for (const auto& a : page.at("applications")) check(observed.insert(a.at("resource_id")).second, "duplicate catalog page entry");
        if (page.at("next_offset").is_null()) break;
        page = paged.request("list", {{"offset", page.at("next_offset")}});
    }
    check(observed.size() == 180 && paged.resources({}).at(0).at("state").at("total") == 180,
          "pagination hid provider resources");
    Catalog unavailable({{"unavailable", []() -> std::vector<Application> { throw std::runtime_error("offline"); }}}, [](const auto&) {});
    for (int i = 0; i < 2; ++i) {
        const auto failed = unavailable.request("refresh", Json::object());
        check(!failed.at("complete").get<bool>() && !failed.at("errors").at(0).at("retained_previous").get<bool>(),
              "Never-successful backend reported a previous snapshot");
    }
    std::cout << "Application catalog identity, refresh, failure retention, generation guards and snapshot reads passed\n";
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
