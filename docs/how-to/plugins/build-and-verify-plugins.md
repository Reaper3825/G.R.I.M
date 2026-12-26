# Build and verify native plugins

Use this guide to build a standalone provider or verify registration and lifecycle behavior with the focused test suite. Use installed dependencies and a matching ABI. The [plugin deployment reference](../../../plugins/README.md) describes the individual providers.

## Independent plugin builds

The standalone CMake entry point builds plugins with installed dependencies
without configuring or building GRIM. Native UI plugins import host C++ symbols
and need the matching host import library. See
[native provider panels](../../reference/plugins/plugin-api.md#native-provider-panels).

    cmake -S plugins -B .codex-build/plugins-standalone -G "Visual Studio 17 2022" -A x64 -DGRIM_DEPLOY_PLUGINS=ON -DGRIM_PLUGIN_DEPLOY_DIR=.codex-build/plugins-standalone/deployed_plugins
    cmake --build .codex-build/plugins-standalone --config Release --target deploy_osint_plugin deploy_network_test_plugin --parallel 2

On Windows, nlohmann_json is discovered from the existing vcpkg_installed tree.
Other platforms can supply its installed package through CMAKE_PREFIX_PATH.
Nothing downloads or installs packages. Each plugin subdirectory can also be
configured independently with its own build directory.

Build output goes into the build directory's `plugins` folder by default.
Deployment publishes to `deployed_plugins/` under the GRIM root unless you
set `GRIM_PLUGIN_DEPLOY_DIR`. Host builds deploy by default. To deploy from a
standalone build, set `-DGRIM_DEPLOY_PLUGINS=ON` and build the default target or
`deploy_<plugin-target>`.

The published folder contains the library, manifest, and selected private runtime
DLLs. Identical files keep their timestamps. Stop the host before updating a
bundle. To disable a plugin, remove its bundle folder before the next startup.
See [build instructions](../../../plugins/README.md).

Each library logs through its private bridge to the plugin API.

## Verification

Run the focused host-only suite with an existing MSVC installation:

    powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_plugin_shutdown.ps1

The suite builds small plugin DLL fixtures and uses the real loader, API, and
registry with stubbed host services. It checks discovery, ABI rejection, failed
initialization cleanup, atomic publication, aliases, copied metadata and results,
missing or malformed results, provider ownership, and draining active calls. It
also checks folder additions and removals, queued reloads, rejected and successful
replacements, and cleanup by provider generation. The suite runs without
building or starting GRIM or training or runtime targets.

To inspect registrations from the independently built real plugins as well,
without invoking scans or network tests:

    powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_plugin_shutdown.ps1 -PluginDirectory .codex-build/plugins-standalone/deployed_plugins
