# Native GRIM tool plugins

Use this guide to build and deploy native providers and find their individual
contracts. The current host uses [plugin ABI v29](../docs/reference/plugins/plugin-api.md).

- [Build and deployment](#build-and-deployment)
- [Terminal and editor](#terminal-provider)
- [Application discovery](#application-plugin)
- [Perception, voice, UI, and input](#perception-plugin)
- [Native panels](#native-panels)

## Build and deployment

Native UI plugins import host UI classes and must match the host compiler, CRT,
and class ABI. API v15 uses this provider-owned panel model. See
[native panels](../docs/reference/plugins/plugin-api.md#native-provider-panels).
Windows standalone native UI builds require a matching
`-DGRIM_HOST_IMPORT_LIBRARY=<path>`. Host-tree all-target builds link these
plugins against `GRIM_EXPORT` after building the host. Focused native panel
tests use an isolated headless host import library.

GeoSpatial Plugin owns the globe panel and streams Cesium content through the
host viewport and bgfx context. On Windows, deployment places its runtime DLL
dependencies under `deployed_plugins/geospatial_plugin/dependencies/`. The
loader copies them to the instance cache for native loading.

API v3.14 adds guarded hide (`GRIM_UI_HIDE_CURRENT`). Like `ui.show`, `ui.hide`
accepts optional `expected_runtime_id`; World Lab supplies it automatically when
resolving an observed panel. Existing unguarded hide JSON remains supported.

API v3.13 adds guarded panel show and cancellation through the existing UI service.
`ui.show` accepts optional `expected_runtime_id`; `ui.poll` accepts optional `cancel`.
No table or registration layout changes. World Lab uses these to protect observed
panel references and release interrupted requests. See
[manual UI dispatch](../docs/how-to/world/world-lab.md#live-provider-resources).

Pair each provider library with a `<library-stem>.tools.json` sidecar.
Set `TOOL_MANIFEST` on `grim_configure_plugin` to copy the manifest alongside
the library in the build output and deployment folder. See
[tool manifests](../docs/reference/plugins/plugin-api.md#tool-registration).

Use installed dependencies. Standalone builds write to
`.codex-build/plugins-standalone/plugins` by default. Set
`GRIM_PLUGIN_OUTPUT_DIR` to change the output directory. Each plugin subdirectory is also a
standalone CMake project.

Normal host builds (including `cmake --build --preset release -j 100`) automatically
deploy completed plugin bundles into `deployed_plugins/` under the GRIM root.
Building just the `GRIM` target also builds and deploys its plugins. Deployment checks run even when no relinking is needed. They replace missing
or stale files in the deployed bundle.
Windows and macOS host builds use the same plugin catalog as the standalone
build. macOS produces `.dylib` libraries; Windows `.dll` files cannot load there.
World Lab's Live view adds rooms when these plugins publish their providers.
After updating an older UI-only Mac build, reconfigure its existing build tree
and build/deploy the plugins with the Mac's installed dependencies. A standalone
Mac build can use `cmake -S plugins -B build-plugins -DGRIM_DEPLOY_PLUGINS=ON`
(plus the existing toolchain options), then `cmake --build build-plugins`.
The standalone build omits the host. Native device support varies by platform.
For example, the digital screen capture and automation backends are unavailable
on macOS.
Each immediate child folder is named after its native library stem. On Windows,
`deployed_plugins/voice_plugin/` contains `voice_plugin.dll` and
`voice_plugin.tools.json`. Private runtime DLLs go in its `dependencies/` folder.
Deployment keeps identical files and marks the bundle pending while it writes
changes.

Standalone builds default to **no deployment**. Opt in with
`-DGRIM_DEPLOY_PLUGINS=ON` and build `deploy_voice_plugin` or the default target.
Use `-DGRIM_PLUGIN_DEPLOY_DIR=<folder>` to publish to a separate destination.
Disable deployment with `-DGRIM_DEPLOY_PLUGINS=OFF`.

Stop the host before deploying updates. Use the CMake deployment target or
run `deploy_plugin.cmake` with the completed library and its manifest to publish
the bundle. The host loads bundles at startup and releases them at shutdown.
Remove a bundle before the next startup to disable it.

Reconfiguring an existing build upgrades the former default deployment path.
Files from the old flat deployment layout can remain during the transition. If you have existing memory
plugin data, stop the host before copying `plugins/memory_plugin_data/` into
`deployed_plugins/memory_plugin/`. The plugin opens its data beside the library.

See the API reference for ownership, startup and shutdown, limits, and focused
verification. [Plugin API](../docs/reference/plugins/plugin-api.md)

The deployment regression suite builds a small fixture for host and plugin
dependencies without building GRIM. Run it with
`python -m unittest discover -s tests -p test_plugin_deployment.py -v`.

## Terminal provider

`terminal.exec` uses the Terminal plugin's local working directory in
Production and the session's copied drives in Docker Sandbox. Production uses
Git for Windows or another POSIX `sh.exe` on `PATH`. The build pins Coffer
v0.9.8 and its stb header and compiles them with MSVC.

Build the Windows plugin with the existing toolchain:

    cmake -S plugins/terminal_plugin -B .codex-build/terminal-plugin -G "Visual Studio 17 2022" -A x64 -DGRIM_DEPLOY_PLUGINS=ON
    cmake --build .codex-build/terminal-plugin --config Release --target deploy_terminal_plugin

Run the Docker-backed Live Sandbox tests with the temporary fixture.

    powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_plugin_shutdown.ps1 -TestLiveSandbox

PluginManager discovers `terminal_plugin.dll` and `terminal_plugin.tools.json`
in `deployed_plugins/terminal_plugin/` at startup. For an upgrade, move the
old `deployed_plugins/filesystem_plugin/` bundle outside `deployed_plugins`
before launching GRIM. The provider uses the existing plugin ABI.

## Text Editor plugin

The Windows Text Editor provider edits UTF-8 files in the active environment.
Use a drive path such as `D/notes.txt` for the local drive in Production or the
staged drive in Sandbox. Production also accepts `D:/notes.txt`.
Each write action saves immediately. Use `editor.read` or `editor.search` to
get the current `revision` and include it in an edit to reject stale positions.

```text
editor.create {"document":"D/notes.txt","text":"Status: queued\n"}
editor.read {"document":"D/notes.txt","start_line":1,"end_line":1}
editor.search {"document":"D/notes.txt","query":"queued"}
editor.replace {"document":"D/notes.txt","range":{"start":{"line":1,"column":9},"end":{"line":1,"column":15}},"text":"done"}
editor.insert {"document":"D/notes.txt","position":{"line":2,"column":1},"text":"Reviewed\n"}
editor.delete {"document":"D/notes.txt","range":{"start":{"line":2,"column":1},"end":{"line":3,"column":1}}}
```

Lines and columns start at 1. Columns count Unicode code points. A read includes both its start and end lines. Edit ranges exclude the end
position, and search returns ranges in the same format. To fetch the next page,
repeat the read or search with `offset` set to the returned `next_offset`. Exact-match replacement takes
`document`, `revision`, `old`, and `new` and requires a unique literal match.
Files are limited to 64 KiB. World Lab accepts up to 512 bytes per command,
including the verb and JSON, so use separate inserts for longer additions.

```powershell
cmake -S plugins/text_editor_plugin -B .codex-build/text-editor-plugin -G "Visual Studio 17 2022" -A x64 -DGRIM_TEXT_EDITOR_TESTS=ON -DGRIM_DEPLOY_PLUGINS=OFF
cmake --build .codex-build/text-editor-plugin --config Release --target text_editor_plugin_tests
ctest --test-dir .codex-build/text-editor-plugin -C Release --output-on-failure
```

## Application plugin

`application_plugin` supplies the `applications.open` and `applications.search` world verbs.
The console registry also accepts `open` as an alias. The provider passes the
opener's raw argument to the platform adapter and trims surrounding whitespace
from search queries. The host supplies configured error messages. Non-Windows
builds return the original stub responses.

    cmake -S plugins/application_plugin -B .codex-build/application-plugin -G "Visual Studio 17 2022" -A x64
    cmake --build .codex-build/application-plugin --config Release --target application_plugin --parallel 2
    powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_plugin_shutdown.ps1 -ApplicationPluginDirectory .codex-build/application-plugin/plugins

Deploy the completed library and manifest to `deployed_plugins/application_plugin/`.
The compatibility test stubs native launch so it can verify requests without
opening applications or browsers. See the provider guide for alias behavior and
platform differences. [Application provider](application_plugin/README.md)

## Calculator plugin

`calculator_plugin` retains its parser and evaluation handler. The handler
accepts raw expressions such as `sqrt(144) + 2^3`. The manifest registers
`calculator.calculate` as a value verb. Angles are radians and arithmetic uses finite doubles.
Inputs are limited to 4096 bytes and 64 active recursive parsing levels.

Successful structured output contains `success`, `value`, and `answer`. Failures
contain `success: false`, `error`, `error_message`, and `error_offset` (a zero-based
byte offset). Error codes use the `ERR_CALC_` prefix; success uses `ERR_NONE`.

Build and test only this plugin using the existing toolchain:

    cmake -S plugins/calculator_plugin -B .codex-build/calculator-plugin -G "Visual Studio 17 2022" -A x64 -DGRIM_CALCULATOR_TESTS=ON -DGRIM_DEPLOY_PLUGINS=OFF
    cmake --build .codex-build/calculator-plugin --config Release --target calculator_plugin_tests --parallel 2
    ctest --test-dir .codex-build/calculator-plugin -C Release --output-on-failure

The tests load the DLL and check its manifest, ABI version checks, and dispatch
error handling. To publish the built DLL:

    cmake -DPLUGIN_FILE=D:/G.R.I.M/.codex-build/calculator-plugin/plugins/calculator_plugin.dll -DPLUGIN_MANIFEST=D:/G.R.I.M/plugins/calculator_plugin/calculator_plugin.tools.json -DDEPLOY_DIR=D:/G.R.I.M/deployed_plugins -P plugins/deploy_plugin.cmake

## Tool inspection plugin

`tool_inspection_plugin` supplies `list_tools`, `tool_info`, and `tool_stats` using
API v3.2's read-only registry snapshots. The tools preserve the original formatting and arguments. Category matching is
exact, lookups accept aliases and display names, and statistics still parse an
integer prefix. The plugin registers
usage, parameter, and example metadata and requires no confirmation.

    cmake -S plugins/tool_inspection_plugin -B .codex-build/tool-inspection-plugin -G "Visual Studio 17 2022" -A x64
    cmake --build .codex-build/tool-inspection-plugin --config Release --target tool_inspection_plugin --parallel 2
    powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_plugin_shutdown.ps1 -ToolInspectionPluginDirectory .codex-build/tool-inspection-plugin/plugins

Deploy the completed library and manifest to `deployed_plugins/tool_inspection_plugin/`.
The plugin imports no host C++ symbols; snapshots contain metadata, not handlers.
The snapshot codec is shared as `MMO/Core/Descriptors/ToolDescriptorJson.hpp`.

Tests cover complete metadata, alias/display-name lookup, unchanged result fields,
statistics limits and errors, large entries/results, copy isolation, lifecycle
metadata, and folder removal. API v3.2 permits result messages up to 16 MiB so
catalog listings can exceed 64 KiB; other result field limits stay unchanged.
World Lab object population remains a separate integration step.

## Removed Aliases plugin

The Aliases plugin and its `alias list`, `alias info`, and `alias refresh` tools
are retired. Use the Application plugin's `applications.*` tools for discovery
and inspection. API v12 removed the host alias cache and services. The
Application plugin owns explicit user aliases and reads legacy user records.
See [configuration](application_plugin/README.md).
Remove stale deployed `aliases_plugin.dll` files from plugin load directories.

## System information plugin

`system_info_plugin` publishes hardware resources and retains its hardware capture handler.
The DLL owns native detection, serialized snapshot state, resource publication,
command formatting, and cleanup. It stages the initial batch during initialization
and refreshes it on each tool invocation through the generic resource API.
The provider uses its own detector and cache. If capture fails, it keeps the
last successful snapshot and reports it as stale with an error. Reloading starts
a fresh cache.
See [System Information resources](../docs/reference/plugins/system-info-resources.md).

    cmake -S plugins/system_info_plugin -B .codex-build/system-info-plugin -G "Visual Studio 17 2022" -A x64 -DGRIM_DEPLOY_PLUGINS=OFF
    cmake --build .codex-build/system-info-plugin --config Release --target system_info_plugin --parallel 2

API v6 required rebuilding the host and plugins together. The focused tests
leave deployment alone. The tool is informational.
For deterministic DLL/resource tests, run
`tests/run_plugin_shutdown.ps1 -BuildSystemInfoFixture`. Native detection/linking
can be checked with `tests/run_system_info_native.ps1`.

## Schedule and memory plugins

`memory_plugin` owns staging, storage, and persistence. The orchestrator reads
copied hits through the System tool `memory.retrieve`. Pending and short-term
records survive unload and reload. See [Manual memory](../docs/reference/plugins/plugin-api.md#manual-memory).

Build the focused Schedule DLL fixture and run lifecycle checks with:

    powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_plugin_shutdown.ps1 -BuildSchedulingFixtures

The fixture stays outside the live plugin directory. API v8 requires matching
host and plugin rebuilds before deployment.

## Perception plugin

API v9 moves digital/physical capture, primitive operators, workers and observation
state into the DLL. The legacy host service, context manager, environment panels,
question routing and session/memory projection connections are removed.
See [provider ownership, tools and validation](perception_plugin/README.md).


## Voice plugin

API v10 moves capture, transcription, wake detection, TTS, playback, caches and
bridge processes into the provider. The former host-forwarding command names and
voice ABI services are removed. The provider loads idle. Use tools to configure it and start capture or
playback. The provider guide lists its tools, changes to host integration, and
standalone lifecycle tests. [Voice provider documentation](voice_plugin/README.md)

## UI plugin

`ui_plugin` exposes generic operations against the host's existing stable panel
keys using API v3.8. It owns tool metadata, JSON argument validation, and result
formatting. The host executes generic UI operations, but resource lifetime
belongs to each declaring provider. Calendar is owned by Schedule and survives
unloading the UI tools provider.

The registered panel verbs are `ui.inspect`, `ui.show`, `ui.hide`, and
`ui.bring_to_front`. World Lab binds each verb to a visible panel and sends the
provider its key and runtime ID. For asynchronous calls, the System tool
`ui.poll` consumes the completed result for an owned request. Unloading or
replacing the UI provider cancels its unprocessed operations.

Build and validate only this plugin with installed dependencies:

```powershell
cmake -S plugins/ui_plugin -B .codex-build/ui-plugin -G "Visual Studio 17 2022" -A x64
cmake --build .codex-build/ui-plugin --config Release --target ui_plugin --parallel 2
powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_plugin_shutdown.ps1 -UIPluginDirectory .codex-build/ui-plugin/plugins
```

Deploy the completed library and manifest to `deployed_plugins/ui_plugin/`
with a matching host build.
This plugin uses the panel operations introduced in v3.8. The new host no longer registers `console`, `toggle_settings`,
`ui.show_surface`, or `ui.hide_surface`. Existing handler functions are retained.
Surface lifecycle and OSINT findings panel handlers remain in the host.

Tests load the real DLL with a controlled host UI queue. They check metadata,
validation, ownership, request limits, cancellation on unload, and results for
pending, completed, or failed requests. The separate UI foundation suite exercises
the production host adapter against real panel management without native UI.
No model, renderer, training, package installation, or application startup occurs.

## Input plugin

API v11 moves native input into the provider and removes the host forwarding
slot. Four Debug tools remain: `move_mouse`, `click`, `type`, and `key`.
See [ownership and validation](input_plugin/README.md).

## OSINT plugin

API v11 consolidates commands, collection, cache, jobs and Python bridges under
`osint_plugin`. Host consumers read copied tool results. Seven Ignore tools remain;
`osint_show_ui` remains unregistered. See [ownership and validation](osint_plugin/README.md).

## Scheduling plugin (API v8)

`schedule_plugin` owns `schedule.create`, `schedule.get`, `schedule.list`,
`schedule.update`, `schedule.cancel`, `schedule.status`, durable storage and due
notification handling. It publishes `schedule.state` resources. It also owns Calendar's controller, drafts,
selection, native widgets and actions as a `UIPanel` subclass. Construction
attaches it during Schedule initialization and the host publishes its
resource under Schedule for World Lab.
No Calendar-specific host class, factory, or UI-plugin declaration remains.
Saved records survive unload; overdue delivery resumes on the next provider poll.
There is no host scheduling service or calendar factory.
See [tool contract](../docs/reference/plugins/scheduling-tools.md) and
[ownership](../docs/explanation/plugins/scheduling-subsystem.md).

## Application discovery (API v3.18)

The Application plugin publishes its catalog and registers resource verbs for
refresh, inspect, and launch. It also registers `applications.open`, `applications.search`,
and `applications.list` as value verbs.
See [Application discovery](../docs/reference/plugins/application-discovery.md) for backend boundaries,
resource identities, guarded launch arguments, testing and platform limitations.

## Native panels

### CAD plugin

`cad_plugin` owns the CAD panel (`cad`), native viewport attachment, and
CAD render pass. It imports the host UI and shared bgfx rendering interfaces.
The UI plugin supplies generic panel operations. The foundation currently
renders an empty viewport. See [CAD provider](cad_plugin/README.md) for scope
and lifecycle.

### Console plugin

`console_plugin` owns the native Console panel (`console`), including its widgets,
input queue, and panel lifetime. It declares no agent tools. Generic panel tools
remain in `ui_plugin`; conversation/session/history services remain in the host.
The plugin uses the exported native C++ UI ABI like `schedule_plugin`, so a
standalone Windows build requires `GRIM_HOST_IMPORT_LIBRARY` from the matching
host build. Both native UI plugins depend on the host import library and are
excluded from the host's reverse deployment dependencies to avoid a build cycle.

No host-factory request creates Console. Removing Console Plugin removes its
panel; notifications still trigger popup activity when the panel is absent.
See [Console lifecycle](../docs/reference/ui/console.md#provider-ownership).

### Settings plugin

`settings_plugin` owns the native Settings panel (`settings`) and all ten existing
tabs. The panel registers under the loaded provider generation and attaches through
that registration. The provider has no host factory or agent tools. UI Plugin
supplies generic `ui.*` operations. Settings imports the native host interfaces
for saving configuration, applying it at runtime, and managing input bindings.

The matching host/compiler/CRT/UI ABI and Windows `GRIM_HOST_IMPORT_LIBRARY` are
required, as for Console and Schedule. Unsaved edits are discarded on unload;
unload never saves or applies configuration. Keybind widgets release their
capture on destruction. World Lab maps the panel to Settings Plugin.

Focused native DLL tests: `tests/run_ui_input_foundation.ps1` (configuration and
platform effects stubbed; no application/model runtime started).

### Model Workspace plugin

`model_workspace_plugin` owns Training Control (`training_control`) and preserves
all nine tabs. It imports shared host UI components and existing host model,
configuration, resource, and dataset services. No agent tools are added. Its
native build requires the matching host import library; it is excluded from
reverse host deployment dependencies to avoid a build cycle. See
[Training panel ownership and validation](../docs/reference/ui/training-panel.md#model-workspace-provider-ownership).

### Storage plugin

`storage_plugin` owns Shared Storage (`storage`) and its My Files/Devices tabs.
Its native panel attaches during initialization and detaches before DLL shutdown.
UI Plugin supplies generic operations but neither declares nor owns this panel.
No agent tools are added.

The DLL imports host UI and copied storage-service operations; DeviceCommServer,
its network workers, storage index and transfers remain host-owned. The host binds
the service before loading plugins and unbinds it after they retire. If the service is missing, initialization fails and logs an error. Reloading
discards widget drafts. The host keeps its transfers, devices, and hub
connection active.

Build with the matching host compiler/CRT/UI ABI and `GRIM_HOST_IMPORT_LIBRARY`
for standalone Windows builds. Like the other native panel plugins, Storage is
excluded from reverse host deployment dependencies. Rebuild the host, Storage and
UI plugins together to remove the old factory declaration.

Focused native DLL validation: `tests/run_ui_input_foundation.ps1`. Network and
storage effects are substituted by the headless fixture; no application, model
runtime or network server is started.

### DataHub plugin

`data_hub_plugin` owns `data_hub`, preserving Home, Sources, HuggingFace,
Structurer, Generator and Curriculum. It owns native widgets, drafts, selections
and display caches, not authoritative dataset or job state. It registers no tools.
Generic `ui.*` operations remain owned by UI Plugin.

Host boundaries:

- `ui/data_hub_services.*`: catalog clients, copied configuration/status,
  source/settings persistence, directory collection, environments and rendering.
- `DataCollection/data_hub_jobs.*`: serialized host HF and structuring lanes,
  bounded transient requests, durable downloads and revision-checked batch writes.
- Existing dataset stream, pipeline and generator services retain their lifetimes.

Downloads and batch structuring survive provider unload/reload. A replacement panel reads the latest status of the work already in progress.
The host assigns IDs to search, preview, and draft requests and discards their
results when the panel retires. Draft results
are also rejected if their destination changed while generation was pending.
No job captures plugin code, a widget or a panel pointer.

The live panel saves source edits as users make them. Constructing or destroying
a candidate panel does not save edits. On download completion, the host adds a
source record without creating widgets from the worker thread. Saving sources
preserves newly downloaded records and rejects conflicting external edits.
**Reload Sources** discards local drafts.
Settings and queue persistence use atomic host writes. Unsaved generation/editor
drafts are not preserved across reload.

Native builds require the matching host/compiler/CRT ABI and Windows
`GRIM_HOST_IMPORT_LIBRARY`. Rebuild the host, DataHub and UI plugins together.
Do not compile duplicate dataset, HTTP or job implementations into the DLL.

Focused validation (no application, training, model server or real HTTP):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_ui_input_foundation.ps1 -DataHub
powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_data_hub_jobs.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File tests/run_dataset_stream.ps1
```
