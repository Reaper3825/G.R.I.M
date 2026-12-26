# G.R.I.M Plugin API v29.0

This reference covers ABI **29.0.0**, tool dispatch, provider resources, and
native lifetimes. Rebuild the host and plugins together and deploy their
matching manifests. The loader rejects version 28 manifests.

- [Tool registration](#tool-registration)
- [Result ownership](#result-ownership)
- [Shutdown and native lifetime](#shutdown-and-native-lifetime)
- [Independent plugin builds](#independent-plugin-builds)
- [Native provider panels](#native-provider-panels)
- [Provider resource reads](#provider-resource-reads)

## ABI changes by version

Version 29 makes the host publish qualified tool IDs. Each manifest declares a
`tool_namespace` once and lists local `tool_id` values. The registry publishes
an ID such as `schedule.cancel` and sends `cancel` to the Schedule DLL.

Version 28 moves provider resources to the optional `grim_plugin_read_resources`
export. The loader reads the initial discovery snapshot after initialization.
After initialization, `resources_changed` tells the host to read a fresh
snapshot. When a caller opens or inspects a catalog entry, the host reads the
provider's data on demand. Rebuild and deploy the host,
plugin libraries, and their manifests together. The loader rejects version 27
manifests.

Version 27 makes plugin dispatch return the provider's JSON result directly.
`execute_command` returns the registry result as a host-owned JSON string.
Rebuild the host and plugins together. The loader rejects version 26 manifests.

Version 25 removes the color field from `GrimToolResult` and the registry's JSON
result. Rebuild and deploy the host, plugin DLLs, and manifests together.

Version 24 removes the plugin permission bitmask and its API entries. Rebuild
and deploy the host, plugin DLLs, and manifests together.

Version 23 removes the retired event slots from the function table. The loader
rejects v22 binaries. Rebuild and deploy the host, plugin DLLs, and manifests
together.

Version 18 moves provider metadata to the required sidecar manifest. Build and
deploy the host, plugin DLLs, and their matching manifests together.

Version 16 removes legacy intent, synonym and conversation history calls,
response output, memory CRUD stubs, process management, command existence
lookup, formatted logging, unused allocation/string creation helpers, and host
timer callbacks. Plugins can subscribe to system ticks and manage their own
due-work policy. Tool registration now carries serialized canonical
`ToolDescriptor` metadata.
The table layout has changed. The loader rejects v15 DLLs. Rebuild the host
and plugins together before deployment.

Version 14 removes the copied-widget definition/event API. Schedule owns a
native `CalendarPanel : UIPanel`, including its widgets, drawing and callbacks.
Native UI plugins import the host UI classes and must match its compiler, CRT
and UI class ABI. Rebuild the host and plugins together before deployment.
See [native provider panels](#native-provider-panels).

Version 12 removes `get_alias_snapshot` and `refresh_aliases`. User application
aliases and portable/Start Menu discovery now belong exclusively to the application
provider. The provider ignores the old automatic alias cache. It can read existing user
aliases without rewriting the database. See [user alias configuration](../../../plugins/application_plugin/README.md).
All host/plugin binaries must be rebuilt together for the changed table layout.

Version 11 moves native input execution into `input_plugin` and removes
`input_primitive` and `GrimInputOperation` from the public ABI. OSINT commands,
collectors, child processes, and Python bridges move into `osint_plugin`. The
question handler used `osint_report` until the handler's removal on November 17,
2026. The retained host findings panel reads copied JSON from
`osint_show_secrets`. The host no longer contains collectors or a direct panel
cache reader. See [input](../../../plugins/input_plugin/README.md)
and [OSINT](../../../plugins/osint_plugin/README.md). All providers and the host must
be rebuilt together; v10 binaries are rejected.

Version 10 moves the voice runtime into `voice_plugin`. It removes
`voice_service`, `GrimVoiceOperation`, `queue_tts`, `stop_tts`, `is_speaking`, and
`GrimVoiceParams`. New explicit JSON tools and copied status/transcript resources
replace those connections. See [voice ownership and lifecycle](../../../plugins/voice_plugin/README.md).
All providers require a rebuild for the new table layout.

Version 9 moves perception into the provider and removes `query_perception`,
`GrimPerceptionQuery`, and the raw-command `input_service` from the ABI.
Rebuild the host and every plugin together; v8 binaries are rejected.
There is no legacy forwarding or compatibility adapter.

The `plugins/perception_plugin` DLL owns the implementation and its state. The
host supplies generic registration, system ticks, resource publication, and
logging. Tools return copied JSON observations and keep OpenCV objects, engines,
devices, and C++ pointers inside the provider. See
[perception ownership and tools](../../../plugins/perception_plugin/README.md).

The input plugin supplies `move_mouse`, `click`, `type`, and `key` using its
own native implementation. Dispatch requires an active provider.
Success reports that the OS accepted the input. It does not verify how the
application responded. `click_on` is retired. Targeting geometry and checked-click
helpers remain under `core/input`.

Version 5 moved application handling into its plugin and added generic resource
publication. Version 6 moves system information handling into its plugin and
removes host hardware services and unused system/CPU/memory query entry points.
Version 7 removes the host file API and `GrimFileHandle`; filesystem operations
and directory state belong to the filesystem plugin. Version 8 removes host
countdown and scheduling services; both providers own their handling and state.
These table changes required rebuilding older DLLs. Removing a field also removed
its former offset from the ABI contract. See [application ownership](application-discovery.md)
and [system information ownership](system-info-resources.md).

## Provider startup

At startup, the host discovers native libraries (`.dll`, `.so`, or `.dylib`) in
per-plugin folders under the deployment root. A plugin exports `grim_plugin_init` and
`grim_plugin_shutdown`. The loader checks the manifest ABI before opening the library.
The loader rejects incompatible major versions and newer unsupported versions.

Version 19 passes a shared host function table and a loaded-instance handle
to `grim_plugin_init(const GrimPluginAPI*, GrimPluginHandle)`. Pass the handle
as the first argument to host services. Rebuild the host and provider DLLs and
deploy their matching manifests together. Desktop startup initializes the
overlay and bgfx before plugin discovery.

## Tool registration

Version 3.8 adds nonblocking stable-key panel operations for the UI Plugin.
It consumes one reserved function pointer slot, preserving the table size and
existing service offsets at the time.
See [generic UI operations](#generic-ui-operations-v38).

Place a UTF-8 `<library-stem>.tools.json` beside each provider library. The
loader expects `schema_version: 2`, the packed integer `api_version` (1900544
for 29.0.0), `provider`, `tool_namespace`, `version`, and a `tools` array.
A provider with tools exports `grim_plugin_dispatch_tool`.
See [Application's manifest](../../../plugins/application_plugin/application_plugin.tools.json)
for raw text and JSON tool declarations.

The host joins `tool_namespace` and `tool_id` with a dot. The namespace is
unique among loaded providers. Each segment starts with a lowercase ASCII
letter and can contain lowercase letters, digits, and underscores. Local IDs
can have multiple segments, such as `stream.start` under `voice`. The dispatcher
receives the local ID. Global lookups and World Lab commands use the qualified
ID. Explicit aliases remain available through ordinary registry dispatch.
Use the local ID in a manifest usage template and the host will qualify it for
display. Each tool declares an `argument_format` of `raw_text` or
`json`. JSON tools provide an `argument_schema` object. `display_name` defaults
to the tool ID, `version` to the manifest version, and `usage_type` to `Model`.

The loader fingerprints the library and its manifest together. Changing just
the manifest can trigger replacement. If the manifest is missing, unreadable,
or invalid, the previous generation stays active while its source DLL still
exists.

### Host tool execution mode

The shared C++ `ToolExecutionMode` selects the data context per
invocation. `ToolRegistry::invoke` accepts optional `ToolInvocationOptions`.
The default mode is `Production`, which calls the registered handler and records
execution statistics. A caller can require the canonical ID of a tool classified
as `Model`. World dispatch binds arguments using the metadata copied when the
registry selects the handler.

`Sandbox` requires a host-supplied session data root and a provider that exports
`grim_plugin_dispatch_sandbox_tool`. The optional entry point receives the usual
`GrimToolCall` plus a borrowed UTF-8 root. The registry checks the canonical ID and
world argument metadata, dispatches only to the scoped entry point, and keeps
these calls out of production execution statistics.

A tool sidecar can set `sandbox_usage` to an empty string to hide that tool
from Sandbox. A nonempty `sandbox_usage` supplies a value-taking call template
for the scoped handler, including for tools that bind to resources in Production.
Omitting `sandbox_usage` keeps the tool's existing world argument contract.
World verbs return a nonempty `message` that tells the player what happened and
can guide the next action. World Lab records it as action feedback for the
transcript and Qwen. Providers put machine-readable results in `payload`.

### Tool usage classification (v3.10)

Each tool has a `ToolUsage usage_type` in the canonical descriptor. Plugin
registrations set `ToolDescriptor::usage_type` using `ToolUsage`:

| Value | Canonical / plugin enum | Intended consumer |
|---|---|---|
| 0 | `Debug` | Developer diagnostics and inspection |
| 1 | `Model` | Model-selectable capability |
| 2 | `System` | Host-controlled operation |
| 3 | `Ignore` | Retained but excluded from model discovery |

The default is **Model**. Usage classification is separate from the `usage`
syntax string, category, informational and action flags, and confirmation
policy. Only loaded Model entries appear in
`getModelTools()`, registry model prompts, the RL action list, and capability-gap
matching. Developer inspection, full snapshots, host command discovery, and
explicit dispatch continue to include all classifications. Classification is
discovery metadata, not a new authorization or execution gate.

Perception and voice provider tools are Debug. Their implementations and runtime
state belong to their respective plugins. Legacy voice cancellation and
embedding-submission placeholder tools are removed.
All OSINT and network-test plugin tools, plus the host OSINT results-panel tool,
are Ignore.
All alias and filesystem plugin tools are System.
All input plugin tools are Debug.

Invalid usage enum values reject the whole registration batch.

Version-1 `grim-tool-snapshot` entries add numeric `usage_type` with the values
above. The shared codec accepts older snapshots without it as Model, while
rejecting invalid values. Existing snapshot fields retain their validation.
The Tools inspector and `tool_info` display the classification.

### World verbs

A Model tool can opt into World Lab with `world_argument_type`. The canonical
`tool_id` is the verb. A `resource_binding` also opts in and defaults to `entity`.

| Type | Command form | Arguments delivered to the provider |
| --- | --- | --- |
| `none` | `<verb>` | Empty text for `raw_text` or `{}` for `json` |
| `value` | `<verb> <value>` | The text after the verb, validated as JSON for `json` tools |
| `entity` | `<verb> <entity>` | Identity arguments for a visible resource of the binding's `kind` |

`entity` requires a `resource_binding`. `none` and `value` require its omission.
Tools that omit both fields use ordinary registry dispatch. Value verbs may set
`usage` to show a specific placeholder, such as `calculate <expression>`, which
the host presents as `calculator.calculate <expression>`.
Set `world_value_optional` to `true` on a `value` verb that accepts a bare
invocation. An omitted value delivers empty text or `{}`, according to the
provider's argument format. Both the bare command and the value template are
available in World Lab.

`id_argument` and `runtime_argument` name the handler's JSON keys for the
resource ID and runtime ID. `id_prefix` can declare a namespace prefix to strip
from the source ID. `across_providers` lets a guarded verb act on resources owned
by other providers, as the generic panel verbs do. A singleton resource action
such as refreshing the Application Catalog can omit both argument keys and
receives an empty JSON object. It binds only to its own provider's entity.

World Lab resolves entity targets against the current view before sending the
provider's JSON payload. The provider's argument schema remains the native
handler contract. See [host tool actions](../world/live-world.md#navigation-and-inspection).

### Catalog summaries (v3.12)

`ToolDescriptor::short_description` supplies an authored, single-line summary of
5-12 whitespace-separated words. The host validates it before registration
returns. Nonempty invalid summaries reject the entire batch. Legacy and third-party registrations can omit the summary. For those tools,
the catalog displays `Short description unavailable for this registered tool`.
Existing full descriptions and argument documentation remain separate.

Version-1 snapshots include an optional `short_description`. The reader uses an
empty string when an older snapshot omits it. The host catalog lists only loaded
Model tools from `getModelTools()` and reads their descriptors without invoking
handlers.

### Descriptor metadata

API v3.13 adds `GRIM_UI_SHOW_CURRENT` and `GRIM_UI_CANCEL` to the existing UI
service operation enum without changing table or descriptor layouts. Guarded show
uses the stable panel key and `request_id` as the expected runtime panel identity;
the UI thread checks this before mutation and returns `stale_panel` on mismatch.
Cancel uses a null key and an owned request ID, sets the queued cancellation flag,
and releases the request. It cannot undo effects that have already occurred.
Cross-provider cancellation is rejected like cross-provider polling.

`ui.list` is a no-argument world verb. `ui.poll` accepts optional boolean
`cancel`. Entity-bound panel verbs receive the selected panel's
`expected_runtime_id` from World Lab. Show and hide use their
guarded API operations. Inspect and bring-to-front pass the expected ID to the
same UI-thread identity check. See [UI dispatch](../world/live-world.md#navigation-and-inspection).

Descriptors require a canonical tool ID, display name, tool version,
description, category, and argument format. The host derives usage for resource
verbs. Other tools supply usage. Descriptors can additionally supply the following.

- Named parameters with types, descriptions, and required flags.
- Aliases, keywords, and capability tags.
- Preconditions.
- Informational/action classification and a confirmation requirement.
- An argument schema encoded as JSON.

The argument format is `raw_text` or `json`. A `json` tool must supply a JSON
schema object. The host checks that the schema parses and is an object. The
caller and handler are responsible for validating arguments against it. Parameter lists
are documentation, not an automatic command-line parser. Existing plugins
explicitly describe their raw command-line argument strings.

The host derives the provider name, source path, and a unique ID for the loaded
instance. Plugin metadata cannot set another provider's identity, load status,
or execution statistics. Metadata flags describe policy. Direct registry calls
bypass confirmation and the orchestration policy gate.

The host owns the decoded descriptors and initializes execution statistics.
The manifest can supply up to 256 tools. The host validates metadata when it
reads the manifest and checks for duplicate tool IDs and aliases when publishing
the provider.

### Provider initialization

The loader stages the provider and its manifest tools before invoking init.
Init can publish resources and attach panels to that staged instance. Tools and tick callbacks become available after the host publishes the
successfully initialized provider. If initialization fails, the host uses the
same teardown path as unload.

`unregister_command` removes a canonical tool owned by the calling instance.

## Result ownership

A plugin with tools exports:

    extern "C" PLUGIN_EXPORT GrimToolReply grim_plugin_dispatch_tool(
        const char* tool_id, const GrimToolCall* call);

The call and its argument bytes are borrowed during dispatch. The provider builds
and validates its result, then returns UTF-8 JSON bytes, their size, and a release
function in `GrimToolReply`. `grim::toolReply` builds a result using the common
fields and allocates the buffer in the provider. The host parses the bytes and
calls the provider's release function before allowing the DLL to unload. The
returned buffer need not be NUL-terminated.

A delivered result has `status`, `error_code`, `message`, `category`, and an
object-valued `payload`. Providers can add fields. A provider reports
`completed`, `failed`, or `unknown` for the invocation. A submission can succeed while the provider is still doing the work. In that
case, its payload can contain a pending service status and job ID. Use the
provider's status tool to check progress when one is available.

`GrimToolReply::delivery` describes whether the dispatcher returned a buffer.
A non-OK delivery code, missing buffer, or unreadable JSON produces
`ERR_PLUGIN_RESULT`. `ToolRegistry::invoke` returns the decoded provider result
and generates its own errors for dispatch failures. World Lab records the
invocation status and retains structured results separately from the action
feedback.

`execute_command(instance, command_text)` returns the registry result serialized
as a host-owned JSON string. The caller releases it with `string_free`. A null
pointer indicates an API failure.

## Shutdown and native lifetime

The host closes the instance's callback gate and retires its provider record.
Retirement removes the provider, tools, aliases, and resources together. The
host detaches panels and drains active calls, then removes subscriptions and
cancels queued panel requests before invoking shutdown.

Shutdown stops and joins the plugin's background work. It also runs after
failed initialization, so the plugin must be able to clean up a partially
initialized instance. The instance handle
remains valid for teardown logging through shutdown. The loader then
invalidates the handle and unloads the DLL.

Lifecycle operations run on the host frame thread outside plugin callbacks.
Tool calls retain the selected provider instance and use its shared dispatcher.
Tool dispatch, reply release, and tick callbacks use the instance's call gate.

The migrated OSINT plugin joins outstanding scans at shutdown. The network
plugin joins its coordinator, which owns worker joins and network cleanup.

## Other API services and current limits

The function table retains logging, notifications,
manual memory services, and generation-scoped provider resource publication.

Host-returned strings use the `string_free` ownership contract. The API does not sandbox native code.

## Startup and shutdown batches

`PluginManager::loadBatch()` discovers native plugin bundles in sorted order at
host startup. The DLL and manifest live in an immediate child folder named for
the DLL stem. On Windows the loader also searches the bundle's `dependencies`
directory for native imports. The host opens the deployed DLL directly. Stop
the host before replacing a deployed DLL.

The host initializes each DLL with its own provider entry. During initialization,
the plugin can use that entry's handle to register resources and subscribe to
ticks. After discovery, the registry publishes the successful providers and
their tools, aliases, and resources together. The loader reports a typed outcome
for each rejected DLL, cleans it up, and continues with the other bundles. ABI v26 removes the reload request field.
Build and deploy all plugins with the updated ABI before restarting the host.

`PluginManager::shutdownBatch()` disables new dispatch and withdraws the batch
from the registry. It drains active calls, retires native panels, and invokes
plugin shutdown before releasing each module in reverse load order.

## System tick subscriptions (v15.2)

`subscribe_system_tick` registers one callback per plugin generation. The host
calls it on the application frame thread. It receives two times in seconds.
One measures time since the previous frame began, and the other measures time
since the first application frame began. Both values are zero
on the first frame. Subscriptions registered during init start receiving ticks
after publication. Keep the callback context alive through shutdown. The host
drains active callbacks before plugin shutdown and removes the subscription
before unloading the DLL.

## Generic UI operations (v3.8)

`ui_panel_service(self, operation, panel_key, request_id)` requires a published,
accepting plugin instance. Initialization cannot submit UI work.
The service never dispatches another command and never blocks on the UI thread.

- Submit `GRIM_UI_LIST` with a null key and request ID zero.
- Submit `GRIM_UI_INSPECT`, `GRIM_UI_SHOW`, `GRIM_UI_HIDE`, or
  `GRIM_UI_BRING_TO_FRONT` with a nonempty stable key (up to 256 bytes) and ID zero.
- Poll using `GRIM_UI_POLL`, a null key, and the returned positive request ID.

Returned strings are host-owned JSON released with `string_free`:

```json
{"format":"grim-ui-panel-response","version":1,"request_id":1,"status":"pending"}
```

The host queues accepted submissions and returns `pending`. When the request
finishes, `completed` includes `result` with `success` and either panel
metadata, a panel list, or an error such as `not_found`. Use the stable panel
key to address the panel. The result captures UI state when the operation runs.

Polling returns without blocking. Reading a completed result consumes it. A
request ID that is unknown, already consumed, or owned by another instance
returns `status:error` with `error:request_not_found`.
Each plugin instance can retain at most 64 requests, including unconsumed
completed results. Further submissions return `too_many_requests`. Null returns
mean invalid arguments, a nonpublished/stopping provider, or
an API failure. Host execution exceptions become failed completed results.

The host queues copied data and cancellation flags without retaining plugin
code, callback pointers, or API contexts. Shutdown or replacement cancels
unprocessed requests and discards results owned by the retired instance. The
effects of completed operations remain. Requests need an initialized UI and
active frame processing; polling cannot advance the frame loop. No background
UI thread or automatic timeout is introduced. As with existing plugin services,
callers must honor the documented lifecycle/service serialization requirements.

`ui_plugin` registers `ui.inspect`, `ui.show`, `ui.hide`, and `ui.bring_to_front`
as panel verbs. `ui.poll` is a System tool. The provider retains its panel list
handler for internal use.
A caller that sets `wait_for_completion` in `GrimToolCall` can
wait for a completed panel operation. The UI plugin polls the native service and
returns its completed result object. Direct callers can still use the asynchronous
request protocol and the system tool `ui.poll`.
Mutations carry confirmation metadata; direct registry invocation does not
enforce that policy. The old `console`, `toggle_settings`, `ui.show_surface`, and
`ui.hide_surface` registrations are removed. Surface creation, destruction, and
OSINT findings panel handlers remain host-owned after their tool registrations were removed.
See [UI panel operations](../ui/panel-operations.md) for stable keys and examples.

## Input tool migration (v3.9) — removed in v9

This section records the old host `input_service` ABI that v9 removed. See the
[input provider guide](../../../plugins/input_plugin/README.md) for current behavior.

In v3.9, `input_plugin` registered `move_mouse`, `click`, `type`, `key`, and
`click_on` in place of the host registrations. The legacy service remained in
use for `click_on` after the four direct tools switched to the v8.1 primitive
interface. During that period, the host still owned the legacy handlers and
live input and perception services.

API v3.9 used a reserved pointer slot and kept the table size and existing
field offsets. The input plugin checked for v3.9 before using `input_service`.

`input_service(self, operation, arguments, arguments_size)` requires the new
`GRIM_PERM_INPUT` permission (bit 7). `GRIM_INPUT_CLICK_ON` additionally requires
`GRIM_PERM_SYSTEM` for capture/targeting. UI permission alone does not authorize
input. The host requires a published, accepting provider; initialization cannot
execute input. It copies up to 65,536 argument bytes before calling its existing
host operation. A null argument pointer is valid only for zero bytes.

The service called `ExecuteInputCommandService` directly to avoid a plugin
registration dispatching recursively through the registry. Calls were synchronous,
including typing and key delays and fresh observation for `click_on`. The
migration added no scheduler, job IDs, or polling. The call gate kept the API
and plugin loaded until a call finished.

The returned host-owned string, released with `string_free`, is versioned JSON:

```json
{"format":"grim-input-result","version":1,"result":{"success":true,"message":"...","error_code":"ERR_NONE","category":"routine","voice":"...","structured_output_json":"","color_rgb":65535}}
```

The plugin preserves every result field, including `click_on`'s structured
coordinates and `application_response_verified:false`. Standard/unknown host
exceptions are encoded in an `exception` field and rethrown on the plugin side,
preserving the registry's `ERR_CMD_EXCEPTION` policy. A null result meant
invalid arguments, a provider that was not accepting calls, or API failure.
The plugin reported `ERR_INPUT_SERVICE` in that case.

Raw argument behavior is unchanged: coordinate commas/integer-prefix parsing,
default mouse button, verbatim typing with a 15 ms delay, and plus-separated key
handling. The four direct input commands retain their existing void host input
interfaces and success reporting; this migration does not add OS-delivery checks
to them, validate all key/button names, or change platform stubs. `click_on`
retains its separately implemented checked targeting/delivery contract. See
[retired targeting helpers](../input/tools.md#retired-targeting-helpers) for the
current status of `click_on`.

All five tools are state-changing and carry confirmation metadata. As elsewhere,
direct registry calls do not enforce that metadata, and native plugin code is
not sandboxed. The permission controls access to this host service.

## Independent plugin builds

The standalone CMake entry point builds plugins with installed dependencies
without configuring or building GRIM. Native UI plugins import host C++ symbols
and need the matching host import library. See
[native provider panels](#native-provider-panels).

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

The Tools viewer uses the same descriptors, including argument format/schema
and plugin source path. Its Usage type and Plugin dropdowns combine with search;
plugin choices are derived from current registry providers and refresh when
plugins register or unload.

### Terminal provider

Terminal Plugin is discovered from `deployed_plugins/terminal_plugin` and
publishes the `working_directory` resource. `terminal.exec` runs POSIX shell
commands locally in Production using Git for Windows or `sh.exe` on `PATH`.
The published directory is the Production starting directory. In Sandbox,
Docker mounts the session's copied drives at `/profile` for each command.
Both modes report stdout, stderr, exit status, timeout, and output truncation.
The plugin uses Coffer to decode terminal formatting in the captured output.

### Text Editor provider

The `editor` tools use the same UTF-8 editing operations in both modes. A drive
path such as `D/notes.txt` resolves to the corresponding local drive in
Production and to the staged drive in Sandbox. Production also accepts an
absolute Windows drive path such as `D:/notes.txt`.

### Native calculator plugin

`calculator_plugin` registers its expression evaluator as the `calculator.calculate`
world value verb.

The result includes a human-readable message and a payload containing
`success`, `value`, and `answer`. Evaluation errors use an `ERR_CALC_` code and JSON
fields `success: false`, `error`, `error_message`, and `error_offset` (a zero-based
byte offset). The plugin bounds input length and recursive parsing, rejects
non-finite results, and keeps C++ parser exceptions within the plugin boundary.

See the [calculator plugin instructions](../../../plugins/README.md#calculator-plugin)
for the standalone build and DLL ABI and manifest tests.

### Retired host tools and compatibility boundary

When AI, NLP, and administration tools were retired, static help dropped
`ai_backend` and the historical `reloadnlp` entry. The eleven handlers remain
for possible host use. See [Retired agent tools](retired-agent-tools.md).

Tools requiring live host state remain built-in until the API can preserve their
full behavior; stub or partial services are not used as migration substitutes.

### Application/browser migration (v3.1)

`application_plugin` owns `applications.open` and `applications.search`. The plugin preserves the former
handlers' argument handling, Google URL construction, success/failure messages,
error codes, categories, voice, colors, and informational/confirmation flags.
`applications.open` keeps raw arguments, and `applications.search` trims surrounding
whitespace. Both are value verbs. Console callers can use the `open` alias.
Non-Windows builds return the original stub responses.

Two v3.1 host services provide the required shared boundary:

- `get_user_error_message(self, code)` reads the current host ErrorManager. The
  returned string is copied by the host and must be released with `string_free`.
  Null arguments or lookup/allocation errors return null.
- `open_target(self, target, native_status)` requires `GRIM_PERM_PROCESS`. On
  Windows it uses the same `ShellExecuteA(..., "open", ..., SW_SHOWNORMAL)` call
  as the original handlers, returning its unmodified native status. `GRIM_OK`
  means a status was obtained; a status above 32 means launch success. Other
  platforms return `GRIM_ERROR_UNSUPPORTED`. This service does not dispatch a
  registered command, so it cannot recurse into `open` or `search`.

The existing status-only `launch_app` service uses the same native primitive without depending on the
removed `cmdOpenApp` handler. Neither service confirms that an application has
finished opening or that a web search completed.

The focused suite's `-ApplicationPluginDirectory` option loads the real DLL and
checks exact result compatibility, raw/trimmed arguments, native status 32/33,
current host error messages and DLL removal. The OS primitive is
replaced with a test sink; no applications or browsers are opened. The production
OS implementation receives a separate syntax check. See the
[build and deployment instructions](../../../plugins/README.md#application-plugin).

### Tool inspection migration (v3.2)

`tool_inspection_plugin` supplies `list_tools`, `tool_info`, and `tool_stats`.
The host no longer registers these tools. The original command bodies retain
their formatting, category filtering, alias/display-name lookup, statistics,
integer-prefix parsing, error codes, voice, and colors. `tool_stats` still
defaults to 20 rows, accepts zero/negative limits as an empty listing, and lets
invalid/out-of-range integer arguments become `ERR_CMD_EXCEPTION` at dispatch.
No new trimming, sorting, or validation policy is introduced.

API v3.2 used one reserved slot without changing the table size or existing
service offsets. It still supported v3.0 and v3.1 plugins. Plugins had to check
for v3.2 before using `get_tool_snapshot(self, tool_id)`.

This service returns a host-owned JSON string, released with `string_free`:

```json
{"format":"grim-tool-snapshot","version":1,"tools":[]}
```

- A null `tool_id` selects all registered metadata in category/ID order. Each
  call copies the registry's current entries under its existing mutex.
- A supplied string uses the registry's existing canonical-ID, display-name, and
  alias lookup. Missing tools yield an empty `tools` array; a null return means
  API failure. Plugin tools appear while their provider generation is published.
- Each entry combines tool metadata with the owning provider generation and source.
  Tool metadata includes identity, documentation, arguments/schema/parameters, policy,
  preconditions, aliases/keywords/tags, and stats. Version-1 snapshots emit
  `examples`, `context_requirements`, and `affordance_tokens` as empty arrays for older readers.
  `provider_type` is numeric (0 built-in, 1 plugin). The legacy `swap_state` key
  is emitted as 0 (loaded) for version-1 readers. The codec lives in
  `MMO/Core/Descriptors/ToolDescriptorJson.hpp`.
- Snapshots carry no handlers and do not execute tools or change counters.
  Calling an inspection command still records that command's own usage after
  its handler completes, as before. Snapshot strings remain independent of
  later registrations, metadata changes, and removals.
- Snapshot strings are not restricted to an individual field's 64-KiB limit.
  Command result messages support 16 MiB; other result and registration field
  limits remain unchanged. Oversized command results fail explicitly rather
  than being silently truncated.

The snapshot API provides read-only data for future World Lab catalog population;
this migration does not bind or modify world objects. The optional
`-ToolInspectionPluginDirectory` test argument exercises the real DLL, including
rich snapshots, alias lookup, preserved results, statistics parsing, 70-KB
entries, metadata updates/removals, and DLL removal. See the
[plugin instructions](../../../plugins/README.md#tool-inspection-plugin).

### Application aliases (v12)

The application provider owns user alias configuration and reads the legacy
FlatBuffer user vector without importing automatic records or writing that file.
Host alias APIs, startup loading, scanning, and cached state are removed.
`open` resolves explicit user aliases; `applications.refresh` reloads configuration
and native discovery. ToolRegistry command aliases are unchanged.
See [provider configuration and compatibility](../../../plugins/application_plugin/README.md).

### Application catalog descriptors (v21)

Application catalog results return plain resource descriptors. The host assigns
provider identity when resolving resources through the plugin read export.
API v21 removed the provider identity callback. API v22 removes the
current-provider callback. The host gate blocks new dispatch during retirement
and lets admitted calls drain before shutdown. Rebuild plugin DLLs against the current API.

### System information provider (v6)

`system_info_plugin` supplies hardware resources and retains its capture handler.
Its DLL owns detection, last-good snapshot state, resource construction, command
formatting and cleanup. The host stages the initial copied snapshot with the tools
and reads subsequent captures after the plugin signals a resource change.
There is no `get_hardware_snapshot` or `register_hardware_resource` host service.
The historical v3.4 forwarding contract and v3.19 opt-in contract are removed.
See [System Information resources](system-info-resources.md) for schemas,
failure handling, native detection and lifecycle validation.

### Manual memory

`memory_plugin` owns memory staging, search, and persistence.
The retained `remember` handler queues a record, and `recall` returns the first
stored match. The next `memory.retrieve` request promotes pending records before
searching by text and tags. The orchestrator calls this System tool and reads
copied hits and retrieval diagnostics from the result payload.

The provider opens `memory_plugin_data/records.fb` beside the deployed DLL.
It writes pending and short-term records to an atomic transient snapshot at
unload and restores those tiers on load. Before unload, the storage worker
finishes queued work and joins. API v20 removed three former host memory callback
slots, requiring a rebuild for the new table layout.

### Perception observation migration (v3.6)

This section records the forwarding API that v9 removed. See the current
[perception provider guide](../../../plugins/perception_plugin/README.md) for the
provider-owned implementation.

In v3.6, `perception_plugin` supplied `perception_what_see`, `perception_read_text`,
and `perception_detect_objects`. Input-control commands stayed built in. The host
still owned capture, OCR, detection, models, context, and subsystem lifetime.
The plugin created no capture thread, context cache, or OpenCV object, initialized
no models, and imported no host C++ symbols.

API v3.6 consumes one reserved slot, keeping table size and earlier offsets.
At the time, existing v3.0-v3.5 plugin binaries remained supported. The new plugin required
v3.6 before accessing `query_perception(self, query)`.

This service requires SYSTEM permission and accepts the typed query values
`GRIM_PERCEPTION_ANALYZE_SCREEN`, `GRIM_PERCEPTION_READ_TEXT`, and
`GRIM_PERCEPTION_DETECT_OBJECTS`. Each call checks the existing host
`Perception::isAvailable()` once. If available, it invokes the corresponding
existing host operation once; OCR uses its original default region arguments
(-1 for x/y/width/height). It returns the version-1 runtime-service envelope
with `value:{available:bool,text:string}`. Host-owned strings are released with
`string_free`. Invalid queries, permission denial, or API failure return null;
standard and unknown host exceptions use the existing runtime-service error
envelope and retain their original dispatch error responses.

All three commands continue to ignore arguments. Unavailable perception yields
the original `ERR_PERCEPTION_NOT_INITIALIZED` result. Available observations
retain their exact text in both message and voice, with `success:true`,
`ERR_NONE`, routine category, and Cyan color, even if text is empty or looks like
an error. Returned text alone did not establish readiness or completion. The
plugin filled the historical ABI voice slot, which the host ignored. The host
copied the observation in the message field, up to its 16 MiB limit.

The optional `-PerceptionPluginDirectory` test argument exercises the real DLL,
API, registry, and JSON results against controlled host observation services.
It checks initialization/availability transitions, exact routing and
OCR defaults, ignored arguments, literal/empty/error results, 70-KB text and voice,
exception paths, and DLL removal without changing host state. No screen capture,
OCR engine, object model, or model server runs during validation. The remaining
host input-command source receives a syntax check using existing OpenCV headers.
See [plugin build instructions](../../../plugins/README.md#perception-plugin).

### Historical voice forwarding migration (v3.7; removed in v10)

The following describes the retired boundary, not the current API.

`voice_plugin` supplies eleven former built-ins: `voice`, `voice_stream`,
`test_tts`, `list_voices`, `test_sapi`, `tts_device`, `nevermind`,
`create_embedding`, `list_embeddings`, `clear_tts_cache`, and `reset_tts_cache`.
Command parsing, formatting, result fields, and informational/confirmation policy
remain in the plugin. The host owns capture, synthesis, playback, live voice
configuration, default-session history, Whisper context, streaming state, and
cache lifecycle. The plugin imports no host C++ or native SAPI symbols.

API v3.7 used a reserved slot and kept the table size and existing offsets. It
still supported binaries built for v3.0 through v3.6. The voice plugin checked
for v3.7 before calling `voice_service(self, operation, arguments_json)`.

`GrimVoiceOperation` defines typed domain operations; this service does not
dispatch commands. All operations require VOICE permission. Cache shutdown,
initialization, and common-phrase precaching additionally require FILESYSTEM.
Arguments are an optional JSON object (null means `{}`); unknown operations,
malformed/nonobject JSON, permission denial, and API failure return null. Responses
use the existing version-1 `grim-runtime-service` envelope, with standard and
unknown host exceptions preserved. Host-owned strings use `string_free`.

| Operation group | Request/result and existing host behavior |
|---|---|
| CAPTURE | Calls `captureAndTranscribeSpeech(aiConfig)` with the live mutable configuration; returns transcript text. |
| HAS_STREAM_CONTEXT / START_STREAM | Reads the existing context; starts the existing stream with the default session history and original memory reference. |
| XTTS_ENABLED / LANGUAGE / CONFIG | Reads existing live voice state. CONFIG uses the original `aiConfig["voice"]` access semantics. |
| SYNTHESIZE_COQUI | `{text,speaker,speed}` returns a WAV path; retains the original default pitch. |
| PLAY_AUDIO / PLAY_WAV | `{path}` calls the original playback function; PLAY_WAV returns its success boolean. |
| LIST_SAPI / SAPI_DEVICE | Native host COM/SAPI queries return status/description data for the plugin's original formatting. |
| IS_SPEAKING | Reads current host speaking status; does not stop playback. |
| CACHE_SHUTDOWN / CACHE_INIT / PRECACHE_COMMON | Calls the existing cache/voice lifecycle functions, in the order selected by the command. |
| PATHS | Returns the original test-WAV, embedding, temporary/cache, and index paths; no relocation/configuration redesign. |

The command behavior is intentionally retained: `voice` returns the transcript
without invoking reasoning or speaking it again; `test_tts` keeps its original
default phrase and empty category/error-code/voice fields. SAPI COM/enumeration
failures, output-token failures, and successful empty device descriptions retain
their original results. Non-Windows unsupported responses remain unchanged.
`test_sapi` still plays the existing test WAV rather than synthesizing SAPI speech.

Cache commands retain their original direct-directory `.wav` removal rules,
index handling, shutdown/init order, exception responses, and reset precaching.
The original absolute `D:/G.R.I.M/resources/...` cache/embedding paths and relative
`resources/test.wav` path are preserved.

The migration kept the placeholders' original behavior. `nevermind` acknowledged
cancellation and checked speaking status without stopping playback or streaming.
`create_embedding` said the request was queued without submitting a bridge
request. A missing path still triggered its `substr(npos)` exception.
Metadata identifies these placeholders. DLL load/unload performs no capture,
playback, stream stop, model startup, or cache shutdown.

The optional `-VoicePluginDirectory` test argument uses the real DLL, host service
dispatcher, session context/history, registry, and JSON results with controlled
capture/audio/cache/native-query endpoints. Cache and embedding file operations
run only in a private temporary directory. Tests cover all eleven tools, exact
results, shared stream references, live configuration, SAPI status branches,
placeholders, large transcripts, exception behavior, cache ordering,
and unload survival. Native COM/SAPI code receives a syntax check. Validation
does not record audio, play sound, start a model/server, or modify the real cache.
See [build and deployment instructions](../../../plugins/README.md#voice-plugin).

## Scheduling provider (v8)

`schedule_plugin` owns all six `schedule.*` handlers, durable storage, revision
checks, due-item selection and delivery state. It publishes `schedule.state`
resources (`items` and `delivery`) through generic resource registration.
`items` contains at most 200 records plus the total; tools provide paginated access.
Calendar is a native panel inside Schedule and uses that provider's existing
service. See [native provider panels](#native-provider-panels).

API v8 removes `schedule_user_timer`, `create_local_calendar` and
`schedule_service` outright. Host and plugins must be rebuilt together.
The host dispatches system ticks, gates callbacks by plugin generation, and
delivers copied notifications. Schedule decides which notifications are due.
Saved schedules survive unload, and delivery resumes
on the next provider poll after reload. See [scheduling contract](scheduling-tools.md).

## Native provider panels

On the UI thread, construct the complete panel with host auto-registration
disabled, then call `panel.attachToProvider(instance)` during provider init.
Attachment checks the live provider instance and validates the stable key
against the live UI. The host binds the panel's `ui.panel` resource as
`panel:<stable-key>` under that instance. The provider owns the panel object.

When the provider retires, the host detaches the panel synchronously before the
plugin destroys it during shutdown. The host checks the runtime ID to ensure it
detaches that exact instance. Native UI plugins use the host's exported C++ UI
interface and must match its compiler, CRT, and class layout.

Windows standalone builds require `GRIM_HOST_IMPORT_LIBRARY`; host-tree builds link
`GRIM_EXPORT`. Building the host target alone does not build Schedule, since
Schedule imports the host. An all-target build builds/deploys it after the host.

Calendar uses native buttons, input boxes, scrolling and overlay drawing. It
refreshes visible, non-minimized content every 500 ms from `update()`. Storage
operations run synchronously. Initialization leaves calendar storage closed.
Unloading discards unsaved widget drafts and preserves saved events. The generic
UI plugin supplies panel discovery and interaction.

GeoSpatial Plugin owns the `geospatial` panel, globe camera, native viewport
attachment, and Cesium runtime. It connects the attachment during initialization
and subscribes to a tick callback that runs once per application frame through
the provider call gate. The plugin submits its clear
and scene to the same host bgfx view. Native render callbacks execute on the
application frame thread, which also retires the plugin. Shutdown unregisters
the render callbacks, clears native input, and drains Cesium destruction before
the loader releases the library.

`tests/run_ui_input_foundation.ps1` tests native controls, direct provider attachment,
collision/replacement, and synchronous retirement. It also builds
an isolated Schedule DLL against the headless test host's exports and tests
native draw dispatch, DLL replacement, synchronous detach, and failed init.
No application, renderer backend, model or training process is started.

## Application provider (v5+)

Application discovery, catalog state, and launch handling live in the application
plugin. The old `register_application_catalog` and `application_service` host
services are removed. Initial tools and resources commit atomically; subsequent
updates use generic resource publication. See
[Application discovery](application-discovery.md).

## Provider resource reads

The optional provider export accepts a `GrimResourceQuery` and returns a
`GrimResourceReply` with provider-owned UTF-8 JSON. The host copies the result
and calls the provider's release function before leaving the provider call gate.

- `GRIM_RESOURCE_SNAPSHOT` returns an array of discoverable resource descriptors.
  An empty array removes the provider's previous discovery snapshot.
- `GRIM_RESOURCE_OPEN` returns a resource descriptor and a page of its attached
  entry references. The reply includes `total` and `next_offset`.
- `GRIM_RESOURCE_INSPECT` returns the selected resource descriptor. Use the
  supplied parent ID and runtime ID to verify attached entry references.

Application catalog open and inspection replies include a nonempty `feedback`
string. Live World records that text with the command's catalog guidance.

Identify each resource by `resource_id`, `kind`, `name`, a positive
`runtime_id`, and object-valued `state`. The host derives provider identity
from the loaded generation. Providers implement the read operations they
support and keep scans and mutations behind explicit actions.

## Hardware resources (v6)

Hardware resources use generic publication. The plugin owns its snapshots and
refresh behavior. See [System Information resources](system-info-resources.md).

Console is now a native provider-owned panel in `console_plugin` (provider name
`Console Plugin`, stable key `console`), using the same initialization lease as
Calendar. It imports host UI, command, and session services. See
[Console ownership](../ui/console.md#provider-ownership).

Storage Plugin owns the native Shared Storage panel (`storage`), including My Files
and Devices. It imports the host UI and `ui/storage_panel_services.*`; it registers
no tools and never owns or stops DeviceCommServer. Network bootstrap binds that
service before plugin initialization, and shutdown unbinds it after provider
retirement. The host passes copies of snapshots to the panel. Reload discards panel drafts.
The host keeps connection, device, storage, and transfer state. The native
DLL tests in `tests/run_ui_input_foundation.ps1` exercise both tabs, device actions,
explicit port validation, resource ownership, replacement and failed initialization
without starting networking. Matching host/plugin binaries must be rebuilt together.

DataHub Plugin owns `data_hub` and all six tabs. It imports native UI and host
catalog/service APIs; no domain runtime is compiled into the plugin. The host
starts `DataHubJobs` with dataset services and drains it at application shutdown.
HuggingFace downloads and batch structuring continue through provider retirement.
When the panel is destroyed, it releases its search, preview, and draft request
IDs. The host workers retain no provider callbacks or widgets. A replacement
panel reads a fresh copy of the retained job status. Batch writes require the
captured catalog revision.

The host saves sources and configuration atomically. Creating or destroying a
candidate panel does not save its state. When the live panel saves source edits,
the host uses an optimistic merge to preserve sources downloaded since the panel
read the catalog. Conflicting external edits produce an error and require
**Reload Sources**. Settings save after live interaction.
Canonical rendering and concept supervision semantics are unchanged.
