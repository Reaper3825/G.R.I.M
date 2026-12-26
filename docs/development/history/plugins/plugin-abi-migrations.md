# Plugin ABI migration history

This record describes prior ABI versions and superseded host forwarding services. Use the [current Plugin API reference](../../../reference/plugins/plugin-api.md) for active interfaces and compatibility requirements.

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
See [native provider panels](../../../reference/plugins/plugin-api.md#native-provider-panels).

Version 12 removes `get_alias_snapshot` and `refresh_aliases`. User application
aliases and portable/Start Menu discovery now belong exclusively to the application
provider. The provider ignores the old automatic alias cache. It can read existing user
aliases without rewriting the database. See [user alias configuration](../../../../plugins/application_plugin/README.md).
All host/plugin binaries must be rebuilt together for the changed table layout.

Version 11 moves native input execution into `input_plugin` and removes
`input_primitive` and `GrimInputOperation` from the public ABI. OSINT commands,
collectors, child processes, and Python bridges move into `osint_plugin`. The
question handler used `osint_report` until the handler's removal on November 17,
2026. The retained host findings panel reads copied JSON from
`osint_show_secrets`. The host no longer contains collectors or a direct panel
cache reader. See [input](../../../../plugins/input_plugin/README.md)
and [OSINT](../../../../plugins/osint_plugin/README.md). All providers and the host must
be rebuilt together; v10 binaries are rejected.

Version 10 moves the voice runtime into `voice_plugin`. It removes
`voice_service`, `GrimVoiceOperation`, `queue_tts`, `stop_tts`, `is_speaking`, and
`GrimVoiceParams`. New explicit JSON tools and copied status/transcript resources
replace those connections. See [voice ownership and lifecycle](../../../../plugins/voice_plugin/README.md).
All providers require a rebuild for the new table layout.

Version 9 moves perception into the provider and removes `query_perception`,
`GrimPerceptionQuery`, and the raw-command `input_service` from the ABI.
Rebuild the host and every plugin together; v8 binaries are rejected.
There is no legacy forwarding or compatibility adapter.

The `plugins/perception_plugin` DLL owns the implementation and its state. The
host supplies generic registration, system ticks, resource publication, and
logging. Tools return copied JSON observations and keep OpenCV objects, engines,
devices, and C++ pointers inside the provider. See
[perception ownership and tools](../../../../plugins/perception_plugin/README.md).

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
its former offset from the ABI contract. See [application ownership](../../../reference/plugins/application-discovery.md)
and [system information ownership](../../../reference/plugins/system-info-resources.md).

## Input tool migration (v3.9) — removed in v9

This section records the old host `input_service` ABI that v9 removed. See the
[input provider guide](../../../../plugins/input_plugin/README.md) for current behavior.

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
[retired targeting helpers](../../../reference/input/tools.md#retired-targeting-helpers) for the
current status of `click_on`.

All five tools are state-changing and carry confirmation metadata. As elsewhere,
direct registry calls do not enforce that metadata, and native plugin code is
not sandboxed. The permission controls access to this host service.

## Application/browser migration (v3.1)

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
[build and deployment instructions](../../../../plugins/README.md#application-plugin).

## Perception observation migration (v3.6)

This section records the forwarding API that v9 removed. See the current
[perception provider guide](../../../../plugins/perception_plugin/README.md) for the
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
See [plugin build instructions](../../../../plugins/README.md#perception-plugin).

## Historical voice forwarding migration (v3.7; removed in v10)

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
See [build and deployment instructions](../../../../plugins/README.md#voice-plugin).
