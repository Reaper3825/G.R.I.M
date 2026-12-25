# Application provider: user aliases — API v12

The application provider loads and resolves user aliases and discovers native
applications. API v12 removed the host alias store, scanner, detached refresh
worker, and alias-specific ABI services. `ToolRegistry` still manages command
aliases separately.

## Configuration and compatibility

The provider reads `application_aliases.json` in its configuration directory:

```json
{
  "version": 1,
  "aliases": {
    "editor": "C:/Tools/Editor/editor.exe",
    "work browser": "https://example.com/work"
  }
}
```

The provider chooses its configuration directory once per load. It checks these
locations in order.

1. The absolute path in `GRIM_APPLICATION_CONFIG_DIR`.
2. The repository `resources` directory recorded at build time, when available.
3. On Windows, `resources` beside the host executable.
4. `resources` under the current working directory.

Loading or refreshing aliases creates no directories or files. To change an
alias, edit the JSON and call `applications.refresh`. The provider does not add
separate alias-management tools.

If the JSON file does not exist, the provider reads **only the user vector** from
the existing `app_aliases.fb`. Automatic records are ignored. The original file
is never rewritten, deleted, or silently repaired. The compatibility schema and
generated reader are private provider sources. When the JSON file exists, the provider uses it exclusively, even if its
`aliases` object is empty.

The provider trims names and matches ASCII names without regard to case. It
preserves target text exactly. Duplicate normalized names, invalid UTF-8, empty
or oversized values, malformed files, and corrupt legacy buffers cause the alias
refresh to fail. The last valid aliases and resource snapshot remain available. Errors appear in
the existing catalog `errors` array. If no prior valid aliases exist, none are
loaded. Missing both files means an empty alias set. Each file is limited to
16 MiB, with at most 10,000 entries, 256-byte names and 8,192-byte targets.

On Windows `open editor` resolves the explicit alias before calling the native
opener. Unmatched raw targets retain their original untrimmed behavior. Targets
are passed to the OS opener, not interpreted as shell command lines. There is
no fuzzy application-alias fallback. Existing non-Windows raw `open` stubs are
unchanged; native `applications.launch` remains available through each platform's
existing discovery backend.

Existing absolute Windows executable/shortcut targets (`.exe`, `.lnk`, `.bat`,
`.cmd`) also appear as `user.alias` catalog records. Two user names for the same
target retain separate identities. Other explicit targets, such as URLs or
documents, resolve through `open` without becoming application catalog entries.

## Automatic discovery

Windows Shell Applications-folder discovery is supplemented by Start Menu
shortcuts and shallow portable-program discovery under `D:\Program Files`,
`D:\Program Files (x86)`, `D:\Apps`, `D:\Games`, `C:\Program Files`, and
`C:\Program Files (x86)`. This preserves the retired scanner's directory coverage
and additionally checks direct files in each root. It does not import or maintain
an automatic alias cache. The provider scans at load and on explicit catalog refresh, without a detached
refresh worker. If native
discovery fails, the last successful snapshot for that backend remains
available. Linux/macOS native discovery remains unchanged.

## Application status in Production and Sandbox

`applications.inspect` returns `state.availability`, `state.launch_outcome`,
and `state.running_state`. A launch request can complete while the running state is still `unknown`. On
Windows, inspection can confirm a file-backed executable by checking its process
image in the current Windows session. Shell registrations and other
unverified targets report `unknown` for running state.

Sandbox reads `applications.json` beside `drives/` in the staged PC profile. A
minimal manifest declares an ID and display name.

```json
{"version":1,"applications":[{"id":"notepad","name":"Notepad"}]}
```

`available` defaults to `true`. Use the `resource_id` and `runtime_id` shown by
`applications.list` to address a Sandbox application. Production uses its
existing application catalog selections. Sandbox launch updates a provider-owned
record for the staged profile, and inspection reads that record. Starting a new
Goal in Live Sandbox stages a fresh profile on the next action.

## Isolated validation

```powershell
cmake -S plugins/application_plugin -B .codex-build/application-owned-aliases -G "Visual Studio 17 2022" -A x64 -DGRIM_DEPLOY_PLUGINS=OFF -DGRIM_APPLICATION_ALIAS_TESTS=ON
cmake --build .codex-build/application-owned-aliases --config Release --target application_plugin application_alias_tests --parallel 2
ctest --test-dir .codex-build/application-owned-aliases -C Release --output-on-failure
powershell -File tests/run_plugin_shutdown.ps1 -BuildApplicationFixture
```

Alias and storage tests use a private directory and synthetic FlatBuffers. The
DLL tests stub discovery and native launch and use isolated configuration. They
leave the real alias database alone and run without launching applications or
deploying the plugin. The API v12 transition required matching host and plugin
rebuilds before deployment.
