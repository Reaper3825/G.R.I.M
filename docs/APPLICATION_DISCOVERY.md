# Application discovery and provider resources

The Application plugin owns its catalog, discovery backends, launch handling and
private state. Initialization scans and stages copied `application` resource
records through the generic provider API. The framework publishes the provider,
tools and initial resources in one registry transaction. Failed initialization
may have scanned, but publishes nothing and destroys the candidate catalog.
Unload/replacement withdraws that generation, drains active callbacks, destroys
its catalog through plugin shutdown, then unloads the DLL.

## Organization

- `plugins/application_plugin/application_catalog.*`: common records, backend composition,
  identity deduplication, generation tracking, atomic resource publication and
  guarded operations. Publication is an injected callback; no registry singleton
  or host implementation is linked into the plugin.
- `application_backends.cpp`: native/portable backend assembly and the provider-owned user alias adapter.
- `application_backend_windows.cpp`: Windows Shell Applications folder enumeration
  with `SHGetKnownFolderItem(FOLDERID_AppsFolder)` and `IEnumShellItems`. Includes
  desktop and packaged apps registered there. Launches the recorded shell item
  through `ShellExecuteExW` and a parsed PIDL. UTF-8/UTF-16 boundaries are explicit;
  COM initialization, interfaces and allocated metadata use scoped cleanup.
- `application_backend_linux.cpp`: XDG desktop entries, with per-user precedence,
  Hidden/NoDisplay, desktop visibility and TryExec checks. Flatpak and Snap export
  locations supplement XDG paths. Launch delegates to an existing `gio launch`
  through `posix_spawnp` argv, never a shell or a homegrown Exec parser.
- `application_backend_macos.mm`: application bundles in standard per-user,
  system and network application directories, with NSBundle identity and
  NSWorkspace/Launch Services activation.
- `plugins/application_plugin/application_tools.*`: tool contracts and direct calls
  into the plugin-owned catalog. The plugin also handles `applications.open` and `applications.search`.

No third-party discovery package is required. A future appcatalog or other
scanner adapter can implement `Backend` without changing resource consumers.
All files above live under `plugins/application_plugin`. Its native discovery and
launch implementations are compiled into the DLL, never into the host. Shared
error text is copied from a framework service. Alias configuration is read by
the provider itself; there is no host alias cache or scanner.

## Resource identity and refresh

Identity is a native namespace plus native ID, not a display name. The resource
ID is a deterministic hash of that pair; collisions abort publication. Records
with the same identity merge provenance in backend priority order. Equal names
with different identities remain separate. Windows Shell entries, portable files, and user-defined
aliases use different namespaces and can describe the same application;
they are deliberately not merged by name or a guessed executable relationship.

A runtime ID remains unchanged across identical scans. Changed metadata or
removal/reappearance produces a new runtime ID. Launch requires the resource ID,
runtime ID and provider instance from a current observation. Running state is
`unknown`: an installed application is not a running process or window.

Successful scans replace that backend's snapshot. Failed scans preserve its last
good snapshot and return a backend error with `retained_previous`; failures must
not look like uninstallations. The merged resource batch replaces only the
current provider's `application` kind in one registry transaction. Other resource
kinds are preserved. Stale generations cannot republish.

Discovery runs during plugin initialization and explicit `applications.refresh`; there is
no filesystem watcher or periodic scanning yet. Calls are synchronous and serialized
per catalog. User aliases reload from provider-owned configuration; only explicit
user records from the legacy database are retained. Existing absolute Windows
`.exe`, `.lnk`, `.bat` and `.cmd` alias targets appear with distinct `user.alias`
identities.
The native Windows discovery composition includes Start Menu shortcuts and the
old program-directory coverage without persisting automatic aliases. See
[alias configuration and precedence](../plugins/application_plugin/README.md).

## World verbs

The Application provider registers `applications.refresh <catalog>`,
`applications.inspect <application>`, and `applications.launch <application>`.
Open the catalog to browse entries and use `next <catalog>` to page. The launch
handler receives the selected resource ID and runtime ID. Its declaration
marks it as requiring confirmation under normal tool policy.

`applications.list` returns the first page by default and accepts an optional
JSON object with `offset` and `limit`. Use `applications.open <target>` for the
platform opener and `applications.search <query>` for web search. The plain `open` verb in
World Lab opens a world object.

Catalog tools return a `grim-application-result` version 2 envelope with
`success` and either `value` or `error`. A refresh returns catalog data with
`applications`, `complete`, and `errors`. A successful refresh can be incomplete;
inspect `complete` and `errors`.

Live World projects these resources into the Application room. Authored
TextWorld episodes can expose the catalog through an accessible container.

## Coverage and verification

This is a desktop application catalog, not every executable or installed package.
Windows portable discovery scans direct files and one subdirectory under
`D:\Program Files`, `D:\Program Files (x86)`, `D:\Apps`, `D:\Games`,
`C:\Program Files`, and `C:\Program Files (x86)`. Other locations need an
explicit user alias.
macOS custom locations and Linux unregistered AppImages are not scanned. Linux
currently uses the base desktop-entry name rather than locale-specific names;
`gio` must already exist to launch applications. Windows/macOS icon rendering is
not implemented; Linux returns the desktop entry's icon reference.

`tests/run_application_catalog.ps1` tests catalog identity, failed scans, removals,
generation guards and atomic publication, then runs read-only native Windows
discovery without launching apps. `tests/run_plugin_shutdown.ps1
-BuildApplicationFixture` tests the real plugin/API/registry lifecycle with a
fake OS backend and launcher. Linux/macOS backends need native-platform testing.
`tests/run_plugin_shutdown.ps1 -TestApplicationTextWorld` also exercises the
launch verb through the installed TextWorld worker and the fake launcher.

Platform references:
- https://learn.microsoft.com/windows/win32/api/shlobj_core/nf-shlobj_core-shgetknownfolderitem
- https://specifications.freedesktop.org/desktop-entry/latest-single/
- https://developer.apple.com/documentation/appkit/nsworkspace

## Host catalog reads

The Application provider exposes `application_catalog` as a discoverable
resource. It holds the actual entries and supplies pages and entry details through
`grim_plugin_read_resources`. The host resolves the provider generation, then
checks each entry's catalog and runtime identity when reading its details.
`applications.refresh` runs discovery and signals the host after the provider
updates its own catalog.

World Lab Live can open the catalog from the Application room and inspect the
entries through Available actions. For TextWorld Play, add the Application room
asset with its catalog container. Use `open application catalog`, then
`examine <entry> in application catalog`. Both can request another page with
`next <catalog>`. An open page makes its application entries available as world
entities. In Live or TextWorld Play, choose `applications.launch <application
name>` from Available actions or type the command. The menu supplies a qualified
`resource_id@runtime_id` reference when display names collide. If the page
changes, reopen the catalog to get its current entries.

The host callback gate blocks new dispatch during retirement and drains admitted
calls before shutdown. The catalog checks the supplied
resource ID and runtime ID against its current entries before invoking the native launcher.

The removed `launch_app`, `open_target`, `register_application_catalog` and
`application_service` API entries and their retired layout slots are removed.
API v21 removed the provider identity callback. API v22 removes the current-provider callback. The loader rejects older DLLs
before initialization. Rebuild plugins against the matching SDK before deploying
them with the updated host.
