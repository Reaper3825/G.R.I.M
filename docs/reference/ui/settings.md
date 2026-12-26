# Settings provider

`plugins/settings_plugin` owns `UISettingsMenu`, its widgets, callbacks, and
pending edits. The provider is **Settings Plugin**, and its panel key remains
`settings`. General, Voice, Audio, Vision, UI, Preferences, GeoSpatial, Memory,
Controls, and Intents remain tabs within this one panel.

The plugin creates the panel during initialization. The base constructor stages
the registration for that provider generation. When registration commits, the
host attaches the panel and publishes its `ui.panel` resource. The panel starts
hidden. The host handles drawing, input, and visibility, and detaches the panel
synchronously before the plugin destroys it during shutdown.

Configuration loading/saving and runtime side effects remain host services in
`settings/`. Input bindings and native widgets also use the existing host
implementation. The plugin imports these C++ interfaces, requiring a matching
host compiler, CRT, and UI ABI. The configuration service runs its callbacks
synchronously and does not keep them after the call returns.

Save & Close persists pending changes, applies runtime effects, and hides the
panel. Cancel reloads configuration and hides the panel. Unloading the provider
discards unsaved edits. Destroying a key binding widget releases any shortcut
capture it holds. Reloading creates a fresh panel.

The bootstrap Settings factory and UI Plugin's `ui.settings` implementation
request are removed. UI Plugin still owns generic panel operation tools. The
`settings` agent wrapper is retired. In World Lab, the Settings resource
belongs to the Settings Plugin room.

`tests/run_ui_input_foundation.ps1` builds a focused native DLL fixture against a
test host. It checks tab rendering, Save/Cancel service calls, capture release,
replacement, queued activation cancellation, permission denial, and configuration
load failure. The test host stubs configuration and OS effects and leaves real
settings alone.
