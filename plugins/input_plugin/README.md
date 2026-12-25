# Input provider — API v11

The provider parses raw arguments, interprets key and button names, and sends
input through `InputController` and `input_service` on Windows. It runs without
host input forwarding or perception. API v11 removed the public input
forwarding slot. Loading or unloading the DLL leaves desktop input untouched.

Four Debug tools retain raw-text arguments: `move_mouse`, `click`, `type`, `key`.
The provider must be loaded and handles one call at a time. The host registry
waits for active calls before unloading the DLL. The provider rejects unknown
buttons and keys and empty key combinations. It reports failures when Windows
cannot send input or move the pointer. Success reports OS acceptance. Check the
focused application separately to determine how it responded.

Native execution requires Windows. Typing uses byte-oriented `VkKeyScanA` and
skips characters it cannot map to a key. Unicode typing is unavailable.

Helpers for calculating click targets and checking delivery remain under
`core/input`. The `click_on` tool is retired. Host UI keybindings, cursor presentation and
platform window event handling are separate and remain host-owned.

## Validation (no deployment)

```powershell
cmake -S plugins/input_plugin -B .codex-build/input-owned -G "Visual Studio 17 2022" -A x64 -DGRIM_DEPLOY_PLUGINS=OFF -DGRIM_INPUT_PROVIDER_TESTS=ON
cmake --build .codex-build/input-owned --config Release --target input_plugin input_provider_tests --parallel 2
ctest --test-dir .codex-build/input-owned -C Release --output-on-failure
powershell -File tests/run_plugin_shutdown.ps1 -InputPluginDirectory .codex-build/input-owned/plugins
powershell -File tests/run_click_target.ps1
```

Provider tests stub native device calls. The DLL integration test sends only
invalid arguments. These tests run without injecting input or launching GRIM.
The API v11 transition required rebuilding the host and all providers because
v10 DLLs were incompatible.
