# Console and Settings Integration

The Console opens as an overlay `ConsolePanel`. It replaces the separate GDI
console window and thread. The source was last reviewed on November 15, 2026.

## Current source

- [ConsolePanel constructor](../../../plugins/console_plugin/console_panel.cpp#L29) builds the input box
  and toolbar. Its Settings button shows the provider-owned `Settings` panel.
- [ConsolePanel::submitPrompt / startNextRequest](../../../plugins/console_plugin/console_panel.cpp#L454)
  queue prompts for the current session and run `handleCommand` asynchronously.
  [handleCommand](../../../commands/commands_core.cpp#L18) passes the text to
  `ai_process` even when it looks like a tool call. The older host multi-command
  flow used a separate entry point.
- [Popup window procedure](../../../popup_ui/popup_window.cpp#L89) handles
  `WM_LBUTTONDOWN` by showing the `Console` panel. It does not call the former
  `GRIMConsole::showConsole()` API.
- [processPanelShortcuts](../../../ui/ui_shortcuts.cpp#L28) toggles panels through
  `UIRoot`. It skips shortcuts while widget focus, popup ownership, or pointer
  capture is active.

## Access and visibility

Defaults in [InputBindings::actions](../../../core/input/InputBindings.cpp#L57) are
**Ctrl+Shift+Grave** for Console and **Ctrl+Shift+F10** for Settings. They are
configurable in Settings → Controls. Bare Grave is not the documented default.
Right Ctrl is the default `wake_voice` binding;
[WakeKey::update](../../../wake/wake_key.cpp#L60) initiates capture on its press.

Escape in [ConsolePanel::update](../../../plugins/console_plugin/console_panel.cpp#L251) hides the console.
The close button in the panel header does the same thing. The host keeps running.

## Agent panel operations

[ui_plugin](../../../plugins/ui_plugin/ui_plugin.cpp#L85) supplies `ui.list`,
`ui.inspect`, `ui.show`, `ui.hide`, `ui.bring_to_front`, and `ui.poll` through
the host panel service. For example, tool arguments for showing Settings are
`{"panel_id":"settings"}`. If the response is pending, call `ui.poll` with the returned `request_id` to
check whether the operation has finished.

The `settings` AI/admin wrapper is retired. The actual Settings panel and host
configuration services remain; see [retained-handler distinctions](../plugins/retired-agent-tools.md).

## Provider ownership

`console_plugin` owns the implementation and the `ConsolePanel` instance. It
constructs the panel during provider initialization; the `UIPanel` constructor
stages registration under that generation. The stable key remains `console`,
and the panel starts hidden, matching the former host factory default.

The host attaches, draws, routes input, publishes the `ui.panel` resource, and
detaches before plugin shutdown. The plugin destroys the panel before DLL unload.
During provider retirement, the plugin discards queued prompts and waits for
any active command to finish. It delivers the result to the host session history
before panel destruction completes. An active command can therefore delay
shutdown.

Conversation handling, session state, and display histories remain host services.
Notifications use `ConsoleNotificationTarget`, with a fresh UI-thread lookup,
without importing the plugin's concrete class. Generic `ui.*` operations remain
in `ui_plugin`. The Console Plugin room owns the Console panel resource in World Lab.

Native UI plugins must match the host's compiler, CRT, and UI ABI and use its
import libraries. Focused DLL lifecycle tests run through
`tests/run_ui_input_foundation.ps1`, with command and render services stubbed.
