# Retired handler migration history

This record describes the cleanup and ownership changes as they occurred. The [retained handler reference](../../../reference/plugins/retired-agent-tools.md) defines the current boundary.

## Removed disconnected host paths

On November 8, 2026, the separate dead-code cleanup removed 29 source/header
files: the old feedback and command-execution adapters, host PPO/reward adapters,
training-server manager and training-command adapters, ActionExecutor parser,
LM intent bridge, proactive dialogue, unused grammar-test command and command
helpers, style loader, orphan perception/capability types, and empty alerts files.

Their PPO bootstrap/shutdown hooks, unused training-manager shutdown hook, and
wake-voice pending-feedback capture branch were removed together. Normal wake
capture still calls [handleCommand](../../../../commands/commands_core.cpp); explicit
tool dispatch uses [ToolRegistry::invoke](../../../../MMO/Core/Registries/ToolRegistry.hpp). Grounded click failure tests now
exercise the [then-current host input service](https://github.com/Reaper3825/G.R.I.M/blob/1786e87f369a059f0d86e85a8e63c24fb935e2ba/perception/input_command_service.cpp).

That cleanup left all eleven handlers intact. Underlying conversation,
grammar, learned-memory storage, session context, configuration UI, input, and
voice services remain. The exported [verification reward API](../../../../ai/verification_reward.hpp)
and standalone Python/control-server sources were not deletion targets.
Action-policy enforcement and classifier initialization remain separate
integration questions; this cleanup does not connect them.

Only focused tests and static diagnostics validate this cleanup. The host
executable and model/training runtimes are not rebuilt or deployed by it.

## Perception ownership break (November 13, 2026)

API v9 removes the retained question handler's automatic vision-question branch
and its direct OCR/detection helpers. Its unrelated conversation, memory, OSINT,
and generation logic remains; the retired `question` tool is not re-registered.
Perception now exposes explicit plugin-owned observation tools. Legacy
`PerceptionContextManager`, host capture/engine lifecycle, automatic visual-memory
writers, and session projectors were removed rather than adapted. Input devices
are accessed independently through `core/input/input_service.cpp`.

## Voice ownership break (November 13, 2026)

Voice now owns its runtime in `plugins/voice_plugin`. Streaming and wake detection
no longer call AI/conversation handlers. Normal typed conversation handling and
retained AI/NLP handlers remain. `handleCommand` no longer automatically speaks
its result; speech must be requested explicitly through the voice provider.

## OSINT and input ownership break (November 13, 2026)

API v11 removes the host input primitive and moves native execution into
`plugins/input_plugin`. Pure targeting geometry and checked-click helpers remain
under `core/input`; `click_on` stays retired. Host UI keybindings remain host-owned.

OSINT implementation now lives exclusively in `plugins/osint_plugin`. Before its
November 17 removal, the retained question handler invoked `osint_report` through ordinary tool dispatch and consumed
its copied result. The handler had dropped its direct collector dependency and
separate 10-second configuration.
The retained OSINT panel consumes copied findings from `osint_show_secrets` rather
than reading provider cache files. Its `osint_show_ui` handler remains unregistered.
