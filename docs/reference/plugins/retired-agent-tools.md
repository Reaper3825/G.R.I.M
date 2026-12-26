# Retained AI, NLP, and administration handlers

## Provider commands restored as World Lab verbs

The resource-binding migration initially withdrew 19 provider commands. The
remaining 17 are registered with `none` or `value` argument types. They include
`calculator.calculate`, `applications.open`, `applications.search`,
`applications.list`, `memory.remember`, `memory.recall`, the six `schedule.*`
commands, `system_info.get`, the three `tool_inspection.*` commands, and `ui.list`.
`applications.open` retains `open` as a registry alias for console callers.
The native `open` command handles doors and containers in World Lab.

## Retired Utility plugin

The Utility plugin and its `utility.clean` and `utility.help` tools were removed
along with the `clean` and `help` aliases. The former returned a console-clear
acknowledgement, and the latter returned a static command list. Current tools
are discoverable through `tool_inspection.list_tools` or the Live `inventory` command.
On an existing deployment, remove the old `deployed_plugins/utility_plugin`
bundle before restarting GRIM so it is no longer loaded at startup.

## Retired host commands

On October 29, 2026, eleven legacy commands were removed from the built-in
agent tool registrations in `plugins/core_plugin.cpp`. At that point, their implementations,
declarations, and underlying services remained available in the host source.
They are not migrated plugins and are not available through normal registry
discovery or command dispatch unless explicitly registered again.

The model's tool catalog should expose concrete task capabilities. Developer
diagnostics, grammar maintenance, session administration, and generic calls back
into answer generation do not need to be model-selectable tools. Removing these
registrations does not remove the normal conversation or model-routing paths.

On November 17, 2026, the implementations of `question`, `nlp_learn`, and
`nlp_save` were removed. The NLP diagnostic still checks parsing and statistics.
Dynamic rule authoring and persistence were removed, while static and plugin
rule support and the memory file format were preserved.

An executable predating the host command retirement retains those registrations
until the host is rebuilt.

The original purposes below are inferred from implementation comments, handler
behavior, and command help; they are not a claim about undocumented design history.
Future uses are possibilities, not implemented integrations or commitments.

| Former tool / retained handler | What it does today | Apparent original purpose | Why retained / possible future use |
|---|---|---|---|
| `reload_nlp` / `cmdReloadNlp` | Calls `reloadNlpRules()` and adjusts result category and voice text. | Reload language rules without restarting the application. | Explicit host/developer grammar reload control. |
| `clear_context` / `cmdClearContext` | Calls `clearConversationHistory()`, which clears the default session's history. It is not a reset of every memory or session. | Start a fresh conversation through a command. | User-operated session reset; a future multi-session control would need an explicit session identity. |
| `grim_ai` / `cmdGrimAi` | Passes input to `ai_process`, supplies default presentation fields, and maps failures through ErrorManager. | Direct/catch-all entry point into AI processing. | Host console or integration adapter; underlying AI processing remains needed for conversation. |
| `test_intent` / `cmdTestIntent` | Prints fixed input/expected-intent cases with pending-implementation status. It does not run a classifier. | Scaffold for classifier diagnostics. | Reference cases for a real developer test harness; current output must not be treated as measured accuracy. |
| `test_nlp` / `cmdTestNlp` | Exercises grammar statistics, parsing, contextual parsing, and fuzzy matches. Records parse successes. | Interactive grammar regression checks. | Material for isolated developer tests. It updates live parser statistics. |
| `nlp_stats` / `cmdNlpStats` | Reads `g_nlp.getStats()` and formats rule counts and parse statistics. | Inspect legacy parser coverage and behavior. | Developer diagnostics or a host grammar inspector. |
| `settings` / `cmdSettings` | Prints a resource/config path, static command guidance, and hardcoded quick-setting values. It does not inspect complete current configuration. | Temporary command-based settings/help surface; source labels it a stub. | Historical UI/reference material. A future configuration inspector should read actual state rather than reuse these values as facts. |
| `ai_backend` / `cmdAiBackend` | Reads or assigns the in-memory `aiConfig["backend"]` string. It does not validate or persist the supplied value. AI routing reads this key, including direct `grim_native` and `ollama` paths. | Command-based backend selection. | User/developer routing controls; a future interface should validate supported selections and define persistence explicitly. |

## Remaining source and ownership

- `commands/commands_ai.cpp` and `.hpp`: backend, context, NLP reload, and AI entry handlers.
- `commands/commands_system.cpp` and `.hpp`: diagnostics, grammar maintenance, and settings stub.
- `ai/ai.cpp`: underlying AI routing and default-session history clearing.
- `nlp/`: grammar implementation and shared state.

No replacement API services or plugin registrations were added for these eleven
names. Existing learned routes or legacy grammar strings that refer to a retired
name do not restore its registry handler. Any future reintroduction should define
the intended consumer, actual metadata, state ownership, and side effects first.

## Removed disconnected host paths

Historical cleanup and ownership changes are recorded in
[retired handler migration history](../../development/history/plugins/retired-handler-migrations.md).

## Current provider boundaries

- Perception acquisition and observation tools belong to the
  [perception provider](../../../plugins/perception_plugin/README.md).
- Voice capture, streaming, wake detection and playback belong to the
  [voice provider](../../../plugins/voice_plugin/README.md). Typed conversation
  handling remains host-owned; the provider exposes explicit voice operations.
- Native desktop input belongs to the [input provider](../../../plugins/input_plugin/README.md).
  Pure targeting geometry and checked-click helpers remain under `core/input`.
  `click_on` remains retired.
- OSINT commands, collectors, jobs and cache belong to the
  [OSINT provider](../../../plugins/osint_plugin/README.md). The host results
  panel consumes the copied `osint.show_secrets` result; its former opening
  handler is unregistered.
