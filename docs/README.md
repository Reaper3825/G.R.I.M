# Documentation

Start with the category index that owns the feature you are working on.
Current implementation contracts, future designs, and historical observations
are deliberately separated.

| Category | Contents |
|---|---|
| [UI](ui/README.md) | Rendering, widgets/input/layout, panels, Console, Observatory, and popup presentation |
| [OSINT](osint/README.md) | Registered tools, jobs/cache, setup, and sensitive-pattern scanning |
| [Desktop input](input/README.md) | Input-tool contracts, grounded targeting, cursor/capture, and OS hit testing |
| [Model and training](model/README.md) | Autograd, loss, parameters, RMSNorm/readout, batching, math, telemetry, plans, and investigations |
| [Legacy](legacy/) | Retired architectures and historical replacement snippets; not current instructions |

## Cross-feature contracts

These remain at the root because they define boundaries shared by multiple
categories:

- [Reasoning data contract](GRIM_REASONING_DATA_CONTRACT.md): model-visible
  structured text, Goal/evidence, supervision, and environment interactions.
- [World Lab](WORLD_LAB.md), [reference](WORLD_LAB_REFERENCE.md), and
  [Live World](LIVE_WORLD.md): environment/resource behavior and UI.
- [Plugin API](PLUGIN_API.md) and [retained handlers](RETIRED_AGENT_TOOLS.md):
  registered capabilities versus retained host services.
- [Configuration](CONFIG_SYSTEM.md), [voice](VOICE_TUNING_GUIDE.md), and
  [physical perception](PHYSICAL_PERCEPTION_SUBSYSTEM.md).
- [Log attribution](LOG_FILE_CONVENTION.md): identify exact run/log sources.
- [Plateau investigation](PLATEAU_BUG_INVESTIGATION.md): historical run evidence,
  not current architecture. Its established root reference is retained.

## Subsystem ownership

| Responsibility | Owner | Contract | Focused regression |
|---|---|---|---|
| User application aliases, discovery, and catalog | `plugins/application_plugin` | [Alias configuration and compatibility](../plugins/application_plugin/README.md#configuration-and-compatibility), [application discovery and provider resources](APPLICATION_DISCOVERY.md) | [A failed reload preserves the last valid aliases](../tests/application_alias_tests.cpp#L33-L35) |
| Input tool parsing and native device execution | `plugins/input_plugin` | [Input provider boundary](../plugins/input_plugin/README.md) | [Malformed moves are rejected through the tool registry](../tests/input_plugin_tests.cpp#L22-L23) |
| Perception acquisition, processing, and observation resources | `plugins/perception_plugin` | [Perception provider boundary](../plugins/perception_plugin/README.md#breaking-boundary), [worker and device lifecycle](../plugins/perception_plugin/README.md#lifecycle) | — |
| Live world and Goal attempt | [`LiveWorldSession`](../world_lab/live_world_session.hpp) | [Live World](LIVE_WORLD.md) | [Live World tests](../tests/live_world_tests.cpp) and [editor provider integration](../tests/text_editor_plugin_tests.cpp) |
| Authored-world state, interpreter, and Sandbox effect evaluation | TextWorld worker. The [native client](../world_lab/textworld_client.hpp) owns the worker process, request correlation, and stop receipts. | [World Lab](WORLD_LAB.md) | [Worker regression suite](../tests/test_world_worker.py) |
| Provider verb eligibility and argument binding | [`WorldToolDispatch`](../world_lab/world_tool_dispatch.hpp). `ToolRegistry` owns invocation and providers own their handlers. | [Plugin API](PLUGIN_API.md) | [Application provider integration](../tests/application_plugin_tests.cpp) |

## Historical project reports

- [April 3-9, 2026](reports/Weekly_Report_April_3-9_2026.md)
- [April 10-16, 2026](reports/Weekly_Report_April_10-16_2026.md)

Reports cover the wider project, so they do not belong exclusively to model
documentation. Their current-code reconciliation is separate from original
reporting-period measurements.

Use existing guides for new feature knowledge instead of creating competing
quick references, implementation summaries, or one-off fix recipes. Link to
the actual source and distinguish source inspection from executed validation.
