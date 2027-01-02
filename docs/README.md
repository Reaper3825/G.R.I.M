# Documentation

G.R.I.M. documentation follows [Diátaxis](https://diataxis.fr/). Choose a
section based on what you need to do.

| Documentation | Use it to |
|---|---|
| [Tutorials](tutorials/README.md) | Learn by completing a guided exercise |
| [How-to guides](how-to/README.md) | Accomplish a specific task |
| [Reference](reference/README.md) | Look up interfaces, data contracts, and supported behavior |
| [Explanation](explanation/README.md) | Understand architecture and design decisions |

## Browse by subsystem

| Topic | Contents |
|---|---|
| [Model and training](topics/model.md) | Architecture, training math, tensors, runtime, and investigations |
| [UI](topics/ui.md) | Rendering, layout, panel operations, Console, Observatory, and Settings |
| [Desktop input](topics/input.md) | Native input, targeting, and cursor handling |
| [OSINT](topics/osint.md) | Setup, tools, discovery, jobs, and scan results |
| [Native plugins](../plugins/README.md) | Provider deployment, tools, resources, and native UI |

For design proposals, engineering investigations, and historical reports, see
[development records](development/README.md).

## Subsystem ownership

| Responsibility | Owner | Contract | Focused regression |
|---|---|---|---|
| User application aliases, discovery, and catalog | `plugins/application_plugin` | [Alias configuration and compatibility](../plugins/application_plugin/README.md#configuration-and-compatibility), [application discovery and provider resources](reference/plugins/application-discovery.md) | [A failed reload preserves the last valid aliases](../tests/application_alias_tests.cpp#L33-L35) |
| Input tool parsing and native device execution | `plugins/input_plugin` | [Input provider boundary](../plugins/input_plugin/README.md) | [Malformed moves are rejected through the tool registry](../tests/input_plugin_tests.cpp#L22-L23) |
| Perception acquisition, processing, and observation resources | `plugins/perception_plugin` | [Perception provider boundary](../plugins/perception_plugin/README.md#breaking-boundary), [worker and device lifecycle](../plugins/perception_plugin/README.md#lifecycle) | — |
| Voice capture, transcription, synthesis, and playback | `plugins/voice_plugin` | [Voice provider](../plugins/voice_plugin/README.md) | [Voice provider tests](../tests/voice_provider_tests.cpp) |
| OSINT collection, jobs, and cache | `plugins/osint_plugin` | [OSINT provider](../plugins/osint_plugin/README.md) | [Provider tests](../tests/osint_provider_tests.cpp), [process tests](../tests/osint_process_tests.cpp) |
| GeoSpatial panel, globe camera, and Cesium rendering | `plugins/geospatial_plugin` | [Plugin deployment](../plugins/README.md#build-and-deployment) | — |
| CAD panel and native CAD viewport | `plugins/cad_plugin` | [CAD provider](../plugins/cad_plugin/README.md) | — |
| Generic panel operations | `plugins/ui_plugin` | [Panel operations](reference/ui/panel-operations.md) | — |
| Live world and Goal attempt | [`LiveWorldSession`](../world_lab/live_world_session.hpp) | [Live World](reference/world/live-world.md) | [Live World tests](../tests/live_world_tests.cpp) and [editor provider integration](../tests/text_editor_plugin_tests.cpp) |
| Local Ollama server lifecycle | [`ollama_server_manager`](../ai/ollama_server_manager.cpp) | [Live World model startup](reference/world/live-world.md#run-a-goal-with-qwen) | — |
| Provider verb eligibility and argument binding | [`WorldToolDispatch`](../world_lab/world_tool_dispatch.hpp). `ToolRegistry` owns invocation and providers own their handlers. | [Plugin API](reference/plugins/plugin-api.md) | [Application provider integration](../tests/application_plugin_tests.cpp) |
