# Live System World

World Lab's **Live** button opens a host-owned session. System Hub at `/` has a
child room for every provider committed by the startup plugin batch, including
providers with no tools. The session builds the room map once. **World editor**
returns to the authored world. Reopening Live resumes the same session.

## Startup and updates

When Live first opens, the host supplies the startup providers and their latest
tool and resource lists. It attaches update delivery under the same registry
lock used to copy the initial contents. The session owns its copied descriptors.
Resource actions dispatch through the host registry.

The host coalesces committed changes by provider instance and delivers the
latest changed collections on the UI thread. Tool metadata, usage statistics,
and withdrawals flow through the same path as resource publication,
replacement, and removal. Delivery continues while Live is hidden. The session
uses the provider instance as its update ID. Retirement clears that instance's
tools and resources. Its room and the player's location stay in place. A provider
loaded after startup has no room in the current session.

The model workspace schedules session updates on the system tick, including
when the panel is hidden. Hiding stops new model turns. The session records
the outcome of an accepted provider action when it settles.

## Production and Sandbox

The mode button selects the data source for provider commands. Production
terminal and editor commands use local files. In Sandbox they share the
session's copied drives. The terminal mounts those drives at `/profile`.
Pass a path such as `D/Hartwell/notes.txt` to select a drive in the copy.

On Windows the default extracted profile is
`D:\GRIM-Sandbox-PCs\win_computer_000007`. Set `GRIM_SANDBOX_PROFILE` to
select another directory containing `drives/` and `file_list.json`. A Goal
assignment can supply its own profile. See [terminal image setup](../../how-to/build/textworld-setup.md).

## Start with a course Goal

Starting a Goal returns the session to System Hub with a fresh attempt. The
briefing contains the ConceptBlock prompt, Goal target, success criteria, and
constraints. Sandbox uses the assigned profile when available and the configured
profile otherwise. The hub's `look` command repeats the briefing.

## Run a Goal with Qwen

Qwen uses the same host-managed Live session and staged Sandbox as manual
commands. A selected Goal can continue an open attempt. Starting a new attempt
or changing modes resets the location, history, and Sandbox copy. Without a
course, the demo inspects a working directory and returns to System Hub.

See [Run a Live World Goal](../../how-to/world/run-a-live-goal.md) for the procedure.

On Windows, GRIM bootstrap starts the local Ollama API at
`http://127.0.0.1:11434` when it is not already available. The host checks the
installed-model list to establish readiness. If it starts `ollama serve`, it
owns that process and its runner children until system teardown. An existing
Ollama API is reused as an external service. Startup failures are logged so
GRIM can continue to initialize. The executable is resolved from
`GRIM_OLLAMA_EXECUTABLE` (an absolute path), `PATH`, or the standard Windows
installation directory under `%LOCALAPPDATA%\Programs\Ollama`.

The server starts without a generation request. **Run Qwen** sends the first
chat request for `qwen3.5:9b-q4_K_M`, which Ollama loads on demand if the model
is installed. Ollama's configured idle retention governs the loaded model
between and after Goal attempts. The model controller cancels and drains its
active request when the Live view is destroyed.

Qwen's thinking mode is enabled. Ollama returns reasoning in `message.thinking`
and the controller interprets only `message.content` as a command or answer.
The controller streams thinking and content into the selected turn while the
request is active. The HTTP transport allows long-running generation while
bytes continue arriving and reports a transport timeout after a sustained
60-second interval without progress. An action is dispatched only after the
stream reports a completed turn.
Qwen replies with one plain-text world command while pursuing the Goal. When
the observed results show the Goal is complete, Qwen starts its reply with
`response:` and follows it with a brief report. The host submits that report
as the final answer. World commands in the model input are suggestions.
`inventory` returns the active tool catalog, and
`examine <tool_id>` reads an available tool contract. Qwen can invoke a known
eligible tool directly with its ID and arguments, including on the first turn.
The host checks the session mode, current provider, argument type, and any
required visible resource when dispatching.

Each Qwen request uses an 8,192-token context with a 1,024-token minimum output
reserve in the input budget. `num_predict = -1` allows generation up to the
runner's context and stop conditions. The host conservatively budgets serialized
UTF-8 input bytes, reserving space for system instructions and chat-template tokens. The model
input retains the Goal, constraints, current observation, available commands,
and latest action result. If the request exceeds the budget, older action
results are removed in chronological order and `omitted_action_results` records
the number omitted. An oversized request that cannot retain these fields fails
before dispatch. The host keeps the complete attempt history for grading and
captures, and disables Ollama's automatic prompt truncation for these requests.

Qwen gets up to 12 action turns and one last opportunity to submit a final answer
at the limit. The attempt ends as incomplete if Qwen reaches the limit without
a final answer. Rejected commands and confirmed tool failures become feedback.
An unresolved provider operation ends the run with an infrastructure-invalid
result and retains the receipt. **Stop Qwen** stops new submissions and records
any command already in flight when it resolves.

The host grades the submitted answer against the current world and its receipts.
Live evaluates supported typed evidence and the editor pilot fixtures' private
checks. The editor checks cover the observed directory, exact saved bytes,
readback of the saved revision, final room, and requested answer fields. The
model can choose any valid document operation sequence. A Goal with uncovered
requirements stays unverified. The model receives
check statuses and observed results. Private fixture expectations stay in the
host evaluator.

**Save capture** writes the world history, provider receipts, answer, and attempt
verdict. A Qwen capture also writes `ollama-capture-*.json` alongside the world
history. It records the exact requests, raw replies, HTTP status, and session
action links. Invalid UTF-8 response bodies are stored in
`response_body_bytes`.
For streamed turns, `stream_response_body` preserves the exact HTTP NDJSON
response, and `response_body` contains the assembled Ollama reply. Invalid
UTF-8 stream bytes are retained in `stream_response_body_bytes`.
When Ollama supplies `message.thinking`, the capture preserves its text in
`thinking`, including on incomplete or ignored turns.
For a submitted single-line model command, `execute_span` stores the normalized
command wrapped in `<execute>` and `</execute>` on separate lines. Final answers,
ignored replies, and malformed command text have no Execute span. The existing
action ID and world-history link identify the corresponding feedback and outcome.
When both fields are present, `combined_result` contains the thinking text inside
`<think>` delimiters followed by the Execute span. This is a teacher capture for
review; the controller dispatches the command content only.

Open **Model turns** to inspect the current run or a saved capture. **Model
input** shows the sent Goal, observation, action history, and world suggestions.
**Reply and outcome** displays incoming thinking and reply text, then links the
completed response to its session action and resulting checks. **Raw JSON** shows
the original Ollama request and response stream, along with the assembled reply.

## Navigation and inspection

Live resolves navigation and resource commands in the host session. It submits
normalized provider commands through the shared registry dispatcher.

The room paths use readable provider names, with a trailing `Plugin` label
omitted and a numeric suffix added for path collisions. Use `go /UI` or `enter UI` to enter a
room and `back` to return to the hub before entering another room. Clicking a
room previews its resources. **Available actions** lists navigation, inspection,
and resource commands for the current location. Type a command in the field
below it and press **Enter** or click **Send**.

Use `inventory` to browse verbs across providers and `examine <tool_id>` to
read a verb contract.
Eligible value and no-argument verbs can be entered directly from the hub or
any provider room. The tool catalog shows the invocation syntax.
To launch a discovered application, enter the Application room with
`go /Application`, open `application_catalog`, and choose `applications.launch`
for an application on the current page. The tool catalog lists verb contracts.
The application catalog supplies the application entities those verbs act on.
Live runs one provider action at a time and records one feedback string per
action. The transcript and Qwen both read the recorded text. Qwen receives up to
2,400 bytes of feedback per action. Saved provider receipts carry the structured
outcome used for evaluation.
Model turn details and saved captures retain the recorded room path after each
action and when the model submits its final answer.

Use `examine <object name or resource_id>` to read published resource state in
the current room. Use `examine <resource_id> by id` for ambiguous names or
tool-ID collisions. Resource tiles and inspection commands share a formatter.
[System Information resources](../plugins/system-info-resources.md) shows the hardware
readings and capture-status format.

State-only resource changes refresh the observation without adding transcript
entries. Additions, removals, and identity changes in the current room add
short entries. An inspection becomes stale when the inspected object changes
or is removed. The session retains the recorded inspection in its history.

The first opening exports the fixed room list for offline navigation authoring.
See [Live-world navigation](live-world-navigation.md) for its format.

## Live provider resources

Live provider cards automatically separate using their rendered width and full
content height, leaving a 36-world-pixel gap. The hub stays fixed while provider
cards move apart. Adding/removing providers or contents recomputes spacing;
state-only updates retain positions. Reflow is immediate, with the viewer's
existing automatic fit. Authored-world positions remain manually controlled.

The live canvas and side viewer share a `UISplitPane`. Drag the divider to resize
their widths; right-click it to restore the default split. Custom widths remain
when leaving and returning to the live view. Use Fit to reframe the map after resizing.
The bottom resource viewer uses a second, vertical `UISplitPane`: drag its divider
up or down to adjust its height, or right-click to restore the default height.

The live viewer reads panel resources from their owning providers. Panel
references use the `panel:` prefix, such as `panel:calendar`. Hidden panels
remain discoverable. Enter the owning provider's room and use
`examine panel:calendar by id` to see its current state and available panel
verbs.

Resource revisions and room observations update as the actual panel changes.
Mouse changes are sampled each UI frame and may reach the live view on its next
update. Unloading the provider removes its resources. Reloading preserves the
stable reference with a new runtime ID.

### Live inventory tool catalog
Use `inventory` in any Live room to display the Tool Catalog and its active
world verbs across providers. Use `examine <tool_id>` to read a verb contract.
The catalog follows registry updates. Known eligible tools can be invoked
directly. Live uses the same host session for typed commands and Qwen
submissions. The current room's action suggestions describe navigation and
visible resources.

### Application provider resources

API v3.18 lets the Application plugin opt into native application discovery.
Its discovered applications appear as resources in its provider room after commit;
`applications.refresh` updates them and provider unload removes them. The carried
tool catalog exposes the application refresh, inspect, and launch verbs. Live
dispatches them against visible entities in the Application room.
See [Application discovery](../plugins/application-discovery.md) for architecture and coverage.

## Validation

- `tests/run_live_world.ps1` exercises startup rooms, provider-scoped updates,
  navigation export, resource inspection, and discovery without an inventory prerequisite.
- `tests/run_ui_input_foundation.ps1 -WorldLab` exercises the map, navigation
  controls, resource grid, and delivery while the view is hidden.
- `tests/run_ui_input_foundation.ps1 -QwenSmoke` uses the local Qwen model to
  navigate to a Sandbox fixture, inspect its working directory, return to the
  hub, and verify the saved model capture.
- `tests/run_plugin_shutdown.ps1 -BuildSystemInfoFixture` exercises startup
  membership, tool metadata and withdrawal, and plugin resource delivery.
