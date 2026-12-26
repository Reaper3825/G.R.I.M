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

Choose a course and Goal, then select **Start Goal**. The session returns to
System Hub with a fresh attempt. The briefing starts with the ConceptBlock prompt
and lists the Goal target, success criteria, and constraints. Use `look` at the
hub to read it again. In Sandbox mode the attempt uses the assigned profile
when available and the configured profile otherwise.

## Run a Goal with Qwen

With Ollama serving locally, select **Sandbox mode**, choose a Goal, and select
**Run Qwen**. Qwen drives the same host-owned Live world and staged Sandbox
used by manual commands. It can continue an open attempt for the selected Goal.
Starting a fresh attempt or changing the execution mode resets the room,
action history, and Sandbox copy.
Without a selected course, the demo inspects a working directory and returns to
System Hub.

Qwen replies with one plain-text world command while pursuing the Goal. When
the observed results show the Goal is complete, Qwen starts its reply with
`response:` and follows it with a brief report. The host submits that report
as the final answer. World commands in the model input are suggestions.
`inventory` returns the active tool catalog, and
`examine <tool_id>` reads an available tool contract. Qwen can invoke a known
eligible tool directly with its ID and arguments, including on the first turn.
The host checks the session mode, current provider, argument type, and any
required visible resource when dispatching.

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

Open **Model turns** to inspect the current run or a saved capture. **Model
input** shows the sent Goal, observation, action history, and world suggestions.
**Reply and outcome** links the response to its session action and resulting
checks. **Raw JSON** shows the original Ollama request and response bodies.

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
