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

## Start with a course Goal

Choose a course and one of its Goals, then click **Start Goal**. Live returns
to System Hub and starts a new history with the ConceptBlock's prompt followed
by the Goal's target, success criteria, and constraints. Use `look` at the hub
to read the briefing again. **Save capture** saves the current run's history,
including the opening prompt and Goal. The briefing is for manual play and
leaves Goal evaluation to the authored TextWorld flow.

## Run a Goal with Qwen

With Ollama serving on `127.0.0.1:11434`, select **Sandbox mode**, a course
and Goal, then click **Run Qwen**. GRIM starts an `EnvironmentSession` backed by
the TextWorld worker. The worker compiles the Live provider-room map and stages
the assigned Sandbox profile for provider tools. A Goal without a profile
assignment uses the configured Sandbox profile. Without a selected course, the
demo asks Qwen to examine a working directory and return to System Hub.

During a Qwen turn, **Available actions** displays the exact command and
template strings in the request. The Goal and visible observations use the same
projection as GRIM-text. The Qwen request includes a status for each success
criterion. Criteria default to `pending` and use `satisfied` when the latest
TextWorld evaluation confirms them. Qwen may submit a final answer after up to
12 commands.
Inspection results stay in the action history. After Qwen reads a tool contract
or opens the tool catalog, that command is removed from later model choices.
Argument-taking choices use the tool ID and a separate JSON object or text
argument. The displayed template shows the argument syntax.
**Stop Qwen** stops new commands. An action already submitted can finish.

**Save capture** includes TextWorld observations, the staged profile name,
provider receipts, the answer, and the attempt verdict. TextWorld evidence
determines the verdict. Goals with prose-only criteria remain unverified and
cannot produce passing captures through this path. A Sandbox Goal can use
`file_written` evidence with a drive-relative document path as its subject.
When the editor saves that file, the next model turn shows the criterion as
`satisfied`, based on the confirmed write in the captured host receipt.

For Qwen runs, **Save capture** also writes `ollama-capture-*.json` alongside
the world transcript. Each numbered turn holds the exact HTTP request and raw
response bodies, the HTTP status, and the command sent to the environment when
available. For a response with invalid UTF-8, `response_body_bytes` stores the
original bytes. This file is a local diagnostic for inspecting a run.

Open **Model turns** in Live World to inspect the current run while
Qwen is working, or choose a saved Ollama capture from the source menu. The
turn menu follows the latest request by default and can select any earlier
turn. **Model input** shows the sent instructions, observation, Goal, action
history, and choices. **Reply and outcome** shows the reply, dispatch result,
and available evaluator checks. **Raw JSON** shows the original Ollama request
and response bodies, including the response schema. The viewer reads saved captures
from the same directory used by **Save capture** and pairs each trace with
its world transcript when available.

## Navigation and inspection

The TextWorld action export defines Live command syntax. The same templates
build the available commands and bind submissions to Live operations. Provider
tools come from the current registry roster and use the shared Play and Live
tool dispatcher.

The room paths use readable provider names, with a trailing `Plugin` label
omitted and a numeric suffix added for path collisions. Use `go /UI` to enter a
room and `back` to return to the hub before entering another room. Clicking a
room previews its resources. **Available actions** lists navigation, inspection,
and resource commands for the current location. Type a command in the field
below it and press **Enter** or click **Send**.

Use `inventory` to browse verbs across providers and `examine <tool_id>` to
read a verb contract.
Verbs that take a value or no argument are available from the hub and any
provider room. Selecting a value command such as `calculator.calculate <expression>`
fills in its editable template.
To launch a discovered application, enter the Application room with
`go /Application`, open `application_catalog`, and choose `applications.launch`
for an application on the current page. The tool catalog lists verb contracts.
The application catalog supplies the application entities those verbs act on.
Live runs one provider action at a time and adds the outcome to the transcript.
Each transcript entry shows the recorded room path after the action. This also
shows the actual room alongside a model's final answer.

Use `examine <object name or resource_id>` to read published resource state in
the current room. Use `examine <resource_id> by id` for ambiguous names or
tool-ID collisions. Resource tiles and inspection commands share a formatter.
[System Information resources](SYSTEM_INFO_RESOURCES.md) shows the hardware
readings and capture-status format.

State-only resource changes refresh the observation without adding transcript
entries. Additions, removals, and identity changes in the current room add
short entries. An inspection becomes stale when the inspected object changes
or is removed. The session retains the recorded inspection in its history.

The first opening exports the fixed room list for offline navigation authoring.
See [Live-world navigation](LIVE_WORLD_NAVIGATION.md) for its format.

## Validation

- `tests/run_live_world.ps1` exercises startup rooms, provider-scoped updates,
  navigation export, and resource inspection.
- `tests/run_ui_input_foundation.ps1 -WorldLab` exercises the map, navigation
  controls, resource grid, and delivery while the view is hidden.
- `tests/run_ui_input_foundation.ps1 -QwenSmoke` uses the local Qwen model to
  navigate to a Sandbox fixture, inspect its working directory, return to the
  hub, and verify the saved model capture.
- `tests/run_plugin_shutdown.ps1 -BuildSystemInfoFixture` exercises startup
  membership, tool metadata and withdrawal, and plugin resource delivery.
