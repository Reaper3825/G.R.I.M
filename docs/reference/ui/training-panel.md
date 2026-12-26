# Training Panel: Current Connections and Legacy Control API

The Training panel checks the tokenizer bridge and runs the model config
compiler. It does not start or monitor local training through the old control
API. The source was reviewed on November 15, 2026.

## Current source: connected UI

[UITrainingPanel::setView / update / pollServer](../../../plugins/model_workspace_plugin/ui_training_panel.cpp#L276)
dispatch the panel tabs. `pollServer` calls
`TokenizerClient(modelWorkspaceServerURL()).isServerRunning()`.
The panel checks the bridge when you open Tokenizer and periodically while the
tab stays active. `serverConnected` reports whether that bridge is running.

[beginConfigCompile / compileConfigPreset](../../../plugins/model_workspace_plugin/training_panel/ui_training_panel_training_tab.cpp#L556)
run the host-only `compile_model_config` utility asynchronously to create
`<model-store>\<model-id>\model.grimcfg` from edited model-schema JSON.
They do not POST a training-start request or launch the trainer.

[Tokenizer tab callers](../../../plugins/model_workspace_plugin/training_panel/ui_training_panel_tokenizer_tab.cpp#L21)
run `TokenizerClient::runTokenizer` and `encodeText` in the background.
`applyTokenizerResults` reads their futures on the UI thread.
[TokenizerClient](../../../control/tokenizer_client.hpp#L15) makes these requests.

| Request | Contract |
|---|---|
| `GET /health` | JSON liveness with service `grim_text_server`. |
| `POST /api/tokenizer/run` | JSON `{}`; validate the loaded tokenizer. |
| `POST /api/tokenizer/encode` | JSON `{"text":"..."}`; encode supplied text. |

These calls target the current public GRIM-text bridge, default
**127.0.0.1:11435**, not the legacy control server.
[Public route handlers](../../../resources/models/GRIM-text/GRIM/grim_text_server.cpp#L261)
implement health and forward tokenizer requests to the worker's internal routes.
[Worker route handlers](../../../resources/models/GRIM-text/training/train_gpu.cu#L278)
implement tokenizer diagnostics. The public health route establishes bridge
liveness, not successful tokenizer/model execution.

## Retained legacy control server: implemented, not connected here

[setupAPI](../../../control/training_control_server.cpp#L521) still registers:

| Route | Implemented server behavior |
|---|---|
| `GET /health` | FlatBuffer `HealthCheckResponse`. |
| `GET /api/status` | FlatBuffer status/stats plus process-state reconciliation. |
| `POST /api/training/start` | Optional FlatBuffer config; calls legacy `ProcessController::startTraining`. |
| `POST /api/training/stop` | Calls legacy process stop; FlatBuffer response. |
| `POST /api/config` | FlatBuffer config update, rejected while Training. |
| `POST /api/server/shutdown` | Stops control server/process management. |
| `POST /api/tokenizer/run` | JSON request; runs a standalone tokenizer executable. |
| `POST /api/tokenizer/encode` | JSON text request; runs a standalone tokenizer executable. |

[StatusFileMonitor::monitorLoop](../../../control/training_control_server.cpp#L172)
polls a status FlatBuffer file every 500 ms.
The uncalled host `TrainingServerManager` and `commands_training` adapters were
removed on November 8, 2026, together with the manager's teardown hook. This does
not remove the standalone control server or connect it to `UITrainingPanel`.

Both the legacy server and the current worker default to **port 11436**. Running
both on that port causes a conflict. The JSON tokenizer client expects the
bridge's JSON health response and cannot read the legacy FlatBuffer response.
The current panel does not call the legacy start, stop, config, or status routes.
Local training controls and progress reporting are still unimplemented. The old
instructions for pausing and updating a progress bar after each batch do not
apply to the current panel.

## Verification boundary

The source review checked the requests, URL configuration, route handlers, and
config compiler call sites. The review did not run the server or trainer, train
over SSH, check whether the status file was up to date, or test the legacy
server against the current trainer.

## Model Workspace provider ownership

`plugins/model_workspace_plugin` owns the `UITrainingPanel` implementation and
instance. Its provider name is **Model Workspace Plugin**, and its stable panel
key remains `training_control`. Home, Knowledge Gaps, Tool Gaps, Model Config,
Tokenizer, Observatory, World Lab, Assets, and Tools remain in this one panel.

Initialization constructs the panel; the base constructor stages registration
under the provider generation. Commit attaches the same instance and publishes
its `ui.panel` resource. Host retirement detaches it before plugin shutdown.
The bootstrap factory and UI Plugin's `ui.training_control` request are removed.
Generic panel operations remain in UI Plugin.

The panel owns its composed view instances. Observatory, World Lab, Assets, and
Tools reuse host UI component implementations through explicit native exports.
Their callbacks are released before unload. Model registry/loading, resource
sampling, configuration persistence, and dataset services remain host services.
`ui/model_workspace_services.*` supplies borrowed services and copied configuration
and server URL data; it also supplies host-owned World Lab goal-access callbacks.
This migration does not transfer model/server/dataset service ownership.

Shutdown destroys composed views and waits for tokenizer-health, tokenizer-run,
encode, and configuration-compile futures before unloading provider code. The
provider lets those operations finish, so an active request or compiler process
can delay unload. Reloading discards unsaved edits and queued panel work.

Native builds require matching host/compiler/CRT/UI ABI and a matching Windows
host import library, as with Console and Settings.

Validation:

- `tests/check_model_workspace_ui.ps1`: syntax-checks all provider sources and the
  host service adapter, without building or running model/training targets.
- `tests/run_ui_input_foundation.ps1 -ModelWorkspace`: loads the real provider DLL
  against a focused test host, tests registration/replacement/unload and eight
  non-tokenizer tabs. Model/server operations are disabled and Observatory's
  native viewport is stubbed. World Lab, Assets, and Tools use real UI components.
- `tests/test_plugin_world_assets.py`: checks the authored Model Workspace room
  and `training_control` resource mapping.
