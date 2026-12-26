# Inspect a model in Observatory

Use Observatory to examine recorded model outputs or request a selected
hidden-state Jacobian row.

## Prerequisites

- The Model + Training Hub is available.
- The selected model store contains a valid `model.grimcfg`.
- To perform a live inspection, the model, bridge and worker must be available.

## Open the model

Open **Model + Training Hub → Observatory**. Select a model from the **Model
store** menu. The menu uses `paths.grim_text.model_store` from the runtime AI
configuration, resolving relative paths against the GRIM root just like Model
Config. The menu lists directories that contain `model.grimcfg`. Selecting a
model loads that file and clears the previous capture. The list refreshes when
you open the tab or select **Refresh store**. After recompiling a model, choose
**Reload model** to reread its file. If the store is empty, compile a model in
Model Config.

## Capture and inspect

1. Choose **Synthetic preview** for a non-model preview, **Load capture** to
   read the capture beside the selected model, or **Run inspection** to request
   a live capture.
2. Choose a token position, layer, and candidate to inspect using the
   [view controls](../../reference/ui/observatory.md#views-and-controls).
3. To request a hidden-state Jacobian row, enter a prompt, set **Target pos**
   and **Output dim**, then choose **Jacobian row**. The Hidden Jacobian view
   opens automatically.
4. Confirm that the selected capture and layer are available. The
   [Observatory reference](../../reference/ui/observatory.md#selected-hidden-state-jacobian-row)
   describes the row layout and limits.

## Troubleshooting

The panel reports HTTP errors before it tries to parse a response as capture
JSON. If it reports HTTP 404, the running bridge or worker lacks the inspection
endpoint. Rebuild and restart those components with the current endpoint code.
If the worker is unavailable, load the model through the model loader. The view
reports empty or malformed HTTP 200 responses as server errors, separately from
errors opening a saved capture.
