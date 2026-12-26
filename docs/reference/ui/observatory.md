# Native Observatory

Open **Model + Training Hub → Observatory**. Select a model from the **Model
store** menu. The menu uses `paths.grim_text.model_store` from the runtime AI
configuration, resolving relative paths against the GRIM root just like Model
Config. The menu lists directories that contain `model.grimcfg`. Selecting a
model loads that file and clears the previous capture. The list refreshes when
you open the tab or select **Refresh store**. After recompiling a model, choose
**Reload model** to reread its file. If the store is empty, compile a model in
Model Config.

The config reader verifies the artifact and reads the architecture for the
layer count, width, attention head counts, and sequence limit. The view reads
the file in a background job and applies the result on the UI thread.

Choose **Synthetic preview** to exercise the controls without running a model.
This uses the configured number of layers with an explicitly labeled six-token
toy vocabulary and fabricated probabilities. It is not a Jacobian calculation
or a capture from the checkpoint. **Run inspection** saves the complete validated
response to `observatory_capture.json` beside the selected model's `model.grimcfg`.
When you select a model, the view creates a `capture_pending` placeholder if no
capture file exists. **Load capture** reads the file from the selected model
directory and prompts you to run an inspection if the file is pending. The view
has no manual path field.

Selecting a model preserves an existing file. A successful inspection writes a
complete temporary file before replacing the saved capture. If saving fails,
the view reports the error and keeps the live report in memory. Synthetic
previews leave saved captures alone. The recorded capture mode and attention
visibility describe how the report was produced. Changing either setting does
not reinterpret a saved report.

The panel reports HTTP errors before it tries to parse a response as capture
JSON. If it reports HTTP 404, the running bridge or worker lacks the inspection
endpoint. Rebuild and restart those components with the current endpoint code.
If the worker is unavailable, load the model through the model loader. The view
reports empty or malformed HTTP 200 responses as server errors, separately from
errors opening a saved capture.

## Views and controls

- 3D coordinates default to X = candidate probability `[0,1]`, Y = shown
  candidate rank (rank 1 at the top), Z = encoder layer. **3D: rank / 3D: entropy**
  toggles Y between rank and full-vocabulary entropy `[0,ln(V)]` in nats.
  Rank spacing uses the maximum displayed candidate count across the selected
  position's layers; changing top-k membership does not stretch individual planes.
  Rank is the order of the recorded probability-sorted candidates, including the
  stored order for ties. Coordinates are scaled without changing recorded values.
- Color-coded X/Y/Z axes have arrowheads, tick marks and camera-facing title
  billboards anchored to their endpoints. X shows probability percentages, Y
  shows candidate rank numbers or entropy in nats, and Z shows one-based encoder
  layer numbers. Axes stay at the first layer as a fixed reference while the
  active plane moves. Tick labels thin out when they overlap on screen; axis
  titles have priority and retain leader lines when repositioned to fit.
- Every encoder layer has a frame. The view dims the frame when the readout is
  unavailable. The active layer has a translucent surface, grid, probability
  ticks, and point count.
  Circular points have stable token colors; their size highlights selection and
  does not encode probability or hidden-state dimensions. `d_model` remains model
  metadata; points represent vocabulary candidates, not individual neurons.
- Paths connect the same vocabulary ID only at consecutive captured layers.
  A missing layer breaks the path. The paths show how predictions change across
  layers.
- Paths use shape-preserving cubic Hermite splines through the captured points.
  Each segment stays within its endpoint probability and rank/entropy ranges;
  depth advances linearly. Two-point paths remain straight. Curves are visual
  interpolation, not additional measurements. Hovered or pinned token paths
  use a brighter, approximately three-pixel-wide camera-facing strip.
- Left drag orbits, right/middle drag pans, wheel zooms, and clicking a point
  selects its layer and candidate. Reset camera restores the overview.
- Hovering shows a camera-facing billboard anchored to the point, with token
  text/ID, shown rank, probability, entropy and changes from the immediately
  preceding layer. Probability changes are in percentage points; positive rank
  changes mean a move toward rank 1. The view labels missing candidates and
  readouts as unavailable. It does not substitute zero probabilities or
  calculate changes across missing layers.
  Clicking pins the token path. Layer scrubbing and playback preserve that token
  even outside top-k; the candidate menu indicates when it is not shown. Choose
  **Select / unpin** to release it. Hover temporarily highlights another path.
- Token position and candidate menus allow exact selection, including points
  which overlap. Candidate menu percentages retain their full-vocabulary
  denominator; the inspector reports the total shown probability mass.
- The layer slider covers the model's entire layer count. Missing readouts are
  labeled. **Play depth** advances through captured layers every 650 ms.
- **Flat view** retains the selected layer's probability / entropy axes,
  independent of the 3D rank toggle. All candidates at one layer share its entropy.
- Changing tabs, minimizing, or hiding the hub hides the native window and
  pauses playback. Open menus temporarily show the flat view to keep native
  input from intercepting menu clicks.

The inspector displays capture mode, attention visibility, checkpoint identity,
input token, layer, full-vocabulary entropy, and candidate IDs/probabilities.
The loaded `.grimcfg` summary remains above both views.

## Selected hidden-state Jacobian row

Enter a prompt, set **Target pos** (`-1`: last real input position), set
**Output dim** (zero-based; defaults to `0`), and choose **Jacobian row**.
This computes one final post-encoder-block hidden dimension with respect to
every source hidden dimension, token position and encoder layer:

`J[layer, source_position][out, in] = d h_final[target_position, out] / d h_layer[source_position, in]`.

Each source position/layer owns a `1 x d_model` row. The target is a hidden
activation before the LM head. The final-layer row is checked against the
corresponding identity row at the target position and zero at other positions.

The **Hidden Jacobian** view opens automatically. Use the position and layer controls to select the source row. X shows the
source hidden dimension, and Y labels the selected output dimension. Blue is negative, orange positive, and color intensity uses
a square-root scale relative to the largest visible absolute derivative.
Overview bins show the signed entry with largest absolute magnitude. Hover
shows its exact coordinates and value. Wheel zoom reaches individual entries;
**Reset matrix** restores all input dimensions. Save/load retains every entry.
Previously saved full matrices still load and display as two-dimensional heatmaps.

Execution performs **one forward/backward pair** on an uncached, dropout-free
activation graph with detached parameters and LoRA views. No full matrix is
allocated or assembled. Ordinary generation and inspection retain their paths;
attention visibility follows the effective model configuration. Execution stays
serialized with generation. For the 12-layer, 768-wide router and five source
positions, retained derivatives occupy **180 KiB**, compared with 135 MiB for
full matrices. This does not imply a measured end-to-end speedup: forward,
readout, serialization and UI overhead remain.

Scratch MiB counts the memory for captured derivatives and root-gradient
buffers. Saved activations, the autograd workspace, and serialization use
additional memory.
The raw derivative response limit remains 192 MiB, with a 512 MiB JSON/file
limit. Oversized captures fail without truncation.

Request `jacobian` fields are `kind: final_hidden`, `target_position` (default
`-1`) and `output_dimension` (default `0`). Capture schema v1 adds those fields
plus `rows: 1`, `columns: d_model`, `layout: output_by_input`,
`encoding: ieee754_f32_hex`, and `boundary: post_encoder_block`. Each layer
stores `hidden_jacobian_f32_hex`: eight most-significant-first hexadecimal
digits per finite IEEE-754 FP32 entry. Explicit `output_dimension` metadata
identifies a selected row. Full saved matrices omit it and require
`rows == d_model`; incomplete matrices remain invalid. The loader validates
shape, target bounds, complete source coverage and finite values. Compact
`.grimlens` storage does not carry this optional JSON extension.

## Developer primitives

The native Observatory uses these host components to show and inspect reports.
You can display a saved report without running the model.

### Model-dependent controls

[CompiledModelConfig](../../../resources/models/GRIM-text/Shared/ModelConfig/CompiledModelConfig.hpp)
supplies the selected model's architecture and identity. Use its
`architecture.num_layers` for layer bounds, not a fixed count or the model
selected for another task.
[observatory_report.cpp](../../../ui/observatory/observatory_report.cpp) validates
capture fingerprint, geometry, source coverage, and finite derivative values.

[UISlider](../../../ui/primitives/ui_slider.hpp) supports model-dependent ranges.
`setRange()` clamps the value and cancels any active edit or drag. Use equal
bounds for a single-layer model. Changes in one-unit steps snap relative to the
minimum, including text and programmatic edits. Neither `setRange()` nor `setValue()` invokes the
user-interaction callback.

### Graph coordinates and selection

[UIGraph](../../../ui/primitives/ui_graph.hpp) supports indexed `DataPoint(value,label)`
and explicit `DataPoint::xy(x,y,label)` for line/scatter/multiline/area plots.
Points stay in supplied order, including backtracking trajectories. Implicit
X in a mixed plot uses its index on the common numeric axis; other graph types
retain categorical behavior.

Use explicit probability `[0,1]` axes and full-vocabulary entropy in nats.
Automatic X scaling includes visible series and expands single-value ranges.
Do not calculate entropy from top-k or collapse the omitted vocabulary into
one invented category.

`hitTest()` identifies the nearest visible point, including the series index
(`-1` for single series); series-point callbacks expose that identity.
Indices refer to displayed/downsampled data. Keep stable identities in labels
or disable downsampling for exact layer inspection. Endpoint preservation
requires a limit of at least two.

### Cartesian camera and native viewport

[UIOrbitCamera](../../../ui/ui_orbit_camera.hpp) is independent of Cesium and the
globe camera. Its Y-up orbit/pan/zoom, bounds fit, projection, and pick rays
share perspective geometry. Supply viewport-local pixels and configure the
clip convention from `bgfx::getCaps()->homogeneousDepth` at the render boundary.
`projectPoint()` returns top-left pixels/depth `[0,1]`, or no result outside
the frustum.

The landscape maps probability to X, rank or full-vocabulary entropy to Y,
and layer to Z according to the active view. Retain original units in labels;
display projection and interpolated paths do not add model measurements.

Reuse [UI3DViewport](../../../ui/primitives/ui_3d_viewport.hpp) and
[UINative3DViewportAttachment](../../../ui/primitives/ui_native_3d_viewport_attachment.hpp).
The scene owner registers/releases its render pass/view IDs, routes input,
and hides the native surface when its tab is inactive or minimized.
The view's background jobs publish immutable results on the UI thread.
For generic overlay navigation/capture, see
[widgets, input, and layout](../../explanation/ui/widgets-input-layout.md#canvas-primitive).

### Focused verification

From the repository root,
[run_ui_observatory_prerequisites.ps1](../../../tests/run_ui_observatory_prerequisites.ps1)
provides host-only graph/slider/camera/widget checks with drawing/input sinks.
It does not launch the host, trainer, or model server. Actual native rendering
still requires an explicitly authorized integration test.
