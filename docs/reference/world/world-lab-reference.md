# World Lab and Assets: user and maintenance reference

This guide covers **Training Control > World Lab** and **Training Control >
Assets**. World Lab opens the editor and also provides the **Live** entry
point. See [Live World](live-world.md) for commands, Goal attempts, and
captures. Other Training Control tabs are documented in the
[panel README](../../../ui/UI_TRAINING_PANEL_README.md).

## Quick workflow

1. Open World Lab and choose New or a game from Saved games.
2. Create rooms with **+ Room**, or drag a compass handle into empty canvas space.
3. Connect rooms by dragging a compass handle onto another room.
4. Add objects using Inspect, or insert presets from Assets.
5. Select the starting room and choose **Set player start**.
6. Save the world to retain environment edits.
7. Open **Live** to interact with provider rooms and start a Goal.

## World Lab controls

World Lab and Assets have draggable pane dividers. Drag the vertical grip between
the canvas and inspector to adjust the inspector width. Drag the horizontal grip
above the Asset Library to adjust its height. Right-click a divider to restore
its default size; Escape cancels an active resize. Completed adjustments survive
tab switches for the current application session, but are not saved across
restarts or stored in world/asset files. Minimum sizes constrain the panes when
space permits; shrinking the outer panel does not erase the preferred sizes.

| Control | Behavior |
|---|---|
| World title | Changes the document title; does not rename its file. |
| New | Starts a one-room world and selects an unused default filename. Prior document changes remain available through Undo. |
| Open | Loads the path in the file field. Invalid files leave the current world intact. |
| Saved games | Opens a direct `.grimworld.json` child of the games folder. Labels derive from filenames. |
| Save | Applies valid edits, saves the persistent environment ID, and registers its location. Duplicate live IDs at different paths are rejected. |
| Save copy | Saves an independent environment under an unused `-copy` filename with a fresh ID. |
| Undo / Redo | Restores document snapshots, including New/Open and whole asset insertions. File paths and filesystem operations are not document history. |
| + Room | Creates a room near the canvas center. |
| Fit | Frames all rooms. |
| Live | Opens the provider-backed Live session. The World editor button returns to the editor. |
| Recover | Loads the per-user recovery snapshot and marks it unsaved. Save it to the intended world path. |

**Canvas interactions**

- Click a room header or an object row to select it; click a connection line to
  select a passage.
- Drag a room header to move its card. Card position does not change compass directions.
- Drag a compass handle to a room to connect them; drop on blank canvas to create
  a new connected room. Exits are reciprocal: east from A means west from B.
- Drag an object row onto a room, container, or supporter to move it there.
- Middle-drag pans; the wheel zooms. Shift-wheel pans horizontally.
- With canvas keyboard focus: Ctrl+Z undoes, Ctrl+Shift+Z or Ctrl+Y redoes,
  Delete removes the selection, and Escape cancels a gesture.
- Text fields own their own keyboard input. Scroll the inspector to reach controls
  below the visible area.

**Inspector controls**

| Selection | Editable fields and actions |
|---|---|
| Room | Name, description, object type + Add here, Set player start, Delete selection, Save as asset. |
| Portable object/key/food | Name, description, Location, Delete selection, Save as asset. |
| Container | Name, description, Location, starting open/closed state, Add here, Delete selection, Save as asset. |
| Supporter | Name, description, Location, Add here, Delete selection, Save as asset. |
| Passage | Door name, starting door state, matching key, Delete selection. |

Apply changes or Enter commits name/description edits. Valid pending edits are
also applied by several navigation/save/recovery actions. A validation error
leaves the problematic field available for correction.

Deleting a holder also removes its contents. Deleting a room removes incident
passages. Deleting a key clears
matching door references and changes a locked door to closed. Undo restores the
whole transaction. If the player-start room is deleted, another remaining room
becomes the start.

## Entity types and customization

| Type | Meaning | Useful customization |
|---|---|---|
| Room | A location the player can occupy. | Name, description, contents, compass connections, start position. |
| Object | A portable generic item. | Name, description, starting location. |
| Key | A portable item that may match a passage's door. | Name, description, location; choose it in the door's matching-key field. |
| Container | A holder that can be opened or closed. | Name, description, state, contents. |
| Supporter | A surface on which items rest. | Name, description, contents; examples include tables and benches. |
| Food | A portable item the player can eat. | Name, description, location; can be used with an eaten condition. |

A door is represented by properties on a passage, not by an ordinary entity.
An empty door name means an unobstructed passage. Named doors can start open,
closed, or locked; locked doors require a matching key.

Container locking is not exposed as an authoring mechanic: containers start open
or closed and have no matching-key field. Although the condition selector accepts
`locked` for containers, the current authoring subset cannot construct a useful
locked-container puzzle. Use a door for key-and-lock puzzles.

Descriptions provide narrative, not executable behavior. Naming an object
"lantern" does not add lighting, and describing seeds does not add a planting
command. Custom actions, characters, dialogue, scripts, physics, crafting, and
arbitrary properties are not exposed. Changing the type selector controls new
items; it does not convert the selected existing item to another type.

## Action inspection

The **Actions** section displays the bundled TextWorld 1.7 rules and previews
commands built from selected document entities. This inspection is available
for world and asset documents. The [Live command picker](live-world.md)
uses the current provider and resource state.

## Assets and presets

World Lab has an **Asset Library** at the bottom of the panel. Saved assets
appear as scrollable tiles showing their type and entity count. Filter by the
asset's root type (room, object, key, container, supporter, or food), or search
names, descriptions, and nested contents. Results rank name matches above
contents matches; this is text relevance, not semantic similarity. The library
refreshes periodically and when returning to World Lab.

Drag a tile onto the canvas to insert an independent copy. Rooms are positioned
at the drop point without changing the canvas view. Other assets must be dropped
on a room header, container row, or supporter row. The drag label indicates
whether the target is valid. Escape, hiding the panel, or releasing outside a
valid target cancels placement. Each successful insertion is one undoable change;
save the world to persist it. Invalid asset files are labelled and cannot be
dragged. Use the Assets tab to create, edit, and save templates.

The **Assets** tab also includes this tiled library, with the same search and
type filters. Click a tile there to load its saved template into the editor.
Save or Discard edits before switching templates; a blocked selection preserves
the draft. Saving updates the opened asset file. Tiles in Assets do not insert
copies into the preview or world; use **Add to world** for world insertion.

Assets are reusable templates stored independently of games. A room asset includes
its contained objects. An object asset can include descendants, such as a chest
containing a key. Capture excludes passages, doors, goals, player-start state,
solutions, and original room coordinates.

| Control | Behavior |
|---|---|
| Saved assets | Browses room and object categories; loads a selected template. Invalid files are labelled. |
| Library name field | Names the browser entry. Saving this change does not rename its existing file or root entity. |
| Type selector + New asset | Creates a room, object, key, container, supporter, or food template. |
| Canvas / Inspector | Select contents; edit in-game names, descriptions, and container state. Pan/zoom are available. |
| Apply | Commits inspector edits to the asset draft. |
| Type selector + Add inside | Adds a new object to the selected room, container, or supporter. |
| Remove item | Deletes a selected descendant and its contents; cannot remove the asset root. |
| Save | Persists the current template; first save chooses a generated filename. |
| Save copy | Persists a separate template under an unused filename. |
| Add to world | Inserts the current draft as an independent copy into World Lab and switches there. Does not save either file automatically. |
| Undo / Redo | Traverses asset-edit history. Opening another asset starts a separate history. |
| Discard edits | Restores the saved/opened/created baseline and clears history. |
| Delete asset | Moves the saved file to `.trash`; does not remove instances from games. |

For object insertion, first select a destination room, container, or supporter in
World Lab. For room insertion, the new card appears near the canvas center. Each
insertion allocates destination IDs, remaps parents, and suffixes conflicting
names. It is one undoable operation. Updating a library preset never updates
previously inserted copies.

The Assets canvas is a selection preview: it does not expose room connections,
object reparenting gestures, or world keyboard-edit shortcuts. Standalone objects
appear in a synthetic preview room which is excluded from the saved asset.

Dirty drafts block replacement actions until saved or discarded. Switching tabs
preserves fields in memory, but assets have no recovery autosave across app exits.
A newly captured, unedited template is labelled New asset and still needs Save;
it is not necessarily considered dirty just because it has no file yet.

**Starter presets**

| Category | Preset | Included contents |
|---|---|---|
| Room | Cozy Cottage | Kitchen table, bread loaf, closed pantry cupboard, clay cup. |
| Room | Small Workshop | Workbench, mallet, closed tool chest, iron key. |
| Room | Walled Garden | Garden bench, watering can, sunflower seeds. |
| Object | Supply Chest | Closed chest, brass key, folded map. |
| Object | Writing Desk | Desk, notebook, pencil. |
| Object | Red Apple | Edible portable food. |
| Object | Brass Lantern | Portable generic item; no lighting mechanic. |

Preset keys need to be assigned to a door in the destination game before they
unlock anything. Templates do not carry challenge rules.

## Files, recovery, and limits

Paths below are relative to the repository's resolved resource directory unless
stated otherwise. In this checkout that directory is `D:\G.R.I.M\resources`.

| Data | Location / format |
|---|---|
| Games | `models/games/*.grimworld.json` stores the environment and its persistent `environment_id`. |
| Environment registry | `models/games/environment_registry.json`; format `grim-environments`, version 1; maps ID to title and absolute UTF-8 world-file path. |
| Room templates | `models/world_assets/rooms/*.grimasset.json`; format `grim-world-asset`, version 1. |
| Object templates | `models/world_assets/objects/*.grimasset.json`; same asset format. |
| Deleted templates | `models/world_assets/.trash/<original filename>.<timestamp>`. |
| World recovery | `%LOCALAPPDATA%/GRIM/WorldLab/recovery.grimworld.json` on Windows. |

To restore a deleted template, move it back to its original category and remove
the appended timestamp so its filename ends in `.grimasset.json` again. There is
no restore button. Avoid overwriting a newer template with the same filename.

Libraries refresh about every two seconds while active and their dropdown is
closed, and after relevant saves. Games scan direct children only; assets scan
only the rooms/objects category directories. They do not recursively search arbitrary
folders. Custom world file paths remain supported if the parent directory exists.

World recovery checkpoints valid changes every ten seconds and when hiding the
view. It is one per-user snapshot, not a backup history or a substitute for Save.
An untouched new session does not overwrite an older recovery snapshot. World
Undo restores document content, not the previously selected save path: check the
path after undoing Open/New before saving.

| Boundary | Current limit |
|---|---|
| JSON input file | 16 MB. |
| World document | 10,000 entities; 20,000 passages. |
| Asset tree | 1–9,999 entities, with one root. |
| Name / description in document | Name 1–256 bytes; description up to 16,384 bytes. |
| Commands | Live commands are limited to 512 bytes and reject embedded line breaks and NUL. |
| Undo snapshots | Up to 100 committed edits. |

JSON saves use a sibling staging directory and atomic destination replacement.
Failed writes preserve the old file.

## Troubleshooting

| Symptom | Check / action |
|---|---|
| Game or asset missing from dropdown | Check category, extension, and folder; close the dropdown and wait for refresh. |
| Add to world fails for an object | Select a valid holder in World Lab first; apply valid pending world edits. |
| New/Open/capture blocked in Assets | Save or Discard the edited asset draft. |
| Lower inspector controls missing | Scroll the inspector or enlarge the panel. |
| Game saves but fails compilation | Check playable names, duplicate names, forbidden text characters, nesting, spawn, and door-key references. |
| Locked door cannot be opened | Ensure its matching key exists, is reachable, and can be carried. Unlock it before opening. |
| Goal never wins | Check all win conditions together, direct vs nested location, and contradictory conditions. Objective prose is not a rule. |
| Live Sandbox terminal fails | Check the existing Docker Desktop Linux engine and `grim-textworld:1.7.0` image; see [image setup](../../how-to/build/textworld-setup.md). |

## Code ownership

| Owner | Responsibility |
|---|---|
| `ui/world_lab/ui_world_lab_view.*` | World editor controls, asset insertion, and the entry point to Live. |
| `world_lab/world_document.*`, `world_lab/environment_registry.hpp` | Authored document validation, edits, persistence, and lookup by environment ID. |
| `ui/world_lab/ui_world_canvas.*` | Room and object rendering, editor gestures, and the Live observation overlay. |
| `world_lab/world_asset.*`, `ui/world_lab/ui_world_assets_view.*` | Asset validation, capture, persistence, editing, and insertion. |
| `ui/world_lab/ui_world_actions.*` | Offline rule inspection and command composition. |
| `world_lab/live_world_session.hpp` | Live navigation, command history, Goal attempts, and Sandbox session state. |
| `world_lab/world_tool_dispatch.hpp` | Provider verb eligibility and argument binding before registry invocation. |

The generated `world_lab/textworld_action_catalog.generated.hpp` supplies
offline rule definitions and Live command patterns. Regenerate it with
`scripts/textworld/action_catalog.py` when updating its source rules.

## Validation workflow

Run `tests/run_ui_input_foundation.ps1 -WorldLab` for host-only editor, asset,
canvas, and Live UI coverage. Run `tests/run_live_world.ps1` for the Live
session and Goal evaluator.
