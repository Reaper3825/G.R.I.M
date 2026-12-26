# World Lab

World Lab opens the world editor in Training Control. Use it to build and save
room layouts and reusable assets. Open **Live** to interact with the host's
provider rooms, run manual commands, or pursue a Goal with Qwen. The editor
document and the Live session have separate lifecycles.
See [Live World](../../reference/world/live-world.md) and the [control reference](../../reference/world/world-lab-reference.md).

## Assign and resolve an environment

A course can store a saved world's persistent environment ID. An empty
assignment is valid. Older curriculum registries load with that default.

1. Save a world in World Lab. Save registers its persistent ID and file location
   in `models/games/environment_registry.json` under the configured resources root.
2. In DataHub's Curriculum tab, select a course. Use **Courses → Refresh
   Environments** to discover saved worlds, then choose its **Environment**.
   Selection persists the ID immediately through the existing course registry.
3. Choose **No environment** to clear the assignment. Multiple courses can select
   the same environment.

`EnvironmentRegistry::resolve(id)` returns a validated location, and `load(id)`
loads the matching document. `UIWorldLabView::openEnvironment(id)` opens it in
the editor. Course references use the same ID with these APIs.

New worlds receive independent IDs. Save, title changes, and file moves retain
identity. **Save copy** creates an independent ID and an unused `-copy` filename;
changing the path alone cannot register a second live file with the same ID.
Editing world content preserves its ID.

If a registered file is renamed/moved within the games folder, refresh environments
to update its location. For moves elsewhere, Open the new path in World Lab to
relink it. Missing files, mismatched IDs, and duplicate live IDs produce errors
and never fall back to another environment. Unresolved course assignments remain
visible until repaired or explicitly reassigned. Corrupt registries are not
silently replaced. Registry discovery validates as a batch before writing.

Every saved world has a persistent environment ID. Discovery validates each
world before updating the registry.
Recovery snapshots retain identity but are not registered as playable locations.
World and registry saves are individually atomic. If a registry write fails
after the world file saves, the editor retains its pre-save state and reports the
partial save; open the saved file and retry Save after fixing the registry.
No existing datasets are migrated.

## Editing

- A new document starts with one room and its player-start marker.
- Drag a room's heading to reposition its card. Pan with the middle button and
  zoom with the wheel. Fit frames all rooms.
- Drag a compass handle onto another room to connect it. Drop on empty canvas
  to create a room and its connection as one undoable operation. Connections are
  reciprocal, occupy both compass exits, and retain their directions when cards move.
- Select a room, container, or supporter, choose an object kind, and use Add here.
  Objects, keys, containers, supporters, and food are supported. Nested contents
  appear as indented rows inside the containing room.
- Drag an object row onto a room heading, container, or supporter to relocate it.
  The inspector's Location selector also provides valid destinations.
- Edit names and descriptions in the inspector; use Apply changes or Enter.
  Selecting another entity, saving, leaving the tab, and periodic recovery also
  commit valid pending edits. Invalid edits remain in the inspector with an error.
- Containers have an open/closed starting state. Select a room and choose Set
  player start to change the spawn room.
- Select a connection by clicking its line. Delete selection removes that passage.
  Deleting a room or container also removes its contents and incident connections;
  deleting the spawn room moves the spawn to the first remaining room.
- Undo/Redo cover document changes, including New/Open. A completed drag is one
  operation; cancelled drags do not change the document. Ctrl+Z, Ctrl+Shift+Z,
  Ctrl+Y, Delete, and Escape work while the canvas has keyboard focus. Text fields
  retain their own keyboard handling. History holds up to 100 edits.
- Scroll the inspector if the panel is too short to show all its controls.

## Files and recovery

Games default to `resources/models/games` under the resolved resource directory.
The folder is created automatically. New chooses an unused `world.grimworld.json`,
`world-2.grimworld.json`, etc. Rename the filename in the path field before saving
to give a game a recognizable name. The Saved games dropdown opens direct
`*.grimworld.json` children and refreshes after saves and every two seconds while
closed. Copy existing games into this folder to include them. Open/Save still
accept custom file paths, whose parent directory must already exist. Unicode paths are supported. Save writes into a
unique staging directory beside the destination, closes the complete file, then
atomically replaces the destination on Windows. Failed saves preserve the previous
file and do not mark the document saved. Malformed or unsupported files cannot
replace the current document.

Valid document changes are checkpointed every ten seconds while the tab is active
and when leaving the tab. On Windows the recovery file is
`%LOCALAPPDATA%/GRIM/WorldLab/recovery.grimworld.json`. Recover explicitly opens that
snapshot; it does not overwrite the chosen world file. Save after recovering.
An untouched new session does not replace a previous recovery snapshot. Recovery
is a single per-user snapshot, not a multi-process document library.

## Built-in action inspection

The World and Asset inspectors use the generated TextWorld 1.7 catalog for
read-only rule inspection and offline command composition. Choose a rule and
typed document entities to preview its command, preconditions, and effects.
Live uses the same catalog's command patterns for navigation and inspection,
and the registry supplies the current provider verbs and visible resources.

Regenerate the snapshot with
`scripts/textworld/action_catalog.py --header world_lab/textworld_action_catalog.generated.hpp`
inside the pinned image when updating the bundled knowledge base. See
[TextWorld image setup](../build/textworld-setup.md).

## Path navigation primitive

Select a room in the editor and choose **Navigation (world-wide) → Path navigation**.
The selected room becomes `/`. Remove existing compass passages first; the mode
switch never silently discards them. Other rooms initially receive their stable
IDs as child segments. New rooms are also added beneath the root. Edit **Room
path** and apply to rename or reparent a room beneath an existing address. Display
names and object containment are independent of navigation addresses. Renaming
a parent updates descendant paths while preserving entity IDs. Deleting a room
deletes its navigation subtree and contained objects; Undo restores it.

Path worlds save a separate `navigation` tree:

```json
"navigation": {
  "mode": "path",
  "rooms": [
    {"id": "r1", "parent": "", "segment": ""},
    {"id": "r2", "parent": "r1", "segment": "section"}
  ]
}
```

Every room must occur exactly once; exactly one root has an empty segment.
Nonroot segments contain 1–80 ASCII letters, digits, underscores or hyphens.
Paths are case-sensitive, unique, and limited to 509 bytes (leaving room for
`go ` in the command limit). Missing parents, cycles, and compass passages are
rejected. Compass worlds use passages. Switching back to Compass removes
address metadata in one undoable edit.

The offline composer offers `go <room path>` and `back` for path documents.
Live room commands follow the [Live navigation contract](../../reference/world/live-world.md#navigation-and-inspection).
Room assets remain individual room and object trees without external links.

## Reusable assets

Training Control now includes an **Assets** tab. The library lives under
`resources/models/world_assets/rooms` and `resources/models/world_assets/objects`.
Each version-1 `.grimasset.json` contains a library name, root entity ID, and a
self-contained entity tree. It does not contain passages, player start, goals,
solutions, or references to other games. A room includes all contained objects;
a container or supporter includes all its descendants.

- In World Lab, select a room or object and use **Save as asset** in the inspector
  (scroll down if necessary). Assets opens a separate editable copy; press Save.
- To start from scratch, choose a type in the inspector and click **New asset**.
- Edit the library name at the top. Select an item in the canvas to edit its
  in-game name, description, or container state. Choose an object type and
  **Add inside** to add contents to the selected room/container/supporter.
- **Save** updates the current asset; **Save copy** writes a separate file.
  Changing the library name updates its browser label without moving its file.
- **Saved assets** lists both categories and refreshes while its menu is closed.
  Malformed files are labelled invalid; attempting to open one preserves the editor.
- **Add to world** inserts into the currently open World Lab game and switches
  back to World Lab. Rooms appear in the canvas center. For objects, first select
  a room, container, or supporter in World Lab. Each insertion is one undoable
  operation, remaps every entity ID and parent, and adds numeric suffixes to
  duplicate names. Save the game to persist the inserted copy.
- **Undo/Redo** cover asset edits. **Discard edits** restores the last loaded or
  saved snapshot. Unsaved edits block New, opening another asset, capture from
  World Lab, and deletion until saved or explicitly discarded. Switching tabs
  preserves the draft in memory; asset drafts are not autosaved across app exits.
- **Delete asset** moves a saved asset into `world_assets/.trash`. Restore its
  file to `rooms` or `objects` to recover it. Existing games retain their copies.

The preview canvas supports selection, pan and zoom. Room topology and the
synthetic preview room for standalone objects cannot be edited in this tab.
Asset copies are independent; linked updates and multi-room templates are not
implemented.

The host-only UI test command above also covers asset round trips, invalid
references, repeated insertion, unique names/IDs, failed placement rollback,
atomic undo, saving, library selection, dirty-edit protection and recoverable deletion.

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
See [Application discovery](../../reference/plugins/application-discovery.md) for architecture and coverage.

## Validation

Run the host-only editor and UI regression suite with
`tests/run_ui_input_foundation.ps1 -WorldLab`.
`tests/run_live_world.ps1` covers session logic. For the Docker-backed terminal
provider, use `tests/run_plugin_shutdown.ps1 -TestLiveSandbox`.
