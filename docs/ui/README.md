# UI Documentation

These guides explain how GRIM draws its UI, handles input, and manages panels.
Add implementation details to the guide for the feature they describe.

| Guide | Scope |
|---|---|
| [Rendering and theme](RENDERING.md) | Overlay renderer modules, glass/backdrop, theme, and styling |
| [Widgets, input, and layout](WIDGETS_INPUT_LAYOUT.md) | Click/capture semantics, containers, Settings refresh, and canvas geometry |
| [Panel operations](PANEL_OPERATIONS.md) | Stable keys, UI-thread operations, plugin requests, completion, and dynamic surfaces |
| [Console](CONSOLE.md) | Prompt entry, Settings access, shortcuts, and panel visibility |
| [Settings](SETTINGS.md) | Tab ownership, saving and canceling changes, and provider reloads |
| [Popup animation](POPUP_ANIMATION.md) | How the 3D popup animates, chooses presets, and passes frames to the window |
| [Popup 3D design](POPUP_3D.md) | Separate native popup renderer/asset design and implementation plan |
| [Observatory](OBSERVATORY.md) | Inspection, capture files, view controls, and shared UI components |
| [Training panel](TRAINING_PANEL.md) | Tokenizer and config compiler integration, plus the limits of the legacy control API |
| [OSINT panel](OSINT_PANEL.md) | OSINT-specific result presentation |

## Related feature contracts

- [Desktop input](../input/README.md) covers registered input tools, cursor
  appearance, and native capture. This UI index covers widget routing.
- [Model/training](../model/README.md) owns math and runtime state behind the
  inspection and training-panel features.
- [OSINT](../osint/README.md) owns scan/tool/storage behavior behind its panel.
- [Voice and voice settings](../VOICE_TUNING_GUIDE.md) describes playback and
  recognition providers and their Settings controls.
- [World Lab](../WORLD_LAB.md), [World Lab reference](../WORLD_LAB_REFERENCE.md),
  and [Live World](../LIVE_WORLD.md) cover the UI alongside environment
  dispatch, Goal evaluation, and host resources.
- [Plugin API](../PLUGIN_API.md) owns ABI/service contracts.
- [Physical perception](../PHYSICAL_PERCEPTION_SUBSYSTEM.md) owns cameras,
  gesture control, and device state.
- [Legacy documents](../legacy/) retain retired architectures and snippets.

## Organization rules

The rendering and widget guides replace the old glassmorphism, polish,
container, button-fix, and canvas documents. Popup animation replaces the
overlapping sprite-era style/performance notes. Observatory prerequisites are
included with the Observatory contract; voice Settings integration belongs in
the voice guide.

Record proposed designs in a clearly marked section of the relevant guide.
Check each plan for its implementation status before relying on proposed
colors or timings. Old performance tables describe the conditions under which
they were written.

The original reorganization covered documentation only. It involved no changes
to the UI implementation, builds, or application runs.
