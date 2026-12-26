# UI Documentation

These guides explain how GRIM draws its UI, handles input, and manages panels.
Add implementation details to the guide for the feature they describe.

## Explanation

| Document | Scope |
|---|---|
| [Rendering and theme](../explanation/ui/rendering.md) | Overlay renderer modules, glass/backdrop, theme, and styling |
| [Widgets, input, and layout](../explanation/ui/widgets-input-layout.md) | Click/capture semantics, containers, Settings refresh, and canvas geometry |
| [Popup animation](../explanation/ui/popup-animation.md) | How the 3D popup animates, chooses presets, and passes frames to the window |

## Reference

| Document | Scope |
|---|---|
| [Panel operations](../reference/ui/panel-operations.md) | Stable keys, UI-thread operations, plugin requests, completion, and dynamic surfaces |
| [Console](../reference/ui/console.md) | Prompt entry, Settings access, shortcuts, and panel visibility |
| [Settings](../reference/ui/settings.md) | Tab ownership, saving and canceling changes, and provider reloads |
| [Observatory](../reference/ui/observatory.md) | Inspection, capture files, view controls, and shared UI components |
| [Training panel](../reference/ui/training-panel.md) | Tokenizer and config compiler integration, plus the limits of the legacy control API |
| [OSINT panel](../reference/ui/osint-panel.md) | OSINT-specific result presentation |

## How-to guides

- [Troubleshoot overlay input and rendering](../how-to/ui/troubleshoot-overlay.md)
- [Extend overlay widgets and canvases](../how-to/ui/extend-overlay-widgets.md)
- [Inspect a model in Observatory](../how-to/ui/inspect-model.md)

## Design history

- [Popup 3D design](../development/plans/ui/popup-3d.md)

## Related feature contracts

- [Desktop input](input.md) covers registered input tools, cursor
  appearance, and native capture. This UI index covers widget routing.
- [Model/training](model.md) owns math and runtime state behind the
  inspection and training-panel features.
- [OSINT](osint.md) owns scan/tool/storage behavior behind its panel.
- [Voice and voice settings](../how-to/voice/voice-tuning-guide.md) describes playback and
  recognition providers and their Settings controls.
- [World Lab](../how-to/world/world-lab.md), [World Lab reference](../reference/world/world-lab-reference.md),
  and [Live World](../reference/world/live-world.md) cover the UI alongside environment
  dispatch, Goal evaluation, and host resources.
- [Plugin API](../reference/plugins/plugin-api.md) owns ABI/service contracts.
- [Physical perception](../../plugins/perception_plugin/README.md) owns cameras,
  gesture control, and device state.
- [Legacy documents](../development/legacy/) retain retired architectures and snippets.
