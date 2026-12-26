# Overlay and popup development history

These records preserve former UI designs, proposals, and performance claims. Use the [current UI explanation and reference](../../../topics/ui.md) for supported behavior.

## Historical fix notes

Copying a vector of `shared_ptr<UIButton>` copies pointers, not button objects.
It does not by itself lose widget state. Callback-driven collection replacement
is a separate lifetime/iteration problem.

The October 2025 panel-close/input-filter log and old 10%-100% click-success
tables were historical claims, not verified current benchmarks. Archived
[Settings replacement snippets](../../legacy/settings_menu_update_FIXED.cpp)
must not be pasted over the current tabbed Settings implementation.

## Historical performance notes

The old GDI `StretchBlt` fix described a sprite-scaling pipeline and unverified
2-to-60-FPS/GPU-acceleration claims. It is not proof of the current 3D readback
or presentation cost and must not be reapplied as the active renderer design.
A 16 ms sleep specifies the pause between iterations. It does not measure the
frame rate.

Measure current render, readback/mailbox, presentation, and visibility costs
separately before claiming performance. This consolidation ran no host,
voice, renderer, or model runtime.

## Future design work

The old polish proposal listed tooltips, keyboard navigation, smooth transitions,
accessibility contrast targets, and advanced theming. Those are design topics,
not verified universal features or fixed 150-ms/60-FPS contracts. Reconsider
them here against actual widget behavior before adopting a requirement.

Earlier estimates for half-resolution blur and dirty-cache updates came from a
proposal. Measuring the current desktop capture and Gaussian blur requires a
named configuration and an authorized native UI test. Use measured results for
performance or visual quality claims. No runtime test or build was performed for this consolidation.
