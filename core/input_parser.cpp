#include "pch.hpp"
#include "input_parser.hpp"
#include "ui/ui_root.hpp"        // ✅ NEW: For checking UI visibility
#include "popup_ui/popup_ui.hpp" // ✅ NEW: For checking popup visibility
#include "platform_input.hpp"    // ✅ NEW: Cross-platform input abstraction
#include "platform_clipboard.hpp" // ✅ NEW: Cross-platform clipboard abstraction
#include "grim_platform.h"

// ====================================================
// Check if mouse input should be processed by UI
// ====================================================
bool InputState::shouldProcessMouseInput()
{
    // ✅ ALWAYS RETURN TRUE - Input should always be captured
    // UI widgets will check their own bounds to decide if they respond
    return true;
}

// ====================================================
// InputState implementation
// ====================================================
InputState InputState::capture()
{
    InputState state{};
    state.mouseInputEnabled = true;

    static std::array<bool, 256> prevKeyDown{};

    int x = 0, y = 0;
    PlatformInput::getCursorPos(x, y);
    state.mousePos.x = static_cast<float>(x);
    state.mousePos.y = static_cast<float>(y);

    for (int i = 0; i < 3; ++i)
    {
        state.mouseDown[i] = PlatformInput::isMouseButtonDown(i);
    }

    state.ctrl = PlatformInput::isKeyDown(static_cast<int>(PlatformInput::Key::Control))
                 || PlatformInput::isCommandDown();
    state.shift = PlatformInput::isKeyDown(static_cast<int>(PlatformInput::Key::Shift));
    state.alt = PlatformInput::isKeyDown(static_cast<int>(PlatformInput::Key::Alt));

    for (int i = 0; i < 256; ++i)
    {
        bool down = PlatformInput::isKeyDown(i);
        state.keysDown[i] = down;

        if (down && !prevKeyDown[i])
        {
            state.keyPressed[i] = true;
        }
        else if (!down && prevKeyDown[i])
        {
            state.keyReleased[i] = true;
        }

        prevKeyDown[i] = down;
    }

    return state;
}

void InputState::captureFromHWND(HWND hwnd)
{
    // Static variables to persist across frames
    static bool prevMouseDown[3] = {false, false, false};
    static std::array<bool, 256> prevKeyDown{};
    static Vec2 prevMousePos{0.0f, 0.0f};
    
    mouseInputEnabled = true;
    mouseWheelDelta = mouseWheelDeltaX = 0.0f;
    
    // Reset per-frame data
    textInput.clear();
    pastedText.clear();
    copyRequested = false;
    pasteRequested = false;
    cutRequested = false;
    
    for (int i = 0; i < 3; ++i)
    {
        mousePressed[i] = false;
        mouseReleased[i] = false;
    }
    keyPressed.fill(false);
    keyReleased.fill(false);
    
    int relX = 0;
    int relY = 0;
    if (hwnd)
    {
        PlatformInput::getCursorPosRelative(reinterpret_cast<void*>(hwnd), relX, relY);
    }
    else
    {
        PlatformInput::getCursorPos(relX, relY);
    }

    mousePos.x = static_cast<float>(relX);
    mousePos.y = static_cast<float>(relY);
    mouseDelta.x = mousePos.x - prevMousePos.x;
    mouseDelta.y = mousePos.y - prevMousePos.y;
    prevMousePos = mousePos;

    // PlatformInput is intentionally global-capable. On Windows it uses
    // GetAsyncKeyState rather than GetKeyboardState, whose snapshot follows
    // only the focused thread's message queue. This keeps wake keys and saved
    // bindings alive while another application owns focus.
    for (int i = 0; i < 3; ++i)
    {
        bool down = PlatformInput::isMouseButtonDown(i);
        if (down && !prevMouseDown[i]) mousePressed[i] = true;
        if (!down && prevMouseDown[i]) mouseReleased[i] = true;
        mouseDown[i] = down;
        prevMouseDown[i] = down;
    }

    for (int i = 0; i < 256; ++i)
    {
        bool down = PlatformInput::isKeyDown(i);

        if (down && !prevKeyDown[i]) keyPressed[i] = true;
        if (!down && prevKeyDown[i]) keyReleased[i] = true;

        keysDown[i] = down;
        prevKeyDown[i] = down;
    }

    ctrl = PlatformInput::isKeyDown(static_cast<int>(PlatformInput::Key::Control))
           || PlatformInput::isCommandDown();
    shift = PlatformInput::isKeyDown(static_cast<int>(PlatformInput::Key::Shift));
    alt = PlatformInput::isKeyDown(static_cast<int>(PlatformInput::Key::Alt));


    // Detect clipboard shortcuts (Ctrl+C / Cmd+C, Ctrl+V / Cmd+V, Ctrl+X / Cmd+X)
    if (ctrl && !shift && !alt) {
        // Ctrl+C - Copy
        if (keyPressed['C']) {
            copyRequested = true;
        }
        // Ctrl+V - Paste
        else if (keyPressed['V']) {
            pasteRequested = true;
            pastedText = PlatformClipboard::getText();
        }
        // Ctrl+X - Cut
        else if (keyPressed['X']) {
            cutRequested = true;
        }
    }
}

void InputState::resetFrameState()
{
    mouseWheelDelta = mouseWheelDeltaX = 0.0f;
    interactionCancelled = false;
    textInput.clear();
    pastedText.clear();
    copyRequested = false;
    pasteRequested = false;
    cutRequested = false;
    
    for (int i = 0; i < 3; ++i)
    {
        mousePressed[i] = false;
        mouseReleased[i] = false;
    }
    
    keyPressed.fill(false);
    keyReleased.fill(false);
}
