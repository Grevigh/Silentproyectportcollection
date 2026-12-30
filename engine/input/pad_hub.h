#pragma once
#include <cstdint>
#include "core/input.h"

namespace br::pad {

// Merges physical SDL3 gamepad state + Android Liquid Glass touch/3D stick overlay.
void Init();
void SetTouchState(uint32_t buttons, uint32_t analog_mask, int16_t lx, int16_t ly, int16_t rx, int16_t ry);
void SetHardwareTriggers(uint8_t lt, uint8_t rt);
void ClearTouchState();
void SetOverlayActive(bool active);
bool IsOverlayActive();

// Free TPP camera look input (touch right-screen drag deltas + merged right stick / L2 recenter)
void AddTouchLookDelta(float dx, float dy);
void SetSwipeToRightStick(bool enable);
void ConsumeCameraInput(float& out_drag_dx, float& out_drag_dy, float& out_rx, float& out_ry, bool& out_l2);

// Explicit manual virtual mouse toggle (SH3 PC puzzles/menus: Keypad, Shakespeare Books, Tarot, etc.)
void SetVirtualMouse(bool enabled, float norm_x, float norm_y, bool lbtn, bool rbtn);
void GetVirtualMouse(bool& enabled, float& norm_x, float& norm_y, bool& lbtn, bool& rbtn);

// Gamepad navigation events dispatched to Android ConsoleOverlayMenu while overlay is open
void HandleSdlEvent(const void* sdl_event);

}  // namespace br::pad
