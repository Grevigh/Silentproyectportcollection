// Game-specific hooks & configuration for Chaos Legion (PC Windows PE32, Bonus Game)
// Reuses our unified x86 -> ARM64 + Win32/D3D8/DSound8/DInput8 -> Vulkan 1.1+ runtime.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "app/app.h"
#include "core/config.h"
#include "core/log.h"
#include "core/perf_hint.h"
#include "core/input.h"
#include "input/pad_hub.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "x86_recomp_shared.h"

X86_EXTERN_FUNC(__imp__sub_0055C3F0);
X86_EXTERN_FUNC(__imp__sub_0056F300);  // libvorbis floor1_inverse2 (guard FLOOR1_fromdB_LOOKUP[256] OOB)
X86_EXTERN_FUNC(__imp__sub_0042DD60);
X86_EXTERN_FUNC(__imp__sub_004DE3C0);  // Per-entity projected shadow RT pass
X86_EXTERN_FUNC(__imp__sub_00488780);  // PS2 GS framebuffer-feedback post-effect dispatcher
X86_EXTERN_FUNC(__imp__sub_004E2E30);  // Official PC RenderTarget / Multi-RT capability probe ([0x005D635C])
X86_EXTERN_FUNC(__imp__sub_00542EC0);  // D3D8 projection matrix builder (w, h, zNear, zFar)
X86_EXTERN_FUNC(__imp__sub_005471A0);  // D3D8 per-mesh 8-corner AABB frustum culler (reads 0x01B4E528)
X86_EXTERN_FUNC(__imp__sub_004EC9D0);  // PS2-port entity/stage 6-plane frustum culler (reads 0x00AD2A38)
X86_EXTERN_FUNC(__imp__sub_004316B0);  // Master DualShock2 pad packet builder (buttons + 360-deg analog sticks)
X86_EXTERN_FUNC(__imp__sub_004E43F0);  // Gameplay camera controller tick (native wall collision + RS orbit)

// D3DX8's bundled libjpeg/libpng image format probers use MSVC _setjmp3/longjmp (0x0057E6E8/0x0057E66C)
// whenever probing non-JPEG/non-PNG files (all 2,445 Chaos Legion textures are TGA). Returning E_FAIL
// immediately skips JPEG/PNG probing and lets D3DX8 fall straight through to its TGA/BMP/DDS decoder.
X86_FUNC(sub_005156DA) {
    ctx.eax = 0x80004005u;  // E_FAIL
    ctx.esp += 12u;         // ret 0x08
}
X86_FUNC(sub_005160C6) {
    ctx.eax = 0x80004005u;  // E_FAIL
    ctx.esp += 12u;         // ret 0x08
}
X86_FUNC(sub_00523692) {
    ctx.eax = 0x80004005u;  // E_FAIL
    ctx.esp += 4u;          // ret
}

// Guard SoundStream_Buffer::Open (0x0055C3F0) against divide-by-zero when Hetima System opens
// MPEG-1 movie files (e.g. MOVIE\CAPROGO.MPG) whose audio WAVEFORMATEX has wBitsPerSample == 0
// or uninitialized DirectShow format fields. Fails stream open cleanly instead of trapping at 0x0055C4E1.
X86_FUNC(sub_0055C3F0) {
    uint32_t src_obj = X86_MEM32(ctx.esp + 4u);
    if (src_obj && mem::IsCommitted(src_obj + 0x120u)) {
        uint32_t wfx_va = X86_MEM32(src_obj + 0x11Cu);
        if (!wfx_va || !mem::IsCommitted(wfx_va + 0x10u)) {
            LOGW("chaos: SoundStream_Buffer::Open skipped (null WAVEFORMATEX)");
            ctx.eax &= 0xFFFFFF00u;  // al = 0
            ctx.esp += 8u;           // ret 0x04
            return;
        }
        uint16_t tag = X86_MEM16(wfx_va + 0u);
        uint16_t ch = X86_MEM16(wfx_va + 2u);
        uint32_t hz = X86_MEM32(wfx_va + 4u);
        uint16_t bits = X86_MEM16(wfx_va + 0x0Eu);
        uint32_t bps = (uint32_t(ch) * uint32_t(bits)) >> 3u;
        if (bps == 0u) {
            LOGW("chaos: SoundStream_Buffer::Open skipped invalid format (tag=0x%X ch=%u hz=%u bits=%u)",
                 tag, ch, hz, bits);
            ctx.eax &= 0xFFFFFF00u;  // al = 0
            ctx.esp += 8u;           // ret 0x04
            return;
        }
    }
    __imp__sub_0055C3F0(ctx, base);
}

// Guard Chaos Legion's bundled libvorbis floor1_inverse2 (0x0056F300) against out-of-bounds
// FLOOR1_fromdB_LOOKUP[256] (0x0062E2F0) reads when an Ogg Vorbis BGM packet races/corrupts
// during stage loads (which otherwise faults at 0x0056F3D6: fld [ecx*4+0x62E2F0]).
X86_FUNC(sub_0056F300) {
    const uint32_t look = X86_MEM32(ctx.esp + 8u);
    const uint32_t fit_va = X86_MEM32(ctx.esp + 12u);
    if (fit_va) {
        bool valid = look && mem::IsCommitted(look + 0x514u);
        uint32_t vi = 0, posts = 0, mult = 0;
        if (valid) {
            vi = X86_MEM32(look + 0x510u);
            posts = X86_MEM32(look + 0x504u);
            valid = vi && mem::IsCommitted(vi + 0x344u) && posts >= 1u && posts <= 65u &&
                    mem::IsCommitted(fit_va + posts * 4u);
        }
        if (valid) {
            mult = X86_MEM32(vi + 0x340u);
            valid = (mult >= 1u && mult <= 4u);
        }
        if (!valid) {
            LOG_FIRST(8, "chaos: vorbis floor1_inverse2 silenced corrupted packet (look=%08X vi=%08X posts=%u mult=%u)",
                      look, vi, posts, mult);
            X86_MEM32(ctx.esp + 12u) = 0u;  // triggers built-in zero-fill path at 0x0056F3F4
        } else {
            const int32_t max_val = int32_t(255u / mult);
            int32_t v0 = static_cast<int32_t>(X86_MEM32(fit_va));
            if (v0 < 0 || v0 > max_val) {
                LOG_FIRST(8, "chaos: vorbis floor1_inverse2 clamped out-of-range fit[0]=%d (mult=%u)", v0, mult);
                X86_MEM32(fit_va) = static_cast<uint32_t>(std::clamp(v0, 0, max_val));
            }
            for (uint32_t i = 1u; i < posts; ++i) {
                const uint32_t idx = X86_MEM32(look + 0x104u + i * 4u);
                if (idx >= 65u || !mem::IsCommitted(fit_va + idx * 4u)) {
                    LOG_FIRST(8, "chaos: vorbis floor1_inverse2 silenced bad forward_index[%u]=%u", i, idx);
                    X86_MEM32(ctx.esp + 12u) = 0u;
                    break;
                }
                int32_t vi_val = static_cast<int32_t>(X86_MEM32(fit_va + idx * 4u));
                if ((vi_val & 0x7FFF) == vi_val && vi_val > max_val) {
                    X86_MEM32(fit_va + idx * 4u) = static_cast<uint32_t>(max_val);
                }
            }
        }
    }
    __imp__sub_0056F300(ctx, base);
}

// Disable Hetima System (DirectShow MPEG-1 movie playback library, 0x0056FC70) on Android.
// Chaos Legion's movie manager (0x004039B0) cleanly records g_MovieSystemEnabled = 0 at 0x006324D8
// when Hetima_Init returns false, causing all movie state machines (0x00403A70/3AC0/3D20/41C0)
// to skip unsupported DirectShow .mpg/.m1v videos cleanly (instead of hanging on black screen with
// drw=0 during MOVIE\CAPROGO.MPG) and proceed straight to the D3D8 Title Screen and 3D gameplay.
X86_FUNC(sub_0056FC70) {
    LOGI("chaos: Hetima_Init disabled (DirectShow unavailable on Android; skipping FMVs cleanly)");
    ctx.eax = 0u;
    ctx.esp += 4u;  // cdecl ret
}

// Title Screen render hook (0x0042DD60):
// On Windows PC, Chaos Legion plays TITLE.m1v via DirectShow behind the title menu and gates BOTH
// drawing "PRESS START BUTTON" (0x0042DEA9) AND transitioning from Title State 2 -> interactive
// State 3 (0x00419675) on g_MoviePlayingFlag (0x006324F1 == 1). With Hetima disabled on Android:
//  1) Draw the preloaded full-screen TIM\TITLE\TitleBG.tga sprite (0x006776E0) as the crisp backdrop.
//  2) Keep 0x006324F1 = 1 while on the title screen so "PRESS START BUTTON" renders and State 2
//     immediately advances to interactive State 3 (all movie-engine functions still no-op because
//     they check g_MovieSystemEnabled at 0x006324D8 == 0 first).
X86_FUNC(sub_0042DD60) {
    if (X86_MEM8(0x006324D8u) == 0u) {
        X86_MEM8(0x006324F1u) = 1u;
        if (X86_MEM32(0x006776E0u) != 0u) {
            // All title sprites are written with the same front Z (0xFF9B). Push the backdrop to the far
            // plane so PStButton / TitShadow / TitLights / text are not rejected by D3DCMP_LESS at equal Z.
            const float kFarZ = 0.9999f;
            uint32_t zbits; std::memcpy(&zbits, &kFarZ, 4);
            X86_MEM32(0x006776E0u + 0x0Cu) = zbits;
            X86_MEM32(0x006776E0u + 0x30u) = zbits;
            X86_PUSH32(0x006776E0u);  // sprite ptr: TIM\TITLE\TitleBG.tga
            X86_PUSH32(0u);           // dummy return address popped by sub_0042D840
            sub_0042D840(ctx, base);
            ctx.esp += 4u;            // clean cdecl argument
        }
    }
    __imp__sub_0042DD60(ctx, base);
}

// Official PC Direct-to-Backbuffer Fast Path (sub_004E2E30 -> [0x005D635C]):
// When Realtime Shadows is Off (default on mobile, shadow_quality >= 2), report 0 here so Chaos Legion
// uses Capcom's built-in PC single-pass backbuffer renderer ([0x005D6348] = 0):
//  - Eliminates all 5 offscreen render targets (RT#1..RT#5) + projected shadow RT (0x00A5D3D8)
//  - Eliminates CopyRects/LockRect CPU readbacks (sub_0048C250) and per-effect RT switches
//  - Drops Vulkan render passes from 47-72 -> 1-2 per frame on Mali/Adreno TBDR (locked 60 FPS in combat)
//  - Renders directly at full native backbuffer resolution instead of blurry 512x512 RT#2
//  - Preserves all models, Legions, VFX, HUD, and graceful alpha fallback (0x004E84E0).
X86_FUNC(sub_004E2E30) {
    if (br::config::Current().shadow_quality >= 2u) {
        static bool s_logged_fast = false;
        if (!s_logged_fast) {
            s_logged_fast = true;
            LOGI("chaos: Direct-to-Backbuffer fast path active (multi-RT/shadows off, single-pass Vulkan)");
        }
        ctx.eax = 0u;
        ctx.esp += 4u;  // cdecl ret
        return;
    }
    __imp__sub_004E2E30(ctx, base);
}

// Optional Performance Hook: Per-entity projected shadow render-target pass (sub_004DE3C0).
// Safety net if Realtime Shadows is toggled live mid-session after multi-RT boot.
X86_FUNC(sub_004DE3C0) {
    if (br::config::Current().shadow_quality >= 2u) {
        ctx.esp += 4u;  // cdecl ret (004DEA10)
        return;
    }
    __imp__sub_004DE3C0(ctx, base);
}

// Guard PS2 GS framebuffer-feedback post-effects (Ultimate radial blur / screen glow) in
// Direct-to-Backbuffer mode ([0x005D6348] == 0): without offscreen RT#1, modes 1..7 bind a
// NULL texture and draw full-screen additive solid-white quads that bleach the stage white.
X86_FUNC(sub_00488780) {
    if (mem::IsCommitted(0x005D6348u) && X86_MEM32(0x005D6348u) == 0u) {
        if (mem::IsCommitted(0x0069D271u)) {
            X86_MEM8(0x0069D270u) = 0u;
            X86_MEM8(0x0069D271u) = 0u;
        }
        if (mem::IsCommitted(0x0069D891u)) X86_MEM8(0x0069D891u) = 0u;
        if (mem::IsCommitted(0x00AD638Cu)) X86_MEM16(0x00AD638Cu) = 0u;
    }
    __imp__sub_00488780(ctx, base);
}

// Keep full PC draw distance (zFar = 1024.0f) in Direct-to-Backbuffer mode ([0x005D635C] == 0):
// sub_004E7360 normally passes zFar=1024.0f when [0x005D635C]==1, but shrinks zFar to
// int([0x00AD9D34] + 32.0f) on its 2003 low-spec fallback path, clipping mid-ground archways
// and buildings into white sky whenever the camera backs up.
X86_FUNC(sub_00542EC0) {
    if (mem::IsCommitted(0x005D635Cu) && X86_MEM32(0x005D635Cu) == 0u) {
        const uint32_t zn_bits = X86_MEM32(ctx.esp + 0x0Cu);
        const uint32_t zf_bits = X86_MEM32(ctx.esp + 0x10u);
        float zn = 0.0f, zf = 0.0f;
        std::memcpy(&zn, &zn_bits, 4);
        std::memcpy(&zf, &zf_bits, 4);
        if (std::fabs(zn - 2.0f) < 0.01f && std::isfinite(zf) && zf > 0.0f && zf < 1024.0f) {
            constexpr float kNormalPcFar = 1024.0f;
            uint32_t out_bits = 0;
            std::memcpy(&out_bits, &kNormalPcFar, 4);
            X86_MEM32(ctx.esp + 0x10u) = out_bits;
        }
    }
    __imp__sub_00542EC0(ctx, base);
}

namespace {
inline float ChaosCullXScale() {
    const uint32_t am = br::config::Current().aspect_mode;
    if (am == 2u) return 0.50f;  // Fill / 20:9-24:9 ultrawide (matches Hor+ Flatten() + margin)
    if (am == 1u) return 0.68f;  // 16:9 widescreen + margin
    return 1.0f;                 // Original 4:3
}
}  // namespace

// Widescreen-aware CPU frustum culling (D3D8 8-corner AABB culler, reads View*Proj at 0x01B4E528):
// Temporarily scales column 0 (clip.x) of 0x01B4E528 so stage tiles & buildings at the left/right
// edges of 16:9 and 20:9 ultrawide displays are not culled by the game's original 4:3 frustum.
X86_FUNC(sub_005471A0) {
    const float sx = ChaosCullXScale();
    if (sx < 0.99f && mem::IsCommitted(0x01B4E564u)) {
        uint32_t saved[4];
        for (int i = 0; i < 4; ++i) {
            const uint32_t va = 0x01B4E528u + uint32_t(i) * 0x10u;
            saved[i] = X86_MEM32(va);
            float v = 0.0f;
            std::memcpy(&v, &saved[i], 4);
            v *= sx;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            X86_MEM32(va) = bits;
        }
        __imp__sub_005471A0(ctx, base);
        for (int i = 0; i < 4; ++i) {
            X86_MEM32(0x01B4E528u + uint32_t(i) * 0x10u) = saved[i];
        }
        return;
    }
    __imp__sub_005471A0(ctx, base);
}

// Widescreen-aware CPU frustum culling (PS2-port 6-plane culler, reads diagonal clip proj 0x00AD2A38):
// Temporarily scales [0x00AD2A38] (M[0][0], horizontal clip scale) to match 16:9 / 20:9 Hor+ width.
X86_FUNC(sub_004EC9D0) {
    const float sx = ChaosCullXScale();
    if (sx < 0.99f && mem::IsCommitted(0x00AD2A38u)) {
        const uint32_t saved = X86_MEM32(0x00AD2A38u);
        float v = 0.0f;
        std::memcpy(&v, &saved, 4);
        v *= sx;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        X86_MEM32(0x00AD2A38u) = bits;
        __imp__sub_004EC9D0(ctx, base);
        X86_MEM32(0x00AD2A38u) = saved;
        return;
    }
    __imp__sub_004EC9D0(ctx, base);
}

// True 360-degree Analog Left Stick + Native Right Stick Camera + Wall-Safe Touch Orbit for Chaos Legion:
//  1) sub_004316B0 fills Chaos Legion's 32-byte PS2 DualShock2 controller packet ([buf+0x04..0x07]):
//     - [buf+0x06]/[buf+0x07] = Left Stick X/Y (0x00..0xFF, center 0x80), read by sub_00432590 via atan2()
//       for continuous 360-degree analog movement (replacing the harsh 8-way digital keyboard arrows!).
//     - [buf+0x04]/[buf+0x05] = Right Stick X/Y (0x00..0xFF, center 0x80), read natively by sub_004E43F0.
//  2) sub_004E43F0 is Chaos Legion's native follow/free camera controller with built-in stage wall-collision
//     raycasting (sub_00503FB0) and camera-aligned movement. Injecting touch-swipe deltas directly into the
//     camera's native yaw ([cam+0x74]/[cam+0x64]) and pitch ([cam+0x70]) BEFORE sub_004E43F0 runs gives:
//     - 100% camera-aligned 360-degree Sieg movement (never fights the camera)
//     - 100% native wall collision (never slams/clips through walls)
//     - Clean Auto-Follow toggle (on = gentle native follow; off = holds user-aimed yaw).
namespace {
constexpr float kChaosPi = 3.14159265358979323846f;

struct ChaosNativeCamera {
    float smooth_dx = 0.0f;
    float smooth_dy = 0.0f;
    float locked_yaw = 0.0f;
    bool has_locked_yaw = false;
    bool prev_reset = false;
    std::chrono::steady_clock::time_point prev_tp{};
    bool has_tp = false;
} g_chaos_cam;

inline float ChaosReadF32(uint32_t va) {
    uint32_t bits = kernel::R32(va);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline void ChaosWriteF32(uint32_t va, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    kernel::W32(va, bits);
}
inline float ChaosWrapAngle(float a) {
    while (a > kChaosPi) a -= 2.0f * kChaosPi;
    while (a < -kChaosPi) a += 2.0f * kChaosPi;
    return a;
}

// Map [-32768..32767] touch/gamepad stick into PS2 DualShock2 [0..255] (0x80 center), smoothly clearing
// Chaos Legion's internal axis deadzone (min_out = 76 for LS 0x38..0xC8, 68 for RS 0x40..0xC0) with
// zero angular distortion across all 360 degrees.
inline void MapChaosStick(int16_t raw_x, int16_t raw_y, float min_out, uint8_t& out_x, uint8_t& out_y) {
    const float nx = std::clamp(float(raw_x) / 32767.0f, -1.0f, 1.0f);
    const float ny = std::clamp(float(-raw_y) / 32767.0f, -1.0f, 1.0f);  // PS2: 0x00=UP, 0xFF=DOWN
    const float mag = std::hypot(nx, ny);
    constexpr float kDeadzone = 0.12f;
    if (mag <= kDeadzone) {
        out_x = 0x80u;
        out_y = 0x80u;
        return;
    }
    const float ux = nx / mag;
    const float uy = ny / mag;
    const float t = std::clamp((mag - kDeadzone) / (1.0f - kDeadzone), 0.0f, 1.0f);
    const float max_axis = std::max(std::fabs(ux), std::fabs(uy));
    const float eff = min_out + t * (127.0f - min_out);
    const float r = std::min(127.0f, eff / std::max(max_axis, 0.001f));
    out_x = static_cast<uint8_t>(std::clamp(int(std::lround(128.0f + ux * r)), 0, 255));
    out_y = static_cast<uint8_t>(std::clamp(int(std::lround(128.0f + uy * r)), 0, 255));
}
}  // namespace

X86_FUNC(sub_004316B0) {
    const uint16_t port = X86_MEM16(ctx.esp + 4u);
    const uint32_t buf_va = X86_MEM32(ctx.esp + 12u);
    __imp__sub_004316B0(ctx, base);
    if (port == 0u && buf_va && mem::IsCommitted(buf_va + 8u)) {
        const input::Pad pad = input::Poll(0);
        uint8_t lx = 0x80u, ly = 0x80u;
        uint8_t rx = 0x80u, ry = 0x80u;
        MapChaosStick(pad.lx, pad.ly, 76.0f, lx, ly);
        MapChaosStick(pad.rx, pad.ry, 68.0f, rx, ry);
        X86_MEM8(buf_va + 0x04u) = rx;
        X86_MEM8(buf_va + 0x05u) = ry;
        X86_MEM8(buf_va + 0x06u) = lx;
        X86_MEM8(buf_va + 0x07u) = ly;
    }
}

X86_FUNC(sub_004E43F0) {
    const bool gameplay = mem::IsCommitted(0x00ACAD58u) && (kernel::R32(0x00ACAD58u) == 0u);
    const uint32_t cam = (gameplay && mem::IsCommitted(0x005D63A8u)) ? kernel::R32(0x005D63A8u) : 0u;
    if (!gameplay || !cam || !mem::IsCommitted(cam + 0x140u)) {
        g_chaos_cam.smooth_dx = 0.0f;
        g_chaos_cam.smooth_dy = 0.0f;
        g_chaos_cam.has_locked_yaw = false;
        __imp__sub_004E43F0(ctx, base);
        return;
    }

    // Keep right-screen touch swipe delivering smooth raw deltas to ConsumeCameraInput
    br::pad::SetSwipeToRightStick(false);
    // Keep Chaos Legion's built-in 360-degree permanent free-orbit camera mode enabled
    if (mem::IsCommitted(0x00AD042Cu)) X86_MEM8(0x00AD042Cu) = 1u;

    auto now = std::chrono::steady_clock::now();
    float dt = 1.0f / 60.0f;
    if (g_chaos_cam.has_tp) {
        dt = std::clamp(std::chrono::duration<float>(now - g_chaos_cam.prev_tp).count(), 0.001f, 0.05f);
    }
    g_chaos_cam.prev_tp = now;
    g_chaos_cam.has_tp = true;

    float drag_dx = 0.0f, drag_dy = 0.0f, rx = 0.0f, ry = 0.0f;
    bool l2_held = false;
    br::pad::ConsumeCameraInput(drag_dx, drag_dy, rx, ry, l2_held);

    // Light touch smoothing removes finger micro-jitter while staying 100% responsive
    g_chaos_cam.smooth_dx = g_chaos_cam.smooth_dx * 0.25f + drag_dx * 0.75f;
    g_chaos_cam.smooth_dy = g_chaos_cam.smooth_dy * 0.25f + drag_dy * 0.75f;
    if (std::fabs(drag_dx) < 0.05f && std::fabs(g_chaos_cam.smooth_dx) < 0.15f) g_chaos_cam.smooth_dx = 0.0f;
    if (std::fabs(drag_dy) < 0.05f && std::fabs(g_chaos_cam.smooth_dy) < 0.15f) g_chaos_cam.smooth_dy = 0.0f;

    const input::Pad pad = input::Poll(0);
    const bool reset_btn = ((pad.buttons & 0x80) != 0);
    const bool locked_on = (X86_MEM8(cam + 0xEEu) != 0u);
    const bool auto_follow = br::config::Current().camera_follow;

    constexpr float kTouchYawSens   = 0.0042f;
    constexpr float kTouchPitchSens = 0.0026f;

    float cur_yaw = ChaosReadF32(cam + 0x74u);
    float tgt_yaw = ChaosReadF32(cam + 0x64u);
    float cur_pitch = ChaosReadF32(cam + 0x70u);

    if (std::isfinite(cur_yaw) && std::isfinite(tgt_yaw) && std::isfinite(cur_pitch)) {
        if (!auto_follow && !locked_on && !reset_btn && g_chaos_cam.has_locked_yaw) {
            // Auto Follow OFF: hold the user's chosen yaw instead of letting native follow-cam swing back
            cur_yaw = g_chaos_cam.locked_yaw;
            tgt_yaw = g_chaos_cam.locked_yaw;
        }

        if (std::fabs(g_chaos_cam.smooth_dx) > 0.01f) {
            const float dyaw = g_chaos_cam.smooth_dx * kTouchYawSens;
            cur_yaw = ChaosWrapAngle(cur_yaw + dyaw);
            tgt_yaw = ChaosWrapAngle(tgt_yaw + dyaw);
            ChaosWriteF32(cam + 0xC0u, 0.0f);  // cancel residual RS inertia during direct touch drag
        }
        if (std::fabs(g_chaos_cam.smooth_dy) > 0.01f) {
            cur_pitch = std::clamp(cur_pitch - g_chaos_cam.smooth_dy * kTouchPitchSens, -0.45f, 0.55f);
            ChaosWriteF32(cam + 0x70u, cur_pitch);
        }

        ChaosWriteF32(cam + 0x74u, cur_yaw);
        ChaosWriteF32(cam + 0x64u, tgt_yaw);
    }

    __imp__sub_004E43F0(ctx, base);

    // Track post-tick yaw (incorporating native RS rotation, lock-on, and R3 recenter) for Auto Follow OFF
    if (mem::IsCommitted(cam + 0x78u)) {
        float post_yaw = ChaosReadF32(cam + 0x74u);
        if (std::isfinite(post_yaw)) {
            if (!auto_follow && !locked_on && !reset_btn && g_chaos_cam.has_locked_yaw) {
                // Only accept manual yaw changes (touch swipe or native Right Stick velocity [cam+0xC0])
                float rs_vel = ChaosReadF32(cam + 0xC0u);
                if (!std::isfinite(rs_vel)) rs_vel = 0.0f;
                g_chaos_cam.locked_yaw = ChaosWrapAngle(
                    g_chaos_cam.locked_yaw + g_chaos_cam.smooth_dx * kTouchYawSens + rs_vel);
            } else {
                g_chaos_cam.locked_yaw = post_yaw;
            }
            g_chaos_cam.has_locked_yaw = true;
        }
    }
    (void)dt;
    (void)rx;
    (void)ry;
    (void)l2_held;
    g_chaos_cam.prev_reset = reset_btn;
}

namespace app {

uint32_t ConsoleLanguage() {
    return br::config::Current().console_language;
}

const GameInfo kGame = {
    L"Chaos Legion",
    L"Chaos Legion",
    L"ChaosLegion",
    "chaoslegion",
    "settings.toml",
    L"",
    L"Extract Chaos Legion PC into /storage/emulated/0/SilentHillCollection/chaos_legion/",
    {{"ChaosLegion.exe", "ChaosLegion"}},
    {},
    nullptr,  // load
    nullptr,  // save
    []() {
        br::config::Load();
        br::perf::JoinThread();
        // Route touch-screen right-side swipe to our free 360-degree orbit camera hook (sub_004FB130)
        br::pad::SetSwipeToRightStick(false);
        LOGI("game: Chaos Legion (PC Native Vulkan Bonus) initialized [lang=%u, scale=%u%%, fps=%u, aspect=%u]",
             br::config::Current().console_language,
             br::config::Current().render_scale,
             br::config::Current().fps_limit,
             br::config::Current().aspect_mode);
    },
    nullptr,  // update_config
    nullptr,  // on_frame
    nullptr,  // on_menu
    nullptr,  // on_exit
};

}  // namespace app

// The stage PAC directory has three entries per tile followed by up to eight
// extra entries tagged with bit 31. The PC loader tests that bit *after*
// adding the archive base, assuming a Win32 heap below 2 GiB. Our system heap
// starts at B0000000, so that test skips normal entries and loses tile sync.
// EDI is only a scratch value for TEST here; keep actual guest pointers intact.
void ChaosPacOffsetTag(X86Context& ctx, uint8_t*) {
    ctx.edi -= ctx.esi;
}

// Preflight the packed groups at 555C38 before 5559C0 relocates their
// pointers in place. All cursor arithmetic must fit the 32-bit guest.
namespace {
bool MeshRange(uint64_t start, uint64_t size) {
    if (start > UINT32_MAX || size > UINT32_MAX - start) return false;
    for (uint64_t page = start & ~uint64_t(4095); page < start + size && size; page += 4096) {
        if (!mem::IsCommitted(uint32_t(page))) return false;
    }
    return true;
}

// 555A2D..555C28 relocates the object and child arrays before the group
// check. In particular 555B74 writes through the computed child cursor.
// Walk the packed counts with 64-bit offsets before modifying the resource.
bool CheckMeshLayout(uint8_t* base, uint32_t resource) {
    if (!resource || !MeshRange(resource, 0x58)) return false;
    uint64_t cursor = uint64_t(resource) + 0x58;
    auto take = [&](uint64_t size) {
        if (!MeshRange(cursor, size)) return false;
        cursor += size;
        return true;
    };
    auto count = [&](uint32_t offset) -> uint64_t { return X86_MEM32(resource + offset); };
    const uint32_t objects = uint32_t(cursor);
    if (!take(232 * count(4) + 4 * count(0x0c) + 136 * count(0x1c))) return false;
    const uint32_t links = uint32_t(cursor);
    if (!take(144 * count(0x24))) return false;
    for (uint32_t i = 0; i < count(0x24); ++i) {
        if (!take(2ull * X86_MEM32(links + 144 * i + 0x84))) return false;
    }
    const uint32_t tracks = uint32_t(cursor);
    if (!take(28 * count(0x14) + 384 * count(0x2c) + 676 * count(0x34) + 404 * count(0x3c) +
              196 * count(0x44) + 236 * count(0x4c) + 464 * count(0x54))) return false;
    for (uint32_t i = 0; i < count(4); ++i) {
        const uint32_t object = objects + 232 * i;
        const uint32_t children = X86_MEM32(object + 0x8c);
        const uint32_t first = uint32_t(cursor);
        if (!take(172ull * children)) return false;
        for (uint32_t j = 0; j < children; ++j) {
            const uint32_t child = first + 172 * j;
            if (!take(60ull * X86_MEM32(child + 0x50) + 128ull * X86_MEM32(child + 0x58) +
                      32ull * X86_MEM32(child + 0x60) + 32ull * X86_MEM32(child + 0x68))) return false;
        }
        if (!take(4ull * X86_MEM32(object + 0x98))) return false;
    }
    for (uint32_t i = 0; i < count(0x14); ++i) {
        const uint32_t track = tracks + 28 * i;
        const uint64_t stride = int32_t(X86_MEM32(track + 8)) < 0 ? 8 : 36;
        if (!take(stride * X86_MEM32(track + 4))) return false;
    }
    return true;
}

bool CheckMeshGroups(uint8_t* base, uint32_t header, uint32_t data) {
    if (!header || !data || !MeshRange(header, 0x130)) return false;
    const uint32_t groups = X86_MEM32(header + 0x12C);
    uint64_t cursor = data;
    auto advance = [&](uint64_t bytes) {
        if (!MeshRange(cursor, bytes)) return false;
        cursor += bytes;
        return true;
    };
    if (!advance(44ull * groups)) return false;
    auto records = [&](uint32_t count) {
        uint32_t record = uint32_t(cursor);
        if (!advance(36ull * count)) return false;
        for (uint32_t i = 0; i < count; ++i, record += 36) {
            const uint64_t n = X86_MEM32(record + 4);
            const uint64_t stride = X86_MEM32(record + 28);
            if (!advance(n * stride) || !advance(2 * n + 2ull * X86_MEM32(record + 12))) return false;
        }
        return true;
    };
    for (uint32_t i = 0; i < groups; ++i) {
        const uint32_t group = data + i * 44;
        if (!records(X86_MEM32(group + 4))) return false;
        for (uint32_t offset : {12u, 20u}) {
            const uint32_t count = X86_MEM32(group + offset);
            const uint32_t table = uint32_t(cursor);
            if (!advance(8ull * count)) return false;
            for (uint32_t j = 0; j < count; ++j) {
                if (!records(X86_MEM32(table + j * 8 + 4))) return false;
            }
        }
    }
    return true;
}
}  // namespace

bool ChaosInvalidMeshLayout(X86Context& ctx, uint8_t* base) {
    if (CheckMeshLayout(base, ctx.esi)) return false;
    LOGW("Chaos: rejected mesh layout before relocation resource=%08X", ctx.esi);
    ctx.eax = 0;  // 555DF8 unwinds the complete prologue; 551C03 propagates failure.
    return true;
}

bool ChaosInvalidMesh(X86Context& ctx, uint8_t* base) {
    if (CheckMeshGroups(base, ctx.edx, ctx.eax)) return false;
    LOGI("Chaos: rejected mesh resource=%08X header=%08X data=%08X", ctx.esi, ctx.edx, ctx.eax);
    ctx.eax = 0;  // 555DF8 restores saved registers and releases locals.
    return true;
}

bool ChaosOpenFailed(X86Context& ctx, uint8_t*) {
    // 551C03 would otherwise report success with a null output to 551C60.
    return ctx.eax == 0;
}
