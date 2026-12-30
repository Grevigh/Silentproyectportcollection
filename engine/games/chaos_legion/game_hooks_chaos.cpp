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
X86_EXTERN_FUNC(__imp__sub_0042DD60);
X86_EXTERN_FUNC(__imp__sub_004DE3C0);  // Per-entity projected shadow RT pass (rp 70 -> rp ~5 when skipped)
X86_EXTERN_FUNC(__imp__sub_004E43F0);  // Gameplay camera controller tick (active when [0x00ACAD58] == 0)
X86_EXTERN_FUNC(__imp__sub_004FB130);  // Camera matrix builder (eye=[cam+0x10], at=[cam+0x20] -> view/yaw/pitch)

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

// Optional Performance Hook: Per-entity projected shadow render-target pass (sub_004DE3C0).
// Chaos Legion renders a separate shadow RT ([0x00A5D3D8]) for every spawned enemy and Legion
// (60-70 Vulkan render passes per frame on mobile Mali TBDR -> 20-27ms frame stalls).
// Controlled by the Realtime Shadows toggle in Pause Menu (shadow_quality >= 2 = Off by default).
X86_FUNC(sub_004DE3C0) {
    if (br::config::Current().shadow_quality >= 2u) {
        ctx.esp += 4u;  // cdecl ret (004DEA10)
        return;
    }
    __imp__sub_004DE3C0(ctx, base);
}

// Free 360-degree Touch-Swipe & Right-Stick Camera Orbit for Chaos Legion:
// During active 3D gameplay ([0x00ACAD58] == 0), sub_004E43F0 computes Sieg's follow camera and calls
// sub_004FB130(cam) to build yaw/pitch/orientation/view/invView/viewProj from eye ([cam+0x10]) & at ([cam+0x20]).
// We rotate eye smoothly around at by user touch-swipe / Right Stick orbit angles, and restore the game's
// un-orbited eye at the start of the next sub_004E43F0 tick so the native camera integrator never feedback-spins.
namespace {
constexpr float kChaosPi = 3.14159265358979323846f;

struct ChaosOrbitCamera {
    float yaw_off = 0.0f;
    float pitch_off = 0.0f;
    float smooth_dx = 0.0f;
    float smooth_dy = 0.0f;
    float look_hold = 0.0f;
    bool has_saved_eye = false;
    uint32_t saved_cam_va = 0;
    float saved_eye[3] = {0.0f, 0.0f, 0.0f};
    float last_at[3] = {0.0f, 0.0f, 0.0f};
    bool has_last_at = false;
    bool has_base_yaw = false;
    float prev_base_yaw = 0.0f;
    bool prev_reset = false;
    float recentre_time = 0.0f;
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
}  // namespace

X86_FUNC(sub_004E43F0) {
    // Restore original un-orbited eye before Chaos Legion integrates the next frame's follow camera
    if (g_chaos_cam.has_saved_eye && g_chaos_cam.saved_cam_va &&
        mem::IsCommitted(g_chaos_cam.saved_cam_va + 0x1Cu)) {
        ChaosWriteF32(g_chaos_cam.saved_cam_va + 0x10u, g_chaos_cam.saved_eye[0]);
        ChaosWriteF32(g_chaos_cam.saved_cam_va + 0x14u, g_chaos_cam.saved_eye[1]);
        ChaosWriteF32(g_chaos_cam.saved_cam_va + 0x18u, g_chaos_cam.saved_eye[2]);
        g_chaos_cam.has_saved_eye = false;
    }
    __imp__sub_004E43F0(ctx, base);
}

X86_FUNC(sub_004FB130) {
    const uint32_t cam = X86_MEM32(ctx.esp + 4u);
    const bool gameplay = mem::IsCommitted(0x00ACAD58u) && (kernel::R32(0x00ACAD58u) == 0u);
    if (!gameplay || !cam || !mem::IsCommitted(cam + 0x30u)) {
        g_chaos_cam.yaw_off = 0.0f;
        g_chaos_cam.pitch_off = 0.0f;
        g_chaos_cam.smooth_dx = 0.0f;
        g_chaos_cam.smooth_dy = 0.0f;
        g_chaos_cam.look_hold = 0.0f;
        g_chaos_cam.has_last_at = false;
        g_chaos_cam.has_base_yaw = false;
        g_chaos_cam.has_saved_eye = false;
        g_chaos_cam.recentre_time = 0.0f;
        __imp__sub_004FB130(ctx, base);
        return;
    }

    // Ensure touch-screen right-side swipe sends crisp raw deltas to ConsumeCameraInput
    br::pad::SetSwipeToRightStick(false);

    auto now = std::chrono::steady_clock::now();
    float dt = 1.0f / 60.0f;
    if (g_chaos_cam.has_tp) {
        dt = std::clamp(std::chrono::duration<float>(now - g_chaos_cam.prev_tp).count(), 0.001f, 0.05f);
    }
    g_chaos_cam.prev_tp = now;
    g_chaos_cam.has_tp = true;

    const float ex = ChaosReadF32(cam + 0x10u);
    const float ey = ChaosReadF32(cam + 0x14u);
    const float ez = ChaosReadF32(cam + 0x18u);
    const float ax = ChaosReadF32(cam + 0x20u);
    const float ay = ChaosReadF32(cam + 0x24u);
    const float az = ChaosReadF32(cam + 0x28u);

    if (!std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(ez) ||
        !std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az)) {
        __imp__sub_004FB130(ctx, base);
        return;
    }

    // Reset orbit cleanly on stage transitions / big teleports
    float move_dist = 0.0f;
    if (g_chaos_cam.has_last_at) {
        move_dist = std::hypot(ax - g_chaos_cam.last_at[0], az - g_chaos_cam.last_at[2]);
        if (move_dist > 1500.0f) {
            g_chaos_cam.yaw_off = 0.0f;
            g_chaos_cam.pitch_off = 0.0f;
            g_chaos_cam.smooth_dx = 0.0f;
            g_chaos_cam.smooth_dy = 0.0f;
            g_chaos_cam.has_base_yaw = false;
            g_chaos_cam.recentre_time = 0.0f;
            move_dist = 0.0f;
        }
    }
    g_chaos_cam.last_at[0] = ax;
    g_chaos_cam.last_at[1] = ay;
    g_chaos_cam.last_at[2] = az;
    g_chaos_cam.has_last_at = true;

    const float ox = ex - ax;
    const float oy = ey - ay;
    const float oz = ez - az;
    const float dist = std::sqrt(ox * ox + oy * oy + oz * oz);
    const float base_horiz = std::hypot(ox, oz);
    const float base_yaw = std::atan2(ox, oz);

    // Keep player-chosen world orbit angle stable even when Chaos Legion's internal follow camera drifts base_yaw!
    if (g_chaos_cam.has_base_yaw && std::fabs(g_chaos_cam.yaw_off) > 0.002f) {
        float base_delta = ChaosWrapAngle(base_yaw - g_chaos_cam.prev_base_yaw);
        if (std::fabs(base_delta) < 0.8f) {
            g_chaos_cam.yaw_off = ChaosWrapAngle(g_chaos_cam.yaw_off - base_delta);
        }
    }
    g_chaos_cam.prev_base_yaw = base_yaw;
    g_chaos_cam.has_base_yaw = true;

    float drag_dx = 0.0f, drag_dy = 0.0f, rx = 0.0f, ry = 0.0f;
    bool l2_held = false;
    br::pad::ConsumeCameraInput(drag_dx, drag_dy, rx, ry, l2_held);

    // Light touch smoothing removes micro-jitter while staying 100% snappy
    g_chaos_cam.smooth_dx = g_chaos_cam.smooth_dx * 0.25f + drag_dx * 0.75f;
    g_chaos_cam.smooth_dy = g_chaos_cam.smooth_dy * 0.25f + drag_dy * 0.75f;
    if (std::fabs(drag_dx) < 0.05f && std::fabs(g_chaos_cam.smooth_dx) < 0.15f) g_chaos_cam.smooth_dx = 0.0f;
    if (std::fabs(drag_dy) < 0.05f && std::fabs(g_chaos_cam.smooth_dy) < 0.15f) g_chaos_cam.smooth_dy = 0.0f;

    const input::Pad pad = input::Poll(0);
    // Both R3 and L2 (Lock/Center) smoothly recenter behind Sieg when tapped
    const bool reset_btn = ((pad.buttons & 0x80) != 0) || l2_held;
    const bool manual_look = (std::hypot(drag_dx, drag_dy) > 0.4f) || (std::hypot(rx, ry) > 0.10f);

    // Normalized swipe sensitivity (1280px reference width) + smooth linear/cubic Right Stick curve
    constexpr float kTouchYawSens    = 0.0040f;
    constexpr float kTouchPitchSens  = 0.0032f;
    constexpr float kStickYawSpeed   = 2.85f;
    constexpr float kStickPitchSpeed = 1.95f;
    const float sx = 0.55f * rx + 0.45f * rx * std::fabs(rx);
    const float sy = 0.55f * ry + 0.45f * ry * std::fabs(ry);

    g_chaos_cam.yaw_off   = ChaosWrapAngle(g_chaos_cam.yaw_off + g_chaos_cam.smooth_dx * kTouchYawSens + sx * kStickYawSpeed * dt);
    g_chaos_cam.pitch_off = std::clamp(g_chaos_cam.pitch_off + g_chaos_cam.smooth_dy * kTouchPitchSens - sy * kStickPitchSpeed * dt,
                                       -0.75f, 0.90f);

    g_chaos_cam.look_hold = manual_look ? 1.4f : std::max(0.0f, g_chaos_cam.look_hold - dt);
    if (reset_btn && !g_chaos_cam.prev_reset) {
        g_chaos_cam.recentre_time = 0.25f;
    }
    g_chaos_cam.prev_reset = reset_btn;
    if (manual_look) {
        g_chaos_cam.recentre_time = 0.0f;
    }
    if (g_chaos_cam.recentre_time > 0.0f) {
        float t = std::min(1.0f, dt / g_chaos_cam.recentre_time);
        g_chaos_cam.yaw_off = ChaosWrapAngle(g_chaos_cam.yaw_off * (1.0f - t));
        g_chaos_cam.pitch_off *= (1.0f - t);
        g_chaos_cam.recentre_time = std::max(0.0f, g_chaos_cam.recentre_time - dt);
    } else if (br::config::Current().camera_follow && g_chaos_cam.look_hold <= 0.0f && move_dist > 1.5f) {
        // Gentle auto-follow behind Sieg while running (only after 1.4s without manual camera input)
        float ease = 1.0f - std::exp(-2.2f * dt);
        g_chaos_cam.yaw_off = ChaosWrapAngle(g_chaos_cam.yaw_off * (1.0f - ease));
        g_chaos_cam.pitch_off *= (1.0f - ease * 0.7f);
    }

    if (dist > 1.0f && (std::fabs(g_chaos_cam.yaw_off) > 0.0005f || std::fabs(g_chaos_cam.pitch_off) > 0.0005f)) {
        g_chaos_cam.saved_cam_va = cam;
        g_chaos_cam.saved_eye[0] = ex;
        g_chaos_cam.saved_eye[1] = ey;
        g_chaos_cam.saved_eye[2] = ez;
        g_chaos_cam.has_saved_eye = true;

        const float base_pitch = std::atan2(oy, base_horiz);
        // Handle both Y-up (base_pitch >= 0) and Y-down (base_pitch < 0) without clamping pitch flat!
        const float y_sign = (base_pitch < -0.02f) ? -1.0f : 1.0f;
        const float base_elev = std::fabs(base_pitch);

        const float new_yaw = ChaosWrapAngle(base_yaw + g_chaos_cam.yaw_off);
        const float new_elev = std::clamp(base_elev + g_chaos_cam.pitch_off, -0.35f, 1.18f);
        const float new_pitch = y_sign * new_elev;
        const float new_horiz = dist * std::cos(new_pitch);

        ChaosWriteF32(cam + 0x10u, ax + new_horiz * std::sin(new_yaw));
        ChaosWriteF32(cam + 0x14u, ay + dist * std::sin(new_pitch));
        ChaosWriteF32(cam + 0x18u, az + new_horiz * std::cos(new_yaw));
    }

    __imp__sub_004FB130(ctx, base);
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
