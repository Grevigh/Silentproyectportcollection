// Silent Hill 3 (PC, Windows PE32) game descriptor and runtime hooks.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "app/app.h"
#include "core/config.h"
#include "core/log.h"
#include "core/perf_hint.h"
#include "input/pad_hub.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "x86_recomp_shared.h"

X86_EXTERN_FUNC(__imp__sub_0063B6AA);
X86_EXTERN_FUNC(__imp__sub_0041B2C0);
X86_EXTERN_FUNC(__imp__sub_0060DA50);

namespace {
bool g_sh3_custom_dt_valid = false;
float g_sh3_last_dt_sec = 1.0f / 60.0f;
double g_sh3_tick_accum = 0.0;
std::chrono::steady_clock::time_point g_sh3_prev_tp{};
bool g_sh3_has_prev_tp = false;

inline uint32_t FloatBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float BitsFloat(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

// Force D3DXCpuOptimizations(FALSE) so SH3 uses the 100% pure x87/C D3DX8 math table (0x007258C0,
// all 57 functions statically recompiled) instead of unimplemented 3DNow!/SSE2/unlisted SIMD routines.
X86_FUNC(sub_0063B6AA) {
    if (mem::IsCommitted(ctx.esp + 4u)) {
        kernel::W32(ctx.esp + 4u, 0u);
    }
    __imp__sub_0063B6AA(ctx, base);
}

// Replace SH3's phase-locked 60Hz QPC grid sleeper (sub_0041B2C0) when targeting >= 60 FPS / Unlimited:
// original sub_0041B2C0 sleeps to the next 16.67ms grid tick, which snaps any 18-32ms frame straight down
// to 33.3ms (30 FPS) and any 34-49ms frame to 50.0ms (20 FPS). Instead, let app::Pace() pace smoothly and
// report accurate real-time frame delta without grid-quantization stalls.
X86_FUNC(sub_0041B2C0) {
    const uint32_t fps_cap = br::config::Current().fps_limit;
    if (fps_cap > 0u && fps_cap < 60u) {
        g_sh3_custom_dt_valid = false;
        g_sh3_has_prev_tp = false;
        g_sh3_tick_accum = 0.0;
        __imp__sub_0041B2C0(ctx, base);
        return;
    }

    auto now = std::chrono::steady_clock::now();
    double raw_dt = 1.0 / 60.0;
    if (g_sh3_has_prev_tp) {
        raw_dt = std::chrono::duration<double>(now - g_sh3_prev_tp).count();
        if (raw_dt < 0.001 || raw_dt > 0.25) raw_dt = 1.0 / 60.0;
    }
    g_sh3_prev_tp = now;
    g_sh3_has_prev_tp = true;
    // Clamp to SH3's safe Verlet/cloth physics envelope [1/120 .. 1/30] (<= 2 ticks) and rate-limit
    // frame-to-frame dt jumps so Heather's hair/cloth spring solver never stretches on transient frame spikes.
    double clamped_dt = std::clamp(raw_dt, 1.0 / 120.0, 1.0 / 30.0);
    double prev_dt = g_sh3_custom_dt_valid ? double(g_sh3_last_dt_sec) : clamped_dt;
    double bounded_dt = std::clamp(clamped_dt, prev_dt * 0.80, prev_dt * 1.25);
    double smooth_dt = 0.30 * prev_dt + 0.70 * bounded_dt;
    g_sh3_last_dt_sec = static_cast<float>(std::clamp(smooth_dt, 1.0 / 120.0, 1.0 / 30.0));
    g_sh3_custom_dt_valid = true;

    g_sh3_tick_accum += double(g_sh3_last_dt_sec) * 60.0;
    uint32_t ticks = 1u;
    if (g_sh3_tick_accum >= 1.0) {
        ticks = static_cast<uint32_t>(std::floor(g_sh3_tick_accum));
        g_sh3_tick_accum -= static_cast<double>(ticks);
        if (ticks > 2u) {
            ticks = 2u;
            g_sh3_tick_accum = 0.0;
        }
    } else {
        // Running above 60 FPS (e.g. 90/120 FPS): emit 1 nominal tick for integer counters while
        // sub_0060DA50 supplies exact fractional dt so gameplay speed stays locked at 1.0x real-time.
        ticks = 1u;
    }

    if (mem::IsCommitted(0x0072C7F0u) && mem::IsCommitted(0x0072C7F8u)) {
        uint32_t total = kernel::R32(0x0072C7F0u);
        kernel::W32(0x0072C7F4u, ticks);
        kernel::W32(0x0072C7F8u, 0u);
        kernel::W32(0x0072C7F0u, total + ticks);
    }
    ctx.esp += 4u;
}

// Supply exact smooth fractional delta-time to SH3's timestep consumer (sub_0060DA50) so unlocked
// 40-120 FPS runs at smooth 1.0x real-time speed without integer 1/2-tick jitter or hair/cloth stretching.
X86_FUNC(sub_0060DA50) {
    __imp__sub_0060DA50(ctx, base);
    const uint32_t fps_cap = br::config::Current().fps_limit;
    if (!g_sh3_custom_dt_valid || (fps_cap > 0u && fps_cap < 60u)) return;
    if (!mem::IsCommitted(0x070E67A4u) || !mem::IsCommitted(0x070E67C4u)) return;
    if (kernel::R32(0x070E67A4u) == 0u) return;  // paused / debug step

    float orig_ticks_f = BitsFloat(kernel::R32(0x070E67A8u));
    float orig_dt = BitsFloat(kernel::R32(0x070E67ACu));
    float hz = (orig_ticks_f > 0.5f && (orig_dt / orig_ticks_f) > 0.018f) ? 50.0f : 60.0f;

    float dt = std::clamp(g_sh3_last_dt_sec, 1.0f / 120.0f, 1.0f / 30.0f);
    float ticks_f = dt * hz;
    float fps_f = 1.0f / dt;
    kernel::W32(0x070E67A8u, FloatBits(ticks_f));
    kernel::W32(0x070E67B4u, FloatBits(ticks_f));
    kernel::W32(0x070E67ACu, FloatBits(dt));
    kernel::W32(0x070E67C4u, FloatBits(fps_f));
}

namespace app {

uint32_t ConsoleLanguage() {
    return br::config::Current().console_language;
}

const GameInfo kGame = {
    L"Silent Hill 3",
    L"Silent Hill 3",
    L"SilentHill3",
    "silenthill3",
    "settings.toml",
    L"",
    L"Extract Silent Hill 3 PC into /storage/emulated/0/SilentHillCollection/sh3_pc/",
    {{"sh3.exe", "SilentHill3"}},
    {},
    nullptr,  // load
    nullptr,  // save
    []() {
        br::config::Load();
        br::perf::JoinThread();
        // Route right-side touch swipe to Right Stick (lZ/lRz) for smooth Search View / camera pan
        br::pad::SetSwipeToRightStick(true);
        LOGI("game: Silent Hill 3 (PC Native Vulkan) initialized [lang=%u, scale=%u%%, fps=%u, aspect=%u]",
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
