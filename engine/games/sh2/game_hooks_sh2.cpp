// Silent Hill 2: Restless Dreams (USA) game descriptor and runtime hooks.
#include <cmath>
#include <cstdint>
#include "app/app.h"
#include "core/config.h"
#include "core/input.h"
#include "core/log.h"
#include "input/pad_hub.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "x86_recomp_shared.h"

X86_EXTERN_FUNC(__imp__sub_000ED490);  // SH2 full-screen Film Grain / Noise overlay draw pass
X86_EXTERN_FUNC(__imp__sub_000ED6C0);  // SH2 per-frame CPU GFSR521 DXT1 128x128 noise texture generator

// Native ARM64 fast-path for MSVC _ftol (0x00180EF4 — 1,330 call sites in SH2).
// Pops ST(0) and truncates toward zero into EDX:EAX, skipping ~45 lines of x87 stack/carry emulation.
X86_FUNC(sub_00180EF4) {
    const double d = X87_ST(0);
    x87_pop(ctx);
    int64_t r;
    if (!std::isfinite(d) || d >= 9223372036854775808.0 || d < -9223372036854775808.0) {
        r = INT64_MIN;
    } else {
        r = static_cast<int64_t>(d);
    }
    ctx.eax = static_cast<uint32_t>(static_cast<uint64_t>(r));
    ctx.edx = static_cast<uint32_t>(static_cast<uint64_t>(r) >> 32);
    ctx.esp += 4u;
}

// Optional Performance Hook: SH2 Film Grain / Noise Filter toggle (default On).
// When Off, skips the full-screen noise draw pass (sub_000ED490) AND skips per-frame CPU PRNG/DXT1
// texture regeneration (sub_000ED6C0) after initial texture creation ([0x00628834] != 0) so in-world
// TVs referencing [0x00628838] remain valid, while Fog, Flashlight, and Blur/DOF stay 100% untouched.
X86_FUNC(sub_000ED490) {
    if (!br::config::Current().film_grain) {
        ctx.esp += 4u;
        return;
    }
    __imp__sub_000ED490(ctx, base);
}

X86_FUNC(sub_000ED6C0) {
    if (!br::config::Current().film_grain &&
        mem::IsCommitted(0x00628834u) && kernel::R32(0x00628834u) != 0u) {
        ctx.esp += 4u;
        return;
    }
    __imp__sub_000ED6C0(ctx, base);
}

namespace app {

uint32_t ConsoleLanguage() {
    return br::config::Current().console_language;
}

const GameInfo kGame = {
    L"Silent Hill 2: Restless Dreams",
    L"Silent Hill 2",
    L"SilentHill2",
    "silenthill2",
    "settings.toml",
    L"",
    L"Place Silent Hill 2 - Restless Dreams.iso in /storage/emulated/0/SilentHillCollection/ or /SilentHill2/",
    {{"default.xbe", "SilentHill2"}},
    {},
    nullptr,  // load
    nullptr,  // save
    []() {
        br::config::Load();
        LOGI("game: Silent Hill 2: Restless Dreams initialized [lang=%u, scale=%u%%, fps=%u, cam=%u, fov=%u]",
             br::config::Current().console_language,
             br::config::Current().render_scale,
             br::config::Current().fps_limit,
             br::config::Current().camera_mode,
             br::config::Current().camera_fov);
    },
    nullptr,  // update_config
    nullptr,  // on_frame
    nullptr,  // on_menu
    nullptr,  // on_exit
};

}  // namespace app

// 130686 advances to another region. Eight 28-byte entries fill +20..+FF;
// leave through the normal finalizer before a ninth overwrites +100.
bool Sh2RegionFull(X86Context& ctx, uint8_t* base) {
    return X86_MEM32(ctx.edx + 0x1C) >= 8;
}
