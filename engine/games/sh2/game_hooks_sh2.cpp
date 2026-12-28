// Silent Hill 2: Restless Dreams (USA) game descriptor and runtime hooks.
#include <cmath>
#include "app/app.h"
#include "core/config.h"
#include "core/input.h"
#include "core/log.h"
#include "core/save_anywhere.h"
#include "input/pad_hub.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "x86_recomp_shared.h"

X86_EXTERN_FUNC(__imp__sub_000ED490);  // SH2 full-screen Film Grain / Noise overlay draw pass
X86_EXTERN_FUNC(__imp__sub_000ED6C0);  // SH2 per-frame CPU GFSR521 DXT1 128x128 noise texture generator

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

X86_EXTERN_FUNC(__imp__sub_000C8DF0);

// Only the free-play event scan at C9264, after the game has checked pause,
// inventory, map and scripted controls. Let any newly found event win first.
X86_EXTERN_FUNC(sub_0010A405);
X86_FUNC(sub_000C8DF0) {
    const auto caller = X86_MEM32(ctx.esp);
    __imp__sub_000C8DF0(ctx, base);
    const auto player = X86_MEM32(0xE6A9E0);
    const bool playable = caller == 0xC9269 && X86_MEM32(0x4AFAA4) == 4 &&
        X86_MEM32(0xE76FF4) == 0 && X86_MEM32(0x623438) == 0xFFFFFFFFu &&
        X86_MEM32(0xE74F20) == 0 && X86_MEM8(0xE90047) != 0xFF &&
        X86_MEM32(0xE6AA44) < 17 && player && player <= UINT32_MAX - 0x144 &&
        mem::IsCommitted(player + 0x13C) && X86_MEMF32(player + 0x13C) > 0 &&
        std::isfinite(X86_MEMF32(player + 0x13C));
    const auto action = br::save::Tick(playable);
    if (action == br::save::Action::None) return;
    if (action == br::save::Action::Load) {
        // Title choice 1 at 11F49 enters the native load dispatcher (1216B).
        // The guest owns selection, validation, cancellation and world reload.
        X86Context call = ctx;
        call.esp -= 4;
        X86_MEM32(call.esp) = 0x11F4E;
        sub_0010A405(call, base);
        X86_MEM32(0x4AFAA0) = 16;
        for (uint32_t step = 0x4AFAA4; step <= 0x4AFAB8; step += 4) X86_MEM32(step) = 0;
        LOGI("SH2: native load menu");
        return;
    }
    // Enter the same slot picker as C6404 without starting a save-point
    // script or marking its story flag. Reset only the nested menu steps.
    X86_MEM16(0xE8E084) = 0;
    for (uint32_t step = 0x4AFAA8; step <= 0x4AFAB8; step += 4) X86_MEM32(step) = 0;
    X86_MEM32(0x4AFAA4) = 9;
    LOGI("Save Anywhere: SH2 normal file menu");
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
