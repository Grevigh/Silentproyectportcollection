// Game-specific hooks & configuration for Chaos Legion (PC Windows PE32, Bonus Game)
// Reuses our unified x86 -> ARM64 + Win32/D3D8/DSound8/DInput8 -> Vulkan 1.1+ runtime.
#include <cstdint>
#include <string>

#include "app/app.h"
#include "core/config.h"
#include "core/log.h"
#include "core/perf_hint.h"
#include "input/pad_hub.h"
#include "x86_recomp_shared.h"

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
        // Touch-screen right-side swipe pans camera (Right Stick) cleanly in Chaos Legion
        br::pad::SetSwipeToRightStick(true);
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
