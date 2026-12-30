// Game-specific hooks & configuration for Chaos Legion (PC Windows PE32, Bonus Game)
// Reuses our unified x86 -> ARM64 + Win32/D3D8/DSound8/DInput8 -> Vulkan 1.1+ runtime.
#include <cstdint>
#include <string>

#include "app/app.h"
#include "core/config.h"
#include "core/log.h"
#include "core/perf_hint.h"
#include "input/pad_hub.h"
#include "kernel/memory.h"
#include "x86_recomp_shared.h"

X86_EXTERN_FUNC(__imp__sub_0055C3F0);
X86_EXTERN_FUNC(__imp__sub_0042DD60);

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
