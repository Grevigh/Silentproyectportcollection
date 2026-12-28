// Silent Hill 4: The Room (USA, XDK 5849) native extensions:
//  - HLE D3DDevice_DrawIndexedVerticesUP (0x001849A0) -> Vulkan indexed user-pointer draws
//  - HLE stubs for extra XDK 5849 DSound buffer methods (Pause, SetRolloffFactor, SetDopplerFactor)
//  - Free Over-The-Shoulder TPP camera (in Otherworld third-person stages; hands-off in Room 302 FPV & cutscenes)
//    with native SH4 wall-collision pushback (sub_001035E0) + hysteresis anti-jitter smoothing
//  - Custom live vertical FOV slider (works across Classic, Free OTS TPP, and Room 302 FPV)
//  - 60/90 FPS real-time speed unlock (dynamic tick-rate sync on 0x00269778 for sub_00157C40)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "core/config.h"
#include "core/log.h"
#include "core/save_anywhere.h"
#include "input/pad_hub.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "xdk/d3d8.h"
#include "xdk/hle.h"
#include "x86_recomp_shared.h"

using namespace kernel;

// -----------------------------------------------------------------------------
// 1. D3DDevice_DrawIndexedVerticesUP (0x001849A0) — 5-arg stdcall (ret 0x14)
//    (PrimitiveType, IndexCount, pIndexData, pVertexStreamZeroData, VertexStreamZeroStride)
// -----------------------------------------------------------------------------
X86_FUNC(sub_001849A0) {
    uint32_t sp = ctx.esp;
    uint32_t prim   = R32(sp + 4);
    uint32_t count  = R32(sp + 8);
    uint32_t idx_va = R32(sp + 12);
    uint32_t vtx_va = R32(sp + 16);
    uint32_t stride = R32(sp + 20);
    if (count > 0 && stride > 0 && idx_va && vtx_va &&
        mem::IsCommitted(idx_va) && mem::IsCommitted(vtx_va)) {
        const auto* indices  = static_cast<const uint16_t*>(HostPtr(idx_va));
        const void* vertices = HostPtr(vtx_va);
        d3d::DrawIndexedUp(prim, count, indices, vertices, stride);
    }
    ctx.eax = 0;
    ctx.esp = sp + 4 + 20;
}

// -----------------------------------------------------------------------------
// 2. Extra XDK 5849 DSound buffer methods (avoid guest CMcpxVoiceClient* null derefs)
// -----------------------------------------------------------------------------
namespace dsound {
void PauseBuffer(uint32_t obj, uint32_t pause_flag);
void SetBufferRolloff(uint32_t obj, float rolloff);
}
X86_FUNC(sub_001B1DDF) {
    uint32_t sp = ctx.esp;
    dsound::PauseBuffer(R32(sp + 4), R32(sp + 8));
    ctx.eax = 0;
    ctx.esp = sp + 4 + 8;
}
X86_FUNC(sub_001B28DF) {
    uint32_t sp = ctx.esp;
    uint32_t raw = R32(sp + 8);
    float f = 1.0f;
    std::memcpy(&f, &raw, 4);
    dsound::SetBufferRolloff(R32(sp + 4), f);
    ctx.eax = 0;
    ctx.esp = sp + 4 + 12;
}
X86_FUNC(sub_001B2903) { ctx.eax = 0; ctx.esp += 4 + 12; }  // IDirectSoundBuffer_SetDopplerFactor

// -----------------------------------------------------------------------------
// 3. Silent Hill 4 Free OTS TPP Camera + Custom FOV + Widescreen Culling + 60/90 FPS Sync
// -----------------------------------------------------------------------------
X86_EXTERN_FUNC(__imp__sub_0001F930);  // Native SH4 SetSkeletalAnimFps(float fps)
X86_EXTERN_FUNC(__imp__sub_00020F90);  // Native SH4 AnimBlend::SetDuration(blend, float sec)
X86_EXTERN_FUNC(__imp__sub_00023730);  // Native SH4 Camera::BuildFrustumPlanes(Camera* eax)
X86_EXTERN_FUNC(__imp__sub_00029F20);  // Native SH4 World/Room 302 block AABB frustum culler
X86_EXTERN_FUNC(__imp__sub_0002E8D0);  // Native SH4 Model (0xFFFF0003) AABB frustum culler
X86_EXTERN_FUNC(__imp__sub_000F2600);  // Normal gameplay camera commit
X86_EXTERN_FUNC(__imp__sub_001035E0);  // Native SH4 camera wall-collision pushback(out_push_vec, test_pos)
X86_EXTERN_FUNC(__imp__sub_00157B10);  // End-of-frame swap wrapper

namespace {

// Verified SH4 USA XBE (SHA-1 b1de953b8a85c99a60442ab9c3e0a5e60c8823f9) memory map:
constexpr uint32_t kStageIdAddr      = 0x00F9BED0;  // 1 = Room 302 FPV, 10 = Room 302 Past FPV, else Otherworld TPP
constexpr uint32_t kCamPauseFlagAddr = 0x00F9C04C;  // 0 = active gameplay, 1 = paused/cutscene
constexpr uint32_t kCamWorldMatAddr  = 0x00F9BF34;  // 4x4 row-major float camera world matrix (Right, Up, Fwd, Eye)
constexpr uint32_t kCamFovAddr       = 0x00F9BFB4;  // float horizontal FOV in radians
constexpr uint32_t kHenryPosAddr     = 0x00F99960;  // vec4(x, y, z, 1) — World Up is (0, -1, 0), units in mm
constexpr uint32_t kHenryYawAddr     = 0x00F999EC;  // float Henry facing yaw (rad)
constexpr uint32_t kTickRateAddr     = 0x00269778;  // int32 frame rate divisor read by sub_00157C40 (GetFrameDeltaTime)
constexpr uint32_t kTickRateF32Addr  = 0x0026977C;  // float frame rate written alongside 0x00269778 at boot
constexpr uint32_t kAnimStepAddr     = 0x00F2D600;  // float 30.0f/tick_rate cutscene/event timeline step (sub_0015BF40)
constexpr uint32_t kSkelAnimFpsAddr  = 0x00B134E8;  // float skeletal anim FPS (set by sub_0001F930)
constexpr uint32_t kSkelAnimDtAddr   = 0x00B134EC;  // float skeletal anim dt (1.0f / fps)
constexpr uint32_t kSkelAnimStepAddr = 0x00B134F0;  // int32 fixed-point 8.8 anim step: round(7680.0f / fps) = 0x100@30, 0x80@60
constexpr uint32_t kWorldVpMatAddr   = 0x00FB4EC0;  // 4x4 ViewProj copied by sub_00029F20 for Room/Stage AABB culling
constexpr uint32_t kModelCullCtxPtr  = 0x00BA5FEC;  // pointer to model render ctx; +0xE060 is exclusive CPU clip X-scale

float g_sh4_eff_fps = 60.0f;
bool  g_sh4_fps_init = false;

inline float DefaultTargetSh4Fps() {
    const auto& cfg = br::config::Current();
    return (cfg.fps_limit > 0 && cfg.fps_limit <= 35 && !cfg.frame_skip) ? 30.0f : 60.0f;
}

inline float Sh4WidescreenCullScale() {
    const auto& cfg = br::config::Current();
    if (cfg.aspect_mode == 2) return 2.25f;  // 20:9 / ultrawide Fill + generous fast-turn margin
    if (cfg.aspect_mode == 1) return 1.65f;  // 16:9 widescreen + margin
    return 1.0f;
}

inline float ReadF32(uint32_t va) {
    uint32_t u = R32(va);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline void WriteF32(uint32_t va, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    W32(va, u);
}

struct Vec3 { float x, y, z; };
inline Vec3 Cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 Normalize(Vec3 v) {
    float l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (l < 1e-6f) return {0.0f, 0.0f, 1.0f};
    return {v.x / l, v.y / l, v.z / l};
}
inline float WrapAngle(float a) {
    constexpr float kPi = 3.14159265f;
    while (a >  kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

struct Sh4OtsState {
    bool  active = false;
    float yaw = 0.0f;
    float pitch = 0.14f;
    float smooth_dist = 1120.0f;
    float hold_timer = 0.0f;
    float look_hold = 0.0f;
    float last_px = 0.0f, last_py = 0.0f, last_pz = 0.0f;
    uint32_t last_stage = 0;
    std::chrono::steady_clock::time_point last_tp{};
};
Sh4OtsState g_ots;
uint32_t g_col_scratch = 0;

// Test a single world point against SH4's native camera wall-collision list (sub_001035E0).
// Returns true if the point penetrates a wall and outputs the pushback vector.
bool TestSh4Wall(X86Context& parent_ctx, uint8_t* base, Vec3 pt, Vec3& out_push) {
    if (!g_col_scratch) {
        g_col_scratch = mem::AllocSystem(64);
    }
    if (!g_col_scratch) return false;

    uint32_t push_va = g_col_scratch;
    uint32_t pos_va  = g_col_scratch + 16;
    WriteF32(push_va + 0, 0.0f); WriteF32(push_va + 4, 0.0f);
    WriteF32(push_va + 8, 0.0f); WriteF32(push_va + 12, 0.0f);
    WriteF32(pos_va  + 0, pt.x); WriteF32(pos_va  + 4, pt.y);
    WriteF32(pos_va  + 8, pt.z); WriteF32(pos_va  + 12, 1.0f);

    X86Context c = parent_ctx;
    // cdecl: sub_001035E0(out_push_vec, test_pos)
    c.esp -= 12;
    W32(c.esp + 0, 0xDEADC0DEu);
    W32(c.esp + 4, push_va);
    W32(c.esp + 8, pos_va);
    __imp__sub_001035E0(c, base);
    if (c.eax != 0) {
        out_push = {ReadF32(push_va + 0), ReadF32(push_va + 4), ReadF32(push_va + 8)};
        return true;
    }
    return false;
}

void UpdateSh4TickRate() {
    if (!mem::IsCommitted(kTickRateAddr)) return;
    const auto& cfg = br::config::Current();
    static auto prev = std::chrono::steady_clock::now();
    static float ema_fps = 60.0f;
    auto now = std::chrono::steady_clock::now();
    float dt = std::chrono::duration<float>(now - prev).count();
    prev = now;
    if (!g_sh4_fps_init) {
        ema_fps = DefaultTargetSh4Fps();
        g_sh4_fps_init = true;
    } else if (dt > 0.002f && dt < 0.25f) {
        float inst = std::clamp(1.0f / dt, 20.0f, 120.0f);
        ema_fps = ema_fps * 0.85f + inst * 0.15f;
    }

    float eff_fps = 60.0f;
    if (cfg.fps_limit > 0 && cfg.fps_limit <= 35 && !cfg.frame_skip) {
        eff_fps = (ema_fps >= 28.5f) ? 30.0f : std::clamp(ema_fps, 20.0f, 30.0f);
    } else if (cfg.fps_limit > 35 && cfg.fps_limit <= 60) {
        // Snap cleanly to 60.0 at steady 60fps (down to 55fps EMA so minor frame jitter never
        // wobbles skeletal step_fp8); adapt smoothly down during heavy cutscenes.
        eff_fps = (ema_fps >= 55.0f) ? 60.0f : std::clamp(ema_fps, 22.0f, 60.0f);
    } else {
        eff_fps = std::clamp(ema_fps, 22.0f, 120.0f);
    }
    g_sh4_eff_fps = eff_fps;

    // Keep ALL SIX SH4 timing globals synchronized:
    //  - 0x00269778 (int):   divisor for GetFrameDeltaTime (movement/physics/cameras)
    //  - 0x0026977C (float): cached float tick rate
    //  - 0x00F2D600 (float): 30.0f / eff_fps cutscene/event timeline step (sub_0015BF40)
    //  - 0x00B134E8 (float): skeletal anim FPS (sub_0001F930)
    //  - 0x00B134EC (float): skeletal anim dt = 1.0f / eff_fps
    //  - 0x00B134F0 (int32): fixed-point 8.8 skeletal keyframe step (0x100@30fps, 0x80@60fps)
    //    Fixing Henry's 60fps walk-sliding (legs previously stepped 0x100/frame = 2x speed!).
    W32(kTickRateAddr, uint32_t(std::clamp(std::lround(eff_fps), 20L, 120L)));
    if (mem::IsCommitted(kTickRateF32Addr)) WriteF32(kTickRateF32Addr, eff_fps);
    if (mem::IsCommitted(kAnimStepAddr)) WriteF32(kAnimStepAddr, 30.0f / eff_fps);
    if (mem::IsCommitted(kSkelAnimFpsAddr)) WriteF32(kSkelAnimFpsAddr, eff_fps);
    if (mem::IsCommitted(kSkelAnimDtAddr)) WriteF32(kSkelAnimDtAddr, 1.0f / eff_fps);
    if (mem::IsCommitted(kSkelAnimStepAddr)) {
        W32(kSkelAnimStepAddr, uint32_t(std::clamp(std::lround(7680.0f / eff_fps), 64L, 384L)));
    }
}

}  // namespace

// Boot-time skeletal anim FPS setup: replace hardcoded 30.0f/25.0f with our target/active FPS
// so skeletal animations initialized before the first frame swap start at 0x80 (60fps) from frame 0.
X86_FUNC(sub_0001F930) {
    uint32_t arg_va = ctx.esp + 4u;
    if (mem::IsCommitted(arg_va + 4u)) {
        float orig = ReadF32(arg_va);
        if (std::isfinite(orig) && orig > 1.0f) {
            float target = g_sh4_fps_init ? g_sh4_eff_fps : DefaultTargetSh4Fps();
            WriteF32(arg_va, target);
            __imp__sub_0001F930(ctx, base);
            WriteF32(arg_va, orig);
            return;
        }
    }
    __imp__sub_0001F930(ctx, base);
}

// Skeletal animation crossfade blender (sub_00020F90(blend, duration_sec)):
// Native code divides by (duration_sec * 30.0f), snapping walk/turn/stop blends at 2x speed at 60fps.
// Temporarily scale duration_sec by (eff_fps / 30.0f) so blends last the exact real-time duration.
X86_FUNC(sub_00020F90) {
    uint32_t arg_va = ctx.esp + 8u;
    if (mem::IsCommitted(arg_va + 4u)) {
        float orig = ReadF32(arg_va);
        float eff  = g_sh4_fps_init ? g_sh4_eff_fps : DefaultTargetSh4Fps();
        float scale = eff / 30.0f;
        if (std::isfinite(orig) && orig != 0.0f && std::fabs(scale - 1.0f) > 0.01f) {
            WriteF32(arg_va, orig * scale);
            __imp__sub_00020F90(ctx, base);
            WriteF32(arg_va, orig);
            return;
        }
    }
    __imp__sub_00020F90(ctx, base);
}

// Widen SH4's camera frustum culling planes in widescreen (16:9 / Fill) on the HORIZONTAL axis:
// In SH4's camera struct (verified from sub_000235F0 & sub_00023F70):
//  - [cam + 0x40] is HORIZONTAL FOV (fov_x, rad) -> HALF_X = near * tan(fov_x / 2)
//  - [cam + 0x48] is HEIGHT / WIDTH (~0.75f)     -> HALF_Y = HALF_X * [cam + 0x48]
// Widen fov_x by `widen` and compensate [cam + 0x48] so left/right frustum planes expand while
// top/bottom planes stay intact (projection matrix in sub_000235F0 remains native 4:3 for Hor+).
X86_FUNC(sub_00023730) {
    uint32_t cam = ctx.eax;
    float widen = Sh4WidescreenCullScale();
    if (widen > 1.0f && cam && mem::IsCommitted(cam + 0x4Cu)) {
        float orig_fov    = ReadF32(cam + 0x40u);
        float orig_aspect = ReadF32(cam + 0x48u);
        if (std::isfinite(orig_fov) && orig_fov > 0.1f && orig_fov < 2.8f &&
            std::isfinite(orig_aspect) && orig_aspect > 0.2f && orig_aspect < 4.0f) {
            float half_tan = std::tan(orig_fov * 0.5f);
            float wide_fov = std::min(2.85f, 2.0f * std::atan(half_tan * widen));
            float wide_tan = std::tan(wide_fov * 0.5f);
            float comp_aspect = (wide_tan > 1e-4f) ? (orig_aspect * (half_tan / wide_tan)) : orig_aspect;
            WriteF32(cam + 0x40u, wide_fov);
            WriteF32(cam + 0x48u, comp_aspect);
            __imp__sub_00023730(ctx, base);
            WriteF32(cam + 0x40u, orig_fov);
            WriteF32(cam + 0x48u, orig_aspect);
            return;
        }
    }
    __imp__sub_00023730(ctx, base);
}

// Primary World / Room 302 stage block AABB frustum culler (0xFC030001 blocks, called by sub_00029A40/2B4A0):
// Copies the native 4:3 ViewProj from 0x00FB4EC0..0x00FB4EFF and culls blocks whose 8 AABB corners
// fall outside |clip_x| <= |clip_w|. Temporarily scale column 0 (0x00FB4EC0/D0/E0/F0) by 1/widen
// so side walls and ceiling corners in Room 302 never pop out into white void in 16:9 / 20:9 Fill!
X86_FUNC(sub_00029F20) {
    float widen = Sh4WidescreenCullScale();
    if (widen > 1.0f && mem::IsCommitted(kWorldVpMatAddr + 0x34u)) {
        float inv = 1.0f / widen;
        float m0 = ReadF32(kWorldVpMatAddr + 0x00u);
        float m1 = ReadF32(kWorldVpMatAddr + 0x10u);
        float m2 = ReadF32(kWorldVpMatAddr + 0x20u);
        float m3 = ReadF32(kWorldVpMatAddr + 0x30u);
        WriteF32(kWorldVpMatAddr + 0x00u, m0 * inv);
        WriteF32(kWorldVpMatAddr + 0x10u, m1 * inv);
        WriteF32(kWorldVpMatAddr + 0x20u, m2 * inv);
        WriteF32(kWorldVpMatAddr + 0x30u, m3 * inv);
        __imp__sub_00029F20(ctx, base);
        WriteF32(kWorldVpMatAddr + 0x00u, m0);
        WriteF32(kWorldVpMatAddr + 0x10u, m1);
        WriteF32(kWorldVpMatAddr + 0x20u, m2);
        WriteF32(kWorldVpMatAddr + 0x30u, m3);
        return;
    }
    __imp__sub_00029F20(ctx, base);
}

// Secondary Character/Prop model (0xFFFF0003) AABB frustum culler (called by sub_0002DA90):
// Reads exclusive CPU clip X-scale at [[0x00BA5FEC] + 0xE060]. Temporarily scale by 1/widen
// so room furniture, doors, and side characters stay rendered at ultrawide screen edges.
X86_FUNC(sub_0002E8D0) {
    float widen = Sh4WidescreenCullScale();
    if (widen > 1.0f && mem::IsCommitted(kModelCullCtxPtr + 4u)) {
        uint32_t mctx = R32(kModelCullCtxPtr);
        if (mctx && mem::IsCommitted(mctx + 0xE064u)) {
            float orig_sx = ReadF32(mctx + 0xE060u);
            if (std::isfinite(orig_sx) && orig_sx != 0.0f) {
                WriteF32(mctx + 0xE060u, orig_sx / widen);
                __imp__sub_0002E8D0(ctx, base);
                WriteF32(mctx + 0xE060u, orig_sx);
                return;
            }
        }
    }
    __imp__sub_0002E8D0(ctx, base);
}

X86_EXTERN_FUNC(__imp__sub_000FB600);
X86_EXTERN_FUNC(__imp__sub_000D0010);
X86_EXTERN_FUNC(__imp__sub_000D00F0);

namespace {
bool notebookFromOverlay = false;
bool loadAfterPlay = false;

// Run the guest's cdecl helpers on a copy; leave the interrupted call intact.
uint32_t NotebookCall(const X86Context& parent, uint8_t* base,
                      void (*fn)(X86Context&, uint8_t*), uint32_t arg = 0) {
    X86Context call = parent;
    call.esp -= 16;
    X86_MEM32(call.esp) = 0xDEADC0DEu;
    X86_MEM32(call.esp + 4) = arg;
    fn(call, base);
    return call.eax;
}
}  // namespace

X86_EXTERN_FUNC(__imp__sub_000345D0);
X86_EXTERN_FUNC(sub_00033FB0);
X86_EXTERN_FUNC(sub_001532C0);
X86_FUNC(sub_000345D0) {
    __imp__sub_000345D0(ctx, base);
    if (!loadAfterPlay) return;
    loadAfterPlay = false;
    // Same cleanup as the Start+Back soft reset at 340F4, followed by
    // the title dispatcher entry 4 (34370). Never resume the old tasks.
    if (R32(0xE49E60) != 0 || R32(0xE49E64) != 6 || R32(0xF9BFE0)) {
        LOGI("SH4: load cancelled during transition");
        return;
    }
    NotebookCall(ctx, base, sub_00033FB0);
    NotebookCall(ctx, base, sub_001532C0, 4);
    LOGI("SH4: native load menu");
}

// GameStatePlay checks menu input before updating the overlay. Use the same
// submode as the notebook, without fabricating a Room 302 event object.
X86_FUNC(sub_000FB600) {
    const auto caller = X86_MEM32(ctx.esp);
    __imp__sub_000FB600(ctx, base);
    const auto stage = R32(kStageIdAddr);
    const float hp = ReadF32(0xCB4FE8);  // PlayerHealAmount(0), 12CBF0
    const bool playable = hp > 0 && hp <= ReadF32(0xCB500C) && caller == 0xF27C6 && !notebookFromOverlay && ctx.eax == 0 &&
        stage > 0 && stage < 10 && R32(kCamPauseFlagAddr) == 0 &&
        R32(0xC91BAC) == 1 && !R32(0xC91BB0) && !R32(0xC91BB4) &&
        !R32(0xF9BFE0) && !R32(0xF9BFE4) && !R32(0xF9BFEC) &&
        R32(0xF80D60) == R32(0xF80D64) && std::isfinite(ReadF32(kHenryPosAddr));
    const auto action = br::save::Tick(playable);
    if (action == br::save::Action::None) return;
    if (action == br::save::Action::Load) {
        // Wait until the nested play dispatcher unwinds before soft reset.
        loadAfterPlay = true;
        return;
    }

    // Reset and menu creation each allocate one entry from the native task pool.
    unsigned freeTasks = 0;
    for (unsigned i = 0; i < 300 && freeTasks < 2; ++i) {
        if (!R32(0xDC9140 + i * 0x430 + 0x404)) ++freeTasks;
    }
    if (freeTasks < 2 || !NotebookCall(ctx, base, sub_000FB780)) {
        LOGI("Save Anywhere: SH4 notebook busy");
        return;
    }
    NotebookCall(ctx, base, sub_000D0090);
    NotebookCall(ctx, base, sub_00033D00);
    NotebookCall(ctx, base, sub_000D40A0, 0xD00F0);
    notebookFromOverlay = true;
    ctx.eax = 1;
    LOGI("Save Anywhere: SH4 normal notebook menu");
}

// The notebook background texture is room-local. Draw the native slot list
// over the fade elsewhere, without dereferencing an unloaded Room 302 sprite.
X86_FUNC(sub_000D0010) {
    if (notebookFromOverlay) {
        ctx.esp += 4;
        return;
    }
    __imp__sub_000D0010(ctx, base);
}

X86_FUNC(sub_000D00F0) {
    __imp__sub_000D00F0(ctx, base);
    if (notebookFromOverlay && X86_MEM8(0xBE7DF7)) {
        notebookFromOverlay = false;
        // Mirror the notebook event's completion and finish on save or cancel.
        WriteF32(0xBE7DF0, 0.0f);
        NotebookCall(ctx, base, sub_00033D10);
        NotebookCall(ctx, base, sub_000D03D0);
    }
}

// Sync SH4 frame delta-time rate on every main swap so 60/90 FPS runs at 100% real-time speed
X86_FUNC(sub_00157B10) {
    UpdateSh4TickRate();
    __imp__sub_00157B10(ctx, base);
}

// Normal gameplay camera commit: applies Custom FOV + Free Over-The-Shoulder TPP Camera in Otherworld
X86_FUNC(sub_000F2600) {
    const auto& cfg = br::config::Current();
    const uint32_t stage = mem::IsCommitted(kStageIdAddr) ? R32(kStageIdAddr) : 0;
    const uint32_t paused = mem::IsCommitted(kCamPauseFlagAddr) ? R32(kCamPauseFlagAddr) : 1;

    // 1. Custom vertical FOV (works in Classic, Room 302 FPV, and Free OTS TPP)
    constexpr float kDegToRad = 3.14159265f / 180.0f;
    if (cfg.camera_fov > 0 && mem::IsCommitted(kCamFovAddr)) {
        float fov_deg = std::clamp(float(cfg.camera_fov), 40.0f, 100.0f);
        WriteF32(kCamFovAddr, fov_deg * kDegToRad);
    }

    // Keep both Room 302 timelines in native first person.
    const bool allow_ots = cfg.camera_mode == 1 && stage >= 2 && stage <= 9 && !paused &&
        !R32(0xF9BFE0) && !R32(0xF9BFE4) && !R32(0xF9BFEC) && !R32(0xC91BB4) &&
        R32(0xC91BAC) && !notebookFromOverlay;
    if (!allow_ots) {
        g_ots.active = false;
        // Enable touch-swipe -> Right Stick in BOTH Room 302 FPV AND all Otherworld Third-Person stages
        // so swiping the right screen smoothly rotates/pans SH4's native camera everywhere!
        br::pad::SetSwipeToRightStick(true);
        __imp__sub_000F2600(ctx, base);
        return;
    }

    float px = ReadF32(kHenryPosAddr + 0);
    float py = ReadF32(kHenryPosAddr + 4);
    float pz = ReadF32(kHenryPosAddr + 8);
    float hyaw = ReadF32(kHenryYawAddr);

    if (!std::isfinite(hyaw) || std::fabs(hyaw) > 1000.0f || !std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
        (std::fabs(px) < 1e-3f && std::fabs(py) < 1e-3f && std::fabs(pz) < 1e-3f)) {
        g_ots.active = false;
        br::pad::SetSwipeToRightStick(true);
        __imp__sub_000F2600(ctx, base);
        return;
    }

    br::pad::SetSwipeToRightStick(false);
    auto now = std::chrono::steady_clock::now();
    float dt = g_ots.active ? std::chrono::duration<float>(now - g_ots.last_tp).count() : 0.016f;
    g_ots.last_tp = now;
    dt = std::clamp(dt, 0.001f, 0.06f);

    // Re-initialize behind Henry on first frame or room teleport
    float jump = std::sqrt((px - g_ots.last_px) * (px - g_ots.last_px) +
                           (py - g_ots.last_py) * (py - g_ots.last_py) +
                           (pz - g_ots.last_pz) * (pz - g_ots.last_pz));
    const bool reset = !g_ots.active || g_ots.last_stage != stage || jump > 2500.0f;
    const float travel = std::hypot(px - g_ots.last_px, pz - g_ots.last_pz);
    if (reset) {
        g_ots.look_hold = 0.0f;
        g_ots.active = true;
        g_ots.last_stage = stage;
        g_ots.yaw = WrapAngle(hyaw);
        g_ots.pitch = 0.14f;
        g_ots.smooth_dist = 1120.0f;
        g_ots.hold_timer = 0.0f;
    }
    g_ots.last_px = px; g_ots.last_py = py; g_ots.last_pz = pz;

    // Consume right-side touch swipe & right stick
    float tdx = 0.0f, tdy = 0.0f, rx = 0.0f, ry = 0.0f;
    bool l2_center = false;
    br::pad::ConsumeCameraInput(tdx, tdy, rx, ry, l2_center);

    constexpr float kTouchYawSens   = 0.0046f;
    constexpr float kTouchPitchSens = 0.0036f;
    constexpr float kStickYawSpeed  = 2.6f;
    constexpr float kStickPitchSpeed = 1.8f;
    g_ots.yaw   = WrapAngle(g_ots.yaw - tdx * kTouchYawSens - rx * kStickYawSpeed * dt);
    g_ots.pitch = std::clamp(g_ots.pitch + tdy * kTouchPitchSens + ry * kStickPitchSpeed * dt, -0.45f, 0.72f);

    const bool manual = std::hypot(tdx, tdy) > 0.5f || std::hypot(rx, ry) > 0.10f;
    g_ots.look_hold = manual ? 1.2f : std::max(0.0f, g_ots.look_hold - dt);
    if (l2_center && !manual) {
        float diff = WrapAngle(hyaw - g_ots.yaw);
        g_ots.yaw = WrapAngle(g_ots.yaw + diff * std::min(1.0f, dt * 11.0f));
        g_ots.pitch += (0.14f - g_ots.pitch) * std::min(1.0f, dt * 10.0f);
    } else if (cfg.camera_follow && !reset && g_ots.look_hold == 0.0f && travel > 120.0f * dt) {
        float turn = WrapAngle(hyaw - g_ots.yaw) * (1.0f - std::exp(-4.0f * dt));
        g_ots.yaw = WrapAngle(g_ots.yaw + std::clamp(turn, -2.8f * dt, 2.8f * dt));
        g_ots.pitch += (0.14f - g_ots.pitch) * (1.0f - std::exp(-1.8f * dt));
    }

    // SH4 coordinate system: -Y is UP, units in millimeters (~1700 mm Henry height)
    constexpr float kShoulderHeight = 1420.0f;
    constexpr float kBaseDist       = 1120.0f;
    constexpr float kMinDist        = 340.0f;
    constexpr float kRightOffset    = 280.0f;

    float cy = std::cos(g_ots.yaw), sy = std::sin(g_ots.yaw);
    float cp = std::cos(g_ots.pitch), sp = std::sin(g_ots.pitch);

    // Camera forward vector looking in direction (yaw, pitch)
    Vec3 fwd = Normalize({sy * cp, sp, cy * cp});
    Vec3 world_up = {0.0f, -1.0f, 0.0f};
    Vec3 right = Normalize(Cross(world_up, fwd));

    // Shoulder pivot slightly to the right of Henry (note SH4 right = cross((0,-1,0), fwd) points to screen-left in LH,
    // so screen-right is -right)
    Vec3 pivot = {
        px - right.x * kRightOffset,
        py - kShoulderHeight,
        pz - right.z * kRightOffset
    };

    // Wall collision guard using SH4's native sub_001035E0 along the boom (with hysteresis anti-jitter)
    float want_dist = kBaseDist;
    for (int i = 1; i <= 4; ++i) {
        float d = kMinDist + (kBaseDist - kMinDist) * (float(i) / 4.0f);
        Vec3 test_pt = {pivot.x - fwd.x * d, pivot.y - fwd.y * d, pivot.z - fwd.z * d};
        Vec3 push{};
        if (TestSh4Wall(ctx, base, test_pt, push)) {
            want_dist = std::max(kMinDist, d - 220.0f);
            break;
        }
    }

    if (want_dist < g_ots.smooth_dist - 10.0f) {
        g_ots.smooth_dist += (want_dist - g_ots.smooth_dist) * std::min(1.0f, dt * 22.0f);
        g_ots.hold_timer = 0.24f;
    } else if (g_ots.hold_timer > 0.0f) {
        g_ots.hold_timer = std::max(0.0f, g_ots.hold_timer - dt);
    } else {
        g_ots.smooth_dist += (want_dist - g_ots.smooth_dist) * std::min(1.0f, dt * 5.5f);
    }

    Vec3 eye = {
        pivot.x - fwd.x * g_ots.smooth_dist,
        pivot.y - fwd.y * g_ots.smooth_dist,
        pivot.z - fwd.z * g_ots.smooth_dist
    };

    // Re-orthonormalize SH4 camera basis: row0=Right, row1=Up=cross(Fwd,Right), row2=Fwd, row3=Eye
    Vec3 f_dir = Normalize({pivot.x - eye.x, pivot.y - eye.y, pivot.z - eye.z});
    Vec3 r_dir = Normalize(Cross(world_up, f_dir));
    Vec3 u_dir = Normalize(Cross(f_dir, r_dir));

    // Write 4x4 row-major world matrix directly into 0x00F9BF34
    WriteF32(kCamWorldMatAddr + 0x00, r_dir.x); WriteF32(kCamWorldMatAddr + 0x04, r_dir.y);
    WriteF32(kCamWorldMatAddr + 0x08, r_dir.z); WriteF32(kCamWorldMatAddr + 0x0C, 0.0f);

    WriteF32(kCamWorldMatAddr + 0x10, u_dir.x); WriteF32(kCamWorldMatAddr + 0x14, u_dir.y);
    WriteF32(kCamWorldMatAddr + 0x18, u_dir.z); WriteF32(kCamWorldMatAddr + 0x1C, 0.0f);

    WriteF32(kCamWorldMatAddr + 0x20, f_dir.x); WriteF32(kCamWorldMatAddr + 0x24, f_dir.y);
    WriteF32(kCamWorldMatAddr + 0x28, f_dir.z); WriteF32(kCamWorldMatAddr + 0x2C, 0.0f);

    WriteF32(kCamWorldMatAddr + 0x30, eye.x);   WriteF32(kCamWorldMatAddr + 0x34, eye.y);
    WriteF32(kCamWorldMatAddr + 0x38, eye.z);   WriteF32(kCamWorldMatAddr + 0x3C, 1.0f);

    // Comfortable default OTS FOV (50 deg vFOV) unless user picked custom FOV
    if (cfg.camera_fov == 0 && mem::IsCommitted(kCamFovAddr)) {
        WriteF32(kCamFovAddr, 50.0f * kDegToRad);
    }

    __imp__sub_000F2600(ctx, base);
}

// The task dispatcher can run this callback during load, before FCC40
// initializes the active player via 12CD60. Leave initialization to the guest.
bool Sh4PlayerUnavailable(X86Context&, uint8_t* base) {
    static thread_local bool waiting = false;
    const bool missing = X86_MEM32(0xF9BFCC) == 0;
    if (waiting != missing) {
        LOGI("SH4: player task %s", missing ? "waiting for initialization" : "resumed");
        waiting = missing;
    }
    return missing;
}
