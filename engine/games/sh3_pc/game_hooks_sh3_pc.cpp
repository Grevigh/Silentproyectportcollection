// Silent Hill 3 (PC, Windows PE32) game descriptor and runtime hooks.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "app/app.h"
#include "core/config.h"
#include "core/log.h"
#include "core/perf_hint.h"
#include "core/runtime_host.h"
#include "core/input.h"
#include "input/pad_hub.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "win32/win32_bridge.h"
#include "x86_recomp_shared.h"

X86_EXTERN_FUNC(__imp__sub_0063B6AA);
X86_EXTERN_FUNC(__imp__sub_0041B2C0);
X86_EXTERN_FUNC(__imp__sub_0060DA50);
// SH3 Over-The-Shoulder / Free TPP Camera Hooks (verified against sh3.exe & generated/sh3_pc)
X86_EXTERN_FUNC(__imp__sub_004A17C0);  // PlayerUpdate
X86_EXTERN_FUNC(__imp__sub_004A0BD0);  // CameraCommit (called from cameraTail 0x00471860 -> ret 0x0047186A)
X86_EXTERN_FUNC(__imp__sub_004718B0);  // SetCameraMatrix(int parent, const float* matrix)
X86_EXTERN_FUNC(__imp__sub_004A0F20);  // SetProjection(float h)
X86_EXTERN_FUNC(__imp__sub_004B1A10);  // SegmentQuery(int* result, void* ignore, const float* from, const float* to, int mask)
X86_EXTERN_FUNC(__imp__sub_0060CC90);  // ControlType() -> uint8_t (1 = 2D camera-relative)
X86_EXTERN_FUNC(__imp__sub_00472E40);  // CameraCutLatch check in sub_004D3A50 (2D heading)
X86_EXTERN_FUNC(__imp__sub_0060BAF0);  // atan2f in sub_004D3A50 (2D heading)
X86_EXTERN_FUNC(__imp__sub_0046EEA0);  // SelectTarget(float* player, float* aimPoint)
X86_EXTERN_FUNC(__imp__sub_004D4700);  // FaceTarget(int useAimPoint)
X86_EXTERN_FUNC(__imp__sub_00490690);  // Soft Shadow render pass (native early-out on [0x008E2B88]==0)
X86_EXTERN_FUNC(__imp__sub_00491320);  // Soft Shadow composite pass 1
X86_EXTERN_FUNC(__imp__sub_004913C0);  // Soft Shadow composite pass 2
X86_EXTERN_FUNC(__imp__sub_0042BC50);  // Screen Filter / Noise Effect dispatcher ([0x0072D277] enable, [0x0072D270] mode)
X86_EXTERN_FUNC(__imp__sub_00436180);  // Per-frame CPU DXT3 Film Grain texture generator (LockRect + LCG)
X86_EXTERN_FUNC(__imp__sub_0043AB80);  // 3D Projection ScaleX (Hor+ true widescreen, no horizontal stretching)
X86_EXTERN_FUNC(__imp__sub_00600920);  // Mouse input poll (GetCursorPos + GetKeyState -> 0x070E63F8..6420)
X86_EXTERN_FUNC(__imp__sub_00600B30);  // Enable clickable mouse cursor hitboxes ([0x070E641A] = 1)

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
    // Clamp to SH3's Verlet hair/cloth stability envelope [1/120 .. 1/42] (~23.8ms max) and
    // tightly rate-limit frame-to-frame dt deltas (0.90x..1.12x) so Heather's hair springs NEVER
    // stretch or explode when sprinting during FPS dips!
    double clamped_dt = std::clamp(raw_dt, 1.0 / 120.0, 1.0 / 42.0);
    double prev_dt = g_sh3_custom_dt_valid ? double(g_sh3_last_dt_sec) : clamped_dt;
    double bounded_dt = std::clamp(clamped_dt, prev_dt * 0.90, prev_dt * 1.12);
    double smooth_dt = 0.50 * prev_dt + 0.50 * bounded_dt;
    g_sh3_last_dt_sec = static_cast<float>(std::clamp(smooth_dt, 1.0 / 120.0, 1.0 / 42.0));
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
// 42-120 FPS runs at smooth 1.0x real-time speed without integer 1/2-tick jitter or hair/cloth stretching.
X86_FUNC(sub_0060DA50) {
    __imp__sub_0060DA50(ctx, base);
    const uint32_t fps_cap = br::config::Current().fps_limit;
    if (!g_sh3_custom_dt_valid || (fps_cap > 0u && fps_cap < 60u)) return;
    if (!mem::IsCommitted(0x070E67A4u) || !mem::IsCommitted(0x070E67C4u)) return;
    if (kernel::R32(0x070E67A4u) == 0u) return;  // paused / debug step

    float orig_ticks_f = BitsFloat(kernel::R32(0x070E67A8u));
    float orig_dt = BitsFloat(kernel::R32(0x070E67ACu));
    float hz = (orig_ticks_f > 0.5f && (orig_dt / orig_ticks_f) > 0.018f) ? 50.0f : 60.0f;

    float dt = std::clamp(g_sh3_last_dt_sec, 1.0f / 120.0f, 1.0f / 42.0f);
    float ticks_f = dt * hz;
    float fps_f = 1.0f / dt;
    // Keep integer tick globals (0x070E67A4 / 0x070E67C0) synced at 1 tick when dt < 25ms so
    // Heather's cloth/hair solver never desyncs between 1-tick and 2-tick substep intervals!
    uint32_t whole = (ticks_f >= 1.75f) ? 2u : 1u;
    kernel::W32(0x070E67A4u, whole);
    kernel::W32(0x070E67C0u, whole);
    kernel::W32(0x070E67A8u, FloatBits(ticks_f));
    kernel::W32(0x070E67B4u, FloatBits(ticks_f));
    kernel::W32(0x070E67ACu, FloatBits(dt));
    kernel::W32(0x070E67C4u, FloatBits(fps_f));
}

// ============================================================================
// Crash guards: Display Options viewport getters (0x004168E0 / 0x004168F0)
// Prevent divide-by-zero at 0x00600A25 / 0x00600A39 if [0x72C780]/[0x72C784] == 0.
// ============================================================================
// Options can submit 120x480 when applying an unrelated effect. Reject it
// before the setter updates both viewport copies and schedules a D3D reset.
X86_EXTERN_FUNC(__imp__sub_00416AE0);
X86_FUNC(sub_00416AE0) {
    const uint32_t w = X86_MEM32(ctx.esp + 4u), h = X86_MEM32(ctx.esp + 8u);
    if (w < 320 || h < 240) {
        const uint32_t old_w = X86_MEM32(0x72C780u), old_h = X86_MEM32(0x72C784u);
        const bool valid = old_w >= 320 && old_h >= 240;
        LOGW("SH3 Options: invalid mode %ux%u, using %ux%u", w, h,
             valid ? old_w : 640u, valid ? old_h : 480u);
        X86_MEM32(ctx.esp + 4u) = valid ? old_w : 640u;
        X86_MEM32(ctx.esp + 8u) = valid ? old_h : 480u;
    }
    __imp__sub_00416AE0(ctx, base);
}

X86_FUNC(sub_004168E0) {
    uint32_t w = X86_MEM32(0x72C780u);
    ctx.eax = w ? w : 640u;
    ctx.esp += 4u;
}

X86_FUNC(sub_004168F0) {
    uint32_t h = X86_MEM32(0x72C784u);
    ctx.eax = h ? h : 480u;
    ctx.esp += 4u;
}

// ============================================================================
// Native ARM64 NEON / C++ Overrides for SH3's Hottest Emulated x87 & CRT Paths
// ============================================================================
namespace {

inline void NativeMatMul(float* dst, const float* a, const float* b) {
    float r[16];
#if defined(__aarch64__)
    float32x4_t b0 = vld1q_f32(b + 0);
    float32x4_t b1 = vld1q_f32(b + 4);
    float32x4_t b2 = vld1q_f32(b + 8);
    float32x4_t b3 = vld1q_f32(b + 12);
    for (int i = 0; i < 4; ++i) {
        float32x4_t ai = vld1q_f32(a + i * 4);
        float32x4_t acc = vmulq_laneq_f32(b0, ai, 0);
        acc = vfmaq_laneq_f32(acc, b1, ai, 1);
        acc = vfmaq_laneq_f32(acc, b2, ai, 2);
        acc = vfmaq_laneq_f32(acc, b3, ai, 3);
        vst1q_f32(r + i * 4, acc);
    }
#else
    for (int i = 0; i < 4; ++i) {
        const float* ai = a + i * 4;
        for (int j = 0; j < 4; ++j) {
            r[i * 4 + j] = ai[0] * b[j] + ai[1] * b[4 + j] + ai[2] * b[8 + j] + ai[3] * b[12 + j];
        }
    }
#endif
    std::memcpy(dst, r, sizeof(r));
}

inline void NativeMatMulTranspose(float* dst, const float* a, const float* b) {
    float r[16];
#if defined(__aarch64__)
    float32x4_t b0 = vld1q_f32(b + 0);
    float32x4_t b1 = vld1q_f32(b + 4);
    float32x4_t b2 = vld1q_f32(b + 8);
    float32x4_t b3 = vld1q_f32(b + 12);
    float32x4_t row[4];
    for (int i = 0; i < 4; ++i) {
        float32x4_t ai = vld1q_f32(a + i * 4);
        float32x4_t acc = vmulq_laneq_f32(b0, ai, 0);
        acc = vfmaq_laneq_f32(acc, b1, ai, 1);
        acc = vfmaq_laneq_f32(acc, b2, ai, 2);
        acc = vfmaq_laneq_f32(acc, b3, ai, 3);
        row[i] = acc;
    }
    float32x4x2_t t0 = vtrnq_f32(row[0], row[1]);
    float32x4x2_t t1 = vtrnq_f32(row[2], row[3]);
    vst1q_f32(r + 0, vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0])));
    vst1q_f32(r + 4, vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1])));
    vst1q_f32(r + 8, vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0])));
    vst1q_f32(r + 12, vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1])));
#else
    for (int i = 0; i < 4; ++i) {
        const float* ai = a + i * 4;
        for (int j = 0; j < 4; ++j) {
            r[j * 4 + i] = ai[0] * b[j] + ai[1] * b[4 + j] + ai[2] * b[8 + j] + ai[3] * b[12 + j];
        }
    }
#endif
    std::memcpy(dst, r, sizeof(r));
}

inline void NativeMatTranspose(float* dst, const float* m) {
    float r[16];
#if defined(__aarch64__)
    float32x4_t r0 = vld1q_f32(m + 0);
    float32x4_t r1 = vld1q_f32(m + 4);
    float32x4_t r2 = vld1q_f32(m + 8);
    float32x4_t r3 = vld1q_f32(m + 12);
    float32x4x2_t t0 = vtrnq_f32(r0, r1);
    float32x4x2_t t1 = vtrnq_f32(r2, r3);
    vst1q_f32(r + 0, vcombine_f32(vget_low_f32(t0.val[0]), vget_low_f32(t1.val[0])));
    vst1q_f32(r + 4, vcombine_f32(vget_low_f32(t0.val[1]), vget_low_f32(t1.val[1])));
    vst1q_f32(r + 8, vcombine_f32(vget_high_f32(t0.val[0]), vget_high_f32(t1.val[0])));
    vst1q_f32(r + 12, vcombine_f32(vget_high_f32(t0.val[1]), vget_high_f32(t1.val[1])));
#else
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = m[j * 4 + i];
#endif
    std::memcpy(dst, r, sizeof(r));
}

inline void NativeVec4Transform(float* dst, const float* v, const float* m) {
    float r[4];
#if defined(__aarch64__)
    float32x4_t vv = vld1q_f32(v);
    float32x4_t acc = vmulq_laneq_f32(vld1q_f32(m + 0), vv, 0);
    acc = vfmaq_laneq_f32(acc, vld1q_f32(m + 4), vv, 1);
    acc = vfmaq_laneq_f32(acc, vld1q_f32(m + 8), vv, 2);
    acc = vfmaq_laneq_f32(acc, vld1q_f32(m + 12), vv, 3);
    vst1q_f32(r, acc);
#else
    float x = v[0], y = v[1], z = v[2], w = v[3];
    for (int j = 0; j < 4; ++j) r[j] = x * m[j] + y * m[4 + j] + z * m[8 + j] + w * m[12 + j];
#endif
    std::memcpy(dst, r, sizeof(r));
}

inline void NativeVec3Transform(float* dst, const float* v, const float* m) {
    float r[4];
    float x = v[0], y = v[1], z = v[2];
#if defined(__aarch64__)
    float32x4_t acc = vld1q_f32(m + 12);
    acc = vfmaq_n_f32(acc, vld1q_f32(m + 0), x);
    acc = vfmaq_n_f32(acc, vld1q_f32(m + 4), y);
    acc = vfmaq_n_f32(acc, vld1q_f32(m + 8), z);
    vst1q_f32(r, acc);
#else
    for (int j = 0; j < 4; ++j) r[j] = x * m[j] + y * m[4 + j] + z * m[8 + j] + m[12 + j];
#endif
    std::memcpy(dst, r, sizeof(r));
}

inline void NativeVec3TransformNormal(float* dst, const float* v, const float* m) {
    float r[3];
    float x = v[0], y = v[1], z = v[2];
#if defined(__aarch64__)
    float32x4_t acc = vmulq_n_f32(vld1q_f32(m + 0), x);
    acc = vfmaq_n_f32(acc, vld1q_f32(m + 4), y);
    acc = vfmaq_n_f32(acc, vld1q_f32(m + 8), z);
    float tmp[4];
    vst1q_f32(tmp, acc);
    r[0] = tmp[0]; r[1] = tmp[1]; r[2] = tmp[2];
#else
    r[0] = x * m[0] + y * m[4] + z * m[8];
    r[1] = x * m[1] + y * m[5] + z * m[9];
    r[2] = x * m[2] + y * m[6] + z * m[10];
#endif
    std::memcpy(dst, r, sizeof(r));
}

inline bool NativeMatInverse(float* dst, float* out_det, const float* mf) {
    double m[16];
    for (int i = 0; i < 16; ++i) m[i] = double(mf[i]);
    double inv[16];
    inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];

    inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];

    inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
    inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
    inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];

    inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
    inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
    inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];

    double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (out_det) *out_det = float(det);
    float inv_det = float(1.0 / det);
    if (!std::isfinite(inv_det)) return false;
    float r[16];
    for (int i = 0; i < 16; ++i) r[i] = float(inv[i] * double(inv_det));
    std::memcpy(dst, r, sizeof(r));
    return true;
}

}  // namespace

// _ftol (1,439 call sites): pop x87 st(0), truncate toward zero to signed 64-bit in edx:eax
X86_FUNC(sub_00662C40) {
    double v = X87_ST(0);
    x87_pop(ctx);
    int64_t r;
    if (v >= -9223372036854775808.0 && v < 9223372036854775808.0) {
        r = static_cast<int64_t>(v);
    } else {
        r = INT64_MIN;
    }
    ctx.eax = static_cast<uint32_t>(static_cast<uint64_t>(r));
    ctx.edx = static_cast<uint32_t>(static_cast<uint64_t>(r) >> 32);
    ctx.esp += 4u;
}

// 16-byte vector/quaternion copy helpers (1,594 call sites combined, cdecl: dst=[esp+4], src=[esp+8])
X86_FUNC(sub_0060BF30) {
    uint32_t dst = X86_MEM32(ctx.esp + 4u);
    uint32_t src = X86_MEM32(ctx.esp + 8u);
    std::memcpy(base + dst, base + src, 16);
    ctx.esp += 4u;
}

X86_FUNC(sub_00678050) {
    uint32_t dst = X86_MEM32(ctx.esp + 4u);
    uint32_t src = X86_MEM32(ctx.esp + 8u);
    std::memcpy(base + dst, base + src, 16);
    ctx.esp += 4u;
}

// D3DXVec4Transform(pOut, pV, pM) — stdcall, ret 0x0C
X86_FUNC(sub_0062ADE6) {
    uint32_t pOut = X86_MEM32(ctx.esp + 4u);
    uint32_t pV   = X86_MEM32(ctx.esp + 8u);
    uint32_t pM   = X86_MEM32(ctx.esp + 12u);
    float v[4], m[16], r[4];
    std::memcpy(v, base + pV, sizeof(v));
    std::memcpy(m, base + pM, sizeof(m));
    NativeVec4Transform(r, v, m);
    std::memcpy(base + pOut, r, sizeof(r));
    ctx.eax = pOut;
    ctx.esp += 16u;
}
X86_FUNC(sub_0062ADE0) { sub_0062ADE6(ctx, base); }

// D3DXMatrixMultiply(pOut, pM1, pM2) — stdcall, ret 0x0C
X86_FUNC(sub_0062AFA2) {
    uint32_t pOut = X86_MEM32(ctx.esp + 4u);
    uint32_t pM1  = X86_MEM32(ctx.esp + 8u);
    uint32_t pM2  = X86_MEM32(ctx.esp + 12u);
    float m1[16], m2[16], r[16];
    std::memcpy(m1, base + pM1, sizeof(m1));
    std::memcpy(m2, base + pM2, sizeof(m2));
    NativeMatMul(r, m1, m2);
    std::memcpy(base + pOut, r, sizeof(r));
    ctx.eax = pOut;
    ctx.esp += 16u;
}
X86_FUNC(sub_0062AF9C) { sub_0062AFA2(ctx, base); }

// D3DXMatrixMultiplyTranspose(pOut, pM1, pM2) — stdcall, ret 0x0C
X86_FUNC(sub_0062B26B) {
    uint32_t pOut = X86_MEM32(ctx.esp + 4u);
    uint32_t pM1  = X86_MEM32(ctx.esp + 8u);
    uint32_t pM2  = X86_MEM32(ctx.esp + 12u);
    float m1[16], m2[16], r[16];
    std::memcpy(m1, base + pM1, sizeof(m1));
    std::memcpy(m2, base + pM2, sizeof(m2));
    NativeMatMulTranspose(r, m1, m2);
    std::memcpy(base + pOut, r, sizeof(r));
    ctx.eax = pOut;
    ctx.esp += 16u;
}
X86_FUNC(sub_0062B265) { sub_0062B26B(ctx, base); }

// D3DXMatrixTranspose(pOut, pM) — stdcall, ret 0x08
X86_FUNC(sub_0062B1EB) {
    uint32_t pOut = X86_MEM32(ctx.esp + 4u);
    uint32_t pM   = X86_MEM32(ctx.esp + 8u);
    float m[16], r[16];
    std::memcpy(m, base + pM, sizeof(m));
    NativeMatTranspose(r, m);
    std::memcpy(base + pOut, r, sizeof(r));
    ctx.eax = pOut;
    ctx.esp += 12u;
}
X86_FUNC(sub_0062B1E5) { sub_0062B1EB(ctx, base); }

// D3DXVec3TransformNormal(pOut, pV, pM) — stdcall, ret 0x0C
X86_FUNC(sub_0062A8A3) {
    uint32_t pOut = X86_MEM32(ctx.esp + 4u);
    uint32_t pV   = X86_MEM32(ctx.esp + 8u);
    uint32_t pM   = X86_MEM32(ctx.esp + 12u);
    float v[3], m[16], r[3];
    std::memcpy(v, base + pV, sizeof(v));
    std::memcpy(m, base + pM, sizeof(m));
    NativeVec3TransformNormal(r, v, m);
    std::memcpy(base + pOut, r, sizeof(r));
    ctx.eax = pOut;
    ctx.esp += 16u;
}
X86_FUNC(sub_0062A89D) { sub_0062A8A3(ctx, base); }

// D3DXVec3Transform(pOut, pV, pM) — 3-float in (w=1) -> 4-float out, stdcall, ret 0x0C
X86_FUNC(sub_0062D749) {
    uint32_t pOut = X86_MEM32(ctx.esp + 4u);
    uint32_t pV   = X86_MEM32(ctx.esp + 8u);
    uint32_t pM   = X86_MEM32(ctx.esp + 12u);
    float v[3], m[16], r[4];
    std::memcpy(v, base + pV, sizeof(v));
    std::memcpy(m, base + pM, sizeof(m));
    NativeVec3Transform(r, v, m);
    std::memcpy(base + pOut, r, sizeof(r));
    ctx.eax = pOut;
    ctx.esp += 16u;
}

// D3DXMatrixInverse(pOut, pDeterminant, pM) — stdcall, ret 0x0C
X86_FUNC(sub_0062B4B4) {
    uint32_t pOut = X86_MEM32(ctx.esp + 4u);
    uint32_t pDet = X86_MEM32(ctx.esp + 8u);
    uint32_t pM   = X86_MEM32(ctx.esp + 12u);
    float m[16], r[16], det = 0.0f;
    std::memcpy(m, base + pM, sizeof(m));
    bool ok = NativeMatInverse(r, pDet ? &det : nullptr, m);
    if (pDet) std::memcpy(base + pDet, &det, sizeof(det));
    if (ok) {
        std::memcpy(base + pOut, r, sizeof(r));
        ctx.eax = pOut;
    } else {
        ctx.eax = 0u;
    }
    ctx.esp += 16u;
}
X86_FUNC(sub_0062B4AE) { sub_0062B4B4(ctx, base); }

// ============================================================================
// Silent Hill 3 Over-The-Shoulder / Free TPP Camera Hook (360° Touch Swipe + Right Stick)
// Modeled on SilentHill3.FusionFix (Camera.ixx) & adapted for Android touch/gamepad UX:
//  - Respects br::config::Current().camera_mode (1 = Free TPP OTS, 0 = Classic Fixed)
//    and br::config::Current().camera_fov (0 = default 60° vFOV / 50° aim, or 45..95° custom)
//  - Auto-disables during cutscenes, scripted cameras, events, pause/menus, and death
//  - 5-ray native SH3 SegmentQuery wall collision (mask 0x103E) + shoulder wall-check
//  - Camera-relative 2D movement (ControlType + heading reference override)
//  - Center-screen target priority (SelectTarget) + camera-aligned aiming (FaceTarget)
// ============================================================================
namespace {

constexpr float kSh3Pi         = 3.14159265f;
constexpr float kSh3Metre      = 500.0f;
constexpr float kSh3RestPitch  = -0.10f;  // slightly looking down (Y points down in SH3)

// Verified SH3 PC (sh3.exe) global addresses
constexpr uint32_t kSh3PlayerPtrAddr       = 0x0712C100u;  // float* (pos[0..2], yaw=[5], hp=+0x180)
constexpr uint32_t kSh3PlayerDtAddr        = 0x0712C108u;  // float
constexpr uint32_t kSh3HeadingRefAddr      = 0x0712C12Cu;  // float[2]
constexpr uint32_t kSh3HeadingSlotAddr     = 0x0712C134u;  // uint8_t[2]
constexpr uint32_t kSh3LockedTargetAddr    = 0x0712C5A8u;  // int32_t
constexpr uint32_t kSh3AimingAddr          = 0x0712C650u;  // uint8_t
constexpr uint32_t kSh3ProjDistAddr        = 0x0712C720u;  // float
constexpr uint32_t kSh3CameraModeAddr      = 0x0712C750u;  // int32_t
constexpr uint32_t kSh3CameraFlagsAddr     = 0x0711A608u;  // uint32_t
constexpr uint32_t kSh3RenderModeAddr      = 0x0081FAB5u;  // uint8_t
constexpr uint32_t kSh3EventIdAddr         = 0x00BA9768u;  // int32_t
constexpr uint32_t kSh3PauseActiveAddr     = 0x00BCC218u;  // uint8_t
constexpr uint32_t kSh3AimCandidatesAddr   = 0x0089E3C8u;  // AimCandidate[20], stride 20 bytes
constexpr uint32_t kSh3AimCandidateCntAddr = 0x0089E558u;  // int32_t (count = 20 - val)

struct Sh3OtsCameraState {
    bool  player_ticked    = false;
    bool  active           = false;
    bool  have_orbit       = false;
    bool  prev_l2          = false;
    int   inactive_frames  = 1000;
    float yaw              = 0.0f;
    float pitch            = kSh3RestPitch;
    float current_dist     = 0.0f;
    float current_shoulder = 0.0f;
    float current_height   = 0.0f;
    float current_zoom     = 1.0f;
    float collision_dist   = 0.0f;
    float recentre_time    = 0.0f;
    float look_hold        = 0.0f;
    float forward_x        = 0.0f;
    float forward_z        = 1.0f;
    float game_projection  = 448.0f;
    float last_px          = 0.0f;
    float last_pz          = 0.0f;
    uint32_t scratch_va    = 0u;
};
Sh3OtsCameraState g_sh3_ots;

inline float Sh3ReadF32(uint32_t va) {
    return BitsFloat(kernel::R32(va));
}
inline void Sh3WriteF32(uint32_t va, float v) {
    kernel::W32(va, FloatBits(v));
}
inline uint8_t Sh3ReadU8(uint32_t va) {
    return *static_cast<const uint8_t*>(kernel::HostPtr(va));
}
inline void Sh3WriteU8(uint32_t va, uint8_t v) {
    *static_cast<uint8_t*>(kernel::HostPtr(va)) = v;
}
inline float Sh3WrapAngle(float a) {
    while (a >  kSh3Pi) a -= 2.0f * kSh3Pi;
    while (a < -kSh3Pi) a += 2.0f * kSh3Pi;
    return a;
}
inline float Sh3Approach(float current, float target, float rate, float dt) {
    return target + (current - target) * std::exp(-rate * dt);
}

inline uint32_t Sh3GetPlayerVa() {
    if (!mem::IsCommitted(kSh3PlayerPtrAddr)) return 0u;
    uint32_t p = kernel::R32(kSh3PlayerPtrAddr);
    if (!p || !mem::IsCommitted(p + 0x184u)) return 0u;
    return p;
}

inline bool Sh3EnsureScratch() {
    if (!g_sh3_ots.scratch_va) {
        g_sh3_ots.scratch_va = mem::AllocSystem(256u);
    }
    return g_sh3_ots.scratch_va != 0u;
}

// Call SH3's cdecl SetCameraMatrix(0, matrix) on a safe isolated guest stack copy
void Sh3CallSetCameraMatrix(const X86Context& parent_ctx, uint8_t* base, const float matrix[16]) {
    if (!Sh3EnsureScratch()) return;
    uint32_t mat_va = g_sh3_ots.scratch_va;  // +0x00 (64 bytes)
    std::memcpy(base + mat_va, matrix, 64);

    X86Context c = parent_ctx;
    c.esp = (parent_ctx.esp - 64u) & ~15u;
    kernel::W32(c.esp + 0u, 0xDEADC0DEu);
    kernel::W32(c.esp + 4u, 0u);
    kernel::W32(c.esp + 8u, mat_va);
    __imp__sub_004718B0(c, base);
}

// Call SH3's cdecl SetProjection(h) on a safe isolated guest stack copy
void Sh3CallSetProjection(const X86Context& parent_ctx, uint8_t* base, float h) {
    if (!std::isfinite(h) || h < 50.0f || h > 5000.0f) return;
    X86Context c = parent_ctx;
    c.esp = (parent_ctx.esp - 64u) & ~15u;
    kernel::W32(c.esp + 0u, 0xDEADC0DEu);
    kernel::W32(c.esp + 4u, FloatBits(h));
    __imp__sub_004A0F20(c, base);
}

// Distance along from->to that is free of walls [0..1] via SH3's native SegmentQuery (mask 0x103E)
float Sh3FreeFraction(const X86Context& parent_ctx, uint8_t* base, const float from[3], const float to[3]) {
    if (!Sh3EnsureScratch()) return 1.0f;
    uint32_t res_va  = g_sh3_ots.scratch_va + 0x40u;  // 40 bytes (int[10])
    uint32_t from_va = g_sh3_ots.scratch_va + 0x70u;  // 16 bytes (float[4])
    uint32_t to_va   = g_sh3_ots.scratch_va + 0x80u;  // 16 bytes (float[4])

    std::memset(base + res_va, 0, 40);
    float a[4] = { from[0], from[1], from[2], 1.0f };
    float b[4] = { to[0],   to[1],   to[2],   1.0f };
    std::memcpy(base + from_va, a, 16);
    std::memcpy(base + to_va,   b, 16);

    X86Context c = parent_ctx;
    c.esp = (parent_ctx.esp - 64u) & ~15u;
    kernel::W32(c.esp + 0u,  0xDEADC0DEu);
    kernel::W32(c.esp + 4u,  res_va);
    kernel::W32(c.esp + 8u,  0u);        // ignore = nullptr
    kernel::W32(c.esp + 12u, from_va);
    kernel::W32(c.esp + 16u, to_va);
    kernel::W32(c.esp + 20u, 0x103Eu);   // camera collision mask
    __imp__sub_004B1A10(c, base);

    if (kernel::R32(res_va) == 0u) return 1.0f;
    float hit[3];
    std::memcpy(hit, base + res_va + 4u, 12);
    float dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    float len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (len < 1.0f) return 1.0f;
    float hx = hit[0] - a[0], hy = hit[1] - a[1], hz = hit[2] - a[2];
    return std::clamp(std::sqrt(hx * hx + hy * hy + hz * hz) / len, 0.0f, 1.0f);
}

bool Sh3InGameplay() {
    uint32_t player = Sh3GetPlayerVa();
    if (!player) return false;
    if (!mem::IsCommitted(kSh3CameraModeAddr) || !mem::IsCommitted(kSh3CameraFlagsAddr) ||
        !mem::IsCommitted(kSh3RenderModeAddr) || !mem::IsCommitted(kSh3EventIdAddr) ||
        !mem::IsCommitted(kSh3PauseActiveAddr)) {
        return false;
    }
    int32_t  cam_mode   = static_cast<int32_t>(kernel::R32(kSh3CameraModeAddr));
    uint32_t cam_flags  = kernel::R32(kSh3CameraFlagsAddr);
    uint8_t  render_mod = Sh3ReadU8(kSh3RenderModeAddr);
    int32_t  event_id   = static_cast<int32_t>(kernel::R32(kSh3EventIdAddr));
    uint8_t  paused     = Sh3ReadU8(kSh3PauseActiveAddr);
    if (cam_mode != 0 || (cam_flags & 3u) != 0u || render_mod == 2u || event_id != -1 || paused != 0u) {
        return false;
    }
    float hp = Sh3ReadF32(player + 0x180u);
    if (!std::isfinite(hp) || hp <= 0.0f) return false;
    return true;
}

void Sh3BuildCameraMatrix(float pitch, float yaw, const float eye[3], float m[16]) {
    float sy = std::sin(yaw), cy = std::cos(yaw);
    float sp = std::sin(pitch), cp = std::cos(pitch);
    const float rows[16] = {
        cy,       0.0f, -sy,      0.0f,
        sy * sp,  cp,    cy * sp, 0.0f,
        sy * cp, -sp,    cy * cp, 0.0f,
        eye[0],   eye[1], eye[2], 1.0f,
    };
    std::memcpy(m, rows, sizeof(rows));
}

uint32_t g_sh3_player_idle_frames = 100;

void Sh3UpdateOtsCamera(const X86Context& ctx, uint8_t* base) {
    bool run = g_sh3_ots.player_ticked && br::config::Current().camera_mode == 1u && Sh3InGameplay();
    g_sh3_ots.player_ticked = false;

    if (!run) {
        if (g_sh3_ots.active) {
            Sh3CallSetProjection(ctx, base, g_sh3_ots.game_projection);
        }
        g_sh3_ots.active = false;
        g_sh3_ots.prev_l2 = false;
        ++g_sh3_ots.inactive_frames;
        // Re-enable touch swipe -> Right Stick ONLY during Classic free walking;
        // keep raw touch-drag deltas during non-walking puzzles/menus so the virtual cursor glides 1:1!
        const bool free_walk = (g_sh3_player_idle_frames <= 3) && Sh3InGameplay();
        br::pad::SetSwipeToRightStick(free_walk);
        return;
    }

    uint32_t player = Sh3GetPlayerVa();
    if (!player) return;

    float px = Sh3ReadF32(player + 0x00u);
    float py = Sh3ReadF32(player + 0x04u);
    float pz = Sh3ReadF32(player + 0x08u);
    float player_yaw = Sh3ReadF32(player + 0x14u);  // player[5]
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) || !std::isfinite(player_yaw)) {
        return;
    }

    // Route right-screen touch swipe exclusively to our OTS camera (not DirectInput Right Stick)
    br::pad::SetSwipeToRightStick(false);

    float dt = mem::IsCommitted(kSh3PlayerDtAddr) ? std::clamp(Sh3ReadF32(kSh3PlayerDtAddr), 0.0f, 0.1f) : (1.0f / 60.0f);
    if (dt < 0.0005f) {
        dt = g_sh3_custom_dt_valid ? g_sh3_last_dt_sec : (1.0f / 60.0f);
    }
    bool aiming = mem::IsCommitted(kSh3AimingAddr) && (Sh3ReadU8(kSh3AimingAddr) != 0u);

    // Coming back from cutscene, pause, or doorway teleport: smoothly reset behind Heather
    float jump = std::hypot(px - g_sh3_ots.last_px, pz - g_sh3_ots.last_pz);
    const bool reset_orbit = !g_sh3_ots.have_orbit || g_sh3_ots.inactive_frames > 30 || jump > 1500.0f;
    if (reset_orbit) {
        g_sh3_ots.look_hold = 0.0f;
        g_sh3_ots.yaw = Sh3WrapAngle(player_yaw);
        g_sh3_ots.pitch = kSh3RestPitch;
        g_sh3_ots.have_orbit = true;
        g_sh3_ots.collision_dist = 0.0f;
        g_sh3_ots.recentre_time = 0.0f;
    }
    g_sh3_ots.inactive_frames = 0;
    g_sh3_ots.last_px = px;
    g_sh3_ots.last_pz = pz;

    // Consume right-side touch swipe & gamepad right stick + L2 recenter
    float drag_dx = 0.0f, drag_dy = 0.0f, rx = 0.0f, ry = 0.0f;
    bool l2_held = false;
    br::pad::ConsumeCameraInput(drag_dx, drag_dy, rx, ry, l2_held);

    constexpr float kTouchYawSens    = 0.0048f;
    constexpr float kTouchPitchSens  = 0.0038f;
    constexpr float kStickYawSpeed   = 2.40f;
    constexpr float kStickPitchSpeed = 1.75f;
    float sx = rx * std::fabs(rx);
    float sy = ry * std::fabs(ry);

    // SH3 convention: +yaw turns RIGHT, +pitch looks UP (because world Y points DOWN)
    g_sh3_ots.yaw   = Sh3WrapAngle(g_sh3_ots.yaw + drag_dx * kTouchYawSens + sx * kStickYawSpeed * dt);
    g_sh3_ots.pitch = std::clamp(g_sh3_ots.pitch - drag_dy * kTouchPitchSens + sy * kStickPitchSpeed * dt, -0.85f, 0.95f);

    // L2 press smoothly recenters camera behind Heather (unless user is actively swiping)
    const bool manual_look = std::hypot(drag_dx, drag_dy) > 0.5f || std::hypot(rx, ry) > 0.10f;
    g_sh3_ots.look_hold = manual_look ? 1.2f : std::max(0.0f, g_sh3_ots.look_hold - dt);
    if (l2_held && !g_sh3_ots.prev_l2) {
        g_sh3_ots.recentre_time = 0.25f;
    }
    g_sh3_ots.prev_l2 = l2_held;
    if (manual_look) {
        g_sh3_ots.recentre_time = 0.0f;
    }
    if (g_sh3_ots.recentre_time > 0.0f) {
        float t = std::min(1.0f, dt / g_sh3_ots.recentre_time);
        g_sh3_ots.yaw = Sh3WrapAngle(g_sh3_ots.yaw + Sh3WrapAngle(player_yaw - g_sh3_ots.yaw) * t);
        g_sh3_ots.pitch += (kSh3RestPitch - g_sh3_ots.pitch) * t;
        g_sh3_ots.recentre_time = std::max(0.0f, g_sh3_ots.recentre_time - dt);
    } else if (aiming && !manual_look && mem::IsCommitted(kSh3LockedTargetAddr)) {
        // Auto-Aim Camera Assist: while holding R2 (Aim) and locked onto an enemy (e.g. fast dogs in
        // Amusement Park), smoothly track the locked target's world XZ ([locked+0x60], [locked+0x68])
        // so touch players can track fast-moving enemies effortlessly while still overriding via swipe!
        uint32_t locked_va = kernel::R32(kSh3LockedTargetAddr);
        if (locked_va && mem::IsCommitted(locked_va + 0x6Cu)) {
            float ex = Sh3ReadF32(locked_va + 0x60u);
            float ez = Sh3ReadF32(locked_va + 0x68u);
            if (std::isfinite(ex) && std::isfinite(ez)) {
                float dx = ex - px, dz = ez - pz;
                if (dx * dx + dz * dz > 100.0f) {
                    float aim_yaw = std::atan2(dx, dz);
                    float diff = Sh3WrapAngle(aim_yaw - g_sh3_ots.yaw);
                    g_sh3_ots.yaw = Sh3WrapAngle(g_sh3_ots.yaw + diff * std::min(1.0f, dt * 8.5f));
                }
            }
        }
    }

    // Follow only while travelling; leave a stationary inspection angle alone.
    if (br::config::Current().camera_follow && !reset_orbit && !aiming && !l2_held &&
        g_sh3_ots.recentre_time == 0.0f &&
        g_sh3_ots.look_hold == 0.0f && jump > 0.12f * kSh3Metre * dt) {
        const float delta = Sh3WrapAngle(player_yaw - g_sh3_ots.yaw);
        const float turn = delta * (1.0f - std::exp(-4.0f * dt));
        g_sh3_ots.yaw = Sh3WrapAngle(g_sh3_ots.yaw + std::clamp(turn, -2.8f * dt, 2.8f * dt));
        g_sh3_ots.pitch += (kSh3RestPitch - g_sh3_ots.pitch) * (1.0f - std::exp(-1.8f * dt));
    }

    // Over-the-shoulder framing (spacious for exploration/action, comfortable zoom when aiming with R2)
    float target_dist     = (aiming ? 1.45f : 2.15f) * kSh3Metre;
    float target_shoulder = (aiming ? 0.50f : 0.42f) * kSh3Metre;
    float target_height   = (aiming ? 1.48f : 1.54f) * kSh3Metre;

    // SH3 native vertical FOV is 2*atan(224/448) = 53.13 deg; default OTS is 60 deg (54 deg aiming)
    const uint32_t cfg_fov = br::config::Current().camera_fov;
    float base_fov_deg = (cfg_fov > 0u) ? std::clamp(float(cfg_fov), 45.0f, 95.0f) : 60.0f;
    float fov_deg = std::max(38.0f, base_fov_deg - (aiming ? 6.0f : 0.0f));
    float vertical_rad = fov_deg * (kSh3Pi / 180.0f);
    float target_zoom = 0.5f / std::tan(vertical_rad * 0.5f);

    if (g_sh3_ots.current_dist <= 0.0f) {
        g_sh3_ots.current_dist     = target_dist;
        g_sh3_ots.current_shoulder = target_shoulder;
        g_sh3_ots.current_height   = target_height;
        g_sh3_ots.current_zoom     = target_zoom;
    }
    g_sh3_ots.current_dist     = Sh3Approach(g_sh3_ots.current_dist,     target_dist,     8.0f, dt);
    g_sh3_ots.current_shoulder = Sh3Approach(g_sh3_ots.current_shoulder, target_shoulder, 8.0f, dt);
    g_sh3_ots.current_height   = Sh3Approach(g_sh3_ots.current_height,   target_height,   8.0f, dt);
    g_sh3_ots.current_zoom     = Sh3Approach(g_sh3_ots.current_zoom,     target_zoom,     8.0f, dt);

    float sin_y = std::sin(g_sh3_ots.yaw),   cos_y = std::cos(g_sh3_ots.yaw);
    float sin_p = std::sin(g_sh3_ots.pitch), cos_p = std::cos(g_sh3_ots.pitch);
    float forward[3] = { sin_y * cos_p, -sin_p, cos_y * cos_p };
    float right[3]   = { cos_y, 0.0f, -sin_y };
    g_sh3_ots.forward_x = sin_y;
    g_sh3_ots.forward_z = cos_y;

    // Shoulder pivot above Heather's right shoulder (fades slightly when looking steeply up/down)
    float centre[3] = { px, py - g_sh3_ots.current_height, pz };
    float shoulder_amt = g_sh3_ots.current_shoulder * (0.6f + 0.4f * cos_p);
    float shoulder[3] = {
        centre[0] + right[0] * shoulder_amt,
        centre[1],
        centre[2] + right[2] * shoulder_amt
    };

    // Keep the shoulder pivot itself outside nearby walls
    float shoulder_free = Sh3FreeFraction(ctx, base, centre, shoulder);
    if (shoulder_free < 1.0f) {
        float keep = std::max(0.0f, shoulder_free - 0.15f);
        for (int i = 0; i < 3; ++i) {
            shoulder[i] = centre[i] + (shoulder[i] - centre[i]) * keep;
        }
    }

    float desired[3] = {
        shoulder[0] - forward[0] * g_sh3_ots.current_dist,
        shoulder[1] - forward[1] * g_sh3_ots.current_dist,
        shoulder[2] - forward[2] * g_sh3_ots.current_dist
    };

    // 5-ray bundle wall collision using SH3's native SegmentQuery
    constexpr float kRadius = 0.12f * kSh3Metre;
    constexpr float kOffsets[5][2] = {
        { 0.0f, 0.0f }, { kRadius, 0.0f }, { -kRadius, 0.0f }, { 0.0f, kRadius }, { 0.0f, -kRadius }
    };
    float frac = 1.0f;
    for (const auto& off : kOffsets) {
        float a[3], b[3];
        for (int i = 0; i < 3; ++i) {
            float side = right[i] * off[0] + (i == 1 ? off[1] : 0.0f);
            a[i] = shoulder[i] + side * 0.25f;
            b[i] = desired[i] + side;
        }
        frac = std::min(frac, Sh3FreeFraction(ctx, base, a, b));
    }

    float allowed = std::max(0.15f * kSh3Metre, frac * g_sh3_ots.current_dist - 0.10f * kSh3Metre);
    if (g_sh3_ots.collision_dist <= 0.0f || allowed < g_sh3_ots.collision_dist) {
        g_sh3_ots.collision_dist = allowed;  // pull in immediately to never clip behind walls
    } else {
        g_sh3_ots.collision_dist = Sh3Approach(g_sh3_ots.collision_dist, allowed, 4.0f, dt);  // ease back out smoothly
    }
    float dist = std::min(g_sh3_ots.collision_dist, g_sh3_ots.current_dist);

    float eye[3] = {
        shoulder[0] - forward[0] * dist,
        shoulder[1] - forward[1] * dist,
        shoulder[2] - forward[2] * dist
    };

    float matrix[16];
    Sh3BuildCameraMatrix(g_sh3_ots.pitch, g_sh3_ots.yaw, eye, matrix);
    Sh3CallSetCameraMatrix(ctx, base, matrix);

    if (!g_sh3_ots.active) {
        float cur_proj = mem::IsCommitted(kSh3ProjDistAddr) ? Sh3ReadF32(kSh3ProjDistAddr) : 448.0f;
        g_sh3_ots.game_projection = (std::isfinite(cur_proj) && cur_proj >= 100.0f && cur_proj <= 4000.0f)
            ? cur_proj : 448.0f;
    }
    Sh3CallSetProjection(ctx, base, g_sh3_ots.game_projection * g_sh3_ots.current_zoom);
    g_sh3_ots.active = true;
}

}  // namespace

// Track when Heather's player update runs (gates OTS camera & puzzle cursor to active walking only)
X86_FUNC(sub_004A17C0) {
    __imp__sub_004A17C0(ctx, base);
    g_sh3_ots.player_ticked = true;
    g_sh3_player_idle_frames = 0;
}

// Camera commit hook: when called from cameraTail (0x00471860 -> ret 0x0047186A),
// apply our OTS camera matrix & projection right before SH3 builds the final view matrix.
X86_FUNC(sub_004A0BD0) {
    uint32_t ret_va = X86_MEM32(ctx.esp);
    if (ret_va == 0x0047186Au) {
        Sh3UpdateOtsCamera(ctx, base);
    }
    __imp__sub_004A0BD0(ctx, base);
}

// Force camera-relative ("2D") controls while Free TPP OTS camera is active
X86_FUNC(sub_0060CC90) {
    if (g_sh3_ots.active) {
        ctx.eax = (ctx.eax & 0xFFFFFF00u) | 1u;
        ctx.esp += 4u;
        return;
    }
    __imp__sub_0060CC90(ctx, base);
}

// Prevent fixed-camera cut latching inside sub_004D3A50 (2D movement heading) while OTS is active
X86_FUNC(sub_00472E40) {
    uint32_t ret_va = X86_MEM32(ctx.esp);
    if (g_sh3_ots.active && (ret_va == 0x004D3ACBu || ret_va == 0x004D3B80u)) {
        Sh3WriteF32(kSh3HeadingRefAddr + 0u, g_sh3_ots.yaw);
        Sh3WriteF32(kSh3HeadingRefAddr + 4u, g_sh3_ots.yaw);
        Sh3WriteU8(kSh3HeadingSlotAddr + 1u, 0u);
        ctx.eax = 0u;
        ctx.esp += 4u;
        return;
    }
    __imp__sub_00472E40(ctx, base);
}

// Supply OTS camera yaw as 2D movement heading reference inside sub_004D3A50
X86_FUNC(sub_0060BAF0) {
    uint32_t ret_va = X86_MEM32(ctx.esp);
    if (g_sh3_ots.active && (ret_va == 0x004D3AA8u || ret_va == 0x004D3BBDu)) {
        Sh3WriteF32(kSh3HeadingRefAddr + 0u, g_sh3_ots.yaw);
        Sh3WriteF32(kSh3HeadingRefAddr + 4u, g_sh3_ots.yaw);
        Sh3WriteU8(kSh3HeadingSlotAddr + 1u, 0u);
        x87_push(ctx, static_cast<double>(g_sh3_ots.yaw));
        ctx.esp += 4u;
        return;
    }
    __imp__sub_0060BAF0(ctx, base);
}

// Auto-aim priority: when OTS is active, prefer the enemy closest to the center of the screen
X86_FUNC(sub_0046EEA0) {
    if (!g_sh3_ots.active || !mem::IsCommitted(kSh3AimCandidateCntAddr) || !mem::IsCommitted(kSh3AimCandidatesAddr + 400u)) {
        __imp__sub_0046EEA0(ctx, base);
        return;
    }
    int32_t raw_cnt = static_cast<int32_t>(kernel::R32(kSh3AimCandidateCntAddr));
    int count = std::clamp(20 - raw_cnt, 0, 20);
    uint32_t player_va = X86_MEM32(ctx.esp + 4u);
    if (count <= 1 || !player_va || !mem::IsCommitted(player_va + 12u)) {
        __imp__sub_0046EEA0(ctx, base);
        return;
    }

    float px = Sh3ReadF32(player_va + 0u);
    float pz = Sh3ReadF32(player_va + 8u);
    struct AimCandidate { uint8_t data[20]; };
    std::array<AimCandidate, 20> saved{};
    std::memcpy(saved.data(), base + kSh3AimCandidatesAddr, static_cast<size_t>(count) * sizeof(AimCandidate));

    std::array<std::pair<float, int>, 20> order{};
    for (int i = 0; i < count; ++i) {
        float key = 1000.0f + float(i);
        uint32_t obj_va = 0u;
        int32_t status = 0;
        std::memcpy(&obj_va, saved[i].data + 0, 4);
        std::memcpy(&status, saved[i].data + 4, 4);
        if (obj_va && status == 1 && mem::IsCommitted(obj_va + 12u)) {
            float ox = Sh3ReadF32(obj_va + 0u);
            float oz = Sh3ReadF32(obj_va + 8u);
            float dx = ox - px, dz = oz - pz;
            float len = std::sqrt(dx * dx + dz * dz);
            if (len > 1.0f) {
                float dot = std::clamp((dx * g_sh3_ots.forward_x + dz * g_sh3_ots.forward_z) / len, -1.0f, 1.0f);
                float angle = std::acos(dot);
                // Generous ~60-degree screen-center cone so fast enemies (dogs) lock easily on touch controls
                if (angle < 1.05f) key = angle;
            }
        }
        order[i] = { key, i };
    }
    std::stable_sort(order.begin(), order.begin() + count,
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int i = 0; i < count; ++i) {
        std::memcpy(base + kSh3AimCandidatesAddr + static_cast<uint32_t>(i) * 20u,
                    saved[order[i].second].data, 20);
    }

    __imp__sub_0046EEA0(ctx, base);

    std::memcpy(base + kSh3AimCandidatesAddr, saved.data(), static_cast<size_t>(count) * sizeof(AimCandidate));
}

// Aiming facing: when OTS is active and aiming with no locked target, assist toward the nearest enemy
// in front of the camera (within 6m / 65 deg), otherwise smoothly turn Heather toward camera forward.
X86_FUNC(sub_004D4700) {
    uint32_t player = Sh3GetPlayerVa();
    bool aiming = mem::IsCommitted(kSh3AimingAddr) && (Sh3ReadU8(kSh3AimingAddr) != 0u);
    int32_t locked = mem::IsCommitted(kSh3LockedTargetAddr)
        ? static_cast<int32_t>(kernel::R32(kSh3LockedTargetAddr)) : 0;
    if (g_sh3_ots.active && player && aiming && locked == 0) {
        float target = std::atan2(g_sh3_ots.forward_x, g_sh3_ots.forward_z);
        if (mem::IsCommitted(kSh3AimCandidateCntAddr) && mem::IsCommitted(kSh3AimCandidatesAddr + 400u)) {
            int count = std::clamp(20 - static_cast<int32_t>(kernel::R32(kSh3AimCandidateCntAddr)), 0, 20);
            float px = Sh3ReadF32(player + 0x00u);
            float pz = Sh3ReadF32(player + 0x08u);
            float best_score = 1e9f;
            for (int i = 0; i < count; ++i) {
                uint32_t slot_va = kSh3AimCandidatesAddr + static_cast<uint32_t>(i) * 20u;
                uint32_t obj_va = kernel::R32(slot_va + 0u);
                int32_t status = static_cast<int32_t>(kernel::R32(slot_va + 4u));
                if (obj_va && status == 1 && mem::IsCommitted(obj_va + 12u)) {
                    float dx = Sh3ReadF32(obj_va + 0u) - px;
                    float dz = Sh3ReadF32(obj_va + 8u) - pz;
                    float len = std::sqrt(dx * dx + dz * dz);
                    if (len > 1.0f && len < 3000.0f) {  // within 6 metres
                        float dot = std::clamp((dx * g_sh3_ots.forward_x + dz * g_sh3_ots.forward_z) / len, -1.0f, 1.0f);
                        float angle = std::acos(dot);
                        if (angle < 1.15f) {
                            float score = angle + len * 0.00015f;
                            if (score < best_score) {
                                best_score = score;
                                target = std::atan2(dx, dz);
                            }
                        }
                    }
                }
            }
        }
        float dt = mem::IsCommitted(kSh3PlayerDtAddr)
            ? std::clamp(Sh3ReadF32(kSh3PlayerDtAddr), 0.0f, 0.1f) : (1.0f / 60.0f);
        float cur_yaw = Sh3ReadF32(player + 0x14u);
        float delta = Sh3WrapAngle(target - cur_yaw);
        float step = delta * std::min(1.0f, 15.0f * dt);
        float next_yaw = Sh3WrapAngle(std::fabs(delta) < 0.01f ? target : cur_yaw + step);
        Sh3WriteF32(player + 0x14u, next_yaw);
        ctx.esp += 4u;
        return;
    }
    __imp__sub_004D4700(ctx, base);
}

// Gate only the three passes. Native init (48B430) and cleanup (48B580)
// share [008E2B88]; clearing it after init also prevents cleanup and re-enable.
namespace {
inline bool Sh3ShadowsOff() { return br::config::Current().shadow_quality >= 2u; }
}
X86_FUNC(sub_00490690) {
    if (Sh3ShadowsOff()) { ctx.eax = 0; ctx.esp += 4u; return; }
    __imp__sub_00490690(ctx, base);
}
X86_FUNC(sub_00491320) {
    if (Sh3ShadowsOff()) { ctx.eax = 0; ctx.esp += 4u; return; }
    __imp__sub_00491320(ctx, base);
}
X86_FUNC(sub_004913C0) {
    if (Sh3ShadowsOff()) { ctx.eax = 0; ctx.esp += 4u; return; }
    __imp__sub_004913C0(ctx, base);
}

// Optional Performance Hook: SH3 Film Grain / Noise Filter toggle (default Off).
// When Off, uses SH3's exact native Noise Effect remap in sub_0042BC50 (mode 1->0, 4/5->2) so
// DOF/Blur, Fog, and Flashlight stay 100% untouched, AND skips sub_00436180's per-frame CPU LCG
// noise texture generation + D3D8 LockRect/UnlockRect GPU upload (drops ~50-60 tex uploads/sec -> 0).
X86_FUNC(sub_0042BC50) {
    static bool s_prev_grain = false;
    const bool want_grain = br::config::Current().film_grain;
    if (mem::IsCommitted(0x0072D278u)) {
        auto read_u16 = [](uint32_t va) -> uint16_t {
            uint16_t v = 0;
            if (auto* p = kernel::HostPtr(va)) std::memcpy(&v, p, 2);
            return v;
        };
        auto write_u16 = [](uint32_t va, uint16_t v) {
            if (auto* p = kernel::HostPtr(va)) std::memcpy(p, &v, 2);
        };
        if (want_grain != s_prev_grain) {
            s_prev_grain = want_grain;
            uint16_t mode = read_u16(0x0072D270u);
            if (!want_grain) {
                Sh3WriteU8(0x0072D277u, 0u);
                Sh3WriteU8(0x0072D278u, 0u);
                if (mode == 1u) write_u16(0x0072D270u, 0u);
                else if (mode == 4u || mode == 5u) write_u16(0x0072D270u, 2u);
            } else {
                uint8_t opt = mem::IsCommitted(0x070E66CFu) ? Sh3ReadU8(0x070E66CFu) : 1u;
                Sh3WriteU8(0x0072D277u, opt ? 1u : 0u);
                if (opt) {
                    if (mode == 0u) write_u16(0x0072D270u, 1u);
                    else if (mode == 2u) write_u16(0x0072D270u, 4u);
                }
            }
        } else if (!want_grain) {
            Sh3WriteU8(0x0072D277u, 0u);
            Sh3WriteU8(0x0072D278u, 0u);
        }
    }
    __imp__sub_0042BC50(ctx, base);
}

X86_FUNC(sub_00436180) {
    static bool s_noise_tex_inited = false;
    static uint32_t s_noise_tick = 0;
    const bool grain = br::config::Current().film_grain;
    if (!grain && s_noise_tex_inited) {
        ctx.esp += 4u;
        return;
    }
    // When the user explicitly enables film grain, still halve the per-frame CPU DXT3
    // generation + LockRect/UnlockRect GPU texture upload (~50-60 -> ~25-30 uploads/sec).
    // Holding the previous noise pattern for one extra frame is visually indistinguishable.
    if (grain && s_noise_tex_inited && ((++s_noise_tick & 1u) != 0u)) {
        ctx.esp += 4u;
        return;
    }
    __imp__sub_00436180(ctx, base);
    s_noise_tex_inited = true;
}

// Virtual Mouse Cursor for SH3 PC Puzzles (Shakespeare Anthology books, Bakery/Hospital keypads,
// Tarot cards, menus): SH3 polls GetCursorPos & GetKeyState in sub_00600920 and renders its native
// 2D hand/arrow cursor (sub_004DD300) when mouse movement sets [0x070E6410] >= 3 and hitboxes are active.
// By default, D-Pad / Left Stick + A/X/B run 100% natively with zero delay. The moment the player swipes
// the right screen or moves Right Stick on any non-gameplay screen (puzzles/menus), the native cursor
// appears immediately and tracks 1:1 with A/R1 = Left Click, X/B = Right Click; touching D-Pad/Left Stick
// yields instantaneously back to native gamepad navigation.
namespace {
struct Sh3VirtualCursorState {
    uint64_t frame_tick = 0;
    uint64_t last_request_tick = 0;
    bool active = false;
    bool initialized = false;
    float x = 320.0f;
    float y = 240.0f;
} g_sh3_cursor;
}  // namespace

X86_FUNC(sub_00600B30) {
    g_sh3_cursor.last_request_tick = g_sh3_cursor.frame_tick;
    __imp__sub_00600B30(ctx, base);
}

X86_FUNC(sub_00600920) {
    ++g_sh3_cursor.frame_tick;
    if (g_sh3_player_idle_frames < 1000u) ++g_sh3_player_idle_frames;
    const bool puzzle_hitbox = (g_sh3_cursor.last_request_tick > 0) &&
                               (g_sh3_cursor.frame_tick - g_sh3_cursor.last_request_tick <= 8);
    // Only consider SH3 to be in 3D free walking when Heather is actively ticking AND no hitbox screen is open.
    // Close-up puzzles (Employee Room Keypad, Shakespeare Books) stop player walking or request hitboxes!
    const bool free_walk = !puzzle_hitbox && (g_sh3_ots.active || (g_sh3_player_idle_frames <= 3u && Sh3InGameplay()));

    if (free_walk) {
        if (g_sh3_cursor.active) {
            g_sh3_cursor.active = false;
            win32::SetVirtualCursorActive(false);
        }
        g_sh3_cursor.initialized = false;
        __imp__sub_00600920(ctx, base);
        return;
    }

    // Read SH3's actual internal viewport dimensions ([0x0072C780] x [0x0072C784], e.g. 640x480 after Reset)
    // so cursor coordinates map accurately into SH3's [0..512] virtual space without clipping off-screen!
    uint32_t sh3_w = (mem::IsCommitted(0x0072C780u) && kernel::R32(0x0072C780u) >= 320u)
        ? kernel::R32(0x0072C780u) : std::max<uint32_t>(640u, win32::MainWindowWidth());
    uint32_t sh3_h = (mem::IsCommitted(0x0072C784u) && kernel::R32(0x0072C784u) >= 240u)
        ? kernel::R32(0x0072C784u) : std::max<uint32_t>(480u, win32::MainWindowHeight());
    const float win_w = float(sh3_w);
    const float win_h = float(sh3_h);

    // Keep raw touch-drag deltas routed to ConsumeCameraInput whenever not in 3D gameplay
    // so swiping on any puzzle screen immediately wakes and glides the SH3 mouse cursor.
    br::pad::SetSwipeToRightStick(false);

    const float dt = g_sh3_custom_dt_valid ? std::clamp(g_sh3_last_dt_sec, 0.004f, 0.05f) : (1.0f / 60.0f);

    float drag_dx = 0.0f, drag_dy = 0.0f, rx = 0.0f, ry = 0.0f;
    bool l2_held = false;
    br::pad::ConsumeCameraInput(drag_dx, drag_dy, rx, ry, l2_held);

    const input::Pad pad = input::Poll(0);
    const bool dpad_or_lstick = ((pad.buttons & 0x0Fu) != 0) ||
                                (std::abs(int(pad.lx)) > 10000) ||
                                (std::abs(int(pad.ly)) > 10000);
    const bool moved_cursor = (std::hypot(drag_dx, drag_dy) > 0.5f) || (std::hypot(rx, ry) > 0.12f);

    if (dpad_or_lstick && !moved_cursor) {
        // Yield immediately to D-Pad / Left Stick with zero delay
        g_sh3_cursor.active = false;
    } else if (moved_cursor) {
        if (!g_sh3_cursor.initialized) {
            g_sh3_cursor.x = win_w * 0.5f;
            g_sh3_cursor.y = win_h * 0.5f;
            g_sh3_cursor.initialized = true;
        }
        g_sh3_cursor.active = true;
        const float touch_scale = (win_w / 720.0f) * 1.15f;
        const float sx = rx * std::fabs(rx);
        const float sy = ry * std::fabs(ry);
        g_sh3_cursor.x = std::clamp(g_sh3_cursor.x + drag_dx * touch_scale + sx * win_w * 0.72f * dt,
                                    0.0f, win_w - 1.0f);
        g_sh3_cursor.y = std::clamp(g_sh3_cursor.y + drag_dy * touch_scale - sy * win_h * 0.72f * dt,
                                    0.0f, win_h - 1.0f);
        win32::SetVirtualCursorPos(int32_t(std::lround(g_sh3_cursor.x)),
                                   int32_t(std::lround(g_sh3_cursor.y)));
    }

    win32::SetVirtualCursorActive(g_sh3_cursor.active);
    if (g_sh3_cursor.active) {
        const bool lbtn = (pad.analog[0] > 40) || (pad.analog[4] > 40);  // A or R1 = Left Click
        const bool rbtn = (pad.analog[2] > 40) || (pad.analog[1] > 40);  // X or B  = Right Click / Cancel
        win32::SetVirtualCursorButtons(lbtn, rbtn, false);
    } else {
        win32::SetVirtualCursorButtons(false, false, false);
    }

    __imp__sub_00600920(ctx, base);

    // While actively aiming with touch swipe / Right Stick, keep SH3's native 2D hand/arrow cursor
    // (sub_004DD300) awake and unhidden so sub_00600B50() returns true and sub_00600BF0 renders it!
    if (g_sh3_cursor.active) {
        if (mem::IsCommitted(0x070E6410u)) kernel::W32(0x070E6410u, 3u);
        if (mem::IsCommitted(0x070E6419u)) Sh3WriteU8(0x070E6419u, 0u);
    }
}

// True Hor+ Widescreen for SH3 PC (sub_0043AB80 = ScaleX, modeled on SilentHill3.FusionFix Widescreen.ixx):
// Widens horizontal 3D projection to match the active display aspect ratio (16:9 or Fill Screen) so Heather
// and the 3D world have 100% true proportions without horizontal stretching ("gepeng"), while keeping native
// 4:3 ScaleX for the 2D cursor/item callers (0x004DD32E, 0x004DDB98, and 0x00599C29).
X86_FUNC(sub_0043AB80) {
    uint32_t ret_va = X86_MEM32(ctx.esp);
    __imp__sub_0043AB80(ctx, base);
    if (ret_va == 0x004DD32Eu || ret_va == 0x004DDB98u || ret_va == 0x00599C29u) return;
    if (br::config::Current().aspect_mode == 0u) return;  // Original 4:3
    int sw = 1280, sh = 720;
    br::host::WindowPixels(sw, sh);
    float surface_aspect = (sw > 0 && sh > 0) ? (float(sw) / float(sh)) : (16.0f / 9.0f);
    float display_aspect = std::clamp(br::host::DisplayAspect(surface_aspect), 4.0f / 3.0f, 2.40f);
    float wide_scale = display_aspect / (4.0f / 3.0f);
    if (wide_scale > 1.01f) {
        X87_ST(0) = x87_prec(ctx, X87_ST(0) / static_cast<double>(wide_scale));
    }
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
        // When Free TPP OTS camera is enabled, swipe drives OTS look directly; in Classic mode, swipe pans Right Stick
        br::pad::SetSwipeToRightStick(br::config::Current().camera_mode != 1u);
        LOGI("game: Silent Hill 3 (PC Native Vulkan) initialized [lang=%u, scale=%u%%, fps=%u, aspect=%u, cam=%u, fov=%u]",
             br::config::Current().console_language,
             br::config::Current().render_scale,
             br::config::Current().fps_limit,
             br::config::Current().aspect_mode,
             br::config::Current().camera_mode,
             br::config::Current().camera_fov);
    },
    nullptr,  // update_config
    nullptr,  // on_frame
    nullptr,  // on_menu
    nullptr,  // on_exit
};

}  // namespace app
