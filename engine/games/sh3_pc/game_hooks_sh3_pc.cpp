// Silent Hill 3 (PC, Windows PE32) game descriptor and runtime hooks.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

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

// ============================================================================
// Crash guards: Display Options viewport getters (0x004168E0 / 0x004168F0)
// Prevent divide-by-zero at 0x00600A25 / 0x00600A39 if [0x72C780]/[0x72C784] == 0.
// ============================================================================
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
