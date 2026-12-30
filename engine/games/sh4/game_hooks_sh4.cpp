// Silent Hill 4: The Room (USA) game descriptor and runtime hooks.
#include <cstdint>
#include <cstring>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "app/app.h"
#include "core/config.h"
#include "core/input.h"
#include "core/log.h"
#include "input/pad_hub.h"
#include "x86_recomp_shared.h"

// Native ARM64 NEON hooks for SH4's hottest 3D vector math library (0x00028440..0x00028870).
// Verified 1:1 against generated/sh4/x86_recomp.1.cpp (cdecl, caller cleans stack, ret = esp+=4).
namespace {
inline float* Sh4Vec(uint8_t* base, uint32_t va) { return reinterpret_cast<float*>(base + va); }
inline const float* Sh4VecC(const uint8_t* base, uint32_t va) { return reinterpret_cast<const float*>(base + va); }
}  // namespace

// sub_00028440 (1,476 call sites): Vec4Copy(dst, src)
X86_FUNC(sub_00028440) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t src = X86_MEM32(ctx.esp + 8u);
#if defined(__aarch64__) || defined(__ARM_NEON)
    vst1q_f32(Sh4Vec(base, dst), vld1q_f32(Sh4VecC(base, src)));
#else
    std::memcpy(base + dst, base + src, 16);
#endif
    ctx.esp += 4u;
}

// sub_00028640 (548 call sites): Vec3AddCopyW(dst, a, b) -> dst.xyz = a.xyz + b.xyz, dst.w = a.w
X86_FUNC(sub_00028640) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const uint32_t b = X86_MEM32(ctx.esp + 12u);
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t va = vld1q_f32(Sh4VecC(base, a));
    float32x4_t vb = vld1q_f32(Sh4VecC(base, b));
    float32x4_t r = vaddq_f32(va, vb);
    r = vsetq_lane_f32(vgetq_lane_f32(va, 3), r, 3);
    vst1q_f32(Sh4Vec(base, dst), r);
#else
    const float* fa = Sh4VecC(base, a);
    const float* fb = Sh4VecC(base, b);
    float* fd = Sh4Vec(base, dst);
    float x = fa[0] + fb[0], y = fa[1] + fb[1], z = fa[2] + fb[2], w = fa[3];
    fd[0] = x; fd[1] = y; fd[2] = z; fd[3] = w;
#endif
    ctx.esp += 4u;
}

// sub_00028680: Vec3Add(dst, a, b) -> dst.xyz = a.xyz + b.xyz (w untouched)
X86_FUNC(sub_00028680) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const uint32_t b = X86_MEM32(ctx.esp + 12u);
    const float* fa = Sh4VecC(base, a);
    const float* fb = Sh4VecC(base, b);
    float* fd = Sh4Vec(base, dst);
    float x = fa[0] + fb[0], y = fa[1] + fb[1], z = fa[2] + fb[2];
    fd[0] = x; fd[1] = y; fd[2] = z;
    ctx.esp += 4u;
}

// sub_000286C0: Vec4Sub(dst, a, b) -> dst = a - b
X86_FUNC(sub_000286C0) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const uint32_t b = X86_MEM32(ctx.esp + 12u);
#if defined(__aarch64__) || defined(__ARM_NEON)
    vst1q_f32(Sh4Vec(base, dst), vsubq_f32(vld1q_f32(Sh4VecC(base, a)), vld1q_f32(Sh4VecC(base, b))));
#else
    const float* fa = Sh4VecC(base, a);
    const float* fb = Sh4VecC(base, b);
    float* fd = Sh4Vec(base, dst);
    float x = fa[0] - fb[0], y = fa[1] - fb[1], z = fa[2] - fb[2], w = fa[3] - fb[3];
    fd[0] = x; fd[1] = y; fd[2] = z; fd[3] = w;
#endif
    ctx.esp += 4u;
}

// sub_00028710 (677 call sites): Vec3SubCopyW(dst, a, b) -> dst.xyz = a.xyz - b.xyz, dst.w = a.w
X86_FUNC(sub_00028710) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const uint32_t b = X86_MEM32(ctx.esp + 12u);
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t va = vld1q_f32(Sh4VecC(base, a));
    float32x4_t vb = vld1q_f32(Sh4VecC(base, b));
    float32x4_t r = vsubq_f32(va, vb);
    r = vsetq_lane_f32(vgetq_lane_f32(va, 3), r, 3);
    vst1q_f32(Sh4Vec(base, dst), r);
#else
    const float* fa = Sh4VecC(base, a);
    const float* fb = Sh4VecC(base, b);
    float* fd = Sh4Vec(base, dst);
    float x = fa[0] - fb[0], y = fa[1] - fb[1], z = fa[2] - fb[2], w = fa[3];
    fd[0] = x; fd[1] = y; fd[2] = z; fd[3] = w;
#endif
    ctx.esp += 4u;
}

// sub_00028750: Vec4Mul(dst, a, b) -> dst = a * b
X86_FUNC(sub_00028750) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const uint32_t b = X86_MEM32(ctx.esp + 12u);
#if defined(__aarch64__) || defined(__ARM_NEON)
    vst1q_f32(Sh4Vec(base, dst), vmulq_f32(vld1q_f32(Sh4VecC(base, a)), vld1q_f32(Sh4VecC(base, b))));
#else
    const float* fa = Sh4VecC(base, a);
    const float* fb = Sh4VecC(base, b);
    float* fd = Sh4Vec(base, dst);
    float x = fa[0] * fb[0], y = fa[1] * fb[1], z = fa[2] * fb[2], w = fa[3] * fb[3];
    fd[0] = x; fd[1] = y; fd[2] = z; fd[3] = w;
#endif
    ctx.esp += 4u;
}

// sub_000287A0: Vec3MulCopyW(dst, a, b) -> dst.xyz = a.xyz * b.xyz, dst.w = a.w
X86_FUNC(sub_000287A0) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const uint32_t b = X86_MEM32(ctx.esp + 12u);
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t va = vld1q_f32(Sh4VecC(base, a));
    float32x4_t vb = vld1q_f32(Sh4VecC(base, b));
    float32x4_t r = vmulq_f32(va, vb);
    r = vsetq_lane_f32(vgetq_lane_f32(va, 3), r, 3);
    vst1q_f32(Sh4Vec(base, dst), r);
#else
    const float* fa = Sh4VecC(base, a);
    const float* fb = Sh4VecC(base, b);
    float* fd = Sh4Vec(base, dst);
    float x = fa[0] * fb[0], y = fa[1] * fb[1], z = fa[2] * fb[2], w = fa[3];
    fd[0] = x; fd[1] = y; fd[2] = z; fd[3] = w;
#endif
    ctx.esp += 4u;
}

// sub_000287E0: Vec4Scale(dst, a, s) -> dst = a * s
X86_FUNC(sub_000287E0) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const float s = X86_MEMF32(ctx.esp + 12u);
#if defined(__aarch64__) || defined(__ARM_NEON)
    vst1q_f32(Sh4Vec(base, dst), vmulq_n_f32(vld1q_f32(Sh4VecC(base, a)), s));
#else
    const float* fa = Sh4VecC(base, a);
    float* fd = Sh4Vec(base, dst);
    float x = fa[0] * s, y = fa[1] * s, z = fa[2] * s, w = fa[3] * s;
    fd[0] = x; fd[1] = y; fd[2] = z; fd[3] = w;
#endif
    ctx.esp += 4u;
}

// sub_00028830 (695 call sites): Vec3ScaleCopyW(dst, a, s) -> dst.xyz = a.xyz * s, dst.w = a.w
X86_FUNC(sub_00028830) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const float s = X86_MEMF32(ctx.esp + 12u);
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t va = vld1q_f32(Sh4VecC(base, a));
    float32x4_t r = vmulq_n_f32(va, s);
    r = vsetq_lane_f32(vgetq_lane_f32(va, 3), r, 3);
    vst1q_f32(Sh4Vec(base, dst), r);
#else
    const float* fa = Sh4VecC(base, a);
    float* fd = Sh4Vec(base, dst);
    float x = fa[0] * s, y = fa[1] * s, z = fa[2] * s, w = fa[3];
    fd[0] = x; fd[1] = y; fd[2] = z; fd[3] = w;
#endif
    ctx.esp += 4u;
}

// sub_00028870: Vec3Cross(dst, a, b) -> dst = (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x, 0)
X86_FUNC(sub_00028870) {
    const uint32_t dst = X86_MEM32(ctx.esp + 4u);
    const uint32_t a = X86_MEM32(ctx.esp + 8u);
    const uint32_t b = X86_MEM32(ctx.esp + 12u);
    const float* fa = Sh4VecC(base, a);
    const float* fb = Sh4VecC(base, b);
    const float rx = fa[1] * fb[2] - fa[2] * fb[1];
    const float ry = fa[2] * fb[0] - fa[0] * fb[2];
    const float rz = fa[0] * fb[1] - fa[1] * fb[0];
    float* fd = Sh4Vec(base, dst);
    fd[0] = rx; fd[1] = ry; fd[2] = rz; fd[3] = 0.0f;
    ctx.esp += 4u;
}

namespace app {

uint32_t ConsoleLanguage() {
    return br::config::Current().console_language;
}

const GameInfo kGame = {
    L"Silent Hill 4: The Room",
    L"Silent Hill 4",
    L"SilentHill4",
    "silenthill4",
    "settings.toml",
    L"",
    L"Place Silent Hill 4 - The Room.iso in /storage/emulated/0/SilentHillCollection/",
    {{"default.xbe", "SilentHill4"}},
    {},
    nullptr,  // load
    nullptr,  // save
    []() {
        br::config::Load();
        LOGI("game: Silent Hill 4: The Room initialized [lang=%u, scale=%u%%, fps=%u, cam=%u, fov=%u]",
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
