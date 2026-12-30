#pragma once
// High-speed 4-wide ARM64 NEON + multi-threaded NV2A vertex program evaluator.
// Used ONLY as an automatic runtime fallback on Vulkan 1.1 Mali GPUs (e.g. Mali-G57 r32p1)
// whose shader compiler silently drops 3D programmable vertex draws. Healthy GPUs never touch this.
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BR_HAS_NEON 1
#else
#define BR_HAS_NEON 0
#endif

#include <dxgiformat.h>

#include "gpu/shaders.h"
#include "gpu/state.h"
#include "gpu/vertex.h"

namespace gpu::neon_vs {

// 10 NV2A outputs passed to the lightweight CompatVertexHlsl GPU passthrough shader:
// oPos(0), oD0(3), oD1(4), oFog(5), oB0(7), oB1(8), oT0(9), oT1(10), oT2(11), oT3(12).
inline constexpr int kCompatOutputs[10] = {0, 3, 4, 5, 7, 8, 9, 10, 11, 12};
inline constexpr uint32_t kCompatLanes = 10;
inline constexpr uint32_t kCompatStride = kCompatLanes * 16;  // 160 bytes/vertex
inline constexpr uint16_t kCompatRegs =
    (1u << 0) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 7) | (1u << 8) |
    (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12);
inline constexpr uint64_t kCompatVsKey = 0x4E454F4E56503032ull;

inline std::string CompatVertexHlsl() {
    std::string s = R"(
struct VOut {
    float4 pos : SV_Position;
    float4 d0 : COLOR0;
    float4 d1 : COLOR1;
    float4 b0 : COLOR2;
    float4 b1 : COLOR3;
    float4 tc0 : TEXCOORD0;
    float4 tc1 : TEXCOORD1;
    float4 tc2 : TEXCOORD2;
    float4 tc3 : TEXCOORD3;
    float3 fogray : TEXCOORD6;
    nointerpolation float3 fogcoeff : TEXCOORD7;
    float fogamt : TEXCOORD4;
};
cbuffer VC : register(b0) { float4 c[192]; };
cbuffer DC : register(b1) {
    float4 surf;
    float4 fogp;
    float4 fogcolor;
    float4 misc;
    float4 pc[18];
    float4 tfactor;
    float4 texsize[4];
    float4 bumpmat[4];
    float4 bumplum[4];
    float4x4 wvp;
    float4 ext;
    float4 spread[4];
    float4x4 wv;
    float4x4 wvn;
    float4x4 tm[4];
    float4 mat[5];
    float4 amb;
    float4 lt[56];
    float4 rtshift;
    float4 vattr[16];
};
struct VIn {
    float4 v0 : ATTR0;
    float4 v3 : ATTR3;
    float4 v4 : ATTR4;
    float4 v5 : ATTR5;
    float4 v7 : ATTR7;
    float4 v8 : ATTR8;
    float4 v9 : ATTR9;
    float4 v10 : ATTR10;
    float4 v11 : ATTR11;
    float4 v12 : ATTR12;
};
VOut main(VIn i) {
    float4 oPos = i.v0;
    float4 oD0 = i.v3;
    float4 oD1 = i.v4;
    float4 oFog = i.v5;
    float4 oB0 = i.v7;
    float4 oB1 = i.v8;
    float4 oT0 = i.v9;
    float4 oT1 = i.v10;
    float4 oT2 = i.v11;
    float4 oT3 = i.v12;
    float3 fogcoeff = oFog.yzw;
    VOut o;
    float4 p = oPos;
    float pw_m = clamp(abs(p.w), 5.42101e-20, 1.84467e+19);
    p.w = p.w == 0.0 ? 1.0 : (p.w < 0.0 ? -pw_m : pw_m);
    float4 q;
    if (surf.w == 0 && abs(p.x - (surf.x - 0.5)) < 1e-3) p.x = surf.x;
    if (surf.w == 0 && abs(p.y - (surf.y - 0.5)) < 1e-3) p.y = surf.y;
    q.x = (p.x * 2 / surf.x - 1) * (ext.x > 0 ? ext.x : 1);
    q.y = 1 - p.y * 2 / surf.y;
    q.z = p.z * surf.z;
    q.xyz *= p.w;
    q.w = p.w;
    o.pos = q;
    o.d0 = saturate(oD0);
    o.d1 = saturate(oD1);
    o.b0 = saturate(oB0);
    o.b1 = saturate(oB1);
    o.tc0 = oT0;
    o.tc1 = oT1;
    o.tc2 = oT2;
    o.tc3 = oT3;
    o.fogray = float3((p.x * 2 / surf.x - 1) * p.w, (1 - p.y * 2 / surf.y) * p.w, p.w);
    o.fogcoeff = fogcoeff;
    float fog_d = oFog.x;
    float fog_f = 1.0;
    if (fogp.w == 4.0) fog_f = fog_d;
    else if (fogp.w == 3.0) fog_f = (fogp.y - fog_d) / (fogp.y - fogp.x);
    else if (fogp.w == 1.0) fog_f = exp(-fog_d * fogp.z);
    else if (fogp.w == 2.0) fog_f = exp(-(fog_d * fogp.z) * (fog_d * fogp.z));
    o.fogamt = saturate(fog_f);
    return o;
}
)";
    return s;
}

// ---- 4-wide SOA float vector (native ARM64 NEON float32x4_t, portable fallback on host) ----

#if BR_HAS_NEON
struct F4 {
    float32x4_t v;
};
[[gnu::always_inline]] inline F4 Splat(float x) { return {vdupq_n_f32(x)}; }
[[gnu::always_inline]] inline F4 Load4(const float p[4]) { return {vld1q_f32(p)}; }
[[gnu::always_inline]] inline void Store4(F4 a, float p[4]) { vst1q_f32(p, a.v); }
[[gnu::always_inline]] inline F4 Add(F4 a, F4 b) { return {vaddq_f32(a.v, b.v)}; }
[[gnu::always_inline]] inline F4 Mul(F4 a, F4 b) { return {vmulq_f32(a.v, b.v)}; }
[[gnu::always_inline]] inline F4 Mad(F4 a, F4 b, F4 c) { return {vfmaq_f32(c.v, a.v, b.v)}; }
[[gnu::always_inline]] inline F4 Neg(F4 a) { return {vnegq_f32(a.v)}; }
[[gnu::always_inline]] inline F4 Abs(F4 a) { return {vabsq_f32(a.v)}; }
[[gnu::always_inline]] inline F4 Min(F4 a, F4 b) { return {vminq_f32(a.v, b.v)}; }
[[gnu::always_inline]] inline F4 Max(F4 a, F4 b) { return {vmaxq_f32(a.v, b.v)}; }
[[gnu::always_inline]] inline F4 Slt(F4 a, F4 b) {
    uint32x4_t m = vcltq_f32(a.v, b.v);
    return {vreinterpretq_f32_u32(vandq_u32(m, vreinterpretq_u32_f32(vdupq_n_f32(1.0f))))};
}
[[gnu::always_inline]] inline F4 Sge(F4 a, F4 b) {
    uint32x4_t m = vcgeq_f32(a.v, b.v);
    return {vreinterpretq_f32_u32(vandq_u32(m, vreinterpretq_u32_f32(vdupq_n_f32(1.0f))))};
}
[[gnu::always_inline]] inline F4 RcpClamped(F4 x) {
    float32x4_t ax = vabsq_f32(x.v);
    float32x4_t m = vminq_f32(vmaxq_f32(ax, vdupq_n_f32(5.42101e-20f)), vdupq_n_f32(1.84467e+19f));
    uint32x4_t neg = vcltq_f32(x.v, vdupq_n_f32(0.0f));
    float32x4_t denom = vbslq_f32(neg, vnegq_f32(m), m);
    float32x4_t est = vrecpeq_f32(denom);
    est = vmulq_f32(est, vrecpsq_f32(denom, est));
    est = vmulq_f32(est, vrecpsq_f32(denom, est));
    return {est};
}
[[gnu::always_inline]] inline F4 RccClamped(F4 x) {
    float32x4_t ax = vabsq_f32(x.v);
    float32x4_t m = vminq_f32(vmaxq_f32(ax, vdupq_n_f32(5.42101e-20f)), vdupq_n_f32(1.84467e+19f));
    float32x4_t est = vrecpeq_f32(m);
    est = vmulq_f32(est, vrecpsq_f32(m, est));
    est = vmulq_f32(est, vrecpsq_f32(m, est));
    est = vminq_f32(vmaxq_f32(est, vdupq_n_f32(5.42101e-20f)), vdupq_n_f32(1.84467e+19f));
    uint32x4_t neg = vcltq_f32(x.v, vdupq_n_f32(0.0f));
    return {vbslq_f32(neg, vnegq_f32(est), est)};
}
[[gnu::always_inline]] inline F4 RsqClamped(F4 x) {
    float32x4_t m = vmaxq_f32(vabsq_f32(x.v), vdupq_n_f32(5.42101e-20f));
    float32x4_t est = vrsqrteq_f32(m);
    est = vmulq_f32(est, vrsqrtsq_f32(vmulq_f32(m, est), est));
    est = vmulq_f32(est, vrsqrtsq_f32(vmulq_f32(m, est), est));
    return {est};
}
#else
struct F4 {
    float v[4];
};
inline F4 Splat(float x) { return {{x, x, x, x}}; }
inline F4 Load4(const float p[4]) { return {{p[0], p[1], p[2], p[3]}}; }
inline void Store4(F4 a, float p[4]) { std::memcpy(p, a.v, 16); }
inline F4 Add(F4 a, F4 b) { return {{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]}}; }
inline F4 Mul(F4 a, F4 b) { return {{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]}}; }
inline F4 Mad(F4 a, F4 b, F4 c) {
    return {{a.v[0] * b.v[0] + c.v[0], a.v[1] * b.v[1] + c.v[1], a.v[2] * b.v[2] + c.v[2], a.v[3] * b.v[3] + c.v[3]}};
}
inline F4 Neg(F4 a) { return {{-a.v[0], -a.v[1], -a.v[2], -a.v[3]}}; }
inline F4 Abs(F4 a) { return {{std::fabs(a.v[0]), std::fabs(a.v[1]), std::fabs(a.v[2]), std::fabs(a.v[3])}}; }
inline F4 Min(F4 a, F4 b) {
    return {{std::min(a.v[0], b.v[0]), std::min(a.v[1], b.v[1]), std::min(a.v[2], b.v[2]), std::min(a.v[3], b.v[3])}};
}
inline F4 Max(F4 a, F4 b) {
    return {{std::max(a.v[0], b.v[0]), std::max(a.v[1], b.v[1]), std::max(a.v[2], b.v[2]), std::max(a.v[3], b.v[3])}};
}
inline F4 Slt(F4 a, F4 b) {
    return {{a.v[0] < b.v[0] ? 1.f : 0.f, a.v[1] < b.v[1] ? 1.f : 0.f, a.v[2] < b.v[2] ? 1.f : 0.f,
             a.v[3] < b.v[3] ? 1.f : 0.f}};
}
inline F4 Sge(F4 a, F4 b) {
    return {{a.v[0] >= b.v[0] ? 1.f : 0.f, a.v[1] >= b.v[1] ? 1.f : 0.f, a.v[2] >= b.v[2] ? 1.f : 0.f,
             a.v[3] >= b.v[3] ? 1.f : 0.f}};
}
inline F4 RcpClamped(F4 x) {
    F4 r;
    for (int i = 0; i < 4; ++i) {
        float m = std::clamp(std::fabs(x.v[i]), 5.42101e-20f, 1.84467e+19f);
        r.v[i] = 1.0f / (x.v[i] < 0.0f ? -m : m);
    }
    return r;
}
inline F4 RccClamped(F4 x) {
    F4 r;
    for (int i = 0; i < 4; ++i) {
        float m = std::clamp(std::fabs(x.v[i]), 5.42101e-20f, 1.84467e+19f);
        float inv = std::clamp(1.0f / m, 5.42101e-20f, 1.84467e+19f);
        r.v[i] = x.v[i] < 0.0f ? -inv : inv;
    }
    return r;
}
inline F4 RsqClamped(F4 x) {
    F4 r;
    for (int i = 0; i < 4; ++i) r.v[i] = 1.0f / std::sqrt(std::max(std::fabs(x.v[i]), 5.42101e-20f));
    return r;
}
#endif

struct Vec4x4 {
    F4 c[4];
};

// ---- Pre-decoded NV2A microcode ----

struct DecodedSrc {
    uint8_t mux = 0;     // 1=temp/oPos, 2=input, 3=constant
    uint8_t reg = 0;     // temp(0..12), input(0..15), or const(0..191)
    uint8_t swz[4] = {};
    uint8_t neg = 0;
    uint8_t rel = 0;     // 1 if constant indexed by a0
};

struct DecodedOp {
    uint8_t mac = 0;
    uint8_t ilu = 0;
    uint8_t r = 0;
    uint8_t mac_mask = 0;
    uint8_t ilu_dst = 0;
    uint8_t ilu_mask = 0;
    uint8_t out_reg = 0;
    uint8_t out_mask = 0;  // 0 if no output write
    uint8_t use_ilu = 0;
    DecodedSrc a, b, c;
};

struct DecodedProgram {
    std::vector<DecodedOp> ops;
    uint16_t in_mask = 0;
    uint16_t temp_mask = 0;
    uint16_t out_written_mask = 0;  // bitmask over kCompatOutputs slots (0..9)
    uint8_t active_inputs[16] = {};
    uint8_t num_inputs = 0;
    uint32_t fog_const = 0;
    int fog_mode = 0;  // 0=none, 1=oFog.x, 2=oD1.w
};

inline DecodedProgram DecodeProgram(const std::vector<uint32_t>& prog) {
    DecodedProgram dp;
    auto fld = [](const uint32_t* t, int sub, int bit, int len) -> uint32_t {
        return (t[sub] >> bit) & ((1u << len) - 1u);
    };
    dp.ops.reserve(prog.size() / 4);
    for (size_t n = 0; n + 4 <= prog.size(); n += 4) {
        const uint32_t* t = &prog[n];
        uint32_t mac = fld(t, 1, 21, 4);
        uint32_t ilu = fld(t, 1, 25, 3);
        if (mac || ilu) {
            DecodedOp op{};
            op.mac = uint8_t(mac);
            op.ilu = uint8_t(ilu);
            uint32_t in_reg = fld(t, 1, 9, 4);
            uint32_t const_reg = fld(t, 1, 13, 8);
            uint32_t rel = fld(t, 3, 1, 1);

            auto decode_src = [&](int which) -> DecodedSrc {
                DecodedSrc s{};
                uint32_t reg = 0;
                if (which == 0) {
                    s.neg = uint8_t(fld(t, 1, 8, 1));
                    s.swz[0] = uint8_t(fld(t, 1, 6, 2));
                    s.swz[1] = uint8_t(fld(t, 1, 4, 2));
                    s.swz[2] = uint8_t(fld(t, 1, 2, 2));
                    s.swz[3] = uint8_t(fld(t, 1, 0, 2));
                    reg = fld(t, 2, 28, 4);
                    s.mux = uint8_t(fld(t, 2, 26, 2));
                } else if (which == 1) {
                    s.neg = uint8_t(fld(t, 2, 25, 1));
                    s.swz[0] = uint8_t(fld(t, 2, 23, 2));
                    s.swz[1] = uint8_t(fld(t, 2, 21, 2));
                    s.swz[2] = uint8_t(fld(t, 2, 19, 2));
                    s.swz[3] = uint8_t(fld(t, 2, 17, 2));
                    reg = fld(t, 2, 13, 4);
                    s.mux = uint8_t(fld(t, 2, 11, 2));
                } else {
                    s.neg = uint8_t(fld(t, 2, 10, 1));
                    s.swz[0] = uint8_t(fld(t, 2, 8, 2));
                    s.swz[1] = uint8_t(fld(t, 2, 6, 2));
                    s.swz[2] = uint8_t(fld(t, 2, 4, 2));
                    s.swz[3] = uint8_t(fld(t, 2, 2, 2));
                    reg = (fld(t, 2, 0, 2) << 2) | fld(t, 3, 30, 2);
                    s.mux = uint8_t(fld(t, 3, 28, 2));
                    if (ilu >= 2 && ilu <= 6) s.swz[1] = s.swz[2] = s.swz[3] = s.swz[0];
                }
                if (s.mux == 1) {
                    s.reg = uint8_t(reg <= 12 ? reg : 0);
                    if (s.reg < 12) dp.temp_mask |= uint16_t(1u << s.reg);
                } else if (s.mux == 2) {
                    s.reg = uint8_t(in_reg & 15u);
                    dp.in_mask |= uint16_t(1u << s.reg);
                } else {
                    s.mux = 3;
                    s.reg = uint8_t(std::min<uint32_t>(const_reg, 191u));
                    s.rel = uint8_t(rel);
                }
                return s;
            };

            if (mac) op.a = decode_src(0);
            if (mac >= 2 && mac != 3 && mac != 13) op.b = decode_src(1);
            if (ilu || mac == 3 || mac == 4) op.c = decode_src(2);

            uint32_t r = fld(t, 3, 20, 4);
            uint32_t omask = fld(t, 3, 12, 4);
            bool use_ilu = fld(t, 3, 2, 1) == 1;
            op.r = uint8_t(r <= 12 ? r : 13);
            if (mac && mac != 13 && r <= 12) {
                op.mac_mask = uint8_t((ilu && r == 1) ? 0u : fld(t, 3, 24, 4));
            }
            if (ilu) {
                uint32_t idst = mac ? 1u : r;
                if (idst <= 12) {
                    op.ilu_dst = uint8_t(idst);
                    op.ilu_mask = uint8_t(fld(t, 3, 16, 4));
                }
            }
            if (omask && fld(t, 3, 11, 1) && ((use_ilu && ilu) || (!use_ilu && mac && mac != 13))) {
                uint32_t o = fld(t, 3, 3, 8) & 0xFu;
                if (o == 0 || (o >= 3 && o <= 12)) {
                    if (!use_ilu && mac == 4 && !rel && (o == 5 || (o == 4 && omask == 1))) {
                        bool c_cx = (fld(t, 3, 28, 2) == 3 && fld(t, 2, 10, 1) == 0 && fld(t, 2, 8, 2) == 0);
                        bool a_cy = (fld(t, 2, 26, 2) == 3 && fld(t, 1, 8, 1) == 0 && fld(t, 1, 6, 2) == 1);
                        bool b_cy = (fld(t, 2, 11, 2) == 3 && fld(t, 2, 25, 1) == 0 && fld(t, 2, 23, 2) == 1);
                        if (c_cx && (a_cy || b_cy)) {
                            dp.fog_const = const_reg;
                            dp.fog_mode = (o == 5) ? 1 : 2;
                        }
                    }
                    op.out_reg = uint8_t(o);
                    op.out_mask = uint8_t(o == 5 ? ((0xFu << (4 - std::popcount(omask))) & 0xFu) : omask);
                    op.use_ilu = uint8_t(use_ilu ? 1 : 0);
                    for (uint32_t slot = 0; slot < kCompatLanes; ++slot) {
                        if (kCompatOutputs[slot] == int(o)) {
                            dp.out_written_mask |= uint16_t(1u << slot);
                            break;
                        }
                    }
                }
            }
            if (op.mac_mask && op.r == 12) dp.out_written_mask |= 1u;
            if (op.ilu_mask && op.ilu_dst == 12) dp.out_written_mask |= 1u;
            dp.ops.push_back(op);
        }
        if (fld(t, 3, 0, 1)) break;
    }
    for (uint8_t r = 0; r < 16; ++r) {
        if ((dp.in_mask >> r) & 1u) dp.active_inputs[dp.num_inputs++] = r;
    }
    return dp;
}

// ---- Direct attribute unpacker (reads raw or converted guest buffers straight into 4-wide SOA) ----

inline void UnpackSingleAttr(uint8_t fmt, uint8_t dec, const uint8_t* p, float out[4]) {
    out[0] = 0.0f;
    out[1] = 0.0f;
    out[2] = 0.0f;
    out[3] = 1.0f;
    switch (fmt) {
        case DXGI_FORMAT_R32G32B32A32_FLOAT:
            std::memcpy(out, p, 16);
            break;
        case DXGI_FORMAT_R32G32B32_FLOAT:
            std::memcpy(out, p, 12);
            if (dec == kDecodeFloat2H) {
                out[3] = out[2];
                out[2] = 0.0f;
            }
            break;
        case DXGI_FORMAT_R32G32_FLOAT:
            std::memcpy(out, p, 8);
            break;
        case DXGI_FORMAT_R32_FLOAT:
            std::memcpy(out, p, 4);
            break;
        case DXGI_FORMAT_B8G8R8A8_UNORM:
            out[0] = p[2] * (1.0f / 255.0f);
            out[1] = p[1] * (1.0f / 255.0f);
            out[2] = p[0] * (1.0f / 255.0f);
            out[3] = p[3] * (1.0f / 255.0f);
            break;
        case DXGI_FORMAT_R8G8B8A8_UNORM:
            out[0] = p[0] * (1.0f / 255.0f);
            out[1] = p[1] * (1.0f / 255.0f);
            out[2] = p[2] * (1.0f / 255.0f);
            out[3] = (dec == kDecodeW1) ? 1.0f : (p[3] * (1.0f / 255.0f));
            break;
        case DXGI_FORMAT_R8G8_UNORM:
            out[0] = p[0] * (1.0f / 255.0f);
            out[1] = p[1] * (1.0f / 255.0f);
            break;
        case DXGI_FORMAT_R8_UNORM:
            out[0] = p[0] * (1.0f / 255.0f);
            break;
        case DXGI_FORMAT_R16G16B16A16_SNORM: {
            int16_t s[4];
            std::memcpy(s, p, 8);
            out[0] = std::max(s[0] * (1.0f / 32767.0f), -1.0f);
            out[1] = std::max(s[1] * (1.0f / 32767.0f), -1.0f);
            out[2] = std::max(s[2] * (1.0f / 32767.0f), -1.0f);
            out[3] = (dec == kDecodeW1) ? 1.0f : std::max(s[3] * (1.0f / 32767.0f), -1.0f);
            break;
        }
        case DXGI_FORMAT_R16G16_SNORM: {
            int16_t s[2];
            std::memcpy(s, p, 4);
            out[0] = std::max(s[0] * (1.0f / 32767.0f), -1.0f);
            out[1] = std::max(s[1] * (1.0f / 32767.0f), -1.0f);
            break;
        }
        case DXGI_FORMAT_R16_SNORM: {
            int16_t s;
            std::memcpy(&s, p, 2);
            out[0] = std::max(s * (1.0f / 32767.0f), -1.0f);
            break;
        }
        case DXGI_FORMAT_R16G16B16A16_SINT: {
            int16_t s[4];
            std::memcpy(s, p, 8);
            out[0] = float(s[0]);
            out[1] = float(s[1]);
            out[2] = float(s[2]);
            out[3] = (dec == kDecodeIntW1) ? 1.0f : float(s[3]);
            break;
        }
        case DXGI_FORMAT_R16G16_SINT: {
            int16_t s[2];
            std::memcpy(s, p, 4);
            out[0] = float(s[0]);
            out[1] = float(s[1]);
            break;
        }
        case DXGI_FORMAT_R16_SINT: {
            int16_t s;
            std::memcpy(&s, p, 2);
            out[0] = float(s);
            break;
        }
        case DXGI_FORMAT_R32_UINT: {
            uint32_t u = 0;
            std::memcpy(&u, p, 4);
            int32_t x = int32_t(u << 21) >> 21;
            int32_t y = int32_t(u << 10) >> 21;
            int32_t z = int32_t(u) >> 22;
            out[0] = std::max(x * (1.0f / 1023.0f), -1.0f);
            out[1] = std::max(y * (1.0f / 1023.0f), -1.0f);
            out[2] = std::max(z * (1.0f / 511.0f), -1.0f);
            break;
        }
        default:
            break;
    }
}

struct AttrReader {
    const uint8_t* base = nullptr;
    uint32_t stride = 0;
    uint8_t fmt = 0;
    uint8_t dec = 0;
    bool supplied = false;
    float fallback[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

inline void EvalRange(const DecodedProgram& dp, const State& s, const AttrReader readers[16],
                      const float fog_coeff[3], uint32_t begin, uint32_t end, uint32_t total_verts,
                      float* dst_verts) {
    const auto& vsc = s.vsc;
    const F4 zero = Splat(0.0f);
    const F4 one = Splat(1.0f);

    Vec4x4 in[16];
    Vec4x4 temp[12];
    Vec4x4 out[16];
    int32_t a0[4] = {0, 0, 0, 0};

    const float fog_default[4] = {1.0f, fog_coeff[0], fog_coeff[1], fog_coeff[2]};
    static constexpr float kDefaultVec0001[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    static constexpr float kDefaultVec0000[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if BR_HAS_NEON
    const float32x4_t v_def0001 = vld1q_f32(kDefaultVec0001);
    const float32x4_t v_def0000 = vld1q_f32(kDefaultVec0000);
    const float32x4_t v_deffog = vld1q_f32(fog_default);
#endif

    // Preload constant fallback attributes once per chunk
    uint8_t supplied_inputs[16];
    uint8_t num_supplied = 0;
    for (uint8_t ii = 0; ii < dp.num_inputs; ++ii) {
        const uint8_t r = dp.active_inputs[ii];
        if (!readers[r].supplied) {
            in[r].c[0] = Splat(readers[r].fallback[0]);
            in[r].c[1] = Splat(readers[r].fallback[1]);
            in[r].c[2] = Splat(readers[r].fallback[2]);
            in[r].c[3] = Splat(readers[r].fallback[3]);
        } else {
            supplied_inputs[num_supplied++] = r;
        }
    }

    auto read_src = [&](const DecodedSrc& src) -> Vec4x4 {
        Vec4x4 base;
        if (src.mux == 1) {
            base = (src.reg == 12) ? out[0] : temp[src.reg];
        } else if (src.mux == 2) {
            base = in[src.reg];
        } else if (!src.rel) {
            const auto& cv = vsc[src.reg];
            base.c[0] = Splat(cv[0]);
            base.c[1] = Splat(cv[1]);
            base.c[2] = Splat(cv[2]);
            base.c[3] = Splat(cv[3]);
        } else {
            float tx[4], ty[4], tz[4], tw[4];
            for (int lane = 0; lane < 4; ++lane) {
                int idx = std::clamp(int(src.reg) + a0[lane], 0, 191);
                const auto& cv = vsc[size_t(idx)];
                tx[lane] = cv[0];
                ty[lane] = cv[1];
                tz[lane] = cv[2];
                tw[lane] = cv[3];
            }
            base.c[0] = Load4(tx);
            base.c[1] = Load4(ty);
            base.c[2] = Load4(tz);
            base.c[3] = Load4(tw);
        }
        Vec4x4 res;
        if (src.neg) {
            res.c[0] = Neg(base.c[src.swz[0]]);
            res.c[1] = Neg(base.c[src.swz[1]]);
            res.c[2] = Neg(base.c[src.swz[2]]);
            res.c[3] = Neg(base.c[src.swz[3]]);
        } else {
            res.c[0] = base.c[src.swz[0]];
            res.c[1] = base.c[src.swz[1]];
            res.c[2] = base.c[src.swz[2]];
            res.c[3] = base.c[src.swz[3]];
        }
        return res;
    };

    auto write_masked = [](Vec4x4& dst, const Vec4x4& src, uint8_t m) {
        if (m & 8u) dst.c[0] = src.c[0];
        if (m & 4u) dst.c[1] = src.c[1];
        if (m & 2u) dst.c[2] = src.c[2];
        if (m & 1u) dst.c[3] = src.c[3];
    };

    for (uint32_t v = begin; v < end; v += 4) {
        const uint32_t lanes = std::min<uint32_t>(4u, end - v);
        const uint32_t idx[4] = {
            v,
            std::min(v + 1u, total_verts - 1u),
            std::min(v + 2u, total_verts - 1u),
            std::min(v + 3u, total_verts - 1u),
        };

        // Unpack ONLY active supplied attributes for these 4 vertices into SOA
        for (uint8_t si = 0; si < num_supplied; ++si) {
            const uint8_t r = supplied_inputs[si];
            const AttrReader& rd = readers[r];
            float xs[4], ys[4], zs[4], ws[4];
            if (rd.fmt == DXGI_FORMAT_R32G32B32_FLOAT && rd.dec == kDecodeNone) {
                for (int l = 0; l < 4; ++l) {
                    const float* f = reinterpret_cast<const float*>(rd.base + size_t(idx[l]) * rd.stride);
                    xs[l] = f[0]; ys[l] = f[1]; zs[l] = f[2];
                }
                in[r].c[0] = Load4(xs);
                in[r].c[1] = Load4(ys);
                in[r].c[2] = Load4(zs);
                in[r].c[3] = one;
                continue;
            } else if (rd.fmt == DXGI_FORMAT_R32G32B32A32_FLOAT) {
                for (int l = 0; l < 4; ++l) {
                    const float* f = reinterpret_cast<const float*>(rd.base + size_t(idx[l]) * rd.stride);
                    xs[l] = f[0]; ys[l] = f[1]; zs[l] = f[2]; ws[l] = f[3];
                }
            } else if (rd.fmt == DXGI_FORMAT_R32G32_FLOAT) {
                for (int l = 0; l < 4; ++l) {
                    const float* f = reinterpret_cast<const float*>(rd.base + size_t(idx[l]) * rd.stride);
                    xs[l] = f[0]; ys[l] = f[1];
                }
                in[r].c[0] = Load4(xs);
                in[r].c[1] = Load4(ys);
                in[r].c[2] = zero;
                in[r].c[3] = one;
                continue;
            } else {
                for (int l = 0; l < 4; ++l) {
                    float tmp[4];
                    UnpackSingleAttr(rd.fmt, rd.dec, rd.base + size_t(idx[l]) * rd.stride, tmp);
                    xs[l] = tmp[0]; ys[l] = tmp[1]; zs[l] = tmp[2]; ws[l] = tmp[3];
                }
            }
            in[r].c[0] = Load4(xs);
            in[r].c[1] = Load4(ys);
            in[r].c[2] = Load4(zs);
            in[r].c[3] = Load4(ws);
        }

        // Initialize ONLY NV2A registers touched by this shader (matches shaders.cpp kVsPrologue)
        a0[0] = a0[1] = a0[2] = a0[3] = 0;
        for (int i = 0; i < 12; ++i) {
            if ((dp.temp_mask >> i) & 1u) temp[i] = {{zero, zero, zero, zero}};
        }
        out[0] = {{zero, zero, zero, zero}};
        for (uint32_t slot = 1; slot < kCompatLanes; ++slot) {
            if (!((dp.out_written_mask >> slot) & 1u)) continue;
            const int reg = kCompatOutputs[slot];
            out[reg] = (reg == 5) ? Vec4x4{{one, zero, zero, zero}} : Vec4x4{{zero, zero, zero, one}};
        }

        // Execute pre-decoded NV2A instructions 4 vertices at a time
        for (const DecodedOp& op : dp.ops) {
            Vec4x4 mr{}, ir{};
            if (op.mac) {
                const Vec4x4 a = read_src(op.a);
                switch (op.mac) {
                    case 1:
                    case 13:
                        mr = a;
                        break;
                    case 2: {
                        const Vec4x4 b = read_src(op.b);
                        mr = {{Mul(a.c[0], b.c[0]), Mul(a.c[1], b.c[1]), Mul(a.c[2], b.c[2]), Mul(a.c[3], b.c[3])}};
                        break;
                    }
                    case 3: {
                        const Vec4x4 c = read_src(op.c);
                        mr = {{Add(a.c[0], c.c[0]), Add(a.c[1], c.c[1]), Add(a.c[2], c.c[2]), Add(a.c[3], c.c[3])}};
                        break;
                    }
                    case 4: {
                        const Vec4x4 b = read_src(op.b);
                        const Vec4x4 c = read_src(op.c);
                        mr = {{Mad(a.c[0], b.c[0], c.c[0]), Mad(a.c[1], b.c[1], c.c[1]),
                               Mad(a.c[2], b.c[2], c.c[2]), Mad(a.c[3], b.c[3], c.c[3])}};
                        break;
                    }
                    case 5: {  // DP3
                        const Vec4x4 b = read_src(op.b);
                        F4 d = Mad(a.c[2], b.c[2], Mad(a.c[1], b.c[1], Mul(a.c[0], b.c[0])));
                        mr = {{d, d, d, d}};
                        break;
                    }
                    case 6: {  // DPH
                        const Vec4x4 b = read_src(op.b);
                        F4 d = Add(Mad(a.c[2], b.c[2], Mad(a.c[1], b.c[1], Mul(a.c[0], b.c[0]))), b.c[3]);
                        mr = {{d, d, d, d}};
                        break;
                    }
                    case 7: {  // DP4
                        const Vec4x4 b = read_src(op.b);
                        F4 d = Mad(a.c[3], b.c[3], Mad(a.c[2], b.c[2], Mad(a.c[1], b.c[1], Mul(a.c[0], b.c[0]))));
                        mr = {{d, d, d, d}};
                        break;
                    }
                    case 8: {  // DST
                        const Vec4x4 b = read_src(op.b);
                        mr = {{one, Mul(a.c[1], b.c[1]), a.c[2], b.c[3]}};
                        break;
                    }
                    case 9: {  // MIN
                        const Vec4x4 b = read_src(op.b);
                        mr = {{Min(a.c[0], b.c[0]), Min(a.c[1], b.c[1]), Min(a.c[2], b.c[2]), Min(a.c[3], b.c[3])}};
                        break;
                    }
                    case 10: {  // MAX
                        const Vec4x4 b = read_src(op.b);
                        mr = {{Max(a.c[0], b.c[0]), Max(a.c[1], b.c[1]), Max(a.c[2], b.c[2]), Max(a.c[3], b.c[3])}};
                        break;
                    }
                    case 11: {  // SLT
                        const Vec4x4 b = read_src(op.b);
                        mr = {{Slt(a.c[0], b.c[0]), Slt(a.c[1], b.c[1]), Slt(a.c[2], b.c[2]), Slt(a.c[3], b.c[3])}};
                        break;
                    }
                    case 12: {  // SGE
                        const Vec4x4 b = read_src(op.b);
                        mr = {{Sge(a.c[0], b.c[0]), Sge(a.c[1], b.c[1]), Sge(a.c[2], b.c[2]), Sge(a.c[3], b.c[3])}};
                        break;
                    }
                    default:
                        break;
                }
            }
            if (op.ilu) {
                const Vec4x4 c = read_src(op.c);
                switch (op.ilu) {
                    case 1:
                        ir = c;
                        break;
                    case 2: {
                        F4 r = RcpClamped(c.c[0]);
                        ir = {{r, r, r, r}};
                        break;
                    }
                    case 3: {
                        F4 r = RccClamped(c.c[0]);
                        ir = {{r, r, r, r}};
                        break;
                    }
                    case 4: {
                        F4 r = RsqClamped(c.c[0]);
                        ir = {{r, r, r, r}};
                        break;
                    }
                    case 5: {  // EXP
                        float cv[4], r0[4], r1[4], r2[4];
                        Store4(c.c[0], cv);
                        for (int l = 0; l < 4; ++l) {
                            float e = std::floor(cv[l]);
                            r0[l] = std::exp2(e);
                            r1[l] = cv[l] - e;
                            r2[l] = std::exp2(cv[l]);
                        }
                        ir = {{Load4(r0), Load4(r1), Load4(r2), one}};
                        break;
                    }
                    case 6: {  // LOG
                        float cv[4], r0[4], r1[4], r2[4];
                        Store4(c.c[0], cv);
                        for (int l = 0; l < 4; ++l) {
                            float m = std::max(std::fabs(cv[l]), 5.42101e-20f);
                            float lt = std::log2(m);
                            float e = std::floor(lt);
                            r0[l] = e;
                            r1[l] = m / std::exp2(e);
                            r2[l] = lt;
                        }
                        ir = {{Load4(r0), Load4(r1), Load4(r2), one}};
                        break;
                    }
                    case 7: {  // LIT
                        float cx[4], cy[4], cw[4], r1[4], r2[4];
                        Store4(c.c[0], cx);
                        Store4(c.c[1], cy);
                        Store4(c.c[3], cw);
                        for (int l = 0; l < 4; ++l) {
                            float t = std::max(cx[l], 0.0f);
                            float pw = std::clamp(cw[l], -127.99609375f, 127.99609375f);
                            r1[l] = t;
                            r2[l] = t > 0.0f ? std::exp2(pw * std::log2(std::max(cy[l], 1e-20f))) : 0.0f;
                        }
                        ir = {{one, Load4(r1), Load4(r2), one}};
                        break;
                    }
                    default:
                        break;
                }
            }

            if (op.ilu_mask) {
                Vec4x4& dst = (op.ilu_dst == 12) ? out[0] : temp[op.ilu_dst];
                write_masked(dst, ir, op.ilu_mask);
            }
            if (op.mac == 13) {
                float ax[4];
                Store4(mr.c[0], ax);
                for (int l = 0; l < 4; ++l) {
                    a0[l] = std::isfinite(ax[l]) ? int32_t(std::clamp(std::floor(ax[l] + 0.001f), -256.f, 192.f)) : 0;
                }
            } else if (op.mac_mask) {
                Vec4x4& dst = (op.r == 12) ? out[0] : temp[op.r];
                write_masked(dst, mr, op.mac_mask);
            }
            if (op.out_mask) {
                write_masked(out[op.out_reg], op.use_ilu ? ir : mr, op.out_mask);
            }
        }

        // Pack radial fog coefficients into oFog.yzw (matches CompatVertexHlsl)
        if ((dp.out_written_mask >> 3) & 1u) {
            out[5].c[1] = Splat(fog_coeff[0]);
            out[5].c[2] = Splat(fog_coeff[1]);
            out[5].c[3] = Splat(fog_coeff[2]);
        }

        // Hardware NEON 4x4 transpose for written outputs; single-vector constant store for untouched slots
        for (uint32_t slot = 0; slot < kCompatLanes; ++slot) {
            if (!((dp.out_written_mask >> slot) & 1u)) {
#if BR_HAS_NEON
                const float32x4_t def = (slot == 0) ? v_def0000 : ((slot == 3) ? v_deffog : v_def0001);
                for (uint32_t l = 0; l < lanes; ++l) {
                    vst1q_f32(dst_verts + (size_t(v + l) * kCompatLanes + slot) * 4, def);
                }
#else
                const float* def = (slot == 0) ? kDefaultVec0000 : ((slot == 3) ? fog_default : kDefaultVec0001);
                for (uint32_t l = 0; l < lanes; ++l) {
                    std::memcpy(dst_verts + (size_t(v + l) * kCompatLanes + slot) * 4, def, 16);
                }
#endif
                continue;
            }
            const Vec4x4& oreg = out[kCompatOutputs[slot]];
#if BR_HAS_NEON
            alignas(16) float tr[16];
            float32x4x4_t mat = {{oreg.c[0].v, oreg.c[1].v, oreg.c[2].v, oreg.c[3].v}};
            vst4q_f32(tr, mat);
            for (uint32_t l = 0; l < lanes; ++l) {
                vst1q_f32(dst_verts + (size_t(v + l) * kCompatLanes + slot) * 4, vld1q_f32(tr + l * 4));
            }
#else
            float ox[4], oy[4], oz[4], ow[4];
            Store4(oreg.c[0], ox);
            Store4(oreg.c[1], oy);
            Store4(oreg.c[2], oz);
            Store4(oreg.c[3], ow);
            for (uint32_t l = 0; l < lanes; ++l) {
                float* dst = dst_verts + (size_t(v + l) * kCompatLanes + slot) * 4;
                dst[0] = ox[l];
                dst[1] = oy[l];
                dst[2] = oz[l];
                dst[3] = ow[l];
            }
#endif
        }
    }
}

// ---- Persistent 2-worker thread pool (lazily spawned ONLY when NEON fallback activates) ----

class Evaluator {
public:
    ~Evaluator() { StopWorkers(); }

    void Transform(const State& s, Assembled& a, std::vector<float>& out_buf) {
        if (!s.vs || s.vs->program.empty() || !a.vertex_count) return;
        const uint64_t hash = s.vs->hash;
        auto it = cache_.find(hash);
        if (it == cache_.end()) {
            it = cache_.emplace(hash, DecodeProgram(s.vs->program)).first;
        }
        const DecodedProgram& dp = it->second;

        AttrReader readers[16]{};
        for (int r = 0; r < 16; ++r) {
            if (!((dp.in_mask >> r) & 1u)) continue;
            if ((a.regs >> r) & 1u) {
                const VertexElement& el = a.elements[size_t(r)];
                const VertexBuffer& vb = a.buffers[el.buffer];
                if (vb.src) {
                    readers[r].base = vb.src + el.offset;
                    readers[r].stride = vb.stride;
                    readers[r].fmt = el.format;
                    readers[r].dec = uint8_t((a.decode >> (r * 4)) & 15u);
                    readers[r].supplied = true;
                    continue;
                }
            }
            std::memcpy(readers[r].fallback, s.vattr[size_t(r)].data(), 16);
        }

        float fog_coeff[3] = {0.0f, 0.0f, 0.0f};
        if (dp.fog_mode != 0 && dp.fog_const < 192u) {
            fog_coeff[0] = s.vsc[dp.fog_const][0];
            fog_coeff[1] = s.vsc[dp.fog_const][1];
            fog_coeff[2] = float(dp.fog_mode);
        }

        const size_t needed = size_t(a.vertex_count) * kCompatLanes * 4;
        if (out_buf.size() < needed) out_buf.resize(needed);

        if (a.vertex_count < 256u) {
            EvalRange(dp, s, readers, fog_coeff, 0, a.vertex_count, a.vertex_count, out_buf.data());
        } else {
            EnsureWorkers();
            const uint32_t total = a.vertex_count;
            const uint32_t c0 = ((total / 3u) + 3u) & ~3u;
            const uint32_t c1 = std::min(total, (((total * 2u) / 3u) + 3u) & ~3u);
            job_dp_ = &dp;
            job_s_ = &s;
            job_readers_ = readers;
            job_fog_[0] = fog_coeff[0];
            job_fog_[1] = fog_coeff[1];
            job_fog_[2] = fog_coeff[2];
            job_total_ = total;
            job_dst_ = out_buf.data();
            job_ranges_[0] = {c0, c1};
            job_ranges_[1] = {c1, total};
            workers_done_.store(0, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++gen_;
            }
            cv_.notify_all();
            // Main thread processes chunk [0, c0) in parallel with the 2 workers
            EvalRange(dp, s, readers, fog_coeff, 0, c0, total, out_buf.data());
            while (workers_done_.load(std::memory_order_acquire) < kWorkers) {
                std::this_thread::yield();
            }
        }

        // Rewire Assembled& a to the single interleaved 160-byte compat vertex stream
        a.regs = kCompatRegs;
        a.decode = 0;
        a.buffer_count = 1;
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(out_buf.data());
        a.buffers[0] = {raw, uint32_t(size_t(a.vertex_count) * kCompatStride), kCompatStride};
        for (uint32_t slot = 0; slot < kCompatLanes; ++slot) {
            a.elements[size_t(kCompatOutputs[slot])] = {DXGI_FORMAT_R32G32B32A32_FLOAT, 0, uint16_t(slot * 16)};
        }
    }

private:
    static constexpr uint32_t kWorkers = 2;

    void EnsureWorkers() {
        if (started_) return;
        started_ = true;
        stop_ = false;
        for (uint32_t id = 0; id < kWorkers; ++id) {
            workers_[id] = std::thread([this, id]() { WorkerLoop(id); });
        }
    }

    void StopWorkers() {
        if (!started_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        started_ = false;
    }

    void WorkerLoop(uint32_t id) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            const auto [b, e] = job_ranges_[id];
            if (b < e) {
                EvalRange(*job_dp_, *job_s_, job_readers_, job_fog_, b, e, job_total_, job_dst_);
            }
            workers_done_.fetch_add(1, std::memory_order_release);
        }
    }

    std::unordered_map<uint64_t, DecodedProgram> cache_;
    bool started_ = false;
    bool stop_ = false;
    uint64_t gen_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread workers_[kWorkers];
    std::atomic<uint32_t> workers_done_{0};

    const DecodedProgram* job_dp_ = nullptr;
    const State* job_s_ = nullptr;
    const AttrReader* job_readers_ = nullptr;
    float job_fog_[3] = {};
    uint32_t job_total_ = 0;
    float* job_dst_ = nullptr;
    std::pair<uint32_t, uint32_t> job_ranges_[kWorkers] = {};
};

}  // namespace gpu::neon_vs

#endif  // SH_GAME_SH2 || SH_GAME_SH4
