#pragma once
// High-speed 4-wide ARM64 NEON + multi-threaded NV2A vertex program evaluator (SH2 & SH4 only).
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

// 10 possible NV2A outputs passed to the lightweight CompatVertexHlsl GPU passthrough shader:
// oPos(0), oD0(3), oD1(4), oFog(5), oB0(7), oB1(8), oT0(9), oT1(10), oT2(11), oT3(12).
// Only slots actually written by each shader (out_written_mask) are packed and uploaded,
// cutting vertex staging + Mali GPU vertex-fetch DRAM bandwidth by 50-65% (48-80B vs 160B/vert).
inline constexpr int kCompatOutputs[10] = {0, 3, 4, 5, 7, 8, 9, 10, 11, 12};
inline constexpr uint32_t kCompatLanes = 10;
inline constexpr uint32_t kCompatStride = kCompatLanes * 16;  // max 160 bytes/vertex
inline constexpr uint16_t kCompatAllMask = 0x03FFu;
inline constexpr uint16_t kCompatRegs =
    (1u << 0) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 7) | (1u << 8) |
    (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12);
inline constexpr uint64_t kCompatVsKey = 0x4E454F4E56503033ull;

inline std::string CompatVertexHlsl(uint16_t written_mask = kCompatAllMask) {
    written_mask |= 1u;  // oPos is always present
    auto has = [&](uint32_t slot) -> bool { return ((written_mask >> slot) & 1u) != 0; };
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
)";
    static constexpr const char* kAttrDecl[10] = {
        "    float4 v0 : ATTR0;\n",   "    float4 v3 : ATTR3;\n",   "    float4 v4 : ATTR4;\n",
        "    float4 v5 : ATTR5;\n",   "    float4 v7 : ATTR7;\n",   "    float4 v8 : ATTR8;\n",
        "    float4 v9 : ATTR9;\n",   "    float4 v10 : ATTR10;\n", "    float4 v11 : ATTR11;\n",
        "    float4 v12 : ATTR12;\n",
    };
    for (uint32_t slot = 0; slot < kCompatLanes; ++slot) {
        if (has(slot)) s += kAttrDecl[slot];
    }
    s += "};\nVOut main(VIn i) {\n";
    s += "    float4 oPos = i.v0;\n";
    s += has(1) ? "    float4 oD0 = i.v3;\n" : "    float4 oD0 = float4(0, 0, 0, 1);\n";
    s += has(2) ? "    float4 oD1 = i.v4;\n" : "    float4 oD1 = float4(0, 0, 0, 1);\n";
    s += has(3) ? "    float4 oFog = i.v5;\n" : "    float4 oFog = float4(1, 0, 0, 0);\n";
    s += has(4) ? "    float4 oB0 = i.v7;\n" : "    float4 oB0 = float4(0, 0, 0, 1);\n";
    s += has(5) ? "    float4 oB1 = i.v8;\n" : "    float4 oB1 = float4(0, 0, 0, 1);\n";
    s += has(6) ? "    float4 oT0 = i.v9;\n" : "    float4 oT0 = float4(0, 0, 0, 1);\n";
    s += has(7) ? "    float4 oT1 = i.v10;\n" : "    float4 oT1 = float4(0, 0, 0, 1);\n";
    s += has(8) ? "    float4 oT2 = i.v11;\n" : "    float4 oT2 = float4(0, 0, 0, 1);\n";
    s += has(9) ? "    float4 oT3 = i.v12;\n" : "    float4 oT3 = float4(0, 0, 0, 1);\n";
    s += R"(    float3 fogcoeff = oFog.yzw;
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
// Hardware NEON lane-indexed dot products (4 instructions, zero broadcasts/copies)
[[gnu::always_inline]] inline float32x4_t MulConstLane(float32x4_t a, float32x4_t cv, uint8_t lane) {
    switch (lane) {
        case 0: return vmulq_laneq_f32(a, cv, 0);
        case 1: return vmulq_laneq_f32(a, cv, 1);
        case 2: return vmulq_laneq_f32(a, cv, 2);
        default: return vmulq_laneq_f32(a, cv, 3);
    }
}
[[gnu::always_inline]] inline float32x4_t FmaConstLane(float32x4_t acc, float32x4_t a, float32x4_t cv, uint8_t lane) {
    switch (lane) {
        case 0: return vfmaq_laneq_f32(acc, a, cv, 0);
        case 1: return vfmaq_laneq_f32(acc, a, cv, 1);
        case 2: return vfmaq_laneq_f32(acc, a, cv, 2);
        default: return vfmaq_laneq_f32(acc, a, cv, 3);
    }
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
    uint8_t mux = 0;      // 1=temp/oPos, 2=input, 3=constant
    uint8_t reg = 0;      // temp(0..12), input(0..15), or const(0..191)
    uint8_t swz[4] = {};
    uint8_t neg = 0;
    uint8_t rel = 0;      // 1 if constant indexed by a0
    uint8_t id_swz = 0;   // 1 if swz == {0,1,2,3}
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
    uint8_t eff_mask = 0;  // union of channels actually consumed from MAC result
    DecodedSrc a, b, c;
};

struct DecodedProgram {
    std::vector<DecodedOp> ops;
    uint16_t in_mask = 0;
    uint16_t temp_mask = 0;
    uint16_t out_written_mask = 1u;  // bitmask over kCompatOutputs slots (0..9); slot 0 (oPos) always set
    uint8_t active_inputs[16] = {};
    uint8_t num_inputs = 0;
    uint8_t packed_slots[10] = {};   // compact list of written slot indices
    uint8_t packed_count = 0;
    uint32_t packed_stride = 16;
    uint16_t packed_regs = 1u;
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
                s.id_swz = uint8_t(s.swz[0] == 0 && s.swz[1] == 1 && s.swz[2] == 2 && s.swz[3] == 3);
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
            op.eff_mask = (op.mac == 13) ? 8u : uint8_t(op.mac_mask | (op.use_ilu ? 0u : op.out_mask));
            dp.ops.push_back(op);
        }
        if (fld(t, 3, 0, 1)) break;
    }
    if (dp.fog_mode != 0) dp.out_written_mask |= uint16_t(1u << 3);  // radial fogcoeff lives in oFog.yzw
    for (uint8_t r = 0; r < 16; ++r) {
        if ((dp.in_mask >> r) & 1u) dp.active_inputs[dp.num_inputs++] = r;
    }
    dp.packed_count = 0;
    dp.packed_regs = 0;
    for (uint8_t slot = 0; slot < kCompatLanes; ++slot) {
        if ((dp.out_written_mask >> slot) & 1u) {
            dp.packed_slots[dp.packed_count++] = slot;
            dp.packed_regs |= uint16_t(1u << kCompatOutputs[slot]);
        }
    }
    dp.packed_stride = uint32_t(dp.packed_count) * 16u;
    return dp;
}

// ---- Direct attribute unpacker (NEON 4-wide SOA unpack for hot formats + generic fallback) ----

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

#if BR_HAS_NEON
[[gnu::always_inline]] inline void Transpose4x4(float32x4_t r0, float32x4_t r1, float32x4_t r2, float32x4_t r3,
                                                Vec4x4& dst) {
    float32x4_t t0 = vtrn1q_f32(r0, r1);
    float32x4_t t1 = vtrn2q_f32(r0, r1);
    float32x4_t t2 = vtrn1q_f32(r2, r3);
    float32x4_t t3 = vtrn2q_f32(r2, r3);
    dst.c[0].v = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
    dst.c[1].v = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
    dst.c[2].v = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
    dst.c[3].v = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
}
#endif

inline void Unpack4Attr(const AttrReader& rd, const uint32_t idx[4], bool contiguous, Vec4x4& dst, F4 zero, F4 one) {
    const uint8_t* p0 = rd.base + size_t(idx[0]) * rd.stride;
    const uint8_t* p1 = rd.base + size_t(idx[1]) * rd.stride;
    const uint8_t* p2 = rd.base + size_t(idx[2]) * rd.stride;
    const uint8_t* p3 = rd.base + size_t(idx[3]) * rd.stride;
#if BR_HAS_NEON
    if (rd.fmt == DXGI_FORMAT_R32G32B32_FLOAT && rd.dec == kDecodeNone) {
        if (contiguous && rd.stride == 12u) {
            float32x4x3_t v = vld3q_f32(reinterpret_cast<const float*>(p0));
            dst.c[0].v = v.val[0];
            dst.c[1].v = v.val[1];
            dst.c[2].v = v.val[2];
            dst.c[3] = one;
            return;
        }
        auto load3 = [](const uint8_t* p) -> float32x4_t {
            float32x2_t xy = vld1_f32(reinterpret_cast<const float*>(p));
            float32x2_t z1 = vld1_lane_f32(reinterpret_cast<const float*>(p + 8), vdup_n_f32(1.0f), 0);
            return vcombine_f32(xy, z1);
        };
        Transpose4x4(load3(p0), load3(p1), load3(p2), load3(p3), dst);
        dst.c[3] = one;
        return;
    }
    if (rd.fmt == DXGI_FORMAT_R32G32B32A32_FLOAT) {
        if (contiguous && rd.stride == 16u) {
            float32x4x4_t v = vld4q_f32(reinterpret_cast<const float*>(p0));
            dst.c[0].v = v.val[0];
            dst.c[1].v = v.val[1];
            dst.c[2].v = v.val[2];
            dst.c[3].v = v.val[3];
            return;
        }
        Transpose4x4(vld1q_f32(reinterpret_cast<const float*>(p0)),
                     vld1q_f32(reinterpret_cast<const float*>(p1)),
                     vld1q_f32(reinterpret_cast<const float*>(p2)),
                     vld1q_f32(reinterpret_cast<const float*>(p3)), dst);
        return;
    }
    if (rd.fmt == DXGI_FORMAT_R32G32_FLOAT) {
        if (contiguous && rd.stride == 8u) {
            float32x4x2_t v = vld2q_f32(reinterpret_cast<const float*>(p0));
            dst.c[0].v = v.val[0];
            dst.c[1].v = v.val[1];
            dst.c[2] = zero;
            dst.c[3] = one;
            return;
        }
        float32x2_t a0 = vld1_f32(reinterpret_cast<const float*>(p0));
        float32x2_t a1 = vld1_f32(reinterpret_cast<const float*>(p1));
        float32x2_t a2 = vld1_f32(reinterpret_cast<const float*>(p2));
        float32x2_t a3 = vld1_f32(reinterpret_cast<const float*>(p3));
        float32x4_t q01 = vcombine_f32(a0, a1);
        float32x4_t q23 = vcombine_f32(a2, a3);
        dst.c[0].v = vuzp1q_f32(q01, q23);
        dst.c[1].v = vuzp2q_f32(q01, q23);
        dst.c[2] = zero;
        dst.c[3] = one;
        return;
    }
    if (rd.fmt == DXGI_FORMAT_B8G8R8A8_UNORM || rd.fmt == DXGI_FORMAT_R8G8B8A8_UNORM) {
        uint32_t w[4];
        std::memcpy(&w[0], p0, 4);
        std::memcpy(&w[1], p1, 4);
        std::memcpy(&w[2], p2, 4);
        std::memcpy(&w[3], p3, 4);
        const uint8x16_t raw = vreinterpretq_u8_u32(vld1q_u32(w));
        const uint16x8_t lo16 = vmovl_u8(vget_low_u8(raw));
        const uint16x8_t hi16 = vmovl_u8(vget_high_u8(raw));
        const float32x4_t inv255 = vdupq_n_f32(1.0f / 255.0f);
        float32x4_t r0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), inv255);
        float32x4_t r1 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), inv255);
        float32x4_t r2 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), inv255);
        float32x4_t r3 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), inv255);
        Transpose4x4(r0, r1, r2, r3, dst);
        if (rd.fmt == DXGI_FORMAT_B8G8R8A8_UNORM) {
            std::swap(dst.c[0], dst.c[2]);
        } else if (rd.dec == kDecodeW1) {
            dst.c[3] = one;
        }
        return;
    }
    if (rd.fmt == DXGI_FORMAT_R16G16B16A16_SNORM) {
        const float32x4_t inv = vdupq_n_f32(1.0f / 32767.0f);
        const float32x4_t neg1 = vdupq_n_f32(-1.0f);
        auto ld_sn = [&](const uint8_t* p) -> float32x4_t {
            int16x4_t s = vld1_s16(reinterpret_cast<const int16_t*>(p));
            return vmaxq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(s)), inv), neg1);
        };
        Transpose4x4(ld_sn(p0), ld_sn(p1), ld_sn(p2), ld_sn(p3), dst);
        if (rd.dec == kDecodeW1) dst.c[3] = one;
        return;
    }
#endif
    float xs[4], ys[4], zs[4], ws[4];
    const uint8_t* ptrs[4] = {p0, p1, p2, p3};
    for (int l = 0; l < 4; ++l) {
        float tmp[4];
        UnpackSingleAttr(rd.fmt, rd.dec, ptrs[l], tmp);
        xs[l] = tmp[0]; ys[l] = tmp[1]; zs[l] = tmp[2]; ws[l] = tmp[3];
    }
    dst.c[0] = Load4(xs);
    dst.c[1] = Load4(ys);
    dst.c[2] = Load4(zs);
    dst.c[3] = Load4(ws);
}

inline void EvalRange(const DecodedProgram& dp, const State& s, const AttrReader readers[16],
                      const float fog_coeff[3], uint32_t begin, uint32_t end, uint32_t total_verts,
                      float* dst_verts) {
    const auto& vsc = s.vsc;
    const F4 zero = Splat(0.0f);
    const F4 one = Splat(1.0f);
    const uint32_t packed_count = dp.packed_count;

    Vec4x4 in[16];
    Vec4x4 temp[12];
    Vec4x4 out[16];
    int32_t a0[4] = {0, 0, 0, 0};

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
        } else if (a0[0] == a0[1] && a0[0] == a0[2] && a0[0] == a0[3]) {
            // Uniform bone index fast-path (~90% of adjacent skinned character vertices!)
            const int idx = std::clamp(int(src.reg) + a0[0], 0, 191);
            const auto& cv = vsc[size_t(idx)];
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
        if (src.id_swz && !src.neg) return base;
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

#if BR_HAS_NEON
    // Fast constant-register dot-product helper using ARM64 vfmaq_laneq_f32 (0 splats, 0 Vec4x4 copies)
    auto try_const_ptr = [&](const DecodedSrc& src) -> const float* {
        if (src.mux != 3) return nullptr;
        if (!src.rel) return vsc[src.reg].data();
        if (a0[0] == a0[1] && a0[0] == a0[2] && a0[0] == a0[3]) {
            return vsc[size_t(std::clamp(int(src.reg) + a0[0], 0, 191))].data();
        }
        return nullptr;
    };
    auto dot_with_const = [](const Vec4x4& v, const float* cptr, const DecodedSrc& csrc, int mode) -> F4 {
        float32x4_t cv = vld1q_f32(cptr);
        if (csrc.neg) cv = vnegq_f32(cv);
        float32x4_t d;
        if (csrc.id_swz) {
            d = vmulq_laneq_f32(v.c[0].v, cv, 0);
            d = vfmaq_laneq_f32(d, v.c[1].v, cv, 1);
            d = vfmaq_laneq_f32(d, v.c[2].v, cv, 2);
            if (mode == 7) d = vfmaq_laneq_f32(d, v.c[3].v, cv, 3);
            else if (mode == 6) d = vaddq_f32(d, vdupq_laneq_f32(cv, 3));
        } else {
            d = MulConstLane(v.c[0].v, cv, csrc.swz[0]);
            d = FmaConstLane(d, v.c[1].v, cv, csrc.swz[1]);
            d = FmaConstLane(d, v.c[2].v, cv, csrc.swz[2]);
            if (mode == 7) d = FmaConstLane(d, v.c[3].v, cv, csrc.swz[3]);
            else if (mode == 6) d = vaddq_f32(d, vdupq_n_f32(csrc.neg ? -cptr[csrc.swz[3]] : cptr[csrc.swz[3]]));
        }
        return {d};
    };
#endif

    auto write_masked = [](Vec4x4& dst, const Vec4x4& src, uint8_t m) {
        if (m & 8u) dst.c[0] = src.c[0];
        if (m & 4u) dst.c[1] = src.c[1];
        if (m & 2u) dst.c[2] = src.c[2];
        if (m & 1u) dst.c[3] = src.c[3];
    };
    auto write_scalar_masked = [](Vec4x4& dst, F4 s, uint8_t m) {
        if (m & 8u) dst.c[0] = s;
        if (m & 4u) dst.c[1] = s;
        if (m & 2u) dst.c[2] = s;
        if (m & 1u) dst.c[3] = s;
    };

    for (uint32_t v = begin; v < end; v += 4) {
        const uint32_t lanes = std::min<uint32_t>(4u, end - v);
        const bool contiguous = (v + 3u < total_verts);
        const uint32_t idx[4] = {
            v,
            contiguous ? (v + 1u) : std::min(v + 1u, total_verts - 1u),
            contiguous ? (v + 2u) : std::min(v + 2u, total_verts - 1u),
            contiguous ? (v + 3u) : std::min(v + 3u, total_verts - 1u),
        };

        // Unpack ONLY active supplied attributes for these 4 vertices straight into NEON SOA
        for (uint8_t si = 0; si < num_supplied; ++si) {
            const uint8_t r = supplied_inputs[si];
            Unpack4Attr(readers[r], idx, contiguous, in[r], zero, one);
        }

        // Initialize ONLY NV2A registers touched by this shader (matches shaders.cpp kVsPrologue)
        a0[0] = a0[1] = a0[2] = a0[3] = 0;
        for (int i = 0; i < 12; ++i) {
            if ((dp.temp_mask >> i) & 1u) temp[i] = {{zero, zero, zero, zero}};
        }
        out[0] = {{zero, zero, zero, zero}};
        for (uint32_t p = 1; p < packed_count; ++p) {
            const int reg = kCompatOutputs[dp.packed_slots[p]];
            out[reg] = (reg == 5) ? Vec4x4{{one, zero, zero, zero}} : Vec4x4{{zero, zero, zero, one}};
        }

        // Execute pre-decoded NV2A instructions 4 vertices at a time
        for (const DecodedOp& op : dp.ops) {
            Vec4x4 mr{}, ir{};
            F4 dot_val{};
            bool is_dot = false;
            if (op.mac) {
                const uint8_t em = op.eff_mask;
                if (op.mac == 5 || op.mac == 6 || op.mac == 7) {
                    is_dot = true;
#if BR_HAS_NEON
                    if (const float* bc = try_const_ptr(op.b)) {
                        const Vec4x4 a = read_src(op.a);
                        dot_val = dot_with_const(a, bc, op.b, op.mac);
                    } else if (op.mac != 6 && try_const_ptr(op.a) != nullptr) {
                        const float* ac = try_const_ptr(op.a);
                        const Vec4x4 b = read_src(op.b);
                        dot_val = dot_with_const(b, ac, op.a, op.mac);
                    } else
#endif
                    {
                        const Vec4x4 a = read_src(op.a);
                        const Vec4x4 b = read_src(op.b);
                        F4 d = Mad(a.c[2], b.c[2], Mad(a.c[1], b.c[1], Mul(a.c[0], b.c[0])));
                        if (op.mac == 7) d = Mad(a.c[3], b.c[3], d);
                        else if (op.mac == 6) d = Add(d, b.c[3]);
                        dot_val = d;
                    }
                } else {
                    const Vec4x4 a = read_src(op.a);
                    switch (op.mac) {
                        case 1:
                        case 13:
                            mr = a;
                            break;
                        case 2: {
                            const Vec4x4 b = read_src(op.b);
                            if (em & 8u) mr.c[0] = Mul(a.c[0], b.c[0]);
                            if (em & 4u) mr.c[1] = Mul(a.c[1], b.c[1]);
                            if (em & 2u) mr.c[2] = Mul(a.c[2], b.c[2]);
                            if (em & 1u) mr.c[3] = Mul(a.c[3], b.c[3]);
                            break;
                        }
                        case 3: {
                            const Vec4x4 c = read_src(op.c);
                            if (em & 8u) mr.c[0] = Add(a.c[0], c.c[0]);
                            if (em & 4u) mr.c[1] = Add(a.c[1], c.c[1]);
                            if (em & 2u) mr.c[2] = Add(a.c[2], c.c[2]);
                            if (em & 1u) mr.c[3] = Add(a.c[3], c.c[3]);
                            break;
                        }
                        case 4: {
                            const Vec4x4 b = read_src(op.b);
                            const Vec4x4 c = read_src(op.c);
                            if (em & 8u) mr.c[0] = Mad(a.c[0], b.c[0], c.c[0]);
                            if (em & 4u) mr.c[1] = Mad(a.c[1], b.c[1], c.c[1]);
                            if (em & 2u) mr.c[2] = Mad(a.c[2], b.c[2], c.c[2]);
                            if (em & 1u) mr.c[3] = Mad(a.c[3], b.c[3], c.c[3]);
                            break;
                        }
                        case 8: {  // DST
                            const Vec4x4 b = read_src(op.b);
                            mr = {{one, Mul(a.c[1], b.c[1]), a.c[2], b.c[3]}};
                            break;
                        }
                        case 9: {  // MIN
                            const Vec4x4 b = read_src(op.b);
                            if (em & 8u) mr.c[0] = Min(a.c[0], b.c[0]);
                            if (em & 4u) mr.c[1] = Min(a.c[1], b.c[1]);
                            if (em & 2u) mr.c[2] = Min(a.c[2], b.c[2]);
                            if (em & 1u) mr.c[3] = Min(a.c[3], b.c[3]);
                            break;
                        }
                        case 10: {  // MAX
                            const Vec4x4 b = read_src(op.b);
                            if (em & 8u) mr.c[0] = Max(a.c[0], b.c[0]);
                            if (em & 4u) mr.c[1] = Max(a.c[1], b.c[1]);
                            if (em & 2u) mr.c[2] = Max(a.c[2], b.c[2]);
                            if (em & 1u) mr.c[3] = Max(a.c[3], b.c[3]);
                            break;
                        }
                        case 11: {  // SLT
                            const Vec4x4 b = read_src(op.b);
                            if (em & 8u) mr.c[0] = Slt(a.c[0], b.c[0]);
                            if (em & 4u) mr.c[1] = Slt(a.c[1], b.c[1]);
                            if (em & 2u) mr.c[2] = Slt(a.c[2], b.c[2]);
                            if (em & 1u) mr.c[3] = Slt(a.c[3], b.c[3]);
                            break;
                        }
                        case 12: {  // SGE
                            const Vec4x4 b = read_src(op.b);
                            if (em & 8u) mr.c[0] = Sge(a.c[0], b.c[0]);
                            if (em & 4u) mr.c[1] = Sge(a.c[1], b.c[1]);
                            if (em & 2u) mr.c[2] = Sge(a.c[2], b.c[2]);
                            if (em & 1u) mr.c[3] = Sge(a.c[3], b.c[3]);
                            break;
                        }
                        default:
                            break;
                    }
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
                if (is_dot) write_scalar_masked(dst, dot_val, op.mac_mask);
                else write_masked(dst, mr, op.mac_mask);
            }
            if (op.out_mask) {
                if (op.use_ilu) write_masked(out[op.out_reg], ir, op.out_mask);
                else if (is_dot) write_scalar_masked(out[op.out_reg], dot_val, op.out_mask);
                else write_masked(out[op.out_reg], mr, op.out_mask);
            }
        }

        // Pack radial fog coefficients into oFog.yzw (matches CompatVertexHlsl)
        if ((dp.out_written_mask >> 3) & 1u) {
            out[5].c[1] = Splat(fog_coeff[0]);
            out[5].c[2] = Splat(fog_coeff[1]);
            out[5].c[3] = Splat(fog_coeff[2]);
        }

        // Hardware NEON 4x4 transpose for ONLY the written output slots (compact stride!)
        // Writes strictly sequentially from L1 stack buffer so dst_verts can be write-combined GPU memory!
        for (uint32_t p = 0; p < packed_count; ++p) {
            const uint8_t slot = dp.packed_slots[p];
            const Vec4x4& oreg = out[kCompatOutputs[slot]];
#if BR_HAS_NEON
            alignas(16) float tr[16];
            float32x4x4_t mat = {{oreg.c[0].v, oreg.c[1].v, oreg.c[2].v, oreg.c[3].v}};
            vst4q_f32(tr, mat);
            for (uint32_t l = 0; l < lanes; ++l) {
                vst1q_f32(dst_verts + (size_t(v + l) * packed_count + p) * 4, vld1q_f32(tr + l * 4));
            }
#else
            float ox[4], oy[4], oz[4], ow[4];
            Store4(oreg.c[0], ox);
            Store4(oreg.c[1], oy);
            Store4(oreg.c[2], oz);
            Store4(oreg.c[3], ow);
            for (uint32_t l = 0; l < lanes; ++l) {
                float* dst = dst_verts + (size_t(v + l) * packed_count + p) * 4;
                dst[0] = ox[l];
                dst[1] = oy[l];
                dst[2] = oz[l];
                dst[3] = ow[l];
            }
#endif
        }
    }
}

// ---- Persistent 2-worker spin-then-sleep pool (lazily spawned ONLY when NEON fallback activates) ----

class Evaluator {
public:
    ~Evaluator() { StopWorkers(); }

    // Lookup or decode the NV2A program metadata (also shared with Pure-GPU Compute VS)
    const DecodedProgram& GetProgram(const State& s) { return LookupProgram(s); }

    // Prepare compact output layout in `a` and return written_mask & required byte size
    // without allocating or running the transform yet (enables zero-copy direct Upload() or GPU Compute output).
    uint16_t PrepareLayout(const State& s, Assembled& a, uint32_t& out_bytes) {
        out_bytes = 0;
        if (!s.vs || s.vs->program.empty() || !a.vertex_count) return kCompatAllMask;
        const DecodedProgram& dp = LookupProgram(s);
        out_bytes = uint32_t(size_t(a.vertex_count) * dp.packed_stride);
        a.regs = dp.packed_regs;
        a.decode = 0;
        a.buffer_count = 1;
        a.buffers[0] = {nullptr, out_bytes, dp.packed_stride};
        for (uint32_t p = 0; p < dp.packed_count; ++p) {
            const int reg = kCompatOutputs[dp.packed_slots[p]];
            a.elements[size_t(reg)] = {DXGI_FORMAT_R32G32B32A32_FLOAT, 0, uint16_t(p * 16)};
        }
        return dp.out_written_mask;
    }

    // Transform `raw_a` directly into `dst_verts` (can be mapped Vulkan Upload() memory — write-only!).
    // Uses dynamic 64-vertex atomic work-stealing so big.LITTLE CPUs (e.g. Helio G99 2xA76 + 6xA55)
    // never stall the fast render core waiting on slower efficiency cores.
    void TransformInto(const State& s, const VertexBuffer* raw_bufs, const VertexElement* raw_elems,
                       uint16_t raw_regs, uint64_t raw_decode, uint32_t vertex_count, float* dst_verts) {
        if (!s.vs || s.vs->program.empty() || !vertex_count || !dst_verts) return;
        const DecodedProgram& dp = LookupProgram(s);

        AttrReader readers[16]{};
        for (uint8_t ii = 0; ii < dp.num_inputs; ++ii) {
            const uint8_t r = dp.active_inputs[ii];
            if ((raw_regs >> r) & 1u) {
                const VertexElement& el = raw_elems[size_t(r)];
                const VertexBuffer& vb = raw_bufs[el.buffer];
                if (vb.src) {
                    readers[r].base = vb.src + el.offset;
                    readers[r].stride = vb.stride;
                    readers[r].fmt = el.format;
                    readers[r].dec = uint8_t((raw_decode >> (r * 4)) & 15u);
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

        if (vertex_count < 256u) {
            EvalRange(dp, s, readers, fog_coeff, 0, vertex_count, vertex_count, dst_verts);
            return;
        }

        EnsureWorkers();
        job_dp_ = &dp;
        job_s_ = &s;
        job_readers_ = readers;
        job_fog_[0] = fog_coeff[0];
        job_fog_[1] = fog_coeff[1];
        job_fog_[2] = fog_coeff[2];
        job_total_ = vertex_count;
        job_dst_ = dst_verts;
        job_next_.store(0, std::memory_order_relaxed);
        workers_done_.store(0, std::memory_order_release);
        job_seq_.fetch_add(1, std::memory_order_release);
        // Only touch mutex/condvar when at least one worker actually went to sleep (0 syscalls during active frames!)
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        // Dynamic work-stealing on main render thread (big core naturally completes most chunks)
        RunChunks();
        while (workers_done_.load(std::memory_order_acquire) < kWorkers) {
            std::this_thread::yield();
        }
    }

    void TransformInto(const State& s, const Assembled& raw_a, float* dst_verts) {
        TransformInto(s, raw_a.buffers.data(), raw_a.elements.data(), raw_a.regs, raw_a.decode, raw_a.vertex_count, dst_verts);
    }

    // Convenience helper (used by smoke tests / buffered callers)
    uint16_t Transform(const State& s, Assembled& a, std::vector<float>& out_buf) {
        if (!s.vs || s.vs->program.empty() || !a.vertex_count) return kCompatAllMask;
        Assembled raw_a = a;
        uint32_t out_bytes = 0;
        uint16_t mask = PrepareLayout(s, a, out_bytes);
        const size_t needed = size_t(out_bytes) / sizeof(float);
        if (out_buf.size() < needed) out_buf.resize(needed);
        TransformInto(s, raw_a, out_buf.data());
        a.buffers[0].src = reinterpret_cast<const uint8_t*>(out_buf.data());
        return mask;
    }

private:
    static constexpr uint32_t kWorkers = 2;

    const DecodedProgram& LookupProgram(const State& s) {
        const uint64_t hash = s.vs->hash;
        auto it = cache_.find(hash);
        if (it == cache_.end()) {
            it = cache_.emplace(hash, DecodeProgram(s.vs->program)).first;
        }
        return it->second;
    }

    void EnsureWorkers() {
        if (started_) return;
        started_ = true;
        stop_.store(false, std::memory_order_release);
        for (uint32_t id = 0; id < kWorkers; ++id) {
            workers_[id] = std::thread([this, id]() { WorkerLoop(id); });
        }
    }

    void StopWorkers() {
        if (!started_) return;
        stop_.store(true, std::memory_order_release);
        job_seq_.fetch_add(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        started_ = false;
    }

    void RunChunks() {
        constexpr uint32_t kChunk = 64u;
        const uint32_t total = job_total_;
        for (;;) {
            const uint32_t b = job_next_.fetch_add(kChunk, std::memory_order_relaxed);
            if (b >= total) break;
            const uint32_t e = std::min(b + kChunk, total);
            EvalRange(*job_dp_, *job_s_, job_readers_, job_fog_, b, e, total, job_dst_);
        }
    }

    void WorkerLoop(uint32_t /*id*/) {
        uint64_t seen = 0;
        for (;;) {
            // Brief spin avoids futex wake latency between back-to-back draws in the same frame;
            // auto-parks on cv_ when idle between frames so CPU/battery stay cool.
            uint64_t cur = job_seq_.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int spin = 0; spin < 120; ++spin) {
                    std::this_thread::yield();
                    cur = job_seq_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            }
            if (cur == seen) {
                sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return job_seq_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_acquire); });
                sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                cur = job_seq_.load(std::memory_order_acquire);
            }
            seen = cur;
            if (stop_.load(std::memory_order_acquire)) return;
            RunChunks();
            workers_done_.fetch_add(1, std::memory_order_release);
        }
    }

    std::unordered_map<uint64_t, DecodedProgram> cache_;
    bool started_ = false;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> job_seq_{0};
    std::atomic<int> sleeping_workers_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread workers_[kWorkers];
    std::atomic<uint32_t> workers_done_{0};
    std::atomic<uint32_t> job_next_{0};

    const DecodedProgram* job_dp_ = nullptr;
    const State* job_s_ = nullptr;
    const AttrReader* job_readers_ = nullptr;
    float job_fog_[3] = {};
    uint32_t job_total_ = 0;
    float* job_dst_ = nullptr;
};

}  // namespace gpu::neon_vs

#endif  // SH_GAME_SH2 || SH_GAME_SH4
