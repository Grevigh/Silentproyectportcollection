#pragma once
// Pure-GPU Vulkan 1.1 Compute Shader NV2A vertex evaluator (SH2 & SH4 only).
// Runs NV2A microcode directly on the GPU via VK_SHADER_STAGE_COMPUTE_BIT + SSBO
// (ByteAddressBuffer / RWByteAddressBuffer) and feeds packed outputs into the proven
// CompatVertexHlsl passthrough graphics VS.
//
// Why this exists for Arm Mali-G57 MC2 r32p1 (Vulkan 1.1.177):
//  - Bypasses Mali's broken Graphics IDVS vertex-shader UBO dynamic-indexing compiler
//    (zero flat/black world under robustBufferAccess=1, zero VK_ERROR_DEVICE_LOST).
//  - Keeps 100% of vertex math on the GPU (zero CPU NEON bottleneck on Helio G96/G99/G100).
//  - Dispatched in the frame's pre-pass upload_cb with a single COMPUTE->VERTEX_INPUT
//    barrier per submission so graphics render passes stay completely intact (rp=1).
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include <dxgiformat.h>

#include "video/nv2a_neon.h"

namespace gpu::compute_vs {

struct PushConstants {
    uint32_t vertex_count;
    uint32_t out_off;
    uint32_t vsc_off;
    uint32_t vattr_off;
    uint32_t meta_off;
    uint32_t pad;
};
static_assert(sizeof(PushConstants) == 24);

struct DrawMeta {
    uint32_t base_off[16];  // byte offset inside f.upload (vb_off + el.offset) per input reg
    uint32_t stride[16];    // byte stride per input reg
};
static_assert(sizeof(DrawMeta) == 128);

struct InputSig {
    uint8_t fmt[16] = {};  // 0 = fallback vattr[r], else DXGI_FORMAT
    uint8_t dec[16] = {};  // kDecode* nibble for reg r
};

inline std::string Fmt(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return buf;
}

inline std::string EmitInputLoad(uint8_t r, uint8_t fmt, uint8_t dec) {
    if (fmt == 0) {
        return Fmt("    float4 v%u = asfloat(in_buf.Load4(pc_vattr_off + %uu));\n", r, uint32_t(r) * 16u);
    }
    std::string s = Fmt("    float4 v%u;\n    {\n"
                        "        uint addr = in_buf.Load(pc_meta_off + %uu) + vid * in_buf.Load(pc_meta_off + %uu);\n",
                        r, uint32_t(r) * 4u, 64u + uint32_t(r) * 4u);
    switch (fmt) {
        case DXGI_FORMAT_R32G32B32A32_FLOAT:
            s += Fmt("        v%u = asfloat(in_buf.Load4(addr));\n", r);
            break;
        case DXGI_FORMAT_R32G32B32_FLOAT:
            if (dec == kDecodeFloat2H) {
                s += Fmt("        uint3 raw = in_buf.Load3(addr);\n"
                         "        v%u = float4(asfloat(raw.x), asfloat(raw.y), 0.0, asfloat(raw.z));\n",
                         r);
            } else {
                s += Fmt("        v%u = float4(asfloat(in_buf.Load3(addr)), 1.0);\n", r);
            }
            break;
        case DXGI_FORMAT_R32G32_FLOAT:
            s += Fmt("        v%u = float4(asfloat(in_buf.Load2(addr)), 0.0, 1.0);\n", r);
            break;
        case DXGI_FORMAT_R32_FLOAT:
            s += Fmt("        v%u = float4(asfloat(in_buf.Load(addr)), 0.0, 0.0, 1.0);\n", r);
            break;
        case DXGI_FORMAT_B8G8R8A8_UNORM:
            s += Fmt("        uint u = in_buf.Load(addr);\n"
                     "        v%u = float4(float((u >> 16u) & 255u), float((u >> 8u) & 255u), float(u & 255u), float((u >> 24u) & 255u)) * (1.0 / 255.0);\n",
                     r);
            break;
        case DXGI_FORMAT_R8G8B8A8_UNORM:
            s += Fmt("        uint u = in_buf.Load(addr);\n"
                     "        v%u = float4(float(u & 255u), float((u >> 8u) & 255u), float((u >> 16u) & 255u), %s) * (1.0 / 255.0);\n",
                     r, (dec == kDecodeW1) ? "255.0" : "float((u >> 24u) & 255u)");
            break;
        case DXGI_FORMAT_R8_UNORM:
            s += Fmt("        uint u = (in_buf.Load(addr & ~3u) >> ((addr & 3u) * 8u)) & 255u;\n"
                     "        v%u = float4(float(u) * (1.0 / 255.0), 0.0, 0.0, 1.0);\n",
                     r);
            break;
        case DXGI_FORMAT_R8G8_UNORM:
            s += Fmt("        uint b0 = (in_buf.Load(addr & ~3u) >> ((addr & 3u) * 8u)) & 255u;\n"
                     "        uint a1 = addr + 1u;\n"
                     "        uint b1 = (in_buf.Load(a1 & ~3u) >> ((a1 & 3u) * 8u)) & 255u;\n"
                     "        v%u = float4(float(b0) * (1.0 / 255.0), float(b1) * (1.0 / 255.0), 0.0, 1.0);\n",
                     r);
            break;
        case DXGI_FORMAT_R16_SNORM:
        case DXGI_FORMAT_R16_SINT: {
            const bool snorm = (fmt == DXGI_FORMAT_R16_SNORM);
            s += "        uint w0 = in_buf.Load(addr & ~3u) >> ((addr & 2u) * 8u);\n"
                 "        int s0 = int(w0 << 16u) >> 16;\n";
            if (snorm)
                s += Fmt("        v%u = float4(max(float(s0) * (1.0 / 32767.0), -1.0), 0.0, 0.0, 1.0);\n", r);
            else
                s += Fmt("        v%u = float4(float(s0), 0.0, 0.0, 1.0);\n", r);
            break;
        }
        case DXGI_FORMAT_R16G16_SNORM:
        case DXGI_FORMAT_R16G16_SINT: {
            const bool snorm = (fmt == DXGI_FORMAT_R16G16_SNORM);
            s += "        uint ba0 = addr; uint ba1 = addr + 2u;\n"
                 "        int s0 = int((in_buf.Load(ba0 & ~3u) >> ((ba0 & 2u) * 8u)) << 16u) >> 16;\n"
                 "        int s1 = int((in_buf.Load(ba1 & ~3u) >> ((ba1 & 2u) * 8u)) << 16u) >> 16;\n";
            if (snorm)
                s += Fmt("        v%u = float4(max(float2(float(s0), float(s1)) * (1.0 / 32767.0), -1.0), 0.0, 1.0);\n", r);
            else
                s += Fmt("        v%u = float4(float(s0), float(s1), 0.0, 1.0);\n", r);
            break;
        }
        case DXGI_FORMAT_R16G16B16A16_SNORM:
        case DXGI_FORMAT_R16G16B16A16_SINT: {
            const bool snorm = (fmt == DXGI_FORMAT_R16G16B16A16_SNORM);
            const bool w1 = (dec == kDecodeW1 || dec == kDecodeIntW1);
            s += "        uint ba0 = addr; uint ba1 = addr + 2u; uint ba2 = addr + 4u; uint ba3 = addr + 6u;\n"
                 "        int s0 = int((in_buf.Load(ba0 & ~3u) >> ((ba0 & 2u) * 8u)) << 16u) >> 16;\n"
                 "        int s1 = int((in_buf.Load(ba1 & ~3u) >> ((ba1 & 2u) * 8u)) << 16u) >> 16;\n"
                 "        int s2 = int((in_buf.Load(ba2 & ~3u) >> ((ba2 & 2u) * 8u)) << 16u) >> 16;\n"
                 "        int s3 = int((in_buf.Load(ba3 & ~3u) >> ((ba3 & 2u) * 8u)) << 16u) >> 16;\n";
            if (snorm) {
                s += Fmt("        float4 tmp = max(float4(float(s0), float(s1), float(s2), float(s3)) * (1.0 / 32767.0), -1.0);\n"
                         "        v%u = %s;\n",
                         r, w1 ? "float4(tmp.xyz, 1.0)" : "tmp");
            } else {
                s += Fmt("        v%u = float4(float(s0), float(s1), float(s2), %s);\n",
                         r, w1 ? "1.0" : "float(s3)");
            }
            break;
        }
        case DXGI_FORMAT_R32_UINT:  // kDecodePacked (Xbox NORMPACKED3: 11/11/10 signed)
            s += Fmt("        uint u = in_buf.Load(addr);\n"
                     "        int3 np = int3(int(u << 21u) >> 21, int(u << 10u) >> 21, int(u) >> 22);\n"
                     "        v%u = float4(max(float3(np) / float3(1023.0, 1023.0, 511.0), -1.0), 1.0);\n",
                     r);
            break;
        default:
            s += Fmt("        v%u = asfloat(in_buf.Load4(pc_vattr_off + %uu));\n", r, uint32_t(r) * 16u);
            break;
    }
    s += "    }\n";
    return s;
}

inline std::string EmitSrcExpr(const neon_vs::DecodedSrc& src) {
    static constexpr const char* kXyzw = "xyzw";
    std::string base;
    if (src.mux == 1) {
        base = (src.reg == 12) ? "oPos" : Fmt("R%u", src.reg);
    } else if (src.mux == 2) {
        base = Fmt("v%u", src.reg);
    } else {
        if (src.rel) {
            base = Fmt("asfloat(in_buf.Load4(pc_vsc_off + uint(clamp(a0 + %d, 0, 191)) * 16u))", int(src.reg));
        } else {
            base = Fmt("asfloat(in_buf.Load4(pc_vsc_off + %uu))", uint32_t(src.reg) * 16u);
        }
    }
    return Fmt("(%s(%s).%c%c%c%c)", src.neg ? "-" : "", base.c_str(),
               kXyzw[src.swz[0]], kXyzw[src.swz[1]], kXyzw[src.swz[2]], kXyzw[src.swz[3]]);
}

inline std::string EmitMacExpr(uint8_t op, const std::string& a, const std::string& b, const std::string& c) {
    switch (op) {
        case 1: return a;
        case 2: return "(" + a + " * " + b + ")";
        case 3: return "(" + a + " + " + c + ")";
        case 4: return "(" + a + " * " + b + " + " + c + ")";
        case 5: return "dot((" + a + ").xyz, (" + b + ").xyz).xxxx";
        case 6: return "dot(float4((" + a + ").xyz, 1.0), " + b + ").xxxx";
        case 7: return "dot(" + a + ", " + b + ").xxxx";
        case 8: return "float4(1.0, (" + a + ").y * (" + b + ").y, (" + a + ").z, (" + b + ").w)";
        case 9: return "min(" + a + ", " + b + ")";
        case 10: return "max(" + a + ", " + b + ")";
        case 11: return "(float4(1.0, 1.0, 1.0, 1.0) - step(" + b + ", " + a + "))";
        case 12: return "step(" + b + ", " + a + ")";
        case 13: return a;
        default: return "(float4)0";
    }
}

inline std::string EmitIluStmt(uint8_t op, const std::string& c) {
    switch (op) {
        case 1: return "    ir = " + c + ";\n";
        case 2:
            return "    ilu_t = (" + c + ").x; ilu_m = clamp(abs(ilu_t), 5.42101e-20, 1.84467e+19);\n"
                   "    ir = (1.0 / (ilu_t < 0.0 ? -ilu_m : ilu_m)).xxxx;\n";
        case 3:
            return "    ilu_t = (" + c + ").x; ilu_m = clamp(abs(ilu_t), 5.42101e-20, 1.84467e+19);\n"
                   "    ir = ((ilu_t < 0.0 ? -1.0 : 1.0) * clamp(1.0 / ilu_m, 5.42101e-20, 1.84467e+19)).xxxx;\n";
        case 4:
            return "    ir = rsqrt(max(abs((" + c + ").x), 5.42101e-20)).xxxx;\n";
        case 5:
            return "    ilu_t = (" + c + ").x; ilu_e = floor(ilu_t);\n"
                   "    ir = float4(exp2(ilu_e), ilu_t - ilu_e, exp2(ilu_t), 1.0);\n";
        case 6:
            return "    ilu_m = max(abs((" + c + ").x), 5.42101e-20); ilu_t = log2(ilu_m); ilu_e = floor(ilu_t);\n"
                   "    ir = float4(ilu_e, ilu_m / exp2(ilu_e), ilu_t, 1.0);\n";
        case 7:
            return "    ilu_t = max((" + c + ").x, 0.0);\n"
                   "    ilu_m = exp2(clamp((" + c + ").w, -127.99609375, 127.99609375) * log2(max((" + c + ").y, 1e-20)));\n"
                   "    ir = float4(1.0, ilu_t, ilu_t > 0.0 ? ilu_m : 0.0, 1.0);\n";
        default:
            return "    ir = (float4)0;\n";
    }
}

inline std::string GenerateComputeHlsl(const neon_vs::DecodedProgram& dp, const InputSig& sig) {
    static constexpr const char* kMask[16] = {
        "", "w", "z", "zw", "y", "yw", "yz", "yzw", "x", "xw", "xz", "xzw", "xy", "xyw", "xyz", "xyzw"};
    static constexpr const char* kOutName[16] = {
        "oPos", "", "", "oD0", "oD1", "oFog", "oPts", "oB0", "oB1", "oT0", "oT1", "oT2", "oT3", "", "", ""};

    std::string s = R"(
[[vk::binding(0, 0)]] ByteAddressBuffer in_buf;
[[vk::binding(1, 0)]] RWByteAddressBuffer out_buf;
[[vk::push_constant]]
cbuffer Push {
    uint pc_vertex_count;
    uint pc_out_off;
    uint pc_vsc_off;
    uint pc_vattr_off;
    uint pc_meta_off;
    uint pc_pad;
};

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint vid = tid.x;
    if (vid >= pc_vertex_count) return;
)";
    // Decode only the input registers actually read by this NV2A vertex program
    for (uint8_t ii = 0; ii < dp.num_inputs; ++ii) {
        const uint8_t r = dp.active_inputs[ii];
        s += EmitInputLoad(r, sig.fmt[r], sig.dec[r]);
    }
    s += R"(    int a0 = 0;
    float4 R0 = 0, R1 = 0, R2 = 0, R3 = 0, R4 = 0, R5 = 0, R6 = 0, R7 = 0, R8 = 0, R9 = 0, R10 = 0, R11 = 0;
    float4 oPos = 0;
    float4 mr = 0, ir = 0;
    float ilu_t = 0.0, ilu_m = 0.0, ilu_e = 0.0;
    float4 oD0 = float4(0, 0, 0, 1), oD1 = float4(0, 0, 0, 1), oB0 = float4(0, 0, 0, 1), oB1 = float4(0, 0, 0, 1);
    float4 oFog = float4(1, 0, 0, 0), oPts = 1;
    float4 oT0 = float4(0, 0, 0, 1), oT1 = float4(0, 0, 0, 1), oT2 = float4(0, 0, 0, 1), oT3 = float4(0, 0, 0, 1);
)";

    for (const neon_vs::DecodedOp& op : dp.ops) {
        std::string a = op.mac ? EmitSrcExpr(op.a) : std::string();
        std::string b = (op.mac >= 2 && op.mac != 3 && op.mac != 13) ? EmitSrcExpr(op.b) : std::string();
        std::string c = (op.ilu || op.mac == 3 || op.mac == 4) ? EmitSrcExpr(op.c) : std::string();
        if (op.mac) s += "    mr = " + EmitMacExpr(op.mac, a, b, c) + ";\n";
        if (op.ilu) s += EmitIluStmt(op.ilu, c);

        if (op.mac == 13) {
            s += "    a0 = clamp((int)floor(mr.x + 1e-3), -256, 192);\n";
        } else if (op.mac_mask && op.r <= 12) {
            const std::string dst = (op.r == 12) ? "oPos" : Fmt("R%u", op.r);
            s += Fmt("    %s.%s = mr.%s;\n", dst.c_str(), kMask[op.mac_mask], kMask[op.mac_mask]);
        }
        if (op.ilu_mask && op.ilu_dst <= 12) {
            const std::string dst = (op.ilu_dst == 12) ? "oPos" : Fmt("R%u", op.ilu_dst);
            s += Fmt("    %s.%s = ir.%s;\n", dst.c_str(), kMask[op.ilu_mask], kMask[op.ilu_mask]);
        }
        if (op.out_mask && kOutName[op.out_reg][0]) {
            const char* src = op.use_ilu ? "ir" : "mr";
            if (op.out_reg == 5) {
                // oFog writes scalar x into lanes indicated by op.out_mask
                s += Fmt("    oFog.%s = %s.xxxx.%s;\n", kMask[op.out_mask], src, kMask[op.out_mask]);
            } else {
                s += Fmt("    %s.%s = %s.%s;\n", kOutName[op.out_reg], kMask[op.out_mask], src, kMask[op.out_mask]);
            }
        }
    }

    if (dp.fog_mode != 0 && dp.fog_const < 192u) {
        s += Fmt("    { float4 fc = asfloat(in_buf.Load4(pc_vsc_off + %uu)); oFog.yzw = float3(fc.x, fc.y, %d.0); }\n",
                 dp.fog_const * 16u, dp.fog_mode);
    } else if ((dp.out_written_mask >> 3) & 1u) {
        // Ensure oFog.yzw is zero when radial fog is inactive so CompatVertexHlsl never reads stale fogcoeff
        s += "    oFog.yzw = float3(0.0, 0.0, 0.0);\n";
    }

    s += Fmt("    uint dst = pc_out_off + vid * %uu;\n", dp.packed_stride);
    for (uint32_t p = 0; p < dp.packed_count; ++p) {
        const int reg = neon_vs::kCompatOutputs[dp.packed_slots[p]];
        s += Fmt("    out_buf.Store4(dst + %uu, asuint(%s));\n", p * 16u, kOutName[reg]);
    }
    s += "}\n";
    return s;
}

}  // namespace gpu::compute_vs

#endif  // SH_GAME_SH2 || SH_GAME_SH4
