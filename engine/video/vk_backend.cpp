// The title's Direct3D 8 calls drawn with Vulkan 1.1, dynamic rendering and a timeline semaphore. The SDK's
// translated shaders are HLSL, which glslang turns into SPIR-V (vk_shader.cpp).
#include <vulkan/vulkan.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <dxgiformat.h>

#include "app/app.h"
#include "core/config.h"
#include "core/logger.h"
#include "core/runtime_host.h"
#include "core/storage.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/shaders.h"
#include "gpu/texture.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"
#include "video/etc2_transcode.h"
#include "video/gpu_profile.h"
#include "video/shader_compiler.h"
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
#include "video/nv2a_neon.h"
#include "video/nv2a_compute.h"
#endif
#ifdef SH_GAME_SH2
#include "video/sh2_gpu_trace.h"
#endif

namespace gpu {

namespace {

constexpr int kFrames = 3;

// A lost VkDevice cannot finish outstanding work. Don't return to a caller
// that would recycle in-flight resources, copy a readback or present a bad frame.
[[noreturn]] void StopRenderer(VkResult result, const char* operation) {
#ifdef SH_GAME_SH2
    sh2::trace::gpu.Dump(operation, int(result));
#endif
    LOGE("vulkan: %s failed (%d); stopping game session", operation, int(result));
    logx::Flush();
    br::config::Telemetry().renderer_error.store(int(result), std::memory_order_relaxed);
#ifdef __ANDROID__
    // GameActivity checks telemetry every 350 ms, even with the HUD hidden.
    // Bound the fallback if Android has already taken the activity away.
    SDL_Delay(1500);
#endif
    kernel::Shutdown(1);
}

inline void CheckGpu(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) StopRenderer(result, operation);
}

template<class Wait>
void WaitForGpu(const char* operation, Wait wait) {
    // Some mobile drivers never signal a fence after a reset. Count only
    // foreground timeouts; sleep/resume must not terminate a healthy session.
    unsigned timeouts = 0;
    for (;;) {
        const VkResult r = wait(500'000'000ull);
        if (r != VK_TIMEOUT) return CheckGpu(r, operation);
        if (!br::host::Foreground()) timeouts = 0;
        else if (++timeouts >= 16) StopRenderer(r, operation);
    }
}

constexpr VkDeviceSize kUploadSize = 24ull << 20;  // per frame: vertices, indices, constants, texture bursts (building transitions)
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
constexpr VkDeviceSize kCsOutSize = 16ull << 20;   // per frame: GPU-local Compute VS packed vertex output SSBO/VB
#endif
constexpr VkDeviceSize kUboRange = 3072;           // b0 and b1: 192 vertex constants, DrawConstants under it
constexpr VkDeviceSize kUboAlign = 256;
constexpr VkFormat kBgra = VK_FORMAT_B8G8R8A8_UNORM;
constexpr uint32_t kSetsPerPool = 1024;
static_assert(sizeof(DrawConstants) <= kUboRange);

// Fast single-tap blit shader for standard Present() without post-filter or gamma LUT:
// eliminates nested loops, fwidth(), and branching across all 1M+ swapchain pixels on Mali GPUs.
// xform carries the 2x2 Android swapchain pre-rotation matrix so SurfaceFlinger skips GPU rotation.
const char* kFastBlitHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; float4 src; float4 post; float4 xform; };
Texture2D img : register(t0);
SamplerState ls : register(s0);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    float2 q = t * float2(2, -2) + float2(-1, 1);
    o.p = float4(q.x * xform.x + q.y * xform.y, q.x * xform.z + q.y * xform.w, 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float4 psmain(O i) : SV_Target {
    return float4(img.SampleLevel(ls, i.uv, 0).rgb, 1.0);
}
)";

// Single-tap gamma-LUT blit without fwidth() or nested supersampling loops (massive win on mobile TBDR GPUs)
const char* kFastGammaBlitHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; float4 src; float4 post; float4 xform; };
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    float2 q = t * float2(2, -2) + float2(-1, 1);
    o.p = float4(q.x * xform.x + q.y * xform.y, q.x * xform.z + q.y * xform.w, 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float4 psmain(O i) : SV_Target {
    min16float3 c = (min16float3)img.SampleLevel(ls, i.uv, 0).rgb;
    min16float3 g = min16float3(
        (min16float)lut.SampleLevel(ps, float2((float)c.r, 0.5), 0).r,
        (min16float)lut.SampleLevel(ps, float2((float)c.g, 0.5), 0).g,
        (min16float)lut.SampleLevel(ps, float2((float)c.b, 0.5), 0).b);
    return float4((float3)g, 1.0);
}
)";

const char* kBlitHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; };
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float4 psmain(O i) : SV_Target {
    float4 c = 0;
    int n = max((int)opts.z, 1);
    float2 px = fwidth(i.uv);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) c += img.SampleLevel(ls, i.uv + px * ((float2(x, y) + 0.5) / n - 0.5), 0);
    c /= n * n;
    c.rgb *= opts.w;
    if (opts.x > 0) c.rgb = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
    return float4(c.rgb, opts.y > 0 ? c.a : 1);
}
)";

// post.x: 1 sharpen, 2 vivid, 3 CRT, 4 FSR (separate entry), 5 HDR. post.y: FXAA.
const char* kPresentHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; float4 src; float4 post; float4 xform; };
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    float2 q = t * float2(2, -2) + float2(-1, 1);
    o.p = float4(q.x * xform.x + q.y * xform.y, q.x * xform.z + q.y * xform.w, 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float Luma(float3 c) { return dot(c, float3(0.299, 0.587, 0.114)); }
float3 Tap(float2 uv) { return img.SampleLevel(ls, uv, 0).rgb; }
// FXAA's console form: the edge's direction from the corners' lumas, two blends along it, the wider kept unless it
// leaves the local range
float3 Fxaa(float2 uv) {
    float2 r = src.xy;
    float3 m = Tap(uv);
    float nw = Luma(Tap(uv + float2(-1, -1) * r)), ne = Luma(Tap(uv + float2(1, -1) * r));
    float sw = Luma(Tap(uv + float2(-1, 1) * r)), se = Luma(Tap(uv + float2(1, 1) * r));
    float lm = Luma(m);
    float lo = min(lm, min(min(nw, ne), min(sw, se))), hi = max(lm, max(max(nw, ne), max(sw, se)));
    if (hi - lo < max(0.0312, hi * 0.125)) return m;
    float2 dir = float2(-((nw + ne) - (sw + se)), (nw + sw) - (ne + se));
    float reduce = max((nw + ne + sw + se) * 0.03125, 0.0078125);
    dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + reduce), -8.0, 8.0) * r;
    float3 a = 0.5 * (Tap(uv + dir * (1.0 / 3.0 - 0.5)) + Tap(uv + dir * (2.0 / 3.0 - 0.5)));
    float3 b = a * 0.5 + 0.25 * (Tap(uv - dir * 0.5) + Tap(uv + dir * 0.5));
    float lb = Luma(b);
    return (lb < lo || lb > hi) ? a : b;
}
// AMD FidelityFX CAS-inspired contrast-adaptive sharpening: crisp dark-corridor detail with zero halos
float3 Sharpen(float2 uv, float3 c) {
    float2 r = src.xy * max(opts.z, 1.0);
    float3 n = Tap(uv + float2(0, -r.y)), s = Tap(uv + float2(0, r.y));
    float3 w = Tap(uv + float2(-r.x, 0)), e = Tap(uv + float2(r.x, 0));
    float3 lo = min(c, min(min(n, s), min(w, e)));
    float3 hi = max(c, max(max(n, s), max(w, e)));
    float3 amp = sqrt(saturate(min(lo, 1.0 - hi) / max(hi, 1e-4)));
    float3 weight = amp * -0.18;
    return saturate((c + (n + s + w + e) * weight) / (1.0 + 4.0 * weight));
}
float3 Vivid(float3 c) {
    c = lerp(Luma(c).xxx, c, 1.3);
    return lerp(c, smoothstep(0.0, 1.0, saturate(c)), 0.35);
}
// overbright colours held back: Reinhard's curve over the picture, the shadows' saturation kept and their lift taken
// back down so they stay deep (a player's GLSL filter)
float3 Hdr(float3 c) {
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    float shadow = 1.0 - smoothstep(0.0, 0.8, l);
    c = lerp(l.xxx, c, 1.0 + shadow);
    float3 mapped = pow(max(c / (c + 1.0), 0.0), 1.0 / 2.2);
    c = lerp(c, mapped, 0.8);
    return c * (1.0 - shadow * 0.5);
}
// AMD FidelityFX FSR 1.0 EASU (Edge-Adaptive Spatial Upsampling) + single-pass RCAS micro-sharpen:
// 12-tap directional Lanczos2 with gradient anisotropy & 2x2 anti-ringing in min16float FP16 ALU
// while keeping UV math and denominators FP32 for Mali/Adreno accuracy.
void FsrEasuSet(inout min16float2 dir, inout min16float len, min16float2 pp,
                bool biS, bool biT, bool biU, bool biV,
                min16float lA, min16float lB, min16float lC, min16float lD, min16float lE) {
    min16float w = min16float(0.0);
    min16float one = min16float(1.0);
    if (biS) w = (one - pp.x) * (one - pp.y);
    if (biT) w =        pp.x  * (one - pp.y);
    if (biU) w = (one - pp.x) *        pp.y;
    if (biV) w =        pp.x  *        pp.y;
    float dc = (float)lD - (float)lC, cb = (float)lC - (float)lB;
    float lenX = max(abs(dc), abs(cb));
    lenX = (lenX > 1e-4) ? (1.0 / lenX) : 0.0;
    float dirX = (float)lD - (float)lB;
    dir.x += (min16float)(dirX * (float)w);
    lenX = saturate(abs(dirX) * lenX);
    len += (min16float)(lenX * lenX * (float)w);
    float ec = (float)lE - (float)lC, ca = (float)lC - (float)lA;
    float lenY = max(abs(ec), abs(ca));
    lenY = (lenY > 1e-4) ? (1.0 / lenY) : 0.0;
    float dirY = (float)lE - (float)lA;
    dir.y += (min16float)(dirY * (float)w);
    lenY = saturate(abs(dirY) * lenY);
    len += (min16float)(lenY * lenY * (float)w);
}
void FsrEasuTap(inout float3 aC, inout float aW, min16float2 off, min16float2 dir,
                min16float2 len, min16float lob, min16float clp, min16float3 c) {
    min16float2 v = min16float2(off.x * dir.x + off.y * dir.y, off.x * -dir.y + off.y * dir.x) * len;
    min16float d2 = min(dot(v, v), clp);
    min16float wB = min16float(0.4) * d2 - min16float(1.0);
    min16float wA = lob * d2 - min16float(1.0);
    wB *= wB; wA *= wA;
    wB = min16float(1.5625) * wB - min16float(0.5625);
    float w = (float)(wB * wA);
    aC += (float3)c * w;
    aW += w;
}
float3 Fsr1(float2 uv) {
    float2 srcSize = src.zw;
    float2 invSrc = src.xy;
    float2 ppH = uv * srcSize - float2(0.5, 0.5);
    float2 fp = floor(ppH);
    min16float2 pp = (min16float2)(ppH - fp);
    float2 base = (fp + float2(0.5, 0.5)) * invSrc;
    min16float3 b = (min16float3)Tap(base + float2( 0.0, -1.0) * invSrc);
    min16float3 c = (min16float3)Tap(base + float2( 1.0, -1.0) * invSrc);
    min16float3 e = (min16float3)Tap(base + float2(-1.0,  0.0) * invSrc);
    min16float3 f = (min16float3)Tap(base + float2( 0.0,  0.0) * invSrc);
    min16float3 g = (min16float3)Tap(base + float2( 1.0,  0.0) * invSrc);
    min16float3 h = (min16float3)Tap(base + float2( 2.0,  0.0) * invSrc);
    min16float3 i = (min16float3)Tap(base + float2(-1.0,  1.0) * invSrc);
    min16float3 j = (min16float3)Tap(base + float2( 0.0,  1.0) * invSrc);
    min16float3 k = (min16float3)Tap(base + float2( 1.0,  1.0) * invSrc);
    min16float3 l = (min16float3)Tap(base + float2( 2.0,  1.0) * invSrc);
    min16float3 n = (min16float3)Tap(base + float2( 0.0,  2.0) * invSrc);
    min16float3 o = (min16float3)Tap(base + float2( 1.0,  2.0) * invSrc);
    min16float bL = (min16float)Luma((float3)b), cL = (min16float)Luma((float3)c), eL = (min16float)Luma((float3)e), fL = (min16float)Luma((float3)f);
    min16float gL = (min16float)Luma((float3)g), hL = (min16float)Luma((float3)h), iL = (min16float)Luma((float3)i), jL = (min16float)Luma((float3)j);
    min16float kL = (min16float)Luma((float3)k), lL = (min16float)Luma((float3)l), nL = (min16float)Luma((float3)n), oL = (min16float)Luma((float3)o);
    min16float2 dir = min16float2(0.0, 0.0);
    min16float len = min16float(0.0);
    FsrEasuSet(dir, len, pp, true,  false, false, false, bL, eL, fL, gL, jL);
    FsrEasuSet(dir, len, pp, false, true,  false, false, cL, fL, gL, hL, kL);
    FsrEasuSet(dir, len, pp, false, false, true,  false, fL, iL, jL, kL, nL);
    FsrEasuSet(dir, len, pp, false, false, false, true,  gL, jL, kL, lL, oL);
    float2 dirH = (float2)dir;
    float dirR = dot(dirH, dirH);
    bool zro = dirR < (1.0 / 32768.0);
    dir = zro ? min16float2(1.0, 0.0) : (min16float2)(dirH * rsqrt(dirR));
    len *= min16float(0.5); len *= len;
    min16float stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    min16float2 len2 = min16float2(min16float(1.0) + (stretch - min16float(1.0)) * len,
                                   min16float(1.0) - min16float(0.5) * len);
    min16float lob = min16float(0.5) + (min16float(0.21) - min16float(0.5)) * len;
    min16float clp = (min16float)(1.0 / max((float)lob, 1e-4));
    float3 min4 = (float3)min(min(f, g), min(j, k));
    float3 max4 = (float3)max(max(f, g), max(j, k));
    float3 aC = float3(0.0, 0.0, 0.0); float aW = 0.0;
    FsrEasuTap(aC, aW, min16float2( 0.0, -1.0) - pp, dir, len2, lob, clp, b);
    FsrEasuTap(aC, aW, min16float2( 1.0, -1.0) - pp, dir, len2, lob, clp, c);
    FsrEasuTap(aC, aW, min16float2(-1.0,  0.0) - pp, dir, len2, lob, clp, e);
    FsrEasuTap(aC, aW, min16float2( 0.0,  0.0) - pp, dir, len2, lob, clp, f);
    FsrEasuTap(aC, aW, min16float2( 1.0,  0.0) - pp, dir, len2, lob, clp, g);
    FsrEasuTap(aC, aW, min16float2( 2.0,  0.0) - pp, dir, len2, lob, clp, h);
    FsrEasuTap(aC, aW, min16float2(-1.0,  1.0) - pp, dir, len2, lob, clp, i);
    FsrEasuTap(aC, aW, min16float2( 0.0,  1.0) - pp, dir, len2, lob, clp, j);
    FsrEasuTap(aC, aW, min16float2( 1.0,  1.0) - pp, dir, len2, lob, clp, k);
    FsrEasuTap(aC, aW, min16float2( 2.0,  1.0) - pp, dir, len2, lob, clp, l);
    FsrEasuTap(aC, aW, min16float2( 0.0,  2.0) - pp, dir, len2, lob, clp, n);
    FsrEasuTap(aC, aW, min16float2( 1.0,  2.0) - pp, dir, len2, lob, clp, o);
    float3 pix = clamp(aC / max(aW, 1e-4), min4, max4);
    // Single-pass RCAS anti-ringing crispness using already-fetched 2x2 neighborhood (zero extra taps)
    float3 hitMin = min(min4, pix) / max(4.0 * max4, float3(1e-4, 1e-4, 1e-4));
    float3 hitMax = (float3(1.0, 1.0, 1.0) - max(max4, pix)) / min(4.0 * min4 - float3(4.0, 4.0, 4.0), float3(-1e-4, -1e-4, -1e-4));
    float3 lobeRGB = max(-hitMin, hitMax);
    float rcasLobe = max(-0.14, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * 0.75;
    float3 sum4 = (float3)f + (float3)g + (float3)j + (float3)k;
    return saturate((sum4 * rcasLobe + pix) / (4.0 * rcasLobe + 1.0));
}
// dark between the frame's lines, as a TV's beam leaves them
float Scan(float y, float depth) {
    float s = sin(frac(y * src.z) * 3.14159265);
    return lerp(1.0 - depth, 1.0, s * s);
}
float3 PresentGamma(float3 c) {
    c = saturate(c) * opts.w;
    if (opts.x > 0) c = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
    return c;
}
// A ternary emits both calls followed by OpSelect with our glslang settings.
// Separate entry points keep the 12-tap FSR kernel out of every other filter.
float4 psfsr(O i) : SV_Target {
    return float4(PresentGamma(Fsr1(i.uv)), 1);
}
float4 psmain(O i) : SV_Target {
    int mode = (int)post.x;
    float2 uv = i.uv;
    float3 c;
    // DrawFrame always presents with one source tap unless FXAA is requested.
    [branch] if (post.y > 0) c = Fxaa(uv);
    else c = Tap(uv);
    if (mode == 1) c = Sharpen(uv, c);
    else if (mode == 2) c = Vivid(c);
    else if (mode == 3) {
        // CRT scanlines + soft vignette
        float2 q = (uv - uvrect.xy) / uvrect.zw;
        c *= Scan(q.y, 0.32) * 1.12;
        float v = pow(saturate(16.0 * q.x * q.y * (1.0 - q.x) * (1.0 - q.y)), 0.14);
        c *= lerp(0.85, 1.05, v);
    }
    c = PresentGamma(c);
    // after the game's gamma ramp, so a brightness set high is held back too
    if (mode == 5) c = saturate(Hdr(c));
    return float4(c, 1);
}
)";

const char* kDepthHlsl = R"(
Texture2D<float> img : register(t0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float psmain(O i) : SV_Depth { return img.SampleLevel(ps, i.uv, 0); }
)";

// ---- the console's values as Vulkan's

float Bits(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

void Color(uint32_t argb, float* o) {
    constexpr float kInv255 = 1.0f / 255.0f;
    o[0] = float((argb >> 16) & 255) * kInv255;
    o[1] = float((argb >> 8) & 255) * kInv255;
    o[2] = float(argb & 255) * kInv255;
    o[3] = float(argb >> 24) * kInv255;
}

VkBlendFactor Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 0x300: return alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC_COLOR;
        case 0x301: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 0x302: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 0x303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 0x304: return VK_BLEND_FACTOR_DST_ALPHA;
        case 0x305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 0x306: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
        case 0x307: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 0x308: return alpha ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 0x8001: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 0x8002: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case 0x8003: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
        case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return VK_BLEND_OP_SUBTRACT;
        case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 0x8007: return VK_BLEND_OP_MIN;
        case 0x8008: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}

// D3DCMP_NEVER 0x200 to ALWAYS 0x207: VkCompareOp has the same order, and the shaders take the same numbers
uint32_t CmpIndex(uint32_t v) { return v >= 0x200 && v <= 0x207 ? v - 0x200 : 7; }
VkCompareOp Cmp(uint32_t v) { return VkCompareOp(CmpIndex(v)); }

VkStencilOp StencilOp(uint32_t v) {
    switch (v) {
        case 0: return VK_STENCIL_OP_ZERO;
        case 0x1E01: return VK_STENCIL_OP_REPLACE;
        case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case 0x150A: return VK_STENCIL_OP_INVERT;
        case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default: return VK_STENCIL_OP_KEEP;
    }
}

VkSamplerAddressMode Address(uint32_t v) {
    switch (v) {
        case 2: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

// the input assembler's formats the SDK's vertex.cpp names
VkFormat VertexFormat(uint32_t dxgi) {
    switch (dxgi) {
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case DXGI_FORMAT_R32G32B32_FLOAT: return VK_FORMAT_R32G32B32_SFLOAT;
        case DXGI_FORMAT_R32G32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
        case DXGI_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
        case DXGI_FORMAT_R32_UINT: return VK_FORMAT_R32_UINT;
        case DXGI_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
        case DXGI_FORMAT_R16G16B16A16_SINT: return VK_FORMAT_R16G16B16A16_SINT;
        case DXGI_FORMAT_R16G16_SNORM: return VK_FORMAT_R16G16_SNORM;
        case DXGI_FORMAT_R16G16_SINT: return VK_FORMAT_R16G16_SINT;
        case DXGI_FORMAT_R16_SNORM: return VK_FORMAT_R16_SNORM;
        case DXGI_FORMAT_R16_SINT: return VK_FORMAT_R16_SINT;
        case DXGI_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_R8G8_UNORM: return VK_FORMAT_R8G8_UNORM;
        case DXGI_FORMAT_R8_UNORM: return VK_FORMAT_R8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_UNORM;
        default: return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
}

// ---- DXT on the CPU, for GPUs without BC textures (most phones)

inline uint32_t PackBgra(uint32_t b, uint32_t g, uint32_t r, uint32_t a) {
    return (b & 255u) | ((g & 255u) << 8) | ((r & 255u) << 16) | ((a & 255u) << 24);
}

// Fast bit-shift DXT1/3/5 block decoder for mobile CPUs without GPU BC compression (Mali-G57/PowerVR)
inline void ColourPalette(const uint8_t* b, bool dxt1, uint32_t pal[4]) {
    uint32_t c0 = uint32_t(b[0]) | (uint32_t(b[1]) << 8);
    uint32_t c1 = uint32_t(b[2]) | (uint32_t(b[3]) << 8);
    uint32_t r0 = (c0 >> 11) & 31u; r0 = (r0 << 3) | (r0 >> 2);
    uint32_t g0 = (c0 >> 5) & 63u;  g0 = (g0 << 2) | (g0 >> 4);
    uint32_t b0 = c0 & 31u;         b0 = (b0 << 3) | (b0 >> 2);
    uint32_t r1 = (c1 >> 11) & 31u; r1 = (r1 << 3) | (r1 >> 2);
    uint32_t g1 = (c1 >> 5) & 63u;  g1 = (g1 << 2) | (g1 >> 4);
    uint32_t b1 = c1 & 31u;         b1 = (b1 << 3) | (b1 >> 2);
    pal[0] = PackBgra(b0, g0, r0, 255u);
    pal[1] = PackBgra(b1, g1, r1, 255u);
    if (c0 > c1 || !dxt1) {
        pal[2] = PackBgra(((2u * b0 + b1 + 1u) * 21846u) >> 16, ((2u * g0 + g1 + 1u) * 21846u) >> 16,
                          ((2u * r0 + r1 + 1u) * 21846u) >> 16, 255u);
        pal[3] = PackBgra(((b0 + 2u * b1 + 1u) * 21846u) >> 16, ((g0 + 2u * g1 + 1u) * 21846u) >> 16,
                          ((r0 + 2u * r1 + 1u) * 21846u) >> 16, 255u);
    } else {
        pal[2] = PackBgra((b0 + b1) >> 1, (g0 + g1) >> 1, (r0 + r1) >> 1, 255u);
        pal[3] = 0u;
    }
}

// Returns true iff every 8-byte DXT1 block across all levels/faces uses opaque 4-color mode (c0 > c1),
// guaranteeing zero 1-bit punch-through alpha blocks so Mali/PowerVR can safely use 16-bit R5G6B5 (50% less bandwidth).
bool IsDxt1AllOpaque(const TextureDesc& d, const uint8_t* p) {
    if (!p || !d.data || !mem::IsCommitted(d.data)) return false;
    const size_t bytes = TotalSize(d);
    if (bytes < 8u || bytes > (16u << 20)) return false;
    if (!mem::IsCommitted(d.data + uint32_t(bytes - 1u))) return false;
    const size_t blocks = bytes >> 3;
    for (size_t i = 0; i < blocks; ++i) {
        const uint8_t* b = p + (i << 3);
        const uint16_t c0 = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
        const uint16_t c1 = uint16_t(b[2]) | (uint16_t(b[3]) << 8);
        if (c0 <= c1) return false;
    }
    return true;
}

// Fast opaque DXT1 -> 16-bit RGB565 (VK_FORMAT_R5G6B5_UNORM_PACK16): halves Mali-G57 texture RAM & L2 bandwidth.
void DecodeDxt1To565(const std::vector<uint8_t>& in, uint32_t row_pitch, uint32_t w, uint32_t h, uint32_t z,
                     std::vector<uint8_t>& out) {
    const uint32_t bw = std::max(1u, (w + 3u) >> 2), bh = std::max(1u, (h + 3u) >> 2);
    out.resize(size_t(w) * h * z * 2u);
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(out.data());
    uint16_t pal[4];
    uint16_t px[16];
    for (uint32_t s = 0; s < z; s++) {
        uint16_t* slice_dst = dst16 + size_t(s) * h * w;
        for (uint32_t by = 0; by < bh; by++) {
            const uint32_t y_base = by << 2;
            const uint32_t y_lim = std::min(4u, h - y_base);
            for (uint32_t bx = 0; bx < bw; bx++) {
                const size_t at = (size_t(s) * bh + by) * row_pitch + size_t(bx) * 8u;
                if (at + 8u > in.size()) {
                    std::memset(px, 0, sizeof(px));
                } else {
                    const uint8_t* b = &in[at];
                    const uint32_t c0 = uint32_t(b[0]) | (uint32_t(b[1]) << 8);
                    const uint32_t c1 = uint32_t(b[2]) | (uint32_t(b[3]) << 8);
                    const uint32_t r0 = (c0 >> 11) & 31u, g0 = (c0 >> 5) & 63u, b0 = c0 & 31u;
                    const uint32_t r1 = (c1 >> 11) & 31u, g1 = (c1 >> 5) & 63u, b1 = c1 & 31u;
                    pal[0] = uint16_t(c0);
                    pal[1] = uint16_t(c1);
                    if (c0 > c1) {
                        const uint32_t r2 = ((2u * r0 + r1 + 1u) * 21846u) >> 16;
                        const uint32_t g2 = ((2u * g0 + g1 + 1u) * 21846u) >> 16;
                        const uint32_t b2 = ((2u * b0 + b1 + 1u) * 21846u) >> 16;
                        const uint32_t r3 = ((r0 + 2u * r1 + 1u) * 21846u) >> 16;
                        const uint32_t g3 = ((g0 + 2u * g1 + 1u) * 21846u) >> 16;
                        const uint32_t b3 = ((b0 + 2u * b1 + 1u) * 21846u) >> 16;
                        pal[2] = uint16_t((r2 << 11) | (g2 << 5) | b2);
                        pal[3] = uint16_t((r3 << 11) | (g3 << 5) | b3);
                    } else {
                        pal[2] = uint16_t((((r0 + r1) >> 1) << 11) | (((g0 + g1) >> 1) << 5) | ((b0 + b1) >> 1));
                        pal[3] = 0u;
                    }
                    uint32_t cbits;
                    std::memcpy(&cbits, b + 4, 4);
                    for (int i = 0; i < 16; i++) px[i] = pal[(cbits >> (i * 2)) & 3u];
                }
                const uint32_t x_base = bx << 2;
                const uint32_t x_lim = std::min(4u, w - x_base);
                for (uint32_t y = 0; y < y_lim; y++) {
                    std::memcpy(slice_dst + size_t(y_base + y) * w + x_base, px + (y << 2), x_lim * 2u);
                }
            }
        }
    }
}

// a level of DXT1, 3 or 5 blocks (bw x bh per slice, row_pitch bytes a block row) into w x h BGRA texels
void DecodeDxt(Host host, const std::vector<uint8_t>& in, uint32_t row_pitch, uint32_t w, uint32_t h, uint32_t z,
               std::vector<uint8_t>& out) {
    const uint32_t block = host == Host::BC1 ? 8u : 16u;
    const uint32_t bw = std::max(1u, (w + 3u) >> 2), bh = std::max(1u, (h + 3u) >> 2);
    out.resize(size_t(w) * h * z * 4u);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(out.data());
    uint32_t pal[4];
    uint32_t px[16];
    for (uint32_t s = 0; s < z; s++) {
        uint32_t* slice_dst = dst32 + size_t(s) * h * w;
        for (uint32_t by = 0; by < bh; by++) {
            const uint32_t y_base = by << 2;
            const uint32_t y_lim = std::min(4u, h - y_base);
            for (uint32_t bx = 0; bx < bw; bx++) {
                const size_t at = (size_t(s) * bh + by) * row_pitch + size_t(bx) * block;
                if (at + block > in.size()) {
                    std::memset(px, 0, sizeof(px));
                } else {
                    const uint8_t* b = &in[at];
                    const uint8_t* cb = (host == Host::BC1) ? b : b + 8;
                    ColourPalette(cb, host == Host::BC1, pal);
                    uint32_t cbits;
                    std::memcpy(&cbits, cb + 4, 4);
                    if (host == Host::BC1) {
                        for (int i = 0; i < 16; i++) px[i] = pal[(cbits >> (i * 2)) & 3u];
                    } else if (host == Host::BC2) {
                        for (int i = 0; i < 16; i++) {
                            uint32_t a = uint32_t(((b[i >> 1] >> ((i & 1) << 2)) & 15u) * 17u);
                            px[i] = (pal[(cbits >> (i * 2)) & 3u] & 0x00FFFFFFu) | (a << 24);
                        }
                    } else {
                        uint32_t a[8] = {b[0], b[1]};
                        if (a[0] > a[1]) {
                            for (uint32_t i = 1; i < 7; i++) a[i + 1] = (((7u - i) * a[0] + i * a[1]) * 9363u) >> 16;
                        } else {
                            for (uint32_t i = 1; i < 5; i++) a[i + 1] = (((5u - i) * a[0] + i * a[1]) * 13108u) >> 16;
                            a[6] = 0u;
                            a[7] = 255u;
                        }
                        uint64_t abits = 0;
                        std::memcpy(&abits, b + 2, 6);
                        for (int i = 0; i < 16; i++) {
                            uint32_t av = a[(abits >> (i * 3)) & 7u];
                            px[i] = (pal[(cbits >> (i * 2)) & 3u] & 0x00FFFFFFu) | (av << 24);
                        }
                    }
                }
                const uint32_t x_base = bx << 2;
                const uint32_t x_lim = std::min(4u, w - x_base);
                if (x_lim == 4u) {
                    for (uint32_t y = 0; y < y_lim; y++) {
                        std::memcpy(slice_dst + size_t(y_base + y) * w + x_base, px + (y << 2), 16);
                    }
                } else {
                    for (uint32_t y = 0; y < y_lim; y++) {
                        std::memcpy(slice_dst + size_t(y_base + y) * w + x_base, px + (y << 2), x_lim * 4u);
                    }
                }
            }
        }
    }
}

// ---- device memory: 64 MB blocks per memory type, first fit inside them; big allocations get their own

class Allocator {
public:
    struct Alloc {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize off = 0, size = 0;
        uint8_t* map = nullptr;
        int block = -1;  // -1: memory of its own
    };

    void Init(VkPhysicalDevice pd, VkDevice dev) {
        dev_ = dev;
        vkGetPhysicalDeviceMemoryProperties(pd, &props_);
    }

    bool Get(const VkMemoryRequirements& r, VkMemoryPropertyFlags want, VkMemoryPropertyFlags nice, bool linear, Alloc& out) {
        int type = Type(r.memoryTypeBits, want | nice);
        if (type < 0) type = Type(r.memoryTypeBits, want);
        if (type < 0) return false;
        bool host = props_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        std::lock_guard lock(m_);
        if (r.size > kBlock / 4) {
            out = {};
            if (!Allocate(uint32_t(type), r.size, out.mem)) return false;
            out.size = r.size;
            if (host) vkMapMemory(dev_, out.mem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&out.map));
            return true;
        }
        for (size_t i = 0; i < blocks_.size(); i++) {
            Block& b = blocks_[i];
            if (b.type != uint32_t(type) || b.linear != linear) continue;
            if (Carve(b, r, out)) {
                out.block = int(i);
                return true;
            }
        }
        Block b;
        b.type = uint32_t(type);
        b.linear = linear;
        if (!Allocate(b.type, kBlock, b.mem)) return false;
        if (host) vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&b.map));
        b.free[0] = kBlock;
        blocks_.push_back(std::move(b));
        Carve(blocks_.back(), r, out);
        out.block = int(blocks_.size() - 1);
        return true;
    }

    void Free(Alloc& a) {
        if (!a.mem) return;
        std::lock_guard lock(m_);
        if (a.block < 0) {
            vkFreeMemory(dev_, a.mem, nullptr);
        } else {
            auto& free = blocks_[size_t(a.block)].free;
            auto it = free.emplace(a.off, a.size).first;
            if (auto next = std::next(it); next != free.end() && it->first + it->second == next->first) {
                it->second += next->second;
                free.erase(next);
            }
            if (it != free.begin()) {
                auto prev = std::prev(it);
                if (prev->first + prev->second == it->first) {
                    prev->second += it->second;
                    free.erase(it);
                }
            }
        }
        a = {};
    }

private:
    static constexpr VkDeviceSize kBlock = 64ull << 20;
    struct Block {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t type = 0;
        bool linear = false;
        uint8_t* map = nullptr;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset to size
    };

    int Type(uint32_t bits, VkMemoryPropertyFlags want) const {
        for (uint32_t i = 0; i < props_.memoryTypeCount; i++)
            if ((bits >> i & 1) && (props_.memoryTypes[i].propertyFlags & want) == want) return int(i);
        return -1;
    }

    bool Allocate(uint32_t type, VkDeviceSize size, VkDeviceMemory& mem) {
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = size;
        ai.memoryTypeIndex = type;
        own_type_ = type;
        if (vkAllocateMemory(dev_, &ai, nullptr, &mem) == VK_SUCCESS) return true;
        LOGE("vulkan: out of device memory (%llu bytes)", (unsigned long long)size);
        return false;
    }

    bool Carve(Block& b, const VkMemoryRequirements& r, Alloc& out) {
        for (auto it = b.free.begin(); it != b.free.end(); ++it) {
            VkDeviceSize o = it->first, s = it->second;
            VkDeviceSize at = (o + r.alignment - 1) / r.alignment * r.alignment;
            if (at + r.size > o + s) continue;
            b.free.erase(it);
            if (at > o) b.free[o] = at - o;
            if (at + r.size < o + s) b.free[at + r.size] = o + s - at - r.size;
            out.mem = b.mem;
            out.off = at;
            out.size = r.size;
            out.map = b.map ? b.map + at : nullptr;
            return true;
        }
        return false;
    }

    VkDevice dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties props_{};
    std::vector<Block> blocks_;
    uint32_t own_type_ = 0;
    std::mutex m_;
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;    // sampled: every level, a depth image's depth alone
    VkImageView attach = VK_NULL_HANDLE;  // as a render target: level 0, depth and stencil
    Allocator::Alloc mem;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 1, h = 1, d = 1, layers = 1, levels = 1;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool depth = false, stencil = false;
    explicit operator bool() const { return image != VK_NULL_HANDLE; }
};

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    Allocator::Alloc mem;
};

// a console surface the renderer draws into
struct Target {
    Image img;
    bool depth = false;
    uint32_t gw = 0, gh = 0, w = 0, h = 0;
    uint32_t data = 0, bytes = 0;
    uint64_t epoch = 0, sig = 0;  // last lock seen, guest memory as last matched
    uint64_t sides = ~0ull;       // the present whose first draw found its wide frame's sides cleared
    bool drawn = false;           // the GPU wrote it since the last readback
    std::vector<uint8_t> read;    // what Sync left in guest memory
    Image fb;                     // copy read by draws that sample the target they render to
};

struct Tex {
    Image img;
    TextureDesc d;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    bool decode = false;          // DXT decoded on the CPU to BGRA8/R5G6B5
    bool decode_565 = false;      // all-opaque DXT1 decoded directly to 16-bit R5G6B5
    bool transcode_etc2 = false;  // DXT1/2/3/4/5 transcoded O(1) to mobile hardware ETC2/EAC
#if defined(SH_GAME_SH2)
    uint16_t cutout_atlas = 0;
    uint32_t logged_cutout_passes = 0;
#endif
    uint32_t levels = 1;
    uint64_t sig = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;
    uint64_t dirty_epoch = 0;
    uint64_t upload_frame = 0;   // frame whose upload_cb already uploaded this image
    uint64_t sampled_frame = 0;  // frame whose main cb already sampled this image
    uint32_t stable = 0;         // consecutive unchanged frames (reduces per-frame RAM hashing on low-end chips)
};

struct PsoKey {
    uint64_t vs;
    uint64_t ps;
    uint32_t regs;
    uint32_t topo;  // Topology, strip at bit 4
    uint32_t has_rt;
    uint32_t has_ds;
    uint32_t elements[16];  // per register: DXGI format, buffer << 8, offset << 16
    uint32_t strides[16];
    uint32_t buffers;
    uint32_t blend, src, dst, op, wmask;
    uint32_t zen, zwrite, zfunc;
    uint32_t sten, sfunc, smask, swmask, sfail, szfail, spass;
    uint32_t cull, ccw, fill;
    int32_t zbias;
    float zslope;
    uint32_t rtfmt;
};

struct BlitOptions {
    bool gamma = false;
    bool alpha = false;
    uint32_t taps = 1;
    float mul = 1;
    bool over = false;  // premultiplied over the target, which keeps its alpha
};

struct DrawTextures {
    TexInfo info[4];
    VkImageView view[4] = {};
    VkFormat fmt[4] = {};
    uint32_t levels[4] = {1, 1, 1, 1};
    uint32_t tex_w[4] = {};
    uint32_t tex_h[4] = {};
    bool rt[4] = {};
    float k[4] = {1, 1, 1, 1};
    float wide[4] = {};
    bool blur[4] = {};
    bool small = false;  // a stage reads a target smaller than the frame
    bool has_fmv = false;
#if defined(SH_GAME_SH2)
    uint16_t cutout[4] = {};
    uint32_t log_cutout[4] = {};
#endif
    uint32_t active_mask = 0;
};

struct DrawShaders {
    bool prog = false;
    bool fixed_transform = false;
    bool neon_vs = false;
    uint16_t neon_mask = 0;
    FixedKey fk;
    uint64_t vkey = 0, vh = 0, pkey = 0, ph = 0;
    VkShaderModule vs = VK_NULL_HANDLE, ps = VK_NULL_HANDLE;
};

struct GuestExtent {
    uint32_t w, h;
};

// ---- what the console's state asks of a draw

// screen space to clip space in the epilogue; 2D drawn narrower by ext.x (Flatten) where it is set
const std::string kClipX = "    q.x = p.x * 2 / surf.x - 1;\n";

void ReplaceOnce(std::string& src, const std::string& from, const std::string& to) {
    size_t at = src.find(from);
    if (at != std::string::npos) src.replace(at, from.size(), to);
}

// the game's 2D layer may leave oPos.w at 0: treat as w = 1 like XYZRHW.
// Apply ext.x (4:3 / display_aspect) to both 3D and 2D main-frame draws:
//  - 3D perspective shaders reconstruct true Hor+ clip space (clip.x * ext.x, clip.y, clip.z, clip.w)
//    so fighters/arenas are never horizontally stretched ("gepeng") in 16:9 or Fill widescreen
//  - 2D HUD/menus keep proper 4:3 proportions centered in the frame
//  - Full-screen fades and RT post-process passes pass ext.x = 1.0 to span the full width
std::string VertexProgram(const VertexShader& vs, uint16_t regs, uint64_t decode) {
    std::string src = VertexProgramHlsl(vs.program, regs, decode);
    ReplaceOnce(src, kClipX, "    q.x = (p.x * 2 / surf.x - 1) * (ext.x > 0 ? ext.x : 1);\n");
    return src;
}

// Returns true if the current pixel pipeline actually samples a bound texture (not merely a stale
// leftover texture still bound while fixed-function TSS selects DIFFUSE/TFACTOR for a solid fade quad).
bool ShaderSamplesTexture(const State& s, const DrawTextures& stages) {
    bool any_tex = stages.info[0].kind != kTexNone || stages.info[1].kind != kTexNone ||
                   stages.info[2].kind != kTexNone || stages.info[3].kind != kTexNone;
    if (!any_tex) return false;
    if (s.ps) {
        if (!s.ps->pc_bytecode.empty()) return any_tex;
        // Programmable pixel shader: 4x 5-bit texture modes in kRsPsTextureModes; 0 = NONE
        uint32_t tm = s.rs[kRsPsTextureModes];
        for (int i = 0; i < 4; ++i) {
            uint32_t m = (tm >> (i * 5)) & 0x1Fu;
            if (m && m != 4u && m != 5u && m != 0xAu && m != 0x11u && stages.info[i].kind != kTexNone) return true;
        }
        return false;
    }
    // Fixed-function TSS stages: D3DTOP_DISABLE=1, SELECTARG1=2, SELECTARG2=3; D3DTA_TEXTURE=2
    auto op_uses_tex = [](uint32_t op, uint32_t a1, uint32_t a2, uint32_t a0) -> bool {
        if (op <= 1u) return false;
        if (op == 2u) return (a1 & 0xFu) == 2u;
        if (op == 3u) return (a2 & 0xFu) == 2u;
        return (a1 & 0xFu) == 2u || (a2 & 0xFu) == 2u || (a0 & 0xFu) == 2u;
    };
    for (int i = 0; i < 4; ++i) {
        const auto& t = s.tss[size_t(i)];
        if (t[kTssColorOp] <= 1u) break;
        if (stages.info[i].kind != kTexNone) {
            if (op_uses_tex(t[kTssColorOp], t[kTssColorArg1], t[kTssColorArg2], t[kTssColorArg0]) ||
                op_uses_tex(t[kTssAlphaOp], t[kTssAlphaArg1], t[kTssAlphaArg2], t[kTssAlphaArg0])) {
                return true;
            }
        }
    }
    return false;
}

// Frame-coherent detector for PS2->Xbox tiled/stripped full-screen 2D overlays (e.g. SH4 film grain,
// noise grids, nightmare veil, or strip-based color filters submitted as multiple smaller draw calls).
struct OverlayTracker {
    struct BBox {
        float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f;
        uint32_t draws = 0;
    };
    std::unordered_map<uint64_t, BBox> cur;
    std::unordered_map<uint64_t, uint64_t> active;  // key -> last frame seen spanning screen
    uint64_t frame = 0;

    void NextFrame(uint64_t f, float fw, float fh) {
        for (const auto& [k, b] : cur) {
            if (b.draws >= 2) {
                float sx = b.max_x - b.min_x;
                float sy = b.max_y - b.min_y;
                bool wide_x = (sx >= fw * 0.78f) || (b.min_x <= -0.85f && b.max_x >= 0.85f && sx <= 2.4f);
                bool tall_y = (sy >= fh * 0.54f) || (b.min_y <= -0.54f && b.max_y >= 0.54f && sy <= 2.4f);
                if (wide_x && tall_y) active[k] = f;
            }
        }
        cur.clear();
        for (auto it = active.begin(); it != active.end();) {
            if (f > it->second + 8) it = active.erase(it);
            else ++it;
        }
        frame = f;
    }

    bool TrackAndCheck(uint64_t key, float lo, float hi, float loy, float hiy) {
        auto& b = cur[key];
        b.min_x = std::min(b.min_x, lo);
        b.max_x = std::max(b.max_x, hi);
        b.min_y = std::min(b.min_y, loy);
        b.max_y = std::max(b.max_y, hiy);
        b.draws++;
        return active.find(key) != active.end();
    }
};

// Compute horizontal aspect scale (4:3 / display_aspect) for main-frame draws when displayed wider than 4:3.
// Keeps both 3D cameras (true Hor+ widescreen) and 2D UI unstretched, while untextured full-screen fades
// (including draws with stale bound textures), render-target post-process passes, and full-screen
// alpha-blended noise/film-grain/fog overlays (single-quad, multi-strip, or tiled) keep 1.0 so they cover
// the full widescreen frame seamlessly.
float Flatten(const State& s, const Assembled& a, const DrawTextures& stages, bool prog, uint32_t w, uint32_t h,
              uint32_t frame_w, uint32_t frame_h, float aspect, OverlayTracker& overlays) {
    const int aspect_mode = br::config::Current().aspect_mode;
    bool wide = aspect_mode != 0 && aspect > 1.38f;
    // Only flatten main backbuffer-sized draws — NEVER flatten offscreen 320x240/512x384 post-process RTs
    // (flattening an offscreen RT and then blitting it back onto the backbuffer doubles the horizontal shrink
    // and produces duplicated vertical edge strips in SH4 Room 302 and narrow 0.36x splash logos!).
    if (!wide || w != frame_w || h != frame_h || !(a.regs & 1)) return 1.0f;
    bool tex_used = ShaderSamplesTexture(s, stages);
    const bool any_rt = stages.rt[0] || stages.rt[1] || stages.rt[2] || stages.rt[3];
    const uint32_t vs_insns = (prog && s.vs) ? uint32_t(s.vs->program.size() / 4) : 0;
    const bool blend_on = s.simple[kMBlendEnable >> 2] != 0;
    // On NV2A, kRsZEnable==0 OR kMZFunc==ALWAYS (0x207) disables depth testing (even if ZWriteEnable is left set).
    const bool z_off = (s.rs[kRsZEnable] == 0) || (s.simple[kMZFunc >> 2] == 0x207);
    // Detect fixed-function orthographic projection (proj[11]==0 && proj[15]==1) vs perspective (proj[11]!=0)
    const auto& P = s.transforms[3];
    const bool is_fixed_ortho = !prog && !a.pretransformed &&
                                std::fabs(P[15] - 1.0f) < 1e-3f && std::fabs(P[11]) < 1e-3f &&
                                std::fabs(P[0]) > 1e-6f && std::fabs(P[5]) > 1e-6f;
    // Strictly 2D screen-space pipeline: XYZRHW, fixed-function ortho, OR depth-off <=8-insn NV2A shader.
    // NEVER classify a depth-tested (!z_off) 6-8 insn NV2A shader as 2D — a 3D perspective WVP shader
    // (4x DP4 + RCP + MAD + MOV) is only 7-8 instructions on Xbox and MUST keep 4:3/aspect so 3D decals/shadows never float!
    const bool is_2d_pipe = a.pretransformed || is_fixed_ortho || (z_off && prog && vs_insns > 0 && vs_insns <= 8);
    // Strictly non-perspective 2D pass (depth test off) for multi-draw tiled overlay tracking
    const bool is_pure_screen_2d = z_off && is_2d_pipe;
    // Full-screen post-process / feedback RT passes (dream blur, bloom, sepia haze, film grain, DOF):
    // - Always keep 1.0 when depth test is off or 2D pipe.
    // - Also keep 1.0 when sampling a full-frame/half-frame post-process RT (>=320x240 and non-small-square,
    //   e.g. 640x480, 320x240, 512x448, 512x512) with a small quad/strip vertex count (<=64) even if the game
    //   left ZEnable=1 (e.g. SH4 Room 302 full-screen haze/bloom pass that otherwise squishes a 0.60x box over
    //   the already-Hor+ backbuffer and leaves duplicated window/globe strips on the left & right edges!).
    //   3D world drop shadows & portal holes use <=256x256 square RTs and stay pinned to 4:3/aspect!
    if (any_rt) {
        if (z_off || is_2d_pipe) return 1.0f;
        bool screen_rt = false;
        bool large_sq_rt = false;
        for (int ti = 0; ti < 4; ++ti) {
            if (!stages.rt[ti]) continue;
            uint32_t tw = stages.tex_w[ti], th = stages.tex_h[ti];
            if ((tw == frame_w && th == frame_h) || (tw == frame_w / 2 && th == frame_h / 2) ||
                (tw >= 320 && th >= 240 && tw != th)) {
                screen_rt = true;
                break;
            }
            if (tw >= 512 && th >= 512) large_sq_rt = true;
        }
        const uint32_t vc_est = a.vertex_count ? a.vertex_count : a.draw_count;
        if (screen_rt || (large_sq_rt && vc_est <= 64u)) return 1.0f;
    }

    // Scan vertices for 2D/depth-off overlays, RT passes, or YUY2 FMV quads — NEVER flatten depth-tested 3D world meshes!
    const bool has_fmv_tex = stages.has_fmv;
    if (has_fmv_tex || any_rt || is_2d_pipe || z_off) {
        const VertexElement& e = a.elements[0];
        const VertexBuffer& vb = a.buffers[e.buffer];
        bool is_f32 = e.format == DXGI_FORMAT_R32G32B32A32_FLOAT || e.format == DXGI_FORMAT_R32G32B32_FLOAT ||
                      e.format == DXGI_FORMAT_R32G32_FLOAT;
        bool is_f32_4 = e.format == DXGI_FORMAT_R32G32B32A32_FLOAT;
        bool is_f32_3 = e.format == DXGI_FORMAT_R32G32B32_FLOAT || is_f32_4;
        bool is_s16 = e.format == DXGI_FORMAT_R16G16B16A16_SINT || e.format == DXGI_FORMAT_R16G16_SINT;
        bool is_sn16 = e.format == DXGI_FORMAT_R16G16B16A16_SNORM || e.format == DXGI_FORMAT_R16G16_SNORM;
        const uint32_t avail_v = vb.stride ? (vb.bytes / vb.stride) : 0;
        const uint32_t total_v = a.vertex_count ? std::min(a.vertex_count, avail_v) : avail_v;
        if ((is_f32 || is_s16 || is_sn16) && vb.src && vb.stride && total_v >= 3 && total_v <= 4096) {
            float ortho_wvp[16];
            if (is_fixed_ortho) {
                const float* W = s.transforms[256].data();
                const float* V = s.transforms[2].data();
                float wv[16];
                for (int r = 0; r < 4; r++)
                    for (int col = 0; col < 4; col++)
                        wv[r * 4 + col] = W[r * 4] * V[col] + W[r * 4 + 1] * V[4 + col] +
                                          W[r * 4 + 2] * V[8 + col] + W[r * 4 + 3] * V[12 + col];
                for (int r = 0; r < 4; r++)
                    for (int col = 0; col < 4; col++)
                        ortho_wvp[r * 4 + col] = wv[r * 4] * P[col] + wv[r * 4 + 1] * P[4 + col] +
                                                 wv[r * 4 + 2] * P[8 + col] + wv[r * 4 + 3] * P[12 + col];
            }
            float lo = 1e9f, hi = -1e9f, loy = 1e9f, hiy = -1e9f;
            float nlo = 1e9f, nhi = -1e9f, nloy = 1e9f, nhiy = -1e9f;
            bool has_ndc = false;
            const uint32_t step = std::max(1u, total_v / 128u);
            for (uint32_t v = 0; v < total_v;) {
                float px = 0.0f, py = 0.0f, pz = 0.0f, pw = 1.0f;
                const uint8_t* ptr = vb.src + size_t(v) * vb.stride + e.offset;
                if (is_f32_4) {
                    float p[4];
                    std::memcpy(p, ptr, sizeof(p));
                    px = p[0]; py = p[1]; pz = p[2]; pw = p[3];
                } else if (is_f32_3) {
                    float p[3];
                    std::memcpy(p, ptr, sizeof(p));
                    px = p[0]; py = p[1]; pz = p[2];
                } else if (is_f32) {
                    float p[2];
                    std::memcpy(p, ptr, sizeof(p));
                    px = p[0]; py = p[1];
                } else {
                    int16_t p[2];
                    std::memcpy(p, ptr, sizeof(p));
                    float k = is_sn16 ? (1.0f / 32767.0f) : 1.0f;
                    px = float(p[0]) * k; py = float(p[1]) * k;
                }
                lo = std::min(lo, px);
                hi = std::max(hi, px);
                loy = std::min(loy, py);
                hiy = std::max(hiy, py);
                if (is_fixed_ortho) {
                    float cx = px * ortho_wvp[0] + py * ortho_wvp[4] + pz * ortho_wvp[8] + ortho_wvp[12];
                    float cy = px * ortho_wvp[1] + py * ortho_wvp[5] + pz * ortho_wvp[9] + ortho_wvp[13];
                    float cw = px * ortho_wvp[3] + py * ortho_wvp[7] + pz * ortho_wvp[11] + ortho_wvp[15];
                    if (std::fabs(cw) > 1e-5f) {
                        nlo = std::min(nlo, cx / cw); nhi = std::max(nhi, cx / cw);
                        nloy = std::min(nloy, cy / cw); nhiy = std::max(nhiy, cy / cw);
                        has_ndc = true;
                    }
                } else if (prog && !a.pretransformed && is_f32_4 && std::fabs(pw) > 1e-4f && std::fabs(pw - 1.0f) > 1e-3f) {
                    nlo = std::min(nlo, px / pw); nhi = std::max(nhi, px / pw);
                    nloy = std::min(nloy, py / pw); nhiy = std::max(nhiy, py / pw);
                    has_ndc = true;
                }
                if (v + step >= total_v && v != total_v - 1) v = total_v - 1;
                else v += step;
            }
            // Account for PS2-port 512x448 virtual coordinates (512/640 = 0.80, 448/480 = 0.933)
            // as well as shader-scaled coords via c[3] or ortho matrix diagonal c[0].x / c[1].y.
            float sx = 1.0f, sy = 1.0f;
            bool clip_scaled_x = false, clip_scaled_y = false;
            if (prog) {
                float cx = std::fabs(s.vsc[3][0]);
                float cy = std::fabs(s.vsc[3][1]);
                if (cx > 1.01f && cx < 4.0f) sx = cx;
                else if (cx > 1e-4f && cx < 0.02f && (hi - lo) * cx >= 1.65f && (hi - lo) * cx <= 2.4f) clip_scaled_x = true;
                if (cy > 1.01f && cy < 4.0f) sy = cy;
                else if (cy > 1e-4f && cy < 0.02f && (hiy - loy) * cy >= 1.65f && (hiy - loy) * cy <= 2.4f) clip_scaled_y = true;
                float m00 = std::fabs(s.vsc[0][0]);
                float m11 = std::fabs(s.vsc[1][1]);
                if (!clip_scaled_x && m00 > 1e-4f && (hi - lo) * m00 >= 1.65f && (hi - lo) * m00 <= 2.4f) clip_scaled_x = true;
                if (!clip_scaled_y && m11 > 1e-4f && (hiy - loy) * m11 >= 1.65f && (hiy - loy) * m11 <= 2.4f) clip_scaled_y = true;
            }
            float span_x = (hi - lo) * sx;
            float span_y = (hiy - loy) * sy;
            bool in_screen_px_x = (lo * sx >= -float(w) * 0.25f) && (hi * sx <= float(w) * 1.25f);
            bool in_screen_px_y = (loy * sy >= -float(h) * 0.25f) && (hiy * sy <= float(h) * 1.25f);
            bool low_z = z_off || is_2d_pipe;
            bool unit_x = low_z && (hi - lo) >= 0.90f && (hi - lo) <= 1.10f && lo >= -0.55f && hi <= 1.05f;
            bool unit_y = low_z && (hiy - loy) >= 0.90f && (hiy - loy) <= 1.10f && loy >= -0.55f && hiy <= 1.05f;
            bool ndc_x = has_ndc && nlo <= -0.85f && nhi >= 0.85f && (nhi - nlo) <= 2.4f;
            bool ndc_y = has_ndc && nloy <= -0.78f && nhiy >= 0.78f && (nhiy - nloy) <= 2.4f;
            bool ndc_cinema_y = has_ndc && nloy <= -0.54f && nhiy >= 0.54f && (nhiy - nloy) <= 2.4f;
            bool full_x = clip_scaled_x || unit_x || ndc_x || (in_screen_px_x && span_x >= float(w) * 0.78f) ||
                          (lo <= -0.88f && hi >= 0.88f && (hi - lo) <= 2.2f);
            bool full_y = clip_scaled_y || unit_y || ndc_y || (in_screen_px_y && span_y >= float(h) * 0.80f) ||
                          (loy <= -0.88f && hiy >= 0.88f && (hiy - loy) <= 2.2f);
            // Cutscene cinema-letterbox overlays span ~60-75% of screen height between the black bars
            bool cinema_y = full_y || ndc_cinema_y || (in_screen_px_y && span_y >= float(h) * 0.54f) ||
                            (loy <= -0.54f && hiy >= 0.54f && (hiy - loy) <= 2.2f);
            if (full_x) {
                // Solid/gradient full-screen fades, transitions, and cinema letterbox bars
                if (!tex_used) return 1.0f;
                if (has_fmv_tex) return 1.0f;
                if (any_rt && cinema_y) return 1.0f;
                if (blend_on && cinema_y && (low_z || full_y)) return 1.0f;
                if (full_y) {
                    for (int ti = 0; ti < 4; ++ti) {
                        if (stages.tex_w[ti] && stages.tex_w[ti] <= 64 && stages.tex_h[ti] <= 64) return 1.0f;
                    }
                }
            }
            if (any_rt) {
                LOG_FIRST(16, "flatten-rt-kept: prog=%d insns=%u pre=%d ortho=%d vc=%u x=[%.2f..%.2f] y=[%.2f..%.2f] zen=%u zw=%u zf=0x%x",
                          int(prog), vs_insns, int(a.pretransformed), int(is_fixed_ortho), total_v,
                          has_ndc ? nlo : lo, has_ndc ? nhi : hi, has_ndc ? nloy : loy, has_ndc ? nhiy : hiy,
                          s.rs[kRsZEnable], s.simple[kMZWriteEnable >> 2], s.simple[kMZFunc >> 2]);
            }
            // Multi-draw tiled/stripped 2D screen-space blended overlay tracker (strictly depth-off pure 2D only,
            // never 3D perspective billboards/shadows/holes that do 1/w division in 7/8-insn shaders!)
            if (is_pure_screen_2d && (blend_on || !tex_used)) {
                uint32_t tex0_data = s.textures[0] ? mem::VirtualFromPhysical(kernel::R32(s.textures[0] + 4)) : 0u;
                uint64_t okey = (uint64_t(tex0_data) << 32) ^ (uint64_t(stages.tex_w[0]) << 16) ^
                                uint64_t(stages.tex_h[0]) ^ (prog && s.vs ? s.vs->hash : (is_fixed_ortho ? 0x101u : 0x202u));
                float tlo = has_ndc ? nlo : lo * sx;
                float thi = has_ndc ? nhi : hi * sx;
                float tloy = has_ndc ? nloy : loy * sy;
                float thiy = has_ndc ? nhiy : hiy * sy;
                if (overlays.TrackAndCheck(okey, tlo, thi, tloy, thiy)) return 1.0f;
            }
            if (is_2d_pipe && blend_on && br::logger::IsVerbose()) {
                LOG_FIRST(24, "flatten-2d-kept: prog=%d insns=%u pre=%d ortho=%d vc=%u fmt=%u x=[%.2f..%.2f] y=[%.2f..%.2f] tex=%d(%ux%u) zen=%u zw=%u",
                          int(prog), vs_insns, int(a.pretransformed), int(is_fixed_ortho), total_v, uint32_t(e.format),
                          has_ndc ? nlo : lo, has_ndc ? nhi : hi, has_ndc ? nloy : loy, has_ndc ? nhiy : hiy,
                          int(tex_used), stages.tex_w[0], stages.tex_h[0], s.rs[kRsZEnable], s.simple[kMZWriteEnable >> 2]);
            }
        }
    }
    return 4.0f / 3.0f / aspect;
}

// a point list writes its size: Vulkan leaves it undefined otherwise; empty when the source has no main to wrap
std::string PointsHlsl(const std::string& src) {
    size_t at = src.find("VOut main(");
    if (at == std::string::npos) return {};
    size_t p = at + 10, sp = src.find(' ', p);
    std::string type = src.substr(p, sp - p);
    // the module's entry point is named main: the program's own main goes by another name
    std::string out = src;
    out.replace(at, 10, "VOut vs_body(");
    return out + "\nVOut main_points(" + type + " i, out float psize : PSIZE) { psize = 1; return vs_body(i); }\n";
}

bool UnitTexcoords(const Assembled& a) {
    constexpr float kLo = -1e-4f, kHi = 1.0001f;
    // Only scan small UI/2D quads; scanning 3D character meshes (hundreds/thousands of vertices) per draw wastes CPU
    const uint32_t limit = a.pretransformed ? 256u : 32u;
    if (!a.vertices.empty() || !a.vertex_count || a.vertex_count > limit) return false;
    bool any = false;
    for (int r = 0; r < 16; r++) {
        const VertexElement& e = a.elements[size_t(r)];
        if (!(a.regs >> r & 1) || e.format != DXGI_FORMAT_R32G32_FLOAT) continue;
        const VertexBuffer& vb = a.buffers[e.buffer];
        if (!vb.src || !vb.stride || uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
        for (uint32_t v = 0; v < a.vertex_count; v++) {
            float uv[2];
            std::memcpy(uv, vb.src + size_t(v) * vb.stride + e.offset, sizeof(uv));
            if (!(uv[0] >= kLo && uv[0] <= kHi && uv[1] >= kLo && uv[1] <= kHi)) return false;
        }
        any = true;
    }
    return any;
}

constexpr uint32_t kTaddressWrap = 1;
constexpr uint32_t kTaddressClamp = 3;

bool AnyStageWraps(const State& s) {
    for (const auto& t : s.tss)
        if (t[kTssAddressU] == kTaddressWrap || t[kTssAddressV] == kTaddressWrap) return true;
    return false;
}

constexpr uint32_t kFmtD16 = 0x2C;
constexpr uint32_t kFmtLinD16 = 0x30;
uint8_t ShadowDepthKind(uint32_t format) { return format == kFmtD16 || format == kFmtLinD16 ? 2 : 1; }

uint32_t GuestPitch(uint32_t width) { return (width * 4 + 63) & ~63u; }

constexpr uint32_t kSigWholeMax = 4096;
constexpr uint32_t kSigSamples = 16;
constexpr uint32_t kSigSampleBytes = 32;

// Fast 64-bit word-at-a-time mixer for runtime in-memory caches (PsoKey, PixelKey, Sampler, Set, MemSig).
// Runs ~6-8x faster than byte-by-byte FNV-1a on ARM64 while keeping Hash() untouched for SPIR-V disk cache compatibility.
inline uint64_t FastKeyHash(const void* data, size_t len, uint64_t seed = 0x9E3779B97F4A7C15ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (uint64_t(len) * 0xBF58476D1CE4E5B9ull);
    while (len >= 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        h ^= w;
        h *= 0x94D049BB133111EBull;
        h ^= (h >> 31);
        p += 8;
        len -= 8;
    }
    if (len > 0) {
        uint64_t tail = 0;
        std::memcpy(&tail, p, len);
        h ^= tail;
        h *= 0x94D049BB133111EBull;
        h ^= (h >> 31);
    }
    return h;
}

uint64_t MemSig(uint32_t data, uint32_t total) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(data));
    uint64_t sig = FastKeyHash(&total, sizeof(total));
    if (total <= kSigWholeMax) return FastKeyHash(p, total, sig);
    for (uint32_t i = 0; i < kSigSamples; i++) {
        const uint8_t* sample = p + uint64_t(total - kSigSampleBytes) * i / (kSigSamples - 1);
        sig = FastKeyHash(sample, kSigSampleBytes, sig);
    }
    return sig;
}

bool Changed(const Target& t) {
    if (t.drawn || t.read.empty()) return false;
    uint32_t row = t.gw * 4, pitch = GuestPitch(t.gw);
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++)
        if (std::memcmp(p + size_t(y) * pitch, &t.read[size_t(y) * row], row)) return true;
    return false;
}

bool LatchCpuWrite(Target& t) {
    uint64_t e = DirtyEpoch(t.data);
    if (e <= t.epoch) return false;
    t.epoch = e;
    uint64_t sig = MemSig(t.data, t.bytes);
    if (sig == t.sig && !Changed(t)) return false;
    t.sig = sig;
    return true;
}

std::vector<uint8_t> LatchCpuChanges(Target& t) {
    std::vector<uint8_t> px(t.read.size(), 0);
    uint32_t guest_pitch = GuestPitch(t.gw);
    const uint8_t* guest = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++)
        for (uint32_t x = 0; x < t.gw; x++) {
            const uint8_t* c = guest + size_t(y) * guest_pitch + x * 4;
            size_t i = (size_t(y) * t.gw + x) * 4;
            if (!std::memcmp(c, &t.read[i], 4)) continue;
            std::memcpy(&t.read[i], c, 4);
            std::memcpy(&px[i], c, 3);
            px[i + 3] = 255;
        }
    return px;
}

TexKind TextureKind(const TextureDesc& d) {
    if (d.cube) return kTexCube;
    if (d.depth > 1) return kTex3D;
    return kTex2D;
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.img && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

struct StagePalette {
    uint32_t colours[256] = {};
    uint32_t va = 0;
    uint64_t hash = 0;
};

void ReadStagePalette(const State& s, int stage, const TextureDesc& d, StagePalette& palette) {
    constexpr uint32_t kFmtP8 = 0x0B, kPaletteCommon = 0, kPaletteData = 4, kPaletteSizeShift = 30;
    if (d.format != kFmtP8 || !s.palettes[size_t(stage)]) return;
    uint32_t header = s.palettes[size_t(stage)];
    palette.va = mem::VirtualFromPhysical(kernel::R32(header + kPaletteData));
    uint32_t size_code = kernel::R32(header + kPaletteCommon) >> kPaletteSizeShift;
    size_t bytes = (std::size(palette.colours) >> size_code) * sizeof(uint32_t);
    std::memcpy(palette.colours, kernel::HostPtr(palette.va), bytes);
    palette.hash = FastKeyHash(palette.colours, sizeof(palette.colours));
}

constexpr uint32_t kTexfLinear = 2;
constexpr uint32_t kTexfAnisotropic = 3;

uint32_t SimpleState(const State& s, uint32_t method) { return s.simple[method >> 2]; }

#if defined(SH_GAME_SH2)
// SH2 outdoor DXT3 atlases combine opaque surfaces with foliage cards. Look
// for empty blocks AND lots of hard edges, not a soft smoke/light mask.
// Sample the source once per upload, before lossy EAC conversion.
uint16_t Sh2CutoutAtlas(const uint8_t* data, uint32_t width, uint32_t height) {
    if (height != 512 || (width != 512 && width != 1024)) return 0;
    constexpr unsigned samples = 1024;
    const unsigned stride = (width / 4) * (height / 4) / samples;
    unsigned empty = 0, edges = 0, soft = 0;
    unsigned tile_edges[16] = {};
    for (unsigned i = 0; i < samples; ++i) {
        uint64_t a;
        const unsigned block = i * stride + (i * 17) % stride;
        std::memcpy(&a, data + block * 16, sizeof(a));
        if (!a) { ++empty; continue; }
        if (a == UINT64_MAX) continue;
        // A DXT3 block stores sixteen four-bit alpha values, low nibble first.
        auto has_zero = [](uint64_t x) {
            x |= x >> 2;
            return (~(x | (x >> 1)) & 0x1111111111111111ull) != 0;
        };
        if (has_zero(a) && has_zero(~a)) {
            ++edges;
            const unsigned x = block % (width / 4), y = block / (width / 4);
            ++tile_edges[(y / 32) * 4 + x / (width / 16)];
        } else ++soft;
    }
    if (empty < samples / 32) return 0;
    // The path tiles also have binary alpha, but it is a continuous
    // dithered seam down one side, not holes in the underlying terrain.
    const unsigned seam = tile_edges[3] + tile_edges[7] + tile_edges[11] + tile_edges[15];
    if (seam * 10 >= edges * 9 && tile_edges[3] >= 16 && tile_edges[7] >= 16 &&
        tile_edges[11] >= 16 && tile_edges[15] >= 16) return 0;
    if (edges >= samples / 16 && edges > soft) return 0xFFFF;
    // Some forest banks share an atlas with soft ground blends. Each of
    // the 4x4 regions has 64 samples. Restrict discard to leafy regions.
    if (edges < samples / 16 && (edges <= soft || edges < 20)) return 0;
    uint16_t mask = 0;
    for (unsigned i = 0; i < 16; ++i)
        if (tile_edges[i] >= (edges > soft ? 6u : 10u)) mask |= uint16_t(1u << i);
    return mask;
}

bool Sh2MapCutout(const State& s, const PixelKey& pk, int stage) {
    const auto& t = pk.tex[stage];
    if (t.kind != kTex2D || t.rect || t.shadow) return false;
    if (pk.programmable ? ((pk.tex_modes >> (stage * 5)) & 31u) != 1u : pk.ff[stage][0] <= 1u) return false;
    // Color, fog and depth passes need the same silhouette even when they use
    // different blend factors. Preserve guest inverse masks and stencil-only draws.
    if (pk.alpha_test) {
        const auto func = SimpleState(s, kMAlphaFunc);
        if (func != 0x204 && func != 0x206 && !(func == 0x205 && !(SimpleState(s, kMAlphaRef) & 255u))) return false;
    }
    return (SimpleState(s, kMColorWriteEnable) & 0x00010101u) ||
           (s.rs[kRsZEnable] && SimpleState(s, kMZWriteEnable));
}
#endif

DrawShaders ClassifyShaders(const State& s, const Assembled& a) {
    DrawShaders sh;
    sh.prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    sh.fixed_transform = !sh.prog && !a.pretransformed;
    if (!sh.prog) sh.fk = MakeFixedKey(s);
    return sh;
}

void EnsureProgramHash(const State& s) {
    if (!s.vs->hash) s.vs->hash = Hash(s.vs->program.data(), s.vs->program.size() * 4) | 1;
}

constexpr uint64_t kDeclarationSalt = 0x10000;
constexpr uint64_t kPretransformedSalt = 0x5A5A;
constexpr uint64_t kPointsSalt = 0x9017;
constexpr uint64_t kPixelKeySalt = 0x9E3779B97F4A7C15ull;

uint64_t VertexKey(const State& s, const Assembled& a, const DrawShaders& sh) {
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    if (sh.neon_vs) {
        const uint64_t k = neon_vs::kCompatVsKey ^ (uint64_t(sh.neon_mask) << 16);
        return (a.topology == Topology::Points) ? (k ^ kPointsSalt) : k;
    }
#endif
    uint64_t seed = sh.prog ? s.vs->hash ^ a.regs : FastKeyHash(&s.vs_handle, 4, a.regs | kDeclarationSalt);
    uint64_t vkey = FastKeyHash(&a.decode, 8, seed);
    if (!sh.prog && a.pretransformed) vkey ^= kPretransformedSalt;
    if (!sh.prog) vkey = FastKeyHash(&sh.fk, sizeof(sh.fk), vkey);
    if (a.topology == Topology::Points) vkey ^= kPointsSalt;
    return vkey;
}

std::string VertexHlsl(const State& s, const Assembled& a, const DrawShaders& sh) {
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    if (sh.neon_vs) return neon_vs::CompatVertexHlsl(sh.neon_mask);
#endif
    if (sh.prog) return VertexProgram(*s.vs, a.regs, a.decode);
    std::string src = FixedVertexHlsl(a.regs, a.pretransformed, a.decode, sh.fk);
    if (a.pretransformed) ReplaceOnce(src, kClipX, "    q.x = (p.x * 2 / surf.x - 1) * (ext.x > 0 ? ext.x : 1);\n");
    return src;
}

void KeyBlend(const State& s, PsoKey& k) {
    k.blend = SimpleState(s, kMBlendEnable) != 0;
    if (k.blend) {
        k.src = SimpleState(s, kMSrcBlend);
        k.dst = SimpleState(s, kMDestBlend);
        k.op = SimpleState(s, kMBlendOp);
    }
    uint32_t cw = SimpleState(s, kMColorWriteEnable);
    // console ARGB bytes to Vulkan's RGBA bits
    k.wmask = ((cw >> 16) & 1) | ((cw >> 8) & 1) << 1 | (cw & 1) << 2 | ((cw >> 24) & 1) << 3;
}

void KeyRasterizer(const State& s, const Assembled& a, PsoKey& k) {
    constexpr uint32_t kCullCw = 0x900;
    uint32_t cull = s.rs[kRsCullMode];
    k.cull = cull != 0 && a.topology == Topology::Triangles;
    k.ccw = cull == kCullCw;
    k.fill = s.rs[kRsFillMode];
}

constexpr float kAlphaTestAlways = 7.0f;
constexpr uint32_t kBlendOne = 1;  // D3DBLEND_ONE

void FillFogConstants(const State& s, DrawConstants& c) {
    if (!s.rs[kRsFogEnable]) return;
    c.fog[0] = Bits(s.rs[kRsFogStart]);
    c.fog[1] = Bits(s.rs[kRsFogEnd]);
    c.fog[2] = Bits(s.rs[kRsFogDensity]);
    // D3DRS_FOGTABLEMODE == 0 (D3DFOG_NONE) with FOGENABLE == 1 is NV2A vertex fog (oFog.x factor directly),
    // encoded as mode 4.0f to distinguish it from FOGENABLE == 0 (mode 0.0f).
    uint32_t mode = s.rs[kRsFogTableMode];
    c.fog[3] = mode ? float(mode) : 4.0f;
}

void FillSurfaceConstants(const State& s, GuestExtent size, DrawConstants& c) {
    c.surf[0] = float(size.w);
    c.surf[1] = float(size.h);
    c.surf[2] = 1.0f / s.zscale;
    Color(s.rs[kRsFogColor], c.fog_color);
    const uint32_t at_en = SimpleState(s, kMAlphaTestEnable);
    const uint32_t af_idx = at_en ? CmpIndex(SimpleState(s, kMAlphaFunc)) : 7u;
    c.misc[0] = (af_idx < 7u) ? float(SimpleState(s, kMAlphaRef) & 0xFF) : 0.0f;
    c.misc[1] = float(af_idx);
    c.misc[2] = float(CmpIndex(s.rs[kRsShadowFunc]));
    c.misc[3] = s.rs[kRsSpecularEnable] ? 1.0f : 0.0f;
}

void FillCombinerConstants(const State& s, DrawConstants& c) {
    if (s.ps) {
        if (!s.ps->pc_bytecode.empty()) {
            for (int i = 0; i < 16; i++) {
                std::memcpy(c.pc[i], s.psc[i].data(), 16);
            }
        } else {
            for (int i = 0; i < 8; i++) {
                Color(SimpleState(s, kMPsConstant0 + i * 4), c.pc[i * 2]);
                Color(SimpleState(s, kMPsConstant1 + i * 4), c.pc[i * 2 + 1]);
            }
            Color(SimpleState(s, kMPsFinalConstant0), c.pc[16]);
            Color(SimpleState(s, kMPsFinalConstant1), c.pc[17]);
        }
    }
    Color(s.rs[kRsTextureFactor], c.tfactor);
}

constexpr float kGlowBoxTexels = 3.0f;
constexpr float kBlurTapTexels = 7.0f / 6;

void FillTexelConstants(int i, uint32_t width, uint32_t height, const DrawTextures& stages, DrawConstants& c) {
    c.texsize[i][0] = float(width);
    c.texsize[i][1] = float(height);
    // the console samples pixels at integer positions, the host half a pixel on: targets are read half a texel back
    if (!stages.rt[i]) return;
    float k = stages.k[i];
    c.texsize[i][2] = -0.5f / (float(width) * k);
    c.texsize[i][3] = -0.5f / (float(height) * k);
    if (stages.wide[i] > 0) {
        bool blur = stages.blur[i];
        float fw = blur ? kBlurTapTexels : kGlowBoxTexels;
        float per_texel = blur ? 1.0f : 0.5f;
        float n = std::ceil(fw * stages.wide[i] * per_texel);
        c.spread[i][0] = fw / (n * float(width) * k);
        c.spread[i][1] = fw / (n * float(height) * k);
        c.spread[i][2] = n;
    }
}

void FillTextureConstants(const State& s, const DrawTextures& stages, DrawConstants& c) {
    for (int i = 0; i < 4; i++) {
        if (stages.tex_w[i]) FillTexelConstants(i, stages.tex_w[i], stages.tex_h[i], stages, c);
        if (s.ps) {
            const auto& t = s.tss[size_t(i)];
            c.bump[i][0] = Bits(t[kTssBumpEnvMat00]);
            c.bump[i][1] = Bits(t[kTssBumpEnvMat01]);
            c.bump[i][2] = Bits(t[kTssBumpEnvMat10]);
            c.bump[i][3] = Bits(t[kTssBumpEnvMat11]);
            c.bumpl[i][0] = Bits(t[kTssBumpEnvLScale]);
            c.bumpl[i][1] = Bits(t[kTssBumpEnvLOffset]);
        }
    }
}

void MatMul(const float* x, const float* y, float* o) {
    for (int r = 0; r < 4; r++)
        for (int col = 0; col < 4; col++)
            o[r * 4 + col] = x[r * 4] * y[col] + x[r * 4 + 1] * y[4 + col] + x[r * 4 + 2] * y[8 + col] +
                             x[r * 4 + 3] * y[12 + col];
}

void Transpose(const float* m, float* o) {
    for (int r = 0; r < 4; r++)
        for (int col = 0; col < 4; col++) o[col * 4 + r] = m[r * 4 + col];
}

void InverseTranspose3x3(const float* wv, float* n) {
    float det = wv[0] * (wv[5] * wv[10] - wv[6] * wv[9]) - wv[1] * (wv[4] * wv[10] - wv[6] * wv[8]) +
                wv[2] * (wv[4] * wv[9] - wv[5] * wv[8]);
    float id = det != 0 ? 1.0f / det : 0.0f;
    for (int r = 0; r < 3; r++)
        for (int col = 0; col < 3; col++) {
            int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (col + 1) % 3, c2 = (col + 2) % 3;
            n[r * 4 + col] = (wv[r1 * 4 + c1] * wv[r2 * 4 + c2] - wv[r1 * 4 + c2] * wv[r2 * 4 + c1]) * id;
        }
}

constexpr size_t kTsView = 2;
constexpr size_t kTsProjection = 3;
constexpr size_t kTsTexture0 = 16;
constexpr size_t kTsWorld = 256;

void FillTransformConstants(const State& s, GuestExtent size, DrawConstants& c, float aspect_scale) {
    float wv[16], wvp[16];
    MatMul(s.transforms[kTsWorld].data(), s.transforms[kTsView].data(), wv);
    MatMul(wv, s.transforms[kTsProjection].data(), wvp);
    const auto& v = s.viewport;
    float sx = (float(v.w) / size.w) * aspect_scale, sy = float(v.h) / size.h;
    float ox = ((2.0f * v.x + v.w) / size.w - 1) * aspect_scale, oy = 1 - (2.0f * v.y + v.h) / size.h;
    float vpm[16] = {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, v.max_z - v.min_z, 0, ox, oy, v.min_z, 1};
    float full[16];
    MatMul(wvp, vpm, full);
    Transpose(full, c.wvp);
    Transpose(wv, c.wv);
    float n[16] = {};
    InverseTranspose3x3(wv, n);
    Transpose(n, c.wvn);
    for (int t = 0; t < 4; t++) Transpose(s.transforms[kTsTexture0 + size_t(t)].data(), c.tm[t]);
}

void LightToView(const std::array<uint32_t, 26>& l, const float* vm, float (&o)[7][4]) {
    float f[26];
    std::memcpy(f, l.data(), sizeof(f));
    for (int j = 0; j < 4; j++) {
        o[0][j] = f[1 + j];
        o[1][j] = f[5 + j];
        o[2][j] = f[9 + j];
    }
    const float* pos = f + 13;
    const float* dir = f + 16;
    for (int j = 0; j < 3; j++) {
        o[3][j] = pos[0] * vm[j] + pos[1] * vm[4 + j] + pos[2] * vm[8 + j] + vm[12 + j];
        o[4][j] = dir[0] * vm[j] + dir[1] * vm[4 + j] + dir[2] * vm[8 + j];
    }
    o[3][3] = f[19];
    o[4][3] = f[20];
    o[5][0] = f[21];
    o[5][1] = f[22];
    o[5][2] = f[23];
    o[6][0] = std::cos(f[24] * 0.5f);
    o[6][1] = std::cos(f[25] * 0.5f);
}

void FillLightConstants(const State& s, const FixedKey& fk, DrawConstants& c) {
    std::memcpy(c.mat, s.material.data(), sizeof(float) * 16);
    c.mat[4][0] = s.material[16];
    Color(s.rs[kRsAmbient], c.amb);
    const float* vm = s.transforms[kTsView].data();
    for (int i = 0; i < 8; i++)
        if ((fk.types >> (i * 2)) & 3) LightToView(s.lights[size_t(i)], vm, c.lt[i]);
}

struct GuestRect {
    int32_t left, top, right, bottom;
};
GuestRect ReadGuestRect(uint32_t rects, uint32_t i) {
    uint32_t r = rects + i * 16;
    return {int32_t(kernel::R32(r)), int32_t(kernel::R32(r + 4)), int32_t(kernel::R32(r + 8)),
            int32_t(kernel::R32(r + 12))};
}
void ReadGuestPoint(uint32_t points, uint32_t i, int32_t& x, int32_t& y) {
    x = int32_t(kernel::R32(points + i * 8));
    y = int32_t(kernel::R32(points + i * 8 + 4));
}
uint32_t ScaleUnsigned(int32_t v, float sc) { return uint32_t(uint32_t(v) * sc); }

bool NeedsMali11Compat(const VkPhysicalDeviceProperties& p, uint32_t driver, br::gpu_profile::Kind kind) {
    // Cover all Arm proprietary Vulkan 1.1 Mali GPUs (Helio G100/G99/G96/G88/G85/G80, Mali-G57/G52/G76/G72).
    // Uses per-slot streaming video isolation, inline FMV upload, negative base_vertex rebasing, and safe Vulkan 1.1 sync.
    return kind == br::gpu_profile::Kind::MaliLegacy && p.vendorID == 0x13B5 &&
           (!driver || driver == VK_DRIVER_ID_ARM_PROPRIETARY) &&
           p.apiVersion >= VK_API_VERSION_1_1 && p.apiVersion < VK_API_VERSION_1_2;
}

bool IsMaliG57R32p1(const VkPhysicalDeviceProperties& p, uint32_t driver, br::gpu_profile::Kind kind) {
    // Proven on Infinix/Helio G96/G99/G100 Mali-G57 MC2 r32p1 (08001000, Vulkan 1.1.177):
    // GPU graphics NV2A vertex shaders fault with VK_ERROR_DEVICE_LOST (-4) when robustBufferAccess=0,
    // and drop 3D world draws to flat solid color when robustBufferAccess=1 (IDVS / UBO dynamic-index bug).
    // Pairing robustBufferAccess=1 with our Pure-GPU Vulkan Compute Shader NV2A evaluator (and ARM64 NEON fallback)
    // eliminates both while keeping vertex transforms 100% on the Mali-G57 GPU.
    return NeedsMali11Compat(p, driver, kind) &&
           p.driverVersion == 0x08001000 &&
           br::gpu_profile::ContainsCI(p.deviceName, "Mali-G57");
}

bool IsPackedVideo(uint32_t format) { return format == 0x24 || format == 0x25; }

bool TextureModeSamples(uint32_t mode) {
    return mode && mode != 4u && mode != 5u && mode != 0xAu && mode != 0x11u;
}

uint64_t ColorTargetKey(uint32_t data) { return uint64_t(data) << 1; }

uint64_t TargetMapKey(uint32_t data, bool depth, uint32_t w, uint32_t h) {
    if (!depth) return ColorTargetKey(data);
    return ColorTargetKey(data) | 1ull | (uint64_t(std::max(w, 1u) - 1u) << 33) | (uint64_t(std::max(h, 1u) - 1u) << 48);
}

// ---- layouts: the stages and accesses an image's layout stands for

void LayoutMasks(VkImageLayout l, VkPipelineStageFlags& st, VkAccessFlags& ac) {
    switch (l) {
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            st = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ac = VK_ACCESS_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            st = VK_PIPELINE_STAGE_TRANSFER_BIT;
            ac = VK_ACCESS_TRANSFER_READ_BIT;
            break;
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            // Khronos Vulkan-Samples pipeline_barriers best practice for Mali/Adreno TBDR:
            // D3D8 vs_1_1 never samples textures in vertex shaders, so omitting VERTEX_SHADER_BIT lets
            // Mali overlap the tiler/vertex queue of pass N+1 with the fragment queue of pass N!
            st = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            ac = VK_ACCESS_SHADER_READ_BIT;
            break;
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            st = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            ac = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
            st = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            ac = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
            st = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
            ac = 0;
            break;
        default:
            st = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            ac = 0;
            break;
    }
}

bool HasStencil(VkFormat f) {
    return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT;
}

class VulkanBackend final : public Backend {
public:
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points) override;
    void Present(const Surface& front) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data) override;
    bool DeliverLate(uint32_t data) override;
    void RecordLate(uint32_t data) override;
    void Flush() override { Submit(true, false); }
    void GetReport(uint32_t report) override {
        // Immediately mark NV2A visibility report complete (clearing 0xFFFFFFFF status at +0x0C)
        // so guest code polling raw hardware reports never spins forever on D3DERR_TESTINCOMPLETE.
        if (report && mem::IsCommitted(report) && mem::IsCommitted(report + 12u)) {
            kernel::W32(report + 0u, 0u);
            kernel::W32(report + 4u, 0u);
            kernel::W32(report + 8u, 0u);
            kernel::W32(report + 12u, 0u);
        }
    }
    void SetGamma(const uint8_t* ramp) override {
        std::memcpy(ramp_, ramp, sizeof(ramp_));
        ramp_dirty_ = true;
    }
    void WaitGpuFrame(uint64_t n);

private:
    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkCommandBuffer upload_cb = VK_NULL_HANDLE;  // pre-pass texture uploads (avoids EndRender tile flushes!)
        bool upload_begun = false;
        Buffer upload;
        VkDeviceSize used = 0;
        uint64_t value = 0;  // the timeline's value once the GPU is past this frame
        std::vector<Image> images;
        std::vector<Buffer> buffers;
        std::vector<VkDescriptorPool> pools;
        size_t pool_at = 0;  // the descriptor pool sets come from
#if defined(SH_GAME_SH3_PC)
        // Unwritten sets belong to this frame slot and expire on pool reset.
        std::array<VkDescriptorSet, 16> spare_sets{};
        uint32_t spare_count = 0;
#endif
        std::unordered_map<uint64_t, VkDescriptorSet> sets;
        struct SetFastSlot {
            uint64_t key = 0;
            VkDescriptorSet set = VK_NULL_HANDLE;
        };
        std::array<SetFastSlot, 128> set_fast{};
        uint64_t view_gen = 0;  // matches view_gen_ while cached sets remain valid across frames
        VkSemaphore acquire = VK_NULL_HANDLE;
        VkQueryPool times = VK_NULL_HANDLE;  // disabled on mobile to avoid BOTTOM_OF_PIPE sync stalls
        bool timed = false;
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
        Buffer probe_buf;  // 16x16 RGBA8 async probe buffer for Mali VK1.1 dual-path auto-select
        bool probe_pending = false;
        uint32_t probe_world_vs = 0;
        Buffer cs_out;     // GPU-local SSBO/VB holding Compute VS packed outputs (SH2/SH4 Mali VK1.1 only)
        VkDeviceSize cs_out_used = 0;
        VkDescriptorSet cs_set = VK_NULL_HANDLE;
        bool cs_dispatched = false;
#endif
    };
    struct Alloc {
        VkBuffer buf;
        VkDeviceSize off;
        uint8_t* cpu;
    };
    struct Late {
        Buffer rb[kFrames];
        Image down;
        uint64_t fence[kFrames] = {};
        uint64_t frame[kFrames] = {};
        uint64_t delivered = 0;
        uint32_t gw = 0, gh = 0, next = 0;
    };

    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    VkCommandBuffer Cb() { return CurrentFrame().cb; }

    // Init, in order
    bool CreateInstance();
    bool CreateSurface();
    bool PickDevice();
    bool CreateDevice();
    bool CreateSwapchain();
    void DestroySwapchain();  // caller has drained the queue
    bool CreateLayouts();
    bool CreateFrames();
    bool CreateFixedImages();
    bool InitUi();

    // memory and objects
    bool CreateImage(Image& im, VkFormat fmt, uint32_t w, uint32_t h, uint32_t d, uint32_t layers, uint32_t levels,
                     VkImageUsageFlags usage, VkImageViewType vt, bool cube = false);
    bool CreateBuffer(Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage, bool host);
    void Destroy(Image& im);
    void Destroy(Buffer& b);
    void Retire(Image& im) {
        if (rend_color_ == &im || rend_depth_ == &im) EndRender();
        if (im) CurrentFrame().images.push_back(im);
        im = {};
    }
    void Retire(Buffer& b) {
        if (b.buf) CurrentFrame().buffers.push_back(b);
        b = {};
    }
    Alloc Upload(VkDeviceSize size, VkDeviceSize align = 16);
    Alloc Constants(const void* data, size_t bytes);

    // command recording
    void Begin();
    void Submit(bool wait, bool present);
    void WaitValue(uint64_t v);
    uint64_t Completed();
    VkFence TakeFence();
    void PollFences();
    void ResetFrame(Frame& f);
    void Transition(Image& im, VkImageLayout to, bool discard = false);
    void PrepareAttachments(Image* color, Image* depth, bool discard_color, bool discard_depth);
    void BeginRender(Image* color, Image* depth, bool depth_writes = true);
    void BeginRenderClear(Image* color, Image* depth, bool clear_c, bool clear_z, bool clear_s,
                          const float rgba[4], float z, uint32_t stencil);
    void EndRender();
    // without dynamic rendering: render passes that load/clear and store, and framebuffers per pair of views
    VkRenderPass Pass(VkFormat color, VkFormat depth, uint32_t clear_mask = 0);
    float CurrentDisplayAspect() const {
        const bool rot90 = (swap_transform_ == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
                            swap_transform_ == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR);
        float pw = swap_extent_.width ? float(swap_extent_.width) : 1280.0f;
        float ph = swap_extent_.height ? float(swap_extent_.height) : 720.0f;
        float sw = rot90 ? ph : pw;
        float sh = rot90 ? pw : ph;
        return br::host::DisplayAspect(sw / std::max(sh, 1.0f));
    }
    VkFramebuffer Framebuffer(VkFormat color_fmt, VkFormat depth_fmt, VkImageView color, VkImageView depth,
                              uint32_t w, uint32_t h);
    void DropFramebuffers(VkImageView v);
    void SetViewport(float x, float y, float w, float h);
    void SetScissor(int32_t x0, int32_t y0, int32_t x1, int32_t y1);
    VkDescriptorSet Set(const VkImageView views[4], const VkSampler samplers[4]);
    VkDescriptorSet AllocateSet(Frame& f);
    void BindSet(VkDescriptorSet set, VkDeviceSize vc, VkDeviceSize dc);
    void BindBlitPipeline(VkPipeline pipe);

    // shaders and pipelines
    VkShaderModule Module(const std::string& src, const char* entry, br::shader::Stage stage, uint64_t& hash);
    VkPipeline FullScreenPipeline(const char* hlsl, const char* ps_entry, VkFormat color, VkFormat depth, bool over);
    VkPipeline CompilePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps, VkRenderPass rp,
                               VkPipelineCache cache);
    VkPipeline EnsurePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps);
    VkSampler Sampler(const VkSamplerCreateInfo& ci);
    VkSampler StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp);

    // targets
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    void UploadTarget(Target& t, const Surface& s);
    bool PixelImage(Image& im, const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h);
    void Blit(Image& dst, const VkRect2D& to, Image& src, const float uvrect[4], const BlitOptions& o);
    Image* Feedback(Target& t);
    bool DepthCopy(const State& s);
    bool Shrink(Image& src, uint32_t w, uint32_t h, Image& down, uint32_t taps = 1);
    Image* CopySource(Target& t, Image& down);
    bool ReadBack(Image& im, uint32_t w, uint32_t h, std::vector<uint8_t>& out);

    // draws
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh);
    void EnsurePixelShader(const State& s, const PixelKey& pk, DrawShaders& sh);
    bool BindStageTextures(const State& s, DrawTextures& stages);
    VkImageView BindTexture(const State& s, int stage, DrawTextures& stages);
    VkImageView BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                  DrawTextures& stages);
    VkImageView BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                 DrawTextures& stages, bool streaming_video = false);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key, bool use_r5g6b5 = false);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours,
                       bool streaming_video = false);
    void BuildPipelineKey(const State& s, const Assembled& a, const DrawShaders& sh, PsoKey& k);
    void KeyDepthStencil(const State& s, const Assembled& a, PsoKey& k);
    void ClearTarget(Target& t, const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                     float z, uint32_t stencil);

    // present
    bool AcquireImage(uint32_t& index);
    bool TryAcquireImage(uint32_t& index);
    void CheckSurfaceTransform();
    void DrawFrame(Target* t, uint32_t index);
    void RenderUi();
    void UploadGammaRamp();
    void ReleaseOldTextures();
    void ApplySettings();
    void SavePipelineCache(bool force = false, bool recipes_only = false);
    void WarmGuestPipelines();
    VkShaderModule CachedModule(uint64_t hash);
    std::filesystem::path HistoryPath() const;
    static constexpr size_t kHistoryLimit = 2048;
    std::vector<PsoKey> history_;
    struct CacheProgress {
        size_t recipes = 0, pipelines = 0;
    } saved_;
    std::future<CacheProgress> cache_write_;
    uint64_t draw_hits_ = 0, draw_misses_ = 0, compile_us_ = 0;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    uint32_t surface_epoch_ = 0;
    VkPhysicalDevice pd_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props_{};
    VkPhysicalDeviceFeatures feats_{};
    uint32_t instance_api_ = VK_API_VERSION_1_1;
    uint32_t api_ = VK_API_VERSION_1_1;
    uint32_t qfam_ = 0;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    std::vector<const char*> dev_exts_;
    bool bc_ = false;
    bool etc2_ok_ = false;
    bool r5g6b5_ok_ = false;
    bool mali11_compat_ = false;
    bool mali_g57_r32p1_ = false;
    bool compute_ok_ = false;
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    // Vulkan 1.1 Mali vertex selector:
    //  - Mali-G57 r32p1 starts on Pure-GPU ComputeGpu (with async 16x16 probe fallback to NeonFallback).
    //  - Other Mali VK1.1 GPUs probe graphics VS first and auto-switch to ComputeGpu (or NeonFallback) if flat.
    enum class Vk11VsMode : uint8_t { Probing = 0, GpuVerified = 1, ComputeGpu = 2, NeonFallback = 3 };
    Vk11VsMode vk11_vs_mode_ = Vk11VsMode::GpuVerified;
    bool cs_probing_ = false;
    bool cs_ready_ = false;
    uint32_t vk11_flat_streak_ = 0;
    uint32_t frame_world_vs_ = 0;
    bool frame_has_video_ = false;
    neon_vs::Evaluator nv2a_neon_;
    VkDescriptorSetLayout cs_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout cs_pipe_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool cs_pool_ = VK_NULL_HANDLE;
    std::unordered_map<uint64_t, VkPipeline> cs_pipes_;
    VkPipeline bound_cs_pipe_ = VK_NULL_HANDLE;
    std::array<std::array<float, 4>, 16> vattr_cache_{};
    VkDeviceSize vattr_cache_off_ = 0;
    bool vattr_cache_valid_ = false;
    std::vector<uint16_t> rebased_idx_;
    VkPipeline EnsureComputePipeline(const State& s, const neon_vs::DecodedProgram& dp, const compute_vs::InputSig& sig);
    bool InitComputeVs();
    void RebaseIndices16(Assembled& a);
#endif
    std::array<bool, 256> supported_formats_{};
    br::gpu_profile::Profile profile_{};
    VkFormat depth_fmt_ = VK_FORMAT_D24_UNORM_S8_UINT;
    bool depth_linear_ = false;
    bool r32f_linear_ = false;
    Allocator alloc_;
    PFN_vkCmdBeginRenderingKHR begin_rendering_ = nullptr;
    PFN_vkCmdEndRenderingKHR end_rendering_ = nullptr;
    PFN_vkWaitSemaphoresKHR wait_semaphores_ = nullptr;
    PFN_vkGetSemaphoreCounterValueKHR counter_value_ = nullptr;
    // Vulkan 1.3 core extended dynamic state 1 & 2 (eliminates 75-85% of VkPipeline PSO compile stutters!)
    PFN_vkCmdSetCullMode cmd_set_cull_mode_ = nullptr;
    PFN_vkCmdSetPrimitiveTopology cmd_set_topology_ = nullptr;
    PFN_vkCmdSetFrontFace cmd_set_front_face_ = nullptr;
    PFN_vkCmdSetDepthTestEnable cmd_set_depth_test_enable_ = nullptr;
    PFN_vkCmdSetDepthWriteEnable cmd_set_depth_write_enable_ = nullptr;
    PFN_vkCmdSetDepthCompareOp cmd_set_depth_compare_op_ = nullptr;
    PFN_vkCmdSetStencilTestEnable cmd_set_stencil_test_enable_ = nullptr;
    PFN_vkCmdSetStencilOp cmd_set_stencil_op_ = nullptr;
    PFN_vkCmdSetDepthBiasEnable cmd_set_depth_bias_enable_ = nullptr;
    PFN_vkCmdBindVertexBuffers2 cmd_bind_vertex_buffers2_ = nullptr;
    bool dyn_state13_ = false;
    bool dynamic_ = true;  // dynamic rendering; Vulkan 1.1 drivers (older Adrenos) only have render passes
    bool timeline_ok_ = true;  // without it a fence per submit stands in for the timeline's values
    struct Pending {
        uint64_t value;
        VkFence fence;
    };
    std::mutex fence_lock_;  // the game thread waits on frames too
    std::vector<Pending> pending_;
    std::vector<VkFence> spare_fences_;
    uint64_t fenced_ = 0;  // the highest value whose fence signalled
    std::unordered_map<uint64_t, VkRenderPass> passes_;
    struct Fb {
        VkImageView color, depth;
        VkFramebuffer fb;
    };
    std::unordered_map<uint64_t, Fb> framebuffers_;

    VkSwapchainKHR swap_ = VK_NULL_HANDLE;
    VkFormat swap_fmt_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D swap_extent_{};
    VkSurfaceTransformFlagBitsKHR swap_transform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    std::vector<VkImage> swap_images_;
    std::vector<VkImageView> swap_views_;
    std::vector<VkSemaphore> swap_done_;
    bool vsync_ = true;
    bool memory_budget_ = false;
    bool swap_stale_ = false;
    unsigned acquire_timeouts_ = 0;
    bool fifo_fallback_ = false;
    VkSurfaceTransformFlagBitsKHR surface_transform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    std::chrono::steady_clock::time_point next_transform_check_{};
    bool surface_lost_ = false;  // the driver said the window is gone: the surface is made again too
    uint32_t surface_failures_ = 0;  // presents in a row without a surface, for the log
    uint32_t present_index_ = 0;  // the image the frame's submit signals the present of

    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    std::atomic<uint64_t> value_{0};
    Frame frames_[kFrames];
    uint64_t frame_ = 0;

    // the rendering under way: its attachments & redundant state-bind caches
    bool rendering_ = false;
    Image* rend_color_ = nullptr;
    Image* rend_depth_ = nullptr;
    VkPipeline bound_pipe_ = VK_NULL_HANDLE;
    uint32_t bound_blend_ = 0;
    uint32_t bound_stencil_ = 0;
    bool bound_blend_valid_ = false;
    bool bound_stencil_valid_ = false;
    bool bound_dyn_valid_ = false;
    uint32_t bound_cull_ = 0, bound_ccw_ = 0, bound_topology_ = 0;
    uint32_t bound_zen_ = 0, bound_zwrite_ = 0, bound_zfunc_ = 0;
    uint32_t bound_sten_ = 0, bound_sfunc_ = 0, bound_smask_ = 0, bound_swmask_ = 0;
    uint32_t bound_sfail_ = 0, bound_szfail_ = 0, bound_spass_ = 0;
    int32_t bound_zbias_ = 0;
    float bound_zslope_ = 0.0f;
    bool bound_zbias_en_ = false;
    int last_win_w_ = 0, last_win_h_ = 0;
    VkDescriptorSet bound_set_ = VK_NULL_HANDLE;
    VkDeviceSize bound_vc_ = 0, bound_dc_ = 0;
    float bound_vp_[4] = {};
    bool bound_vp_valid_ = false;
    int32_t bound_sc_[4] = {};
    bool bound_sc_valid_ = false;
    // Redundant VB/IB bind filter (cuts Vulkan command buffer overhead across sub-mesh draws sharing static buffers)
    uint32_t bound_vb_count_ = 0;
    VkBuffer bound_vbufs_[16] = {};
    VkDeviceSize bound_voffs_[16] = {};
    VkDeviceSize bound_vstrides_[16] = {};
    VkBuffer bound_ib_ = VK_NULL_HANDLE;
    VkDeviceSize bound_ib_off_ = 0;
    VkIndexType bound_ib_type_ = VK_INDEX_TYPE_UINT16;
    // per-frame UBO & VB upload caches to cut uncached coherent staging RAM writes on low-end chips
    std::array<std::array<float, 4>, 192> vsc_cache_{};
    VkDeviceSize vsc_cache_off_ = 0;
    bool vsc_cache_valid_ = false;
    DrawConstants dc_cache_{};
    VkDeviceSize dc_cache_off_ = 0;
    bool dc_cache_valid_ = false;
    bool dc_cache_full_ = false;
    VkDeviceSize dummy_vsc_off_ = 0;
    bool dummy_vsc_valid_ = false;
    struct VbCacheSlot {
        const uint8_t* src = nullptr;
        uint32_t bytes = 0;
        uint64_t head = 0;
        uint64_t tail = 0;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceSize off = 0;
        uint32_t gen = 0;
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
        uint32_t revision = 0;
#endif
    };
    std::array<VbCacheSlot, 256> vb_cache_{};
    uint32_t vb_cache_gen_ = 1;
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
    // Cross-frame persistent GPU static geometry buffer for PC Direct3D 8 D3DPOOL_MANAGED VBs:
    // promotes unchanged static room/character geometry after 2 frames so Draw() binds directly with zero memcpy!
    static constexpr VkDeviceSize kStaticGeoSize = 32ull << 20;
    struct StaticGeoEntry {
        uint32_t revision = 0;
        uint32_t bytes = 0;
        uint32_t stable = 0;
        uint64_t last_frame = 0;
        VkDeviceSize off = 0;
        bool cached = false;
    };
    struct StaticGeoFastSlot {
        const uint8_t* src = nullptr;
        uint32_t revision = 0;
        uint32_t bytes = 0;
        uint32_t gen = 0;
        VkDeviceSize off = 0;
    };
    Buffer static_geo_;
    VkDeviceSize static_geo_used_ = 0;
    uint32_t static_geo_gen_ = 1;
    std::array<StaticGeoFastSlot, 256> static_geo_fast_{};
    std::unordered_map<const uint8_t*, StaticGeoEntry> static_geo_map_;
    uint64_t static_geo_pruned_frame_ = 0;
    bool LookupOrCacheStaticGeo(const VertexBuffer& b, VkBuffer& out_buf, VkDeviceSize& out_off) {
        const auto* src = b.src;
        const uint32_t bytes = b.bytes;
        if (!b.revision || !src || bytes < 256u || bytes > (4u << 20)) return false;
        const size_t fidx = ((reinterpret_cast<uintptr_t>(src) >> 4) ^ (bytes >> 3)) & 255u;
        StaticGeoFastSlot& fs = static_geo_fast_[fidx];
        if (static_geo_.buf && fs.gen == static_geo_gen_ && fs.src == src && fs.bytes == bytes &&
            fs.revision == b.revision) {
            out_buf = static_geo_.buf;
            out_off = fs.off;
            return true;
        }
        // Many permanent entries can keep this map above the threshold. Scanning
        // it for every new VB in a busy room costs O(entries * new slices).
        if (static_geo_map_.size() >= 2048u && static_geo_pruned_frame_ != presents_ + 1 &&
            static_geo_map_.find(src) == static_geo_map_.end()) {
            static_geo_pruned_frame_ = presents_ + 1;
            for (auto it = static_geo_map_.begin(); it != static_geo_map_.end();) {
                if (!it->second.cached && (presents_ + 1 - it->second.last_frame) > 4u) {
                    it = static_geo_map_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        auto& e = static_geo_map_[src];
        if (e.bytes == bytes && e.revision == b.revision) {
            if (e.cached && static_geo_.buf) {
                fs = {src, b.revision, bytes, static_geo_gen_, e.off};
                out_buf = static_geo_.buf;
                out_off = e.off;
                return true;
            }
            if (e.last_frame != presents_ + 1) {
                e.last_frame = presents_ + 1;
                e.stable++;
            }
            if (e.stable >= 2u) {
                VkDeviceSize aligned = (static_geo_used_ + 15ull) & ~15ull;
                if (static_geo_.buf && aligned + bytes > kStaticGeoSize) {
                    CurrentFrame().buffers.push_back(static_geo_);
                    static_geo_ = {};
                    static_geo_used_ = 0;
                    static_geo_map_.clear();
                    static_geo_gen_++;
                    return false;
                }
                if (!static_geo_.buf) {
                    if (!CreateBuffer(static_geo_, kStaticGeoSize,
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT, true)) {
                        return false;
                    }
                    static_geo_used_ = 0;
                    aligned = 0;
                }
                std::memcpy(static_geo_.mem.map + aligned, src, bytes);
                e.off = aligned;
                e.cached = true;
                static_geo_used_ = aligned + bytes;
                fs = {src, b.revision, bytes, static_geo_gen_, aligned};
                out_buf = static_geo_.buf;
                out_off = aligned;
                return true;
            }
            return false;
        }
        e = {b.revision, bytes, 0, presents_ + 1, 0, false};
        return false;
    }
#endif
    uint64_t view_gen_ = 1;  // bumped only when a sampled VkImageView is destroyed
    bool store_op_none_ = false;           // VK_ATTACHMENT_STORE_OP_NONE for read-only depth passes (DXVK 2.6.1 TBDR opt)
    bool rend_depth_ro_ = false;           // current pass opened with read-only depth (STORE_OP_NONE)

    std::unordered_map<uint64_t, VkShaderModule> modules_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;
    std::unordered_map<uint64_t, VkPipeline> pipelines_;
#if defined(SH_GAME_SH3_PC)
    // Per-stage D3D8 state survives texture changes. Samplers are device-owned
    // and live as long as this backend; no image handles are cached here.
    struct StageSamplerSlot {
        std::array<uint32_t, 16> state{};
        VkSampler sampler = VK_NULL_HANDLE;
    };
    std::array<StageSamplerSlot, 4> stage_samplers_{};
#endif
    std::unordered_map<uint64_t, VkSampler> samplers_;
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint64_t, Tex> textures_;
    // L1 direct-mapped hot-path caches in front of unordered_maps (eliminates ~3,500 map chases/frame!)
    struct PsoFastSlot { uint64_t h = 0; VkPipeline p = VK_NULL_HANDLE; };
    struct ShaderFastSlot { uint64_t key = 0; uint64_t mod_h = 0; VkShaderModule m = VK_NULL_HANDLE; };
    struct SampFastSlot { uint64_t key = 0; VkSampler s = VK_NULL_HANDLE; };
    struct TexFastSlot { uint64_t key = 0; Tex* t = nullptr; };
    std::array<PsoFastSlot, 64> pso_fast_{};
    std::array<ShaderFastSlot, 64> vs_fast_{};
    std::array<ShaderFastSlot, 64> ps_fast_{};
    std::array<SampFastSlot, 32> samp_fast_{};
    std::array<TexFastSlot, 64> tex_fast_{};
    uint64_t target_bloom_ = 0;
    static inline uint64_t TargetBloomBit(uint64_t key) {
        uint64_t mix = (key ^ (key >> 17) ^ (key >> 33)) * 0x9E3779B97F4A7C15ull;
        return (1ull << (mix & 63u)) | (1ull << ((mix >> 6) & 63u));
    }
    void RebuildTargetBloom() {
        uint64_t m = 0;
        for (const auto& [k, _] : targets_) m |= TargetBloomBit(k);
        target_bloom_ = m;
    }
    Image lut_;
    Image dummy_[3];  // 2D, 3D, cube
    Image upload_tex_[kFrames];  // Reusable per-frame FMV/CPU-surface upload images (eliminates per-frame vkCreateImage stutter)
    VkSampler linear_ = VK_NULL_HANDLE, point_ = VK_NULL_HANDLE;
    VkDescriptorPool ui_pool_ = VK_NULL_HANDLE;
    bool ui_ = false;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    bool gamma_ = false;
    Target* draw_rt_ = nullptr;
    Target* draw_ds_ = nullptr;
    uint32_t guest_w_ = 640, guest_h_ = 480;
    float scale_ = 1.0f;
    Assembled asm_;
    OverlayTracker overlays_;
    std::vector<uint8_t> tex_px_;
#if defined(SH_GAME_SH3_PC)
    // One bounded shadow, never one per cached texture. Valid only for the
    // image generation whose upload was actually recorded.
    VkImage atlas_image_ = VK_NULL_HANDLE;
    std::vector<uint8_t> atlas_pixels_;
    // Highest in-game SH3 Rendering Resolution RT height observed (>= 1024) so the
    // 640x480 backbuffer auto-upgrades to display those rendered pixels sharply.
    uint32_t sh3_max_rt_h_ = 0;
#endif
    std::vector<uint8_t> tex_dec_;
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;
    std::atomic<uint64_t> presents_seen_{0};
    std::atomic<uint64_t> present_value_[kFrames + 1] = {};
    uint64_t presents_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
    uint32_t time_bits_ = 0;  // the queue's valid timestamp bits, 0 without timestamps
    double gpu_ns_ = 0;       // GPU time of the command buffers done since the load was last worked out
};

#define VK_CHECK(x)                                                    \
    do {                                                               \
        VkResult _r = (x);                                             \
        if (_r != VK_SUCCESS) {                                        \
            LOGE("vulkan: %s failed (%d)", #x, int(_r));               \
            return false;                                              \
        }                                                              \
    } while (0)

// ---- Init

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
#if defined(SH_GAME_SH3_PC)
    sh3_max_rt_h_ = 0;
#endif
    if (dev_ != VK_NULL_HANDLE) {
        scale_ = app::RenderScale(guest_h_);
        LOGI("vulkan: guest resolution updated to %ux%u (screen %ux%u, scale %.3f)",
             width, height, swap_extent_.width, swap_extent_.height, scale_);
        return true;
    }
    br::shader::Init(br::storage::Paths().shader_cache);
    if (!CreateInstance() || !CreateSurface() || !PickDevice() || !CreateDevice()) return false;
    alloc_.Init(pd_, dev_);
    if (!CreateLayouts() || !CreateFrames() || !CreateSwapchain() || !CreateFixedImages()) return false;
    // Replay before the guest's first frame, never during a resolution reset.
    WarmGuestPipelines();
    Begin();
    ui_ = InitUi();
    scale_ = app::RenderScale(guest_h_);
    LOGI("vulkan: %ux%u guest, %ux%u screen, render scale %.3f", width, height,
         swap_extent_.width, swap_extent_.height, scale_);
    return true;
}

bool VulkanBackend::CreateInstance() {
    uint32_t n = 0;
    const char* const* sdl = SDL_Vulkan_GetInstanceExtensions(&n);
    std::vector<const char*> exts(sdl, sdl + n);
    uint32_t loader = VK_API_VERSION_1_0;
    VK_CHECK(vkEnumerateInstanceVersion(&loader));
    if (loader < VK_API_VERSION_1_1) {
        LOGE("vulkan: the system loader must support Vulkan 1.1");
        return false;
    }
    instance_api_ = std::min<uint32_t>(loader, VK_API_VERSION_1_3);
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = app::kGame.log;
    ai.pEngineName = "XboxXBE-Recomp";
    ai.apiVersion = instance_api_;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    ci.enabledExtensionCount = uint32_t(exts.size());
    ci.ppEnabledExtensionNames = exts.data();
    VK_CHECK(vkCreateInstance(&ci, nullptr, &instance_));
    return true;
}

// the epoch is taken only once the surface is made: until then each present tries again
bool VulkanBackend::CreateSurface() {
    uint32_t epoch = br::host::SurfaceEpoch();
    // Android has not handed the window back yet (resuming, or a surface change): wait for it without asking SDL,
    // which only fails, and log the outage once, not every present
    SDL_PropertiesID props = SDL_GetWindowProperties(br::host::Window());
    if (!SDL_GetPointerProperty(props, SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nullptr)) {
        if (surface_failures_++ == 0) LOGI("vulkan: waiting for Android's window");
        return false;
    }
    if (!SDL_Vulkan_CreateSurface(br::host::Window(), instance_, nullptr, &surface_)) {
        surface_ = VK_NULL_HANDLE;
        if (surface_failures_++ == 0) LOGE("vulkan: no surface: %s", SDL_GetError());
        return false;
    }
    if (surface_failures_) LOGI("vulkan: surface made after %u tries", surface_failures_ + 1);
    surface_failures_ = 0;
    surface_epoch_ = epoch;
    surface_lost_ = false;
    return true;
}

bool HasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    return std::any_of(list.begin(), list.end(), [&](const VkExtensionProperties& e) { return !std::strcmp(e.extensionName, name); });
}

bool VulkanBackend::PickDevice() {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(instance_, &n, pds.data());
    // rejections are reported, not warned: release logs drop warnings and these are what a bug report needs
    if (pds.empty()) LOGE("vulkan: the driver lists no GPU");
    for (VkPhysicalDevice pd : pds) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        LOGR("GPU: %s, Vulkan %u.%u.%u, driver %08X", p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion),
             VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion), p.driverVersion);
        if (p.apiVersion < VK_API_VERSION_1_1) {
            LOGE("vulkan: %s is below Vulkan 1.1", p.deviceName);
            continue;
        }
        uint32_t en = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, nullptr);
        std::vector<VkExtensionProperties> ext(en);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, ext.data());
        uint32_t api = std::min(p.apiVersion, instance_api_);
        bool swapchain = HasExtension(ext, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        if (!swapchain) {
            LOGE("vulkan: %s lacks swapchain", p.deviceName);
            continue;
        }
        // EnsureTarget also samples and copies depth. Attachment support alone
        // does not make a format usable for that complete combination of flags.
        VkFormat depth = VK_FORMAT_UNDEFINED;
        for (VkFormat fmt : {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D16_UNORM_S8_UINT}) {
            VkImageFormatProperties image{};
            constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            if (vkGetPhysicalDeviceImageFormatProperties(pd, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                        usage, 0, &image) == VK_SUCCESS) {
                depth = fmt;
                break;
            }
        }
        if (depth == VK_FORMAT_UNDEFINED) {
            LOGE("vulkan: %s lacks a sampleable, copyable depth/stencil format", p.deviceName);
            continue;
        }
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qs.data());
        for (uint32_t q = 0; q < qn; q++) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(pd, q, surface_, &present);
            if (!(qs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) || !present) continue;
            pd_ = pd;
            props_ = p;
            api_ = api;
            depth_fmt_ = depth;
            qfam_ = q;
            compute_ok_ = (qs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
            time_bits_ = qs[q].timestampValidBits;
            memory_budget_ = HasExtension(ext, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
            dev_exts_ = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
            if (memory_budget_) dev_exts_.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
            uint32_t driver_id = 0;
            if (api >= VK_API_VERSION_1_2 || HasExtension(ext, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME)) {
                VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
                VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp};
                vkGetPhysicalDeviceProperties2(pd, &p2);
                driver_id = uint32_t(dp.driverID);
                LOGR("vulkan: driver=%s id=%u", dp.driverName, driver_id);
            }
            VkPhysicalDeviceFeatures available{};
            vkGetPhysicalDeviceFeatures(pd, &available);
            profile_ = br::gpu_profile::Classify(p.vendorID, driver_id, p.deviceName, available.textureCompressionBC);
            mali11_compat_ = NeedsMali11Compat(p, driver_id, profile_.kind);
            mali_g57_r32p1_ = IsMaliG57R32p1(p, driver_id, profile_.kind);
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
            vk11_vs_mode_ = (mali_g57_r32p1_ && compute_ok_) ? Vk11VsMode::ComputeGpu
                          : mali_g57_r32p1_                  ? Vk11VsMode::NeonFallback
                          : mali11_compat_                   ? Vk11VsMode::Probing
                                                             : Vk11VsMode::GpuVerified;
            cs_probing_ = (vk11_vs_mode_ == Vk11VsMode::ComputeGpu);
#endif
            // Keep 1.1 on render passes and fences. On 1.2 prefer the core
            // render-pass path for stock mobile drivers; Mesa can use KHR.
            using br::gpu_profile::Kind;
            const bool stock_mobile = profile_.kind == Kind::MaliLegacy || profile_.kind == Kind::MaliModern ||
                profile_.kind == Kind::Adreno6xx || profile_.kind == Kind::Adreno7xx || profile_.kind == Kind::PowerVr;
            dynamic_ = api >= VK_API_VERSION_1_3;
            if (!dynamic_ && api >= VK_API_VERSION_1_2 && !stock_mobile &&
                HasExtension(ext, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)) {
                dev_exts_.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
                dynamic_ = true;
            }
            bool store_none = api >= VK_API_VERSION_1_3;
            if (!store_none && dynamic_ && profile_.allow_store_none) {
                if (HasExtension(ext, "VK_KHR_load_store_op_none")) {
                    dev_exts_.push_back("VK_KHR_load_store_op_none");
                    store_none = true;
                } else if (HasExtension(ext, "VK_EXT_load_store_op_none")) {
                    dev_exts_.push_back("VK_EXT_load_store_op_none");
                    store_none = true;
                }
            }
            store_op_none_ = store_none && profile_.allow_store_none;
            // the 1.1 drivers' timeline extension lost the device on the first submit (Mali-G76): fences there
            timeline_ok_ = api >= VK_API_VERSION_1_2;
            if (!dynamic_) LOGR("vulkan: no dynamic rendering, using render passes");
            if (!timeline_ok_) LOGR("vulkan: Vulkan 1.1, using fences for timeline semaphores");
            return true;
        }
        LOGE("vulkan: %s has no graphics queue that can present", p.deviceName);
    }
    LOGE("vulkan: no GPU with Vulkan 1.1 that can present");
    return false;
}

bool VulkanBackend::CreateDevice() {
    VkPhysicalDeviceTimelineSemaphoreFeaturesKHR ts{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR};
    VkPhysicalDeviceDynamicRenderingFeaturesKHR dr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR};
    // the chain holds only what is used: a 1.1 driver may not know the rest
    auto chain = [&]() -> void* {
        ts.pNext = nullptr;
        dr.pNext = timeline_ok_ ? &ts : nullptr;
        return dynamic_ ? (void*)&dr : timeline_ok_ ? (void*)&ts : nullptr;
    };
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, chain()};
    vkGetPhysicalDeviceFeatures2(pd_, &f2);
    if (timeline_ok_ && !ts.timelineSemaphore) {
        LOGR("vulkan: timeline semaphores not supported, using fences");
        timeline_ok_ = false;
    }
    if (dynamic_ && !dr.dynamicRendering) {
        LOGR("vulkan: dynamic rendering listed but not supported, using render passes");
        dynamic_ = false;
    }
    feats_ = {};
    feats_.samplerAnisotropy = f2.features.samplerAnisotropy;
    feats_.fillModeNonSolid = f2.features.fillModeNonSolid;
    feats_.textureCompressionBC = f2.features.textureCompressionBC;
    feats_.textureCompressionETC2 = f2.features.textureCompressionETC2;
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    // On Mali-G57 MC2 r32p1 (08001000), robustBufferAccess=1 prevents VK_ERROR_DEVICE_LOST (-4)
    // while our 4-wide ARM64 NEON evaluator bypasses its broken NV2A vertex shader compiler.
    if (mali_g57_r32p1_)
        feats_.robustBufferAccess = f2.features.robustBufferAccess;
#endif
    bc_ = feats_.textureCompressionBC && !profile_.prefer_etc2;
    VkPhysicalDeviceFeatures2 on{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, chain()};
    on.features = feats_;
    dr.dynamicRendering = VK_TRUE;
    ts.timelineSemaphore = VK_TRUE;
    float prio = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = qfam_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;
    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &on};
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &qi;
    ci.enabledExtensionCount = uint32_t(dev_exts_.size());
    ci.ppEnabledExtensionNames = dev_exts_.data();
    VkResult created = vkCreateDevice(pd_, &ci, nullptr, &dev_);
    if ((created == VK_ERROR_EXTENSION_NOT_PRESENT || created == VK_ERROR_FEATURE_NOT_PRESENT ||
         created == VK_ERROR_INITIALIZATION_FAILED) && (dev_exts_.size() > 1 || on.pNext)) {
        // One startup retry only. A device lost during gameplay needs a new session.
        LOGR("vulkan: optional device setup rejected (%d), retrying with swapchain only", int(created));
        dynamic_ = timeline_ok_ = store_op_none_ = memory_budget_ = false;
        on.pNext = nullptr;
        dev_exts_ = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
        ci.enabledExtensionCount = 1;
        ci.ppEnabledExtensionNames = dev_exts_.data();
        created = vkCreateDevice(pd_, &ci, nullptr, &dev_);
    }
    if (created != VK_SUCCESS) {
        LOGE("vulkan: vkCreateDevice failed (%d)", int(created));
        return false;
    }
    vkGetDeviceQueue(dev_, qfam_, 0, &queue_);
    bool core13 = api_ >= VK_API_VERSION_1_3, core12 = api_ >= VK_API_VERSION_1_2;
    begin_rendering_ = reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(
        vkGetDeviceProcAddr(dev_, core13 ? "vkCmdBeginRendering" : "vkCmdBeginRenderingKHR"));
    end_rendering_ = reinterpret_cast<PFN_vkCmdEndRenderingKHR>(
        vkGetDeviceProcAddr(dev_, core13 ? "vkCmdEndRendering" : "vkCmdEndRenderingKHR"));
    wait_semaphores_ = reinterpret_cast<PFN_vkWaitSemaphoresKHR>(
        vkGetDeviceProcAddr(dev_, core12 ? "vkWaitSemaphores" : "vkWaitSemaphoresKHR"));
    counter_value_ = reinterpret_cast<PFN_vkGetSemaphoreCounterValueKHR>(
        vkGetDeviceProcAddr(dev_, core12 ? "vkGetSemaphoreCounterValue" : "vkGetSemaphoreCounterValueKHR"));
    if (core13) {
        cmd_set_cull_mode_ = reinterpret_cast<PFN_vkCmdSetCullMode>(vkGetDeviceProcAddr(dev_, "vkCmdSetCullMode"));
        cmd_set_topology_ = reinterpret_cast<PFN_vkCmdSetPrimitiveTopology>(vkGetDeviceProcAddr(dev_, "vkCmdSetPrimitiveTopology"));
        cmd_set_front_face_ = reinterpret_cast<PFN_vkCmdSetFrontFace>(vkGetDeviceProcAddr(dev_, "vkCmdSetFrontFace"));
        cmd_set_depth_test_enable_ = reinterpret_cast<PFN_vkCmdSetDepthTestEnable>(vkGetDeviceProcAddr(dev_, "vkCmdSetDepthTestEnable"));
        cmd_set_depth_write_enable_ = reinterpret_cast<PFN_vkCmdSetDepthWriteEnable>(vkGetDeviceProcAddr(dev_, "vkCmdSetDepthWriteEnable"));
        cmd_set_depth_compare_op_ = reinterpret_cast<PFN_vkCmdSetDepthCompareOp>(vkGetDeviceProcAddr(dev_, "vkCmdSetDepthCompareOp"));
        cmd_set_stencil_test_enable_ = reinterpret_cast<PFN_vkCmdSetStencilTestEnable>(vkGetDeviceProcAddr(dev_, "vkCmdSetStencilTestEnable"));
        cmd_set_stencil_op_ = reinterpret_cast<PFN_vkCmdSetStencilOp>(vkGetDeviceProcAddr(dev_, "vkCmdSetStencilOp"));
        cmd_set_depth_bias_enable_ = reinterpret_cast<PFN_vkCmdSetDepthBiasEnable>(vkGetDeviceProcAddr(dev_, "vkCmdSetDepthBiasEnable"));
        cmd_bind_vertex_buffers2_ = reinterpret_cast<PFN_vkCmdBindVertexBuffers2>(vkGetDeviceProcAddr(dev_, "vkCmdBindVertexBuffers2"));
        dyn_state13_ = cmd_set_topology_ && cmd_set_cull_mode_ && cmd_set_front_face_ && cmd_set_depth_test_enable_ &&
                       cmd_set_depth_write_enable_ && cmd_set_depth_compare_op_ && cmd_set_stencil_test_enable_ &&
                       cmd_set_stencil_op_ && cmd_set_depth_bias_enable_ && cmd_bind_vertex_buffers2_;
    }
    if (dynamic_ && (!begin_rendering_ || !end_rendering_)) {
        LOGR("vulkan: rendering functions missing, using render passes");
        dynamic_ = false;
    }
    if (timeline_ok_ && (!wait_semaphores_ || !counter_value_)) {
        LOGR("vulkan: timeline functions missing, using fences");
        timeline_ok_ = false;
    }
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(pd_, depth_fmt_, &fp);
    depth_linear_ = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    vkGetPhysicalDeviceFormatProperties(pd_, VK_FORMAT_R32_SFLOAT, &fp);
    r32f_linear_ = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    vkGetPhysicalDeviceFormatProperties(pd_, VK_FORMAT_R5G6B5_UNORM_PACK16, &fp);
    constexpr VkFormatFeatureFlags kNeedTex =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    r5g6b5_ok_ = (fp.optimalTilingFeatures & kNeedTex) == kNeedTex;
    bool etc2_a1_ok = false, etc2_a8_ok = false;
    if (feats_.textureCompressionETC2) {
        vkGetPhysicalDeviceFormatProperties(pd_, VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK, &fp);
        etc2_a1_ok = (fp.optimalTilingFeatures & kNeedTex) == kNeedTex;
        vkGetPhysicalDeviceFormatProperties(pd_, VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK, &fp);
        etc2_a8_ok = (fp.optimalTilingFeatures & kNeedTex) == kNeedTex;
    }
    etc2_ok_ = profile_.prefer_etc2 && etc2_a1_ok && etc2_a8_ok;
    const char* bc_mode = bc_ ? "native BC on GPU"
                              : etc2_ok_ ? "HW ETC2/EAC transcoded"
                              : r5g6b5_ok_ ? "CPU decoded (opaque DXT1->R5G6B5)"
                              : "CPU decoded (BGRA8)";
    supported_formats_.fill(false);
    for (uint32_t dxgi : {uint32_t(DXGI_FORMAT_R32G32B32A32_FLOAT), uint32_t(DXGI_FORMAT_R32G32B32_FLOAT),
                          uint32_t(DXGI_FORMAT_R32G32_FLOAT), uint32_t(DXGI_FORMAT_R32_FLOAT),
                          uint32_t(DXGI_FORMAT_R32_UINT), uint32_t(DXGI_FORMAT_R16G16B16A16_SNORM),
                          uint32_t(DXGI_FORMAT_R16G16B16A16_SINT), uint32_t(DXGI_FORMAT_R16G16_SNORM),
                          uint32_t(DXGI_FORMAT_R16G16_SINT), uint32_t(DXGI_FORMAT_R16_SNORM),
                          uint32_t(DXGI_FORMAT_R16_SINT), uint32_t(DXGI_FORMAT_R8G8B8A8_UNORM),
                          uint32_t(DXGI_FORMAT_R8G8_UNORM), uint32_t(DXGI_FORMAT_R8_UNORM),
                          uint32_t(DXGI_FORMAT_B8G8R8A8_UNORM)}) {
        VkFormatProperties vfp{};
        vkGetPhysicalDeviceFormatProperties(pd_, VertexFormat(dxgi), &vfp);
        if (dxgi < supported_formats_.size())
            supported_formats_[dxgi] = (vfp.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0;
    }
    LOGR("vulkan: profile=%s, API=%u.%u, rendering=%s, sync=%s, depth=%s, BC=%s, dyn13=%d, store_none=%d, robust=%d, compat=%s",
         profile_.name, VK_API_VERSION_MAJOR(api_), VK_API_VERSION_MINOR(api_), dynamic_ ? "dynamic" : "passes",
         timeline_ok_ ? "timeline" : "fences", depth_fmt_ == VK_FORMAT_D24_UNORM_S8_UINT ? "D24S8" :
         depth_fmt_ == VK_FORMAT_D32_SFLOAT_S8_UINT ? "D32S8" : "D16S8",
         bc_mode, int(dyn_state13_), int(store_op_none_), int(feats_.robustBufferAccess),
         mali_g57_r32p1_ ? (compute_ok_ ? "mali-g57-r32p1-compute" : "mali-g57-r32p1-neon")
                         : (mali11_compat_ ? "mali-vk11" : "default"));
    return true;
}

bool VulkanBackend::CreateSwapchain() {
    if (!surface_) return false;
    VkSurfaceCapabilitiesKHR caps;
    VkResult cr = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd_, surface_, &caps);
    if (cr != VK_SUCCESS) {
        if (cr == VK_ERROR_SURFACE_LOST_KHR) surface_lost_ = true;
        LOGE("vulkan: surface capabilities failed (%d)", int(cr));
        return false;
    }
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(pd_, surface_, &n, formats.data());
    if (formats.empty()) return false;
    VkSurfaceFormatKHR chosen = formats[0];
    for (const auto& f : formats)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            break;
        }
    // Use SurfaceFlinger's exact physical currentExtent when available so Android 10-13 cutout/nav-bar
    // fullscreen resizes match the edge-to-edge SurfaceView pixels with zero right-side black gap.
    int w = 0, h = 0;
    if (caps.currentExtent.width != 0xFFFFFFFFu && caps.currentExtent.width > 0 && caps.currentExtent.height > 0) {
        w = int(caps.currentExtent.width);
        h = int(caps.currentExtent.height);
    } else {
        br::host::WindowPixels(w, h);
    }
    if (w <= 0 || h <= 0) return false;
    vsync_ = app::Get().vsync;
    uint32_t pn = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd_, surface_, &pn, nullptr);
    std::vector<VkPresentModeKHR> modes(pn);
    vkGetPhysicalDeviceSurfacePresentModesKHR(pd_, surface_, &pn, modes.data());
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync_ && !fifo_fallback_) {
        for (VkPresentModeKHR m : {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR})
            if (std::find(modes.begin(), modes.end(), m) != modes.end()) {
                mode = m;
                break;
            }
    }
    // Android Pre-Rotation (ARM Mali / Khronos best practice): match caps.currentTransform so SurfaceFlinger
    // skips its extra per-frame GPU 90-degree rotation composition pass, cutting `acq` stalls & fillrate waste!
    VkSurfaceTransformFlagBitsKHR pre_t = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    if ((caps.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
         caps.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR ||
         caps.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR ||
         caps.currentTransform == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) &&
        (caps.supportedTransforms & caps.currentTransform)) {
        pre_t = caps.currentTransform;
    } else if (!(caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)) {
        pre_t = caps.currentTransform;
    }
    int swap_w = w, swap_h = h;
    if (pre_t == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR || pre_t == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR) {
        std::swap(swap_w, swap_h);
    }
    swap_w = std::clamp(swap_w, int(caps.minImageExtent.width), int(caps.maxImageExtent.width));
    swap_h = std::clamp(swap_h, int(caps.minImageExtent.height), int(caps.maxImageExtent.height));

    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = std::max(caps.minImageCount, 3u);
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = chosen.format;
    ci.imageColorSpace = chosen.colorSpace;
    ci.imageExtent = {uint32_t(swap_w), uint32_t(swap_h)};
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = pre_t;
    ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                            ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                            : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    ci.presentMode = mode;
    ci.clipped = VK_TRUE;
    ci.oldSwapchain = swap_;
    // retiring the old chain gives its images back to the window: the GPU must be done drawing them
    if (swap_) CheckGpu(vkQueueWaitIdle(queue_), "idle before swapchain replacement");
    VkSwapchainKHR fresh = VK_NULL_HANDLE;
    VkResult sr = vkCreateSwapchainKHR(dev_, &ci, nullptr, &fresh);
    if (sr == VK_ERROR_DEVICE_LOST) StopRenderer(sr, "create swapchain");
    // Passing oldSwapchain retires it even on failure. Never pass a retired
    // handle to the fallback or leave it available for another acquire.
    if (swap_) {
        DestroySwapchain();
        ci.oldSwapchain = VK_NULL_HANDLE;
    }
    if (sr != VK_SUCCESS && sr != VK_ERROR_SURFACE_LOST_KHR && pre_t != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR &&
        (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)) {
        // Fallback cleanly to IDENTITY if a quirky driver rejects pre-rotated swapchain dimensions
        pre_t = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        ci.preTransform = pre_t;
        ci.imageExtent = {uint32_t(w), uint32_t(h)};
        sr = vkCreateSwapchainKHR(dev_, &ci, nullptr, &fresh);
    }
    if (sr != VK_SUCCESS) {
        if (sr == VK_ERROR_DEVICE_LOST) StopRenderer(sr, "create identity swapchain");
        if (sr == VK_ERROR_SURFACE_LOST_KHR || sr == VK_ERROR_NATIVE_WINDOW_IN_USE_KHR) surface_lost_ = true;
        LOGE("vulkan: swap chain %dx%d failed (%d)", int(ci.imageExtent.width), int(ci.imageExtent.height), int(sr));
        return false;
    }
    swap_ = fresh;
    swap_fmt_ = chosen.format;
    swap_extent_ = ci.imageExtent;
    swap_transform_ = pre_t;
    surface_transform_ = caps.currentTransform;
    next_transform_check_ = {};
    uint32_t count = 0;
    CheckGpu(vkGetSwapchainImagesKHR(dev_, swap_, &count, nullptr), "count swapchain images");
    swap_images_.resize(count);
    CheckGpu(vkGetSwapchainImagesKHR(dev_, swap_, &count, swap_images_.data()), "get swapchain images");
    for (VkImage im : swap_images_) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = im;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = swap_fmt_;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView v = VK_NULL_HANDLE;
        CheckGpu(vkCreateImageView(dev_, &vi, nullptr, &v), "create swapchain view");
        swap_views_.push_back(v);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        CheckGpu(vkCreateSemaphore(dev_, &si, nullptr, &s), "create present semaphore");
        swap_done_.push_back(s);
    }
    swap_stale_ = false;
    acquire_timeouts_ = 0;
    br::host::WindowPixels(last_win_w_, last_win_h_);
    const char* mode_str = mode == VK_PRESENT_MODE_FIFO_KHR ? "FIFO"
                         : mode == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX"
                         : mode == VK_PRESENT_MODE_IMMEDIATE_KHR ? "IMMEDIATE" : "OTHER";
    LOGI("vulkan: swap chain %ux%u (preTransform=0x%X), %u images, %s (%s)",
         swap_extent_.width, swap_extent_.height, uint32_t(swap_transform_), count,
         fifo_fallback_ ? "timeout fallback" : vsync_ ? "vsync" : "no vsync", mode_str);
    return true;
}

// the old chain's views and semaphores; the chain itself when it is not being replaced
void VulkanBackend::DestroySwapchain() {
    if (!swap_) return;
    for (VkImageView v : swap_views_) {
        DropFramebuffers(v);
        vkDestroyImageView(dev_, v, nullptr);
    }
    for (VkSemaphore s : swap_done_) vkDestroySemaphore(dev_, s, nullptr);
    swap_views_.clear();
    swap_done_.clear();
    swap_images_.clear();
    vkDestroySwapchainKHR(dev_, swap_, nullptr);
    swap_ = VK_NULL_HANDLE;
}

bool VulkanBackend::CreateLayouts() {
    VkDescriptorSetLayoutBinding b[br::shader::kBindings] = {};
    for (uint32_t i = 0; i < br::shader::kBindings; i++) {
        b[i].binding = i;
        b[i].descriptorCount = 1;
        b[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                              : i < br::shader::kBindingSamplers ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                                               : VK_DESCRIPTOR_TYPE_SAMPLER;
        b[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = br::shader::kBindings;
    li.pBindings = b;
    VK_CHECK(vkCreateDescriptorSetLayout(dev_, &li, nullptr, &set_layout_));
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &set_layout_;
    VK_CHECK(vkCreatePipelineLayout(dev_, &pi, nullptr, &layout_));
    // pipelines from earlier runs: building them is what stutters on a phone
    std::vector<char> blob;
    std::ifstream f(br::storage::Paths().shader_cache / "pipelines.bin", std::ios::binary | std::ios::ate);
    const std::streamoff bytes = f.tellg();
    if (bytes > 0) {
        blob.resize(size_t(bytes));
        f.seekg(0);
        if (!f.read(blob.data(), blob.size())) blob.clear();
    }
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = blob.size();
    ci.pInitialData = blob.data();
    if (vkCreatePipelineCache(dev_, &ci, nullptr, &cache_) != VK_SUCCESS) {
        ci.initialDataSize = 0;
        VK_CHECK(vkCreatePipelineCache(dev_, &ci, nullptr, &cache_));
    }
    return true;
}

bool VulkanBackend::CreateFrames() {
    VkSemaphoreTypeCreateInfoKHR ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO_KHR};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE_KHR;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    if (timeline_ok_) VK_CHECK(vkCreateSemaphore(dev_, &si, nullptr, &timeline_));
    for (Frame& f : frames_) {
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = qfam_;
        VK_CHECK(vkCreateCommandPool(dev_, &pi, nullptr, &f.pool));
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 2;
        VkCommandBuffer cbs[2] = {};
        VK_CHECK(vkAllocateCommandBuffers(dev_, &ai, cbs));
        f.cb = cbs[0];
        f.upload_cb = cbs[1];
        f.upload_begun = false;
        VkBufferUsageFlags upload_usage =
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
        if (mali11_compat_ && compute_ok_) upload_usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
#endif
        if (!CreateBuffer(f.upload, kUploadSize, upload_usage, true))
            return false;
        VkSemaphoreCreateInfo bi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(dev_, &bi, nullptr, &f.acquire));
        // Skip GPU timestamp query pools on mobile TBDR GPUs (Mali/Adreno) to avoid BOTTOM_OF_PIPE sync stalls
        f.times = VK_NULL_HANDLE;
        f.view_gen = view_gen_;
    }
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    if (mali11_compat_ && compute_ok_) {
        if (!InitComputeVs() && vk11_vs_mode_ == Vk11VsMode::ComputeGpu) {
            LOGR("vulkan: compute-vs init failed; falling back to ARM64 NEON vertex path");
            vk11_vs_mode_ = Vk11VsMode::NeonFallback;
            cs_probing_ = false;
        }
    }
#endif
    return true;
}

#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
bool VulkanBackend::InitComputeVs() {
    VkDescriptorSetLayoutBinding b[2] = {};
    for (uint32_t i = 0; i < 2; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 2;
    li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev_, &li, nullptr, &cs_set_layout_) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(compute_vs::PushConstants)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &cs_set_layout_;
    pi.pushConstantRangeCount = 1;
    pi.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev_, &pi, nullptr, &cs_pipe_layout_) != VK_SUCCESS) return false;

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kFrames * 2u};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = kFrames;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(dev_, &pci, nullptr, &cs_pool_) != VK_SUCCESS) return false;

    for (Frame& f : frames_) {
        if (!CreateBuffer(f.cs_out, kCsOutSize,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, false)) {
            return false;
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = cs_pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &cs_set_layout_;
        if (vkAllocateDescriptorSets(dev_, &ai, &f.cs_set) != VK_SUCCESS) return false;

        VkDescriptorBufferInfo bi[2] = {
            {f.upload.buf, 0, VK_WHOLE_SIZE},
            {f.cs_out.buf, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet w[2] = {};
        for (uint32_t i = 0; i < 2; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = f.cs_set;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(dev_, 2, w, 0, nullptr);
    }
    cs_ready_ = true;
    LOGR("vulkan: pure-GPU NV2A compute vertex engine ready (%u MB device-local ring x %u)",
         uint32_t(kCsOutSize >> 20), kFrames);
    return true;
}

VkPipeline VulkanBackend::EnsureComputePipeline(const State& s, const neon_vs::DecodedProgram& dp,
                                                const compute_vs::InputSig& sig) {
    const uint64_t key = FastKeyHash(&sig, sizeof(sig), s.vs->hash ^ 0x434F4D5055544531ull);
    if (auto it = cs_pipes_.find(key); it != cs_pipes_.end()) return it->second;
    std::string hlsl = compute_vs::GenerateComputeHlsl(dp, sig);
    uint64_t h = 0;
    VkShaderModule mod = Module(hlsl, "main", br::shader::Stage::Compute, h);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (mod) {
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = cs_pipe_layout_;
        if (vkCreateComputePipelines(dev_, cache_, 1, &ci, nullptr, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
    }
    cs_pipes_.emplace(key, pipe);
    return pipe;
}

void VulkanBackend::RebaseIndices16(Assembled& a) {
    const uint32_t n = a.index_count;
    const uint16_t sub = uint16_t(-a.base_vertex);
    rebased_idx_.resize(n);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(a.index_src);
    uint16_t* dst = rebased_idx_.data();
    uint32_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    if (n >= 8u) {
        const uint16x8_t vsub = vdupq_n_u16(sub);
        for (; i + 8u <= n; i += 8u) {
            vst1q_u16(dst + i, vsubq_u16(vld1q_u16(src + i), vsub));
        }
    }
#endif
    for (; i < n; ++i) dst[i] = uint16_t(src[i] - sub);
    a.index_src = rebased_idx_.data();
    a.index16 = true;
    a.base_vertex = 0;
}
#endif

bool VulkanBackend::CreateFixedImages() {
    constexpr VkImageUsageFlags kSampled = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!CreateImage(lut_, kBgra, 256, 1, 1, 1, 1, kSampled, VK_IMAGE_VIEW_TYPE_2D) ||
        !CreateImage(dummy_[0], kBgra, 1, 1, 1, 1, 1, kSampled, VK_IMAGE_VIEW_TYPE_2D) ||
        !CreateImage(dummy_[1], kBgra, 1, 1, 1, 1, 1, kSampled, VK_IMAGE_VIEW_TYPE_3D) ||
        !CreateImage(dummy_[2], kBgra, 1, 1, 1, 6, 1, kSampled, VK_IMAGE_VIEW_TYPE_CUBE, true))
        return false;
    VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sc.magFilter = sc.minFilter = VK_FILTER_LINEAR;
    sc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sc.maxLod = VK_LOD_CLAMP_NONE;
    linear_ = Sampler(sc);
    sc.magFilter = sc.minFilter = VK_FILTER_NEAREST;
    sc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    point_ = Sampler(sc);
    // the first frame's commands: the fixed images cleared to black, the ramp the identity
    Begin();
    VkClearColorValue black{};
    for (Image* im : {&lut_, &dummy_[0], &dummy_[1], &dummy_[2]}) {
        Transition(*im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, im->layers};
        vkCmdClearColorImage(Cb(), im->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &r);
        Transition(*im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    for (int i = 0; i < 768; i++) ramp_[i] = uint8_t(i & 255);
    UploadGammaRamp();
    Submit(true, false);
    // Submit(true) began the next recording; Init begins once more
    CheckGpu(vkEndCommandBuffer(Cb()), "end init commands");
    CheckGpu(vkResetCommandPool(dev_, CurrentFrame().pool, 0), "reset init commands");
    // Pre-warm all fullscreen blit/present/depth pipelines once at startup so first FMV, gamma fade,
    // post-filter, or shadow pass has zero glslang / vkCreateGraphicsPipelines stutter during gameplay!
    FullScreenPipeline(kBlitHlsl, "psmain", kBgra, VK_FORMAT_UNDEFINED, false);
    FullScreenPipeline(kBlitHlsl, "psmain", kBgra, VK_FORMAT_UNDEFINED, true);
    FullScreenPipeline(kFastBlitHlsl, "psmain", swap_fmt_, VK_FORMAT_UNDEFINED, false);
    FullScreenPipeline(kFastGammaBlitHlsl, "psmain", swap_fmt_, VK_FORMAT_UNDEFINED, false);
    FullScreenPipeline(kBlitHlsl, "psmain", swap_fmt_, VK_FORMAT_UNDEFINED, false);
    FullScreenPipeline(kPresentHlsl, "psmain", swap_fmt_, VK_FORMAT_UNDEFINED, false);
    FullScreenPipeline(kPresentHlsl, "psfsr", swap_fmt_, VK_FORMAT_UNDEFINED, false);
    FullScreenPipeline(kDepthHlsl, "psmain", VK_FORMAT_UNDEFINED, depth_fmt_, false);
    return true;
}

bool VulkanBackend::InitUi() { return false; }

// ---- memory and objects

bool VulkanBackend::CreateImage(Image& im, VkFormat fmt, uint32_t w, uint32_t h, uint32_t d, uint32_t layers,
                                uint32_t levels, VkImageUsageFlags usage, VkImageViewType vt, bool cube) {
    im = {};
    im.fmt = fmt;
    im.w = w;
    im.h = h;
    im.d = d;
    im.layers = layers;
    im.levels = levels;
    im.depth = fmt == depth_fmt_;
    im.stencil = im.depth && HasStencil(fmt);
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    ci.imageType = d > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, d};
    ci.mipLevels = levels;
    ci.arrayLayers = layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(dev_, &ci, nullptr, &im.image) != VK_SUCCESS) return false;
    VkMemoryRequirements r;
    vkGetImageMemoryRequirements(dev_, im.image, &r);
    if (!alloc_.Get(r, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, im.mem) ||
        vkBindImageMemory(dev_, im.image, im.mem.mem, im.mem.off) != VK_SUCCESS) {
        Destroy(im);
        return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im.image;
    vi.viewType = vt;
    vi.format = fmt;
    vi.subresourceRange = {VkImageAspectFlags(im.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0,
                           levels, 0, layers};
    auto make_view = [&](VkImageView& view) {
        VkResult r = vkCreateImageView(dev_, &vi, nullptr, &view);
        if (r == VK_SUCCESS) return true;
        if (r == VK_ERROR_DEVICE_LOST) StopRenderer(r, "create image view");
        LOGE("vulkan: image view %ux%u format=%d failed (%d)", w, h, int(fmt), int(r));
        Destroy(im);
        return false;
    };
    if ((usage & VK_IMAGE_USAGE_SAMPLED_BIT) && !make_view(im.view)) return false;
    if (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.subresourceRange = {VkImageAspectFlags(im.depth ? VK_IMAGE_ASPECT_DEPTH_BIT | (im.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)
                                                           : VK_IMAGE_ASPECT_COLOR_BIT),
                               0, 1, 0, 1};
        if (!make_view(im.attach)) return false;
    }
    return true;
}

bool VulkanBackend::CreateBuffer(Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
    b = {};
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage;
    if (vkCreateBuffer(dev_, &ci, nullptr, &b.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(dev_, b.buf, &r);
    VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags nice = host && (usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0;
    if (!alloc_.Get(r, want, nice, true, b.mem) || vkBindBufferMemory(dev_, b.buf, b.mem.mem, b.mem.off) != VK_SUCCESS) {
        Destroy(b);
        return false;
    }
    return true;
}

void VulkanBackend::Destroy(Image& im) {
    if (im.view) {
        vkDestroyImageView(dev_, im.view, nullptr);
        view_gen_++;
    }
    DropFramebuffers(im.attach);
    if (im.attach) vkDestroyImageView(dev_, im.attach, nullptr);
    if (im.image) vkDestroyImage(dev_, im.image, nullptr);
    alloc_.Free(im.mem);
    im = {};
}

void VulkanBackend::Destroy(Buffer& b) {
    if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
    alloc_.Free(b.mem);
    b = {};
}

// bytes in this frame's ring; a big upload gets a buffer of its own, released with the frame. A full ring flushes:
// callers upload before they begin rendering and bind
VulkanBackend::Alloc VulkanBackend::Upload(VkDeviceSize size, VkDeviceSize align) {
    if (size > kUploadSize / 4) {
        Buffer b;
        if (!CreateBuffer(b, size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          true))
            return {VK_NULL_HANDLE, 0, nullptr};
        Alloc a{b.buf, 0, b.mem.map};
        CurrentFrame().buffers.push_back(b);
        return a;
    }
    Frame* f = &CurrentFrame();
    VkDeviceSize o = (f->used + align - 1) / align * align;
    if (o + size > kUploadSize) {
        // Avoid mid-frame synchronous Submit(true) GPU stalls during building-load texture bursts:
        // spill non-UBO uploads (textures, VB, IB) into a temporary per-frame staging buffer.
        // UBOs (Constants, align==kUboAlign) must stay in f->upload.buf for descriptor set dynamic offsets.
        if (align != kUboAlign) {
            Buffer b;
            if (CreateBuffer(b, size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             true)) {
                Alloc a{b.buf, 0, b.mem.map};
                f->buffers.push_back(b);
                return a;
            }
        }
        Submit(true, false);
        f = &CurrentFrame();
        o = 0;
    }
    f->used = o + size;
    return {f->upload.buf, o, f->upload.mem.map + o};
}

VulkanBackend::Alloc VulkanBackend::Constants(const void* data, size_t bytes) {
    Alloc a = Upload(kUboRange, kUboAlign);
    if (bytes) std::memcpy(a.cpu, data, std::min<size_t>(bytes, kUboRange));
    return a;
}

// ---- command recording

void VulkanBackend::Begin() {
#ifdef SH_GAME_SH2
    sh2::trace::gpu.Begin(profile_.kind == br::gpu_profile::Kind::MaliLegacy && api_ < VK_API_VERSION_1_2);
#endif
    CurrentFrame().upload_begun = false;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CheckGpu(vkBeginCommandBuffer(Cb(), &bi), "begin frame");
    if (VkQueryPool q = CurrentFrame().times) {
        vkCmdResetQueryPool(Cb(), q, 0, 2);
        vkCmdWriteTimestamp(Cb(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, q, 0);
    }
    rendering_ = false;
    rend_color_ = rend_depth_ = nullptr;
    bound_pipe_ = VK_NULL_HANDLE;
    bound_set_ = VK_NULL_HANDLE;
    bound_blend_valid_ = false;
    bound_stencil_valid_ = false;
    bound_dyn_valid_ = false;
    bound_vp_valid_ = false;
    bound_sc_valid_ = false;
    bound_vb_count_ = 0;
    bound_ib_ = VK_NULL_HANDLE;
    vsc_cache_valid_ = false;
    dc_cache_valid_ = false;
    dummy_vsc_valid_ = false;
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    CurrentFrame().cs_dispatched = false;
    bound_cs_pipe_ = VK_NULL_HANDLE;
    vattr_cache_valid_ = false;
#endif
    if (++vb_cache_gen_ == 0) {
        vb_cache_.fill({});
        vb_cache_gen_ = 1;
    }
}

uint64_t VulkanBackend::Completed() {
    if (!timeline_ok_) {
        std::lock_guard lock(fence_lock_);
        PollFences();
        return fenced_;
    }
    uint64_t v = 0;
    CheckGpu(counter_value_(dev_, timeline_, &v), "query timeline");
    return v;
}

// the signalled fences, oldest first, back to the spares; called with fence_lock_ held
void VulkanBackend::PollFences() {
    size_t done = 0;
    while (done < pending_.size()) {
        VkResult status = vkGetFenceStatus(dev_, pending_[done].fence);
        if (status == VK_NOT_READY) break;
        CheckGpu(status, "query fence");
        CheckGpu(vkResetFences(dev_, 1, &pending_[done].fence), "reset fence");
        fenced_ = pending_[done].value;
#ifdef SH_GAME_SH2
        sh2::trace::gpu.Completed(fenced_);
#endif
        spare_fences_.push_back(pending_[done].fence);
        done++;
    }
    pending_.erase(pending_.begin(), pending_.begin() + done);
}

// A fence only becomes pending once vkQueueSubmit succeeds. Caller holds fence_lock_.
VkFence VulkanBackend::TakeFence() {
    VkFence f = VK_NULL_HANDLE;
    if (!spare_fences_.empty()) {
        f = spare_fences_.back();
        spare_fences_.pop_back();
    } else {
        VkFenceCreateInfo ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        CheckGpu(vkCreateFence(dev_, &ci, nullptr, &f), "create submit fence");
    }
    return f;
}

void VulkanBackend::WaitValue(uint64_t v) {
    if (!v || Completed() >= v) return;
    if (!timeline_ok_) {
        // the lock is held through the wait so no fence is reset under it; the GPU needs no thread to get there
        std::lock_guard lock(fence_lock_);
        if (fenced_ >= v) return;  // another thread completed it since Completed()
        const auto it = std::find_if(pending_.begin(), pending_.end(), [v](const Pending& p) { return p.value == v; });
        if (it == pending_.end()) StopRenderer(VK_ERROR_UNKNOWN, "missing submitted fence");
#ifdef SH_GAME_SH2
        sh2::trace::gpu.Waiting(v);
#endif
        WaitForGpu("wait for fence", [&](uint64_t timeout) {
            return vkWaitForFences(dev_, 1, &it->fence, VK_TRUE, timeout);
        });
#ifdef SH_GAME_SH2
        sh2::trace::gpu.Waiting(0);
#endif
        PollFences();
        return;
    }
    VkSemaphoreWaitInfoKHR wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO_KHR};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_;
    wi.pValues = &v;
    WaitForGpu("wait for timeline", [&](uint64_t timeout) { return wait_semaphores_(dev_, &wi, timeout); });
}

// the frame's garbage freed and its pools reset, once the GPU is past it
void VulkanBackend::ResetFrame(Frame& f) {
    auto wt0 = std::chrono::steady_clock::now();
    WaitValue(f.value);
    gpu::g_perf_gpu_wait_ns.fetch_add(
        uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wt0).count()),
        std::memory_order_relaxed);
    if (f.timed) {
        f.timed = false;
        uint64_t t[2];
        if (vkGetQueryPoolResults(dev_, f.times, 0, 2, sizeof(t), t, sizeof(t[0]), VK_QUERY_RESULT_64_BIT) ==
            VK_SUCCESS) {
            uint64_t mask = time_bits_ >= 64 ? ~0ull : (1ull << time_bits_) - 1;
            gpu_ns_ += double((t[1] - t[0]) & mask) * props_.limits.timestampPeriod;
        }
    }
    for (Image& im : f.images) Destroy(im);
    for (Buffer& b : f.buffers) Destroy(b);
    f.images.clear();
    f.buffers.clear();
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    f.cs_out_used = 0;
    f.cs_dispatched = false;
    if (f.probe_pending) {
        f.probe_pending = false;
        const bool probing_gfx = (vk11_vs_mode_ == Vk11VsMode::Probing);
        const bool probing_cs = (vk11_vs_mode_ == Vk11VsMode::ComputeGpu && cs_probing_);
        if ((probing_gfx || probing_cs) && f.probe_buf.mem.map) {
            const uint8_t* px = f.probe_buf.mem.map;
            uint32_t min_y = 255, max_y = 0, max_c = 0;
            for (uint32_t i = 0; i < 256; ++i) {
                const uint8_t b = px[i * 4 + 0], g = px[i * 4 + 1], r = px[i * 4 + 2];
                const uint32_t lo = std::min({uint32_t(r), uint32_t(g), uint32_t(b)});
                const uint32_t hi = std::max({uint32_t(r), uint32_t(g), uint32_t(b)});
                const uint32_t y = (77u * r + 150u * g + 29u * b) >> 8;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
                if (hi - lo > max_c) max_c = hi - lo;
            }
            const uint32_t span = (max_y >= min_y) ? (max_y - min_y) : 0u;
            // Require real color chroma (not monochrome white-on-black loading/subtitle text!) to verify 3D GPU output.
            if (span > 8u && max_c > 8u) {
                if (probing_cs) {
                    cs_probing_ = false;
                    vk11_flat_streak_ = 0;
                    LOGR("vulkan: vk11 compute-vs -> pure-GPU compute verified (world_vs=%u, luma=%u..%u, chroma=%u)",
                         f.probe_world_vs, min_y, max_y, max_c);
                } else {
                    vk11_vs_mode_ = Vk11VsMode::GpuVerified;
                    LOGR("vulkan: vk11 auto-select -> GPU-native verified (world_vs=%u, luma=%u..%u, chroma=%u)",
                         f.probe_world_vs, min_y, max_y, max_c);
                }
            } else if (span <= 2u && max_c <= 2u && ++vk11_flat_streak_ >= 12u) {
                vk11_flat_streak_ = 0;
                if (probing_gfx && cs_ready_) {
                    vk11_vs_mode_ = Vk11VsMode::ComputeGpu;
                    cs_probing_ = true;
                    LOGR("vulkan: vk11 auto-select -> pure-GPU compute vertex path (flat gfx world, world_vs=%u, luma=%u..%u)",
                         f.probe_world_vs, min_y, max_y);
                } else {
                    vk11_vs_mode_ = Vk11VsMode::NeonFallback;
                    cs_probing_ = false;
                    LOGR("vulkan: vk11 auto-select -> ARM64 NEON vertex path (flat GPU world, world_vs=%u, luma=%u..%u)",
                         f.probe_world_vs, min_y, max_y);
                }
            }
        }
    }
#endif
    // Persistent descriptor set cache per frame slot: f.upload.buf never changes for slot f, so sets stay valid
    // across frames until a sampled VkImageView is actually destroyed (view_gen_ bumps). Eliminates ~150
    // vkAllocateDescriptorSets + vkUpdateDescriptorSets calls per frame on Mali!
    if (f.view_gen != view_gen_ || f.sets.size() >= 4096) {
        for (VkDescriptorPool p : f.pools) vkResetDescriptorPool(dev_, p, 0);
        f.pool_at = 0;
#if defined(SH_GAME_SH3_PC)
        f.spare_count = 0;
#endif
        f.sets.clear();
        f.set_fast.fill({});
        f.view_gen = view_gen_;
    }
    f.used = 0;
}

// present: the frame's last commands, waiting on the acquired image and signalling its present semaphore
void VulkanBackend::Submit(bool wait, bool present) {
    EndRender();
    Frame& f = CurrentFrame();
    if (f.times) {
        vkCmdWriteTimestamp(f.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.times, 1);
        f.timed = true;
    }
    CheckGpu(vkEndCommandBuffer(f.cb), "end frame");
    VkCommandBuffer cbs[2];
    uint32_t cb_count = 0;
    if (f.upload_begun) {
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
        if (f.cs_dispatched) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
            vkCmdPipelineBarrier(f.upload_cb,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            f.cs_dispatched = false;
        }
#endif
        CheckGpu(vkEndCommandBuffer(f.upload_cb), "end uploads");
        f.upload_begun = false;
        cbs[cb_count++] = f.upload_cb;
    }
    cbs[cb_count++] = f.cb;
    const uint64_t signal = value_ + 1;
    // without the timeline only the present semaphore is signalled, and a fence tells when the GPU is past
    VkSemaphore signals[2] = {timeline_, VK_NULL_HANDLE};
    uint64_t values[2] = {signal, 0};
    uint32_t first = timeline_ok_ ? 0 : 1;
    VkTimelineSemaphoreSubmitInfoKHR ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR};
    ti.signalSemaphoreValueCount = present ? 2 : 1;
    ti.pSignalSemaphoreValues = values;
    uint64_t wait_value = 0;
    ti.waitSemaphoreValueCount = present ? 1 : 0;
    ti.pWaitSemaphoreValues = &wait_value;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, timeline_ok_ ? &ti : nullptr};
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (present) {
        signals[1] = swap_done_[present_index_];
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &f.acquire;
        si.pWaitDstStageMask = &stage;
    }
    si.commandBufferCount = cb_count;
    si.pCommandBuffers = cbs;
    si.signalSemaphoreCount = (present ? 2 : 1) - first;
    si.pSignalSemaphores = signals + first;
    VkResult r;
    if (timeline_ok_) {
        r = vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE);
    } else {
        std::lock_guard lock(fence_lock_);
        VkFence fence = TakeFence();
        r = vkQueueSubmit(queue_, 1, &si, fence);
        if (r == VK_SUCCESS) pending_.push_back({signal, fence});
    }
    if (r != VK_SUCCESS) {
        LOGE("vulkan: submit %llu%s failed (%d)", (unsigned long long)signal, present ? " (present)" : "", int(r));
        StopRenderer(r, "queue submit");
    }
    value_ = signal;
    f.value = signal;
#ifdef SH_GAME_SH2
    sh2::trace::gpu.Submitted(signal, presents_ + 1, f.used, present ? int32_t(present_index_) : -1,
                              wait, cb_count == 2);
#endif
    if (wait) {
        ResetFrame(f);
        CheckGpu(vkResetCommandPool(dev_, f.pool, 0), "reset flush commands");
        Begin();
    }
}

void VulkanBackend::Transition(Image& im, VkImageLayout to, bool discard) {
    const bool repeat_write = (im.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && to == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (im.layout == to && !discard && !repeat_write) return;
    EndRender();
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    VkPipelineStageFlags src, dst;
    LayoutMasks(im.layout, src, b.srcAccessMask);
    LayoutMasks(to, dst, b.dstAccessMask);
    if (im.layout == VK_IMAGE_LAYOUT_UNDEFINED) src = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    // Khronos Vulkan-Samples layout_transitions: when old contents will be completely overwritten
    // (e.g. full-screen LOAD_OP_CLEAR), passing oldLayout = UNDEFINED lets Mali/Adreno skip
    // preserving/decompressing stale AFBC/UBWC tile metadata while keeping execution ordering!
    b.oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : im.layout;
    if (discard) b.srcAccessMask = 0;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im.image;
    VkImageAspectFlags aspect = im.depth ? VK_IMAGE_ASPECT_DEPTH_BIT | (im.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)
                                         : VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange = {aspect, 0, im.levels, 0, im.layers};
    vkCmdPipelineBarrier(Cb(), src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
    im.layout = to;
}

// SH2 rotates color buffers but reuses depth, including across submissions.
// A layout transition only synchronizes the image named in that barrier.
void VulkanBackend::PrepareAttachments(Image* color, Image* depth, bool discard_color, bool discard_depth) {
    VkPipelineStageFlags stages = 0;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    auto prepare = [&](Image* im, VkImageLayout layout, bool discard) {
        if (!im) return;
        if (im->layout != layout) {
            Transition(*im, layout, discard);
            return;
        }
        VkPipelineStageFlags stage;
        VkAccessFlags access;
        LayoutMasks(layout, stage, access);
        stages |= stage;
        mb.srcAccessMask |= access & (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        mb.dstAccessMask |= access;
    };
    prepare(color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, discard_color);
    prepare(depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, discard_depth);
    if (stages) vkCmdPipelineBarrier(Cb(), stages, stages, VK_DEPENDENCY_BY_REGION_BIT, 1, &mb, 0, nullptr, 0, nullptr);
}

// Continue the current pass unless changing attachments.
// Never speculatively mark depth STORE_OP_NONE mid-frame: on mobile TBDR GPUs (Mali/Adreno),
// starting a pass on a ZWrite=0 draw and immediately splitting on the next ZWrite=1 draw forces
// dozens of full-screen tile flush+reload cycles (e.g. Chaos Legion rp 49 -> rp ~6).
void VulkanBackend::BeginRender(Image* color, Image* depth, bool depth_writes) {
    (void)depth_writes;
    if (rendering_ && color == rend_color_ && depth == rend_depth_ && (!depth || !rend_depth_ro_)) return;
    EndRender();
    PrepareAttachments(color, depth, false, false);
    const bool depth_ro = false;
    rendering_ = true;
    gpu::g_perf_passes.fetch_add(1, std::memory_order_relaxed);
#ifdef SH_GAME_SH2
    if (sh2::trace::gpu.recording) ++sh2::trace::gpu.current.passes;
#endif
    rend_color_ = color;
    rend_depth_ = depth;
    rend_depth_ro_ = false;
    rend_depth_ro_ = depth_ro;
    if (!dynamic_) {
        Image* any = color ? color : depth;
        VkFormat cf = color ? color->fmt : VK_FORMAT_UNDEFINED, df = depth ? depth->fmt : VK_FORMAT_UNDEFINED;
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        bi.renderPass = Pass(cf, df, depth_ro ? 16u : 0u);
        bi.framebuffer = Framebuffer(cf, df, color ? color->attach : VK_NULL_HANDLE, depth ? depth->attach : VK_NULL_HANDLE,
                                     any->w, any->h);
        bi.renderArea = {{0, 0}, {any->w, any->h}};
        vkCmdBeginRenderPass(Cb(), &bi, VK_SUBPASS_CONTENTS_INLINE);
        return;
    }
    VkRenderingAttachmentInfoKHR ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    VkRenderingAttachmentInfoKHR da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    VkRenderingInfoKHR ri{VK_STRUCTURE_TYPE_RENDERING_INFO_KHR};
    Image* any = color ? color : depth;
    ri.renderArea = {{0, 0}, {any->w, any->h}};
    ri.layerCount = 1;
    if (color) {
        ca.imageView = color->attach;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
    }
    if (depth) {
        da.imageView = depth->attach;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = depth_ro ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
        ri.pDepthAttachment = &da;
        if (depth->stencil) ri.pStencilAttachment = &da;
    }
    begin_rendering_(Cb(), &ri);
}

void VulkanBackend::BeginRenderClear(Image* color, Image* depth, bool clear_c, bool clear_z, bool clear_s,
                                     const float rgba[4], float z, uint32_t stencil) {
    EndRender();
    PrepareAttachments(color, depth, clear_c, depth && clear_z && (!depth->stencil || clear_s));
    rendering_ = true;
    gpu::g_perf_passes.fetch_add(1, std::memory_order_relaxed);
#ifdef SH_GAME_SH2
    if (sh2::trace::gpu.recording) ++sh2::trace::gpu.current.passes;
#endif
    rend_color_ = color;
    rend_depth_ = depth;
    rend_depth_ro_ = false;
    Image* any = color ? color : depth;
    if (!dynamic_) {
        VkFormat cf = color ? color->fmt : VK_FORMAT_UNDEFINED, df = depth ? depth->fmt : VK_FORMAT_UNDEFINED;
        uint32_t mask = (clear_c ? 1u : 0u) | (clear_z ? 2u : 0u) | (clear_s ? 4u : 0u);
        VkClearValue cv[2] = {};
        uint32_t nc = 0;
        if (color) {
            std::memcpy(cv[nc].color.float32, rgba, sizeof(float) * 4);
            nc++;
        }
        if (depth) {
            cv[nc].depthStencil = {z, stencil};
            nc++;
        }
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        bi.renderPass = Pass(cf, df, mask);
        bi.framebuffer = Framebuffer(cf, df, color ? color->attach : VK_NULL_HANDLE,
                                     depth ? depth->attach : VK_NULL_HANDLE, any->w, any->h);
        bi.renderArea = {{0, 0}, {any->w, any->h}};
        bi.clearValueCount = nc;
        bi.pClearValues = cv;
        vkCmdBeginRenderPass(Cb(), &bi, VK_SUBPASS_CONTENTS_INLINE);
        return;
    }
    VkRenderingAttachmentInfoKHR ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    VkRenderingAttachmentInfoKHR da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    VkRenderingAttachmentInfoKHR sa{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    VkRenderingInfoKHR ri{VK_STRUCTURE_TYPE_RENDERING_INFO_KHR};
    ri.renderArea = {{0, 0}, {any->w, any->h}};
    ri.layerCount = 1;
    if (color) {
        ca.imageView = color->attach;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = clear_c ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        std::memcpy(ca.clearValue.color.float32, rgba, sizeof(float) * 4);
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
    }
    if (depth) {
        da.imageView = depth->attach;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        da.loadOp = clear_z ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil = {z, stencil};
        ri.pDepthAttachment = &da;
        if (depth->stencil) {
            sa = da;
            sa.loadOp = clear_s ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            ri.pStencilAttachment = &sa;
        }
    }
    begin_rendering_(Cb(), &ri);
}

void VulkanBackend::EndRender() {
    if (!rendering_) return;
    if (dynamic_)
        end_rendering_(Cb());
    else
        vkCmdEndRenderPass(Cb());
    rendering_ = false;
    rend_color_ = rend_depth_ = nullptr;
    rend_depth_ro_ = false;
    bound_pipe_ = VK_NULL_HANDLE;
    bound_set_ = VK_NULL_HANDLE;
    bound_blend_valid_ = false;
    bound_stencil_valid_ = false;
    bound_dyn_valid_ = false;
    bound_vp_valid_ = false;
    bound_sc_valid_ = false;
    bound_vb_count_ = 0;
    bound_ib_ = VK_NULL_HANDLE;
}

// the layouts stay the attachment ones throughout, as with dynamic rendering: barriers outside do the transitions.
// pipelines only need a compatible pass, which load ops are not part of
VkRenderPass VulkanBackend::Pass(VkFormat color, VkFormat depth, uint32_t clear_mask) {
    const uint64_t k[3] = {uint64_t(color), uint64_t(depth), uint64_t(clear_mask)};
    uint64_t key = Hash(k, sizeof(k));
    if (auto it = passes_.find(key); it != passes_.end()) return it->second;
    const bool clear_c = (clear_mask & 1u) != 0;
    const bool clear_z = (clear_mask & 2u) != 0;
    const bool clear_s = (clear_mask & 4u) != 0;
    const bool discard_c = (clear_mask & 8u) != 0;
    const bool store_none_z = (clear_mask & 16u) != 0;
    VkAttachmentDescription at[2] = {};
    VkAttachmentReference cr{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dr{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    uint32_t n = 0;
    if (color != VK_FORMAT_UNDEFINED) {
        VkAttachmentLoadOp color_load = discard_c ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                                        : clear_c ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                                  : VK_ATTACHMENT_LOAD_OP_LOAD;
        at[n] = {0, color, VK_SAMPLE_COUNT_1_BIT, color_load,
                 VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        cr.attachment = n++;
        sp.colorAttachmentCount = 1;
        sp.pColorAttachments = &cr;
    }
    if (depth != VK_FORMAT_UNDEFINED) {
        VkAttachmentStoreOp ds_store = store_none_z ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
        at[n] = {0, depth, VK_SAMPLE_COUNT_1_BIT, clear_z ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                 ds_store, clear_s ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
                 ds_store,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        dr.attachment = n++;
        sp.pDepthStencilAttachment = &dr;
    }
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    ci.attachmentCount = n;
    ci.pAttachments = at;
    ci.subpassCount = 1;
    ci.pSubpasses = &sp;
    VkRenderPass rp = VK_NULL_HANDLE;
    CheckGpu(vkCreateRenderPass(dev_, &ci, nullptr, &rp), "create render pass");
    passes_[key] = rp;
    return rp;
}

VkFramebuffer VulkanBackend::Framebuffer(VkFormat color_fmt, VkFormat depth_fmt, VkImageView color, VkImageView depth,
                                         uint32_t w, uint32_t h) {
    const uint64_t k[4] = {uint64_t(color), uint64_t(depth), w, h};
    uint64_t key = Hash(k, sizeof(k));
    if (auto it = framebuffers_.find(key); it != framebuffers_.end()) return it->second.fb;
    VkImageView views[2];
    uint32_t n = 0;
    if (color) views[n++] = color;
    if (depth) views[n++] = depth;
    VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    ci.renderPass = Pass(color_fmt, depth_fmt);
    ci.attachmentCount = n;
    ci.pAttachments = views;
    ci.width = w;
    ci.height = h;
    ci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    CheckGpu(vkCreateFramebuffer(dev_, &ci, nullptr, &fb), "create framebuffer");
    framebuffers_[key] = {color, depth, fb};
    return fb;
}

// a view's framebuffers go with it, once the GPU is past them
void VulkanBackend::DropFramebuffers(VkImageView v) {
    if (!v || framebuffers_.empty()) return;
    for (auto it = framebuffers_.begin(); it != framebuffers_.end();) {
        if (it->second.color == v || it->second.depth == v) {
            vkDestroyFramebuffer(dev_, it->second.fb, nullptr);
            it = framebuffers_.erase(it);
        } else {
            ++it;
        }
    }
}

// in the D3D convention, y down from the top: a negative height turns Vulkan's clip space the same way up
void VulkanBackend::SetViewport(float x, float y, float w, float h) {
    if (bound_vp_valid_ && bound_vp_[0] == x && bound_vp_[1] == y && bound_vp_[2] == w && bound_vp_[3] == h) return;
    bound_vp_[0] = x; bound_vp_[1] = y; bound_vp_[2] = w; bound_vp_[3] = h;
    bound_vp_valid_ = true;
    VkViewport vp{x, y + h, w, -h, 0, 1};
    vkCmdSetViewport(Cb(), 0, 1, &vp);
}

void VulkanBackend::SetScissor(int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    if (bound_sc_valid_ && bound_sc_[0] == x0 && bound_sc_[1] == y0 && bound_sc_[2] == x1 && bound_sc_[3] == y1) return;
    bound_sc_[0] = x0; bound_sc_[1] = y0; bound_sc_[2] = x1; bound_sc_[3] = y1;
    bound_sc_valid_ = true;
    VkRect2D r{{std::max(x0, 0), std::max(y0, 0)}, {uint32_t(std::max(x1 - std::max(x0, 0), 0)), uint32_t(std::max(y1 - std::max(y0, 0), 0))}};
    vkCmdSetScissor(Cb(), 0, 1, &r);
}

VkDescriptorSet VulkanBackend::AllocateSet(Frame& f) {
#if defined(SH_GAME_SH3_PC)
    if (f.spare_count) return f.spare_sets[--f.spare_count];
#endif
    for (;;) {
        bool fresh = f.pool_at == f.pools.size();
        if (fresh) {
            VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kSetsPerPool * 2},
                                             {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kSetsPerPool * 4},
                                             {VK_DESCRIPTOR_TYPE_SAMPLER, kSetsPerPool * 4}};
            VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pi.maxSets = kSetsPerPool;
            pi.poolSizeCount = 3;
            pi.pPoolSizes = sizes;
            VkDescriptorPool p = VK_NULL_HANDLE;
            if (vkCreateDescriptorPool(dev_, &pi, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
            f.pools.push_back(p);
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = f.pools[f.pool_at];
#if defined(SH_GAME_SH3_PC)
        // Amortize driver calls on scene changes. A nearly full pool or a
        // driver rejecting a batch can still serve single-set requests.
        std::array<VkDescriptorSetLayout, 16> layouts;
        layouts.fill(set_layout_);
        ai.descriptorSetCount = uint32_t(layouts.size());
        ai.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(dev_, &ai, f.spare_sets.data()) == VK_SUCCESS) {
            f.spare_count = ai.descriptorSetCount - 1;
            return f.spare_sets[f.spare_count];
        }
#endif
        VkDescriptorSet set = VK_NULL_HANDLE;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout_;
        VkResult result = vkAllocateDescriptorSets(dev_, &ai, &set);
        if (result == VK_SUCCESS) return set;
        if (fresh || (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL)) {
            LOG_FIRST(4, "vulkan: descriptor allocation failed (%d)", int(result));
            return VK_NULL_HANDLE;
        }
        f.pool_at++;
    }
}

// the draw's descriptor set: the ring at b0 and b1 (offsets bound with it), the views and samplers; one per
// combination a frame
VkDescriptorSet VulkanBackend::Set(const VkImageView views[4], const VkSampler samplers[4]) {
    Frame& f = CurrentFrame();
    uint64_t key = FastKeyHash(views, sizeof(VkImageView) * 4, FastKeyHash(samplers, sizeof(VkSampler) * 4));
    auto& fast = f.set_fast[key & 127u];
    if (fast.set != VK_NULL_HANDLE && fast.key == key) return fast.set;
    if (auto it = f.sets.find(key); it != f.sets.end()) {
        fast = {key, it->second};
        return it->second;
    }
    VkDescriptorSet set = AllocateSet(f);
    if (!set) return VK_NULL_HANDLE;
    VkDescriptorBufferInfo bi{f.upload.buf, 0, kUboRange};
    VkDescriptorImageInfo ii[4], si[4];
    VkWriteDescriptorSet w[br::shader::kBindings];
    for (uint32_t i = 0; i < br::shader::kBindings; i++) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        if (i < 2) {
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
            w[i].pBufferInfo = &bi;
        } else if (i < br::shader::kBindingSamplers) {
            uint32_t s = i - br::shader::kBindingTextures;
            ii[s] = {VK_NULL_HANDLE, views[s] ? views[s] : dummy_[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            w[i].pImageInfo = &ii[s];
        } else {
            uint32_t s = i - br::shader::kBindingSamplers;
            si[s] = {samplers[s] ? samplers[s] : point_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            w[i].pImageInfo = &si[s];
        }
    }
    vkUpdateDescriptorSets(dev_, br::shader::kBindings, w, 0, nullptr);
    f.sets[key] = set;
    fast = {key, set};
    return set;
}

void VulkanBackend::BindSet(VkDescriptorSet set, VkDeviceSize vc, VkDeviceSize dc) {
    if (set == bound_set_ && vc == bound_vc_ && dc == bound_dc_) return;
    uint32_t offs[2] = {uint32_t(vc), uint32_t(dc)};
    vkCmdBindDescriptorSets(Cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &set, 2, offs);
    bound_set_ = set;
    bound_vc_ = vc;
    bound_dc_ = dc;
}

// ---- shaders and pipelines

VkShaderModule VulkanBackend::Module(const std::string& src, const char* entry, br::shader::Stage stage, uint64_t& hash) {
    uint64_t stage_salt = (stage == br::shader::Stage::Vertex)  ? 1ull
                        : (stage == br::shader::Stage::Pixel)   ? 2ull
                                                                : 3ull;
    uint64_t seed = Hash(entry, std::strlen(entry), stage_salt);
    hash = Hash(src.data(), src.size(), seed);
    if (auto it = modules_.find(hash); it != modules_.end()) return it->second;
    std::vector<uint32_t> spirv;
    VkShaderModule m = VK_NULL_HANDLE;
    if (br::shader::Compile(src, entry, stage, hash, spirv)) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = spirv.size() * 4;
        ci.pCode = spirv.data();
        if (vkCreateShaderModule(dev_, &ci, nullptr, &m) != VK_SUCCESS) m = VK_NULL_HANDLE;
    }
    modules_[hash] = m;
    return m;
}

// a full screen pass: the triangle from SV_VertexID, solid, no culling; depth set: writes depth only
VkPipeline VulkanBackend::FullScreenPipeline(const char* hlsl, const char* ps_entry, VkFormat color, VkFormat depth,
                                             bool over) {
    uint64_t key = Hash(hlsl, std::strlen(hlsl), uint64_t(color) << 32 | uint64_t(depth) << 1 | (over ? 1 : 0));
    key = Hash(ps_entry, std::strlen(ps_entry), key);
    if (auto it = pipelines_.find(key); it != pipelines_.end()) return it->second;
    uint64_t hv, hp;
    VkShaderModule vs = Module(hlsl, "vs", br::shader::Stage::Vertex, hv);
    VkShaderModule ps = Module(hlsl, ps_entry, br::shader::Stage::Pixel, hp);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vs && ps) {
        VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        st[0].module = vs;
        st[0].pName = "main";
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = ps;
        st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = ds.depthWriteEnable = depth != VK_FORMAT_UNDEFINED;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xF;
        if (over) {
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        }
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = color != VK_FORMAT_UNDEFINED ? 1 : 0;
        cb.pAttachments = &ba;
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dy.dynamicStateCount = 2;
        dy.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfoKHR rinfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
        rinfo.colorAttachmentCount = cb.attachmentCount;
        rinfo.pColorAttachmentFormats = &color;
        rinfo.depthAttachmentFormat = depth;
        rinfo.stencilAttachmentFormat = HasStencil(depth) ? depth : VK_FORMAT_UNDEFINED;
        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, dynamic_ ? &rinfo : nullptr};
        if (!dynamic_) pi.renderPass = Pass(color, depth);
        pi.stageCount = 2;
        pi.pStages = st;
        pi.pVertexInputState = &vi;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vp;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &cb;
        pi.pDynamicState = &dy;
        pi.layout = layout_;
        VkResult r = vkCreateGraphicsPipelines(dev_, cache_, 1, &pi, nullptr, &pipe);
        if (r == VK_ERROR_DEVICE_LOST) StopRenderer(r, "create fullscreen pipeline");
        if (r != VK_SUCCESS) {
            LOGE("vulkan: fullscreen pipeline %s color=%d depth=%d failed (%d)", ps_entry, int(color), int(depth), int(r));
            pipe = VK_NULL_HANDLE;
        }
    }
    pipelines_[key] = pipe;
    return pipe;
}

static VkPrimitiveTopology PrimitiveTopology(uint32_t key) {
    const auto topo = Topology(key & 0xF);
    const bool strip = (key & 0x10) != 0;
    if (topo == Topology::Points) return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    if (topo == Topology::Lines) return strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    return strip ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

VkPipeline VulkanBackend::CompilePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps,
                                          VkRenderPass rp, VkPipelineCache cache) {
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                             {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = vs;
    st[0].pName = "main";
    st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st[1].module = ps;
    st[1].pName = "main";
    // the attributes at their register's location, as vk_shader.cpp numbers the inputs
    VkVertexInputBindingDescription vb[16];
    VkVertexInputAttributeDescription va[16];
    uint32_t na = 0;
    for (uint32_t i = 0; i < k.buffers; i++) vb[i] = {i, k.strides[i], VK_VERTEX_INPUT_RATE_VERTEX};
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        va[na++] = {r, (e >> 8) & 0xFF, VertexFormat(e & 0xFF), e >> 16};
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = k.buffers;
    vi.pVertexBindingDescriptions = vb;
    vi.vertexAttributeDescriptionCount = na;
    vi.pVertexAttributeDescriptions = va;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = PrimitiveTopology(k.topo);
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    constexpr uint32_t kFillWireframe = 0x1B01;
    rs.polygonMode = k.fill == kFillWireframe && feats_.fillModeNonSolid ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.cullMode = k.cull ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    rs.frontFace = k.ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = k.zbias != 0 || k.zslope != 0;
    rs.depthBiasConstantFactor = float(k.zbias);
    rs.depthBiasSlopeFactor = k.zslope;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = k.zen;
    ds.depthWriteEnable = k.zwrite;
    ds.depthCompareOp = Cmp(k.zfunc);
    ds.stencilTestEnable = k.sten;
    VkStencilOpState so{StencilOp(k.sfail), StencilOp(k.spass), StencilOp(k.szfail), Cmp(k.sfunc), k.smask, k.swmask, 0};
    ds.front = ds.back = so;
    VkPipelineColorBlendAttachmentState ba{};
    ba.blendEnable = k.blend;
    ba.srcColorBlendFactor = Blend(k.src, false);
    ba.dstColorBlendFactor = Blend(k.dst, false);
    ba.colorBlendOp = BlendOp(k.op);
    ba.srcAlphaBlendFactor = Blend(k.src, true);
    ba.dstAlphaBlendFactor = Blend(k.dst, true);
    ba.alphaBlendOp = BlendOp(k.op);
    ba.colorWriteMask = k.wmask;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = k.has_rt ? 1 : 0;
    cb.pAttachments = &ba;
    VkDynamicState dyn[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_CULL_MODE,
        VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
        VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
    };
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = dyn_state13_ ? uint32_t(std::size(dyn)) : 4u;
    dy.pDynamicStates = dyn;
    VkFormat color = VkFormat(k.rtfmt);
    VkPipelineRenderingCreateInfoKHR rinfo{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
    rinfo.colorAttachmentCount = cb.attachmentCount;
    rinfo.pColorAttachmentFormats = &color;
    rinfo.depthAttachmentFormat = k.has_ds ? depth_fmt_ : VK_FORMAT_UNDEFINED;
    rinfo.stencilAttachmentFormat = k.has_ds && HasStencil(depth_fmt_) ? depth_fmt_ : VK_FORMAT_UNDEFINED;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, dynamic_ ? &rinfo : nullptr};
    if (!dynamic_) pi.renderPass = rp;
    pi.stageCount = 2;
    pi.pStages = st;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cb;
    pi.pDynamicState = &dy;
    pi.layout = layout_;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(dev_, cache, 1, &pi, nullptr, &pipe) != VK_SUCCESS) {
        LOGE("vulkan: pipeline creation failed");
        pipe = VK_NULL_HANDLE;
    }
    return pipe;
}

// History contains no driver handles. Bump the schema when changing key semantics.
std::filesystem::path VulkanBackend::HistoryPath() const {
    return br::storage::Paths().shader_cache / ("guest_v1_" + std::to_string(br::shader::kCacheRevision) +
        "_" + std::to_string(sizeof(PsoKey)) + "_" + std::to_string(depth_fmt_) +
        (dynamic_ ? "_dyn" : "_rp") + (dyn_state13_ ? "_13.bin" : "_11.bin"));
}

VkShaderModule VulkanBackend::CachedModule(uint64_t hash) {
    if (auto it = modules_.find(hash); it != modules_.end()) return it->second;
    std::vector<uint32_t> code;
    if (!br::shader::ReadCached(hash, code)) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size() * sizeof(uint32_t);
    ci.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev_, &ci, nullptr, &module) != VK_SUCCESS) return VK_NULL_HANDLE;
    modules_.emplace(hash, module);
    return module;
}

void VulkanBackend::WarmGuestPipelines() {
    if (br::storage::Paths().shader_cache.empty()) return;
    std::ifstream file(HistoryPath(), std::ios::binary | std::ios::ate);
    if (!file) return;
    const std::streamoff bytes = file.tellg();
    if (bytes <= 8 || bytes > std::streamoff(8 + kHistoryLimit * sizeof(PsoKey)) ||
        (bytes - 8) % sizeof(PsoKey)) return;
    std::vector<PsoKey> keys((bytes - 8) / sizeof(PsoKey));
    uint64_t checksum = 0;
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(&checksum), sizeof(checksum)) ||
        !file.read(reinterpret_cast<char*>(keys.data()), bytes - 8) ||
        checksum != FastKeyHash(keys.data(), bytes - 8)) return;
    const auto start = std::chrono::steady_clock::now();
    for (auto& k : keys) {
        if (k.buffers > 16 || (k.regs >> 16) || k.has_ds > 1 || k.has_rt > 1) continue;
        if (dyn_state13_) k.topo &= 0xFu;  // normalize older strip recipes too
        const auto h = FastKeyHash(&k, sizeof(k));
        if (pipelines_.count(h)) continue;
        auto vs = CachedModule(k.vs);
        auto ps = CachedModule(k.ps);
        if (!vs || !ps) continue;
        VkRenderPass rp = dynamic_ ? VK_NULL_HANDLE
            : Pass(k.has_rt ? VkFormat(k.rtfmt) : VK_FORMAT_UNDEFINED, k.has_ds ? depth_fmt_ : VK_FORMAT_UNDEFINED);
        if (!dynamic_ && !rp) continue;
        // A failed precompile must not become a permanent null entry on draw.
        if (auto pipe = CompilePipeline(k, vs, ps, rp, cache_)) {
            pipelines_.emplace(h, pipe);
            history_.push_back(k);
        }
    }
    saved_.recipes = history_.size();
    saved_.pipelines = pipelines_.size();
    LOGR("vulkan: startup warmup %zu/%zu guest pipelines in %.1f ms", history_.size(), keys.size(),
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
}

VkPipeline VulkanBackend::EnsurePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps) {
    uint64_t h = FastKeyHash(&k, sizeof(k));
    auto& fast = pso_fast_[h & 63u];
    ++draw_hits_;
    if (fast.p != VK_NULL_HANDLE && fast.h == h) return fast.p;
    if (auto it = pipelines_.find(h); it != pipelines_.end()) {
        fast = {h, it->second};
        return it->second;
    }
    // The key already excludes dynamic state. Blend and color writes are baked
    // into the pipeline, so a miss needs an exact compile before this draw.
    VkRenderPass rp = dynamic_ ? VK_NULL_HANDLE
                               : Pass(k.has_rt ? VkFormat(k.rtfmt) : VK_FORMAT_UNDEFINED,
                                      k.has_ds ? depth_fmt_ : VK_FORMAT_UNDEFINED);
    if (!dynamic_ && !rp) return VK_NULL_HANDLE;
    --draw_hits_;
    ++draw_misses_;
    const auto start = std::chrono::steady_clock::now();
    VkPipeline pipe = CompilePipeline(k, vs, ps, rp, cache_);
    compile_us_ += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    if (!pipe) return VK_NULL_HANDLE;
    if (history_.size() < kHistoryLimit) history_.push_back(k);
    gpu::g_perf_pso_created.fetch_add(1, std::memory_order_relaxed);
#ifdef SH_GAME_SH2
    if (sh2::trace::gpu.recording) ++sh2::trace::gpu.current.compiles;
#endif
    pipelines_[h] = pipe;
    fast = {h, pipe};
    return pipe;
}

VkSampler VulkanBackend::Sampler(const VkSamplerCreateInfo& ci) {
    uint64_t key = FastKeyHash(&ci.magFilter, sizeof(VkSamplerCreateInfo) - offsetof(VkSamplerCreateInfo, magFilter));
    auto& fast = samp_fast_[key & 31u];
    if (fast.s != VK_NULL_HANDLE && fast.key == key) return fast.s;
    if (auto it = samplers_.find(key); it != samplers_.end()) {
        fast = {key, it->second};
        return it->second;
    }
    VkSampler s = VK_NULL_HANDLE;
    vkCreateSampler(dev_, &ci, nullptr, &s);
    samplers_[key] = s;
    fast = {key, s};
    return s;
}

// fixed border colours only: the console's nearest
VkBorderColor Border(uint32_t argb) {
    if ((argb >> 24) < 128) return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    uint32_t sum = ((argb >> 16) & 255) + ((argb >> 8) & 255) + (argb & 255);
    return sum >= 384 ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
}

VkSampler VulkanBackend::StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp) {
    VkSamplerCreateInfo sd{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    const auto& t = s.tss[size_t(i)];
    const uint32_t aniso = app::Get().aniso;
#if defined(SH_GAME_SH3_PC)
    auto& last = stage_samplers_[i];
    const std::array<uint32_t, 16> state = {
        t[kTssMagFilter], t[kTssMinFilter], t[kTssMipFilter], t[kTssMaxAnisotropy],
        t[kTssAddressU], t[kTssAddressV], t[kTssAddressW], t[kTssMipLodBias],
        t[kTssMaxMipLevel], t[kTssBorderColor], aniso, stages.levels[i],
        uint32_t(stages.fmt[i]), uint32_t(stages.info[i].kind),
        uint32_t(clamp) | (stages.info[i].shadow ? 2u : 0u),
        stages.info[i].shadow ? s.rs[kRsShadowFunc] : 0u};
    if (last.sampler && last.state == state) return last.sampler;
#endif
    uint32_t mag = t[kTssMagFilter], min = t[kTssMinFilter], mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    bool filterable = stages.fmt[i] != VK_FORMAT_R32_SFLOAT || r32f_linear_;
    sd.minFilter = lin(min) && filterable ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sd.magFilter = lin(mag) && filterable ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sd.mipmapMode = filterable && mip == kTexfLinear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    bool anisotropic = min == kTexfAnisotropic || mag == kTexfAnisotropic;
    uint32_t an = anisotropic ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    bool mipped = mip && stages.levels[i] > 1;
    if (aniso && lin(min) && mipped && !stages.info[i].shadow) an = aniso;
    if (filterable && an > 1 && feats_.samplerAnisotropy) {
        sd.anisotropyEnable = VK_TRUE;
        sd.maxAnisotropy = std::min(float(an), props_.limits.maxSamplerAnisotropy);
    }
    uint32_t u = t[kTssAddressU], v = t[kTssAddressV];
    // For 2D non-shadow textures with D3DTADDRESS_BORDER (4), border2d() in shaders.cpp enforces exact
    // border clamping so Adreno 5xx/Vulkan 1.1 drivers never hit buggy hardware CLAMP_TO_BORDER wrapping!
    bool sh_border = (stages.info[i].kind == kTex2D && !stages.info[i].shadow);
    uint32_t eff_u = (sh_border && u == 4u) ? kTaddressClamp : (clamp && u == kTaddressWrap ? kTaddressClamp : u);
    uint32_t eff_v = (sh_border && v == 4u) ? kTaddressClamp : (clamp && v == kTaddressWrap ? kTaddressClamp : v);
    sd.addressModeU = Address(eff_u);
    sd.addressModeV = Address(eff_v);
    sd.addressModeW = Address(t[kTssAddressW]);
    float limit = props_.limits.maxSamplerLodBias;
    sd.mipLodBias = std::clamp(Bits(t[kTssMipLodBias]), -limit, limit);
    sd.minLod = std::min(float(t[kTssMaxMipLevel]), float(stages.levels[i] - 1));
    sd.maxLod = mip ? VK_LOD_CLAMP_NONE : sd.minLod;
    sd.borderColor = Border(t[kTssBorderColor]);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, Vulkan r OP texel
        static const uint8_t swap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        bool linear = (lin(min) || lin(mag)) && depth_linear_;
        sd.minFilter = sd.magFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sd.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sd.compareEnable = VK_TRUE;
        sd.compareOp = VkCompareOp(swap[CmpIndex(s.rs[kRsShadowFunc])]);
        sd.anisotropyEnable = VK_FALSE;
        sd.maxAnisotropy = 1;
    }
    VkSampler sampler = Sampler(sd);
#if defined(SH_GAME_SH3_PC)
    last = {state, sampler};
#endif
    return sampler;
}

// ---- targets

Target* VulkanBackend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data), gw, gh;
    SurfaceSize(s, gw, gh);
    auto it = targets_.find(TargetMapKey(data, depth, gw, gh));
    if (it == targets_.end() || it->second.gw != gw || it->second.gh != gh) return nullptr;
    return &it->second;
}

void VulkanBackend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    if (draw_rt_ == &it->second) draw_rt_ = nullptr;
    if (draw_ds_ == &it->second) draw_ds_ = nullptr;
    Retire(it->second.img);
    Retire(it->second.fb);
    targets_.erase(it);
    RebuildTargetBloom();
}

Target* VulkanBackend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data), gw, gh;
    SurfaceSize(s, gw, gh);
    uint64_t key = TargetMapKey(data, depth, gw, gh);
    auto it = targets_.find(key);
    if (it != targets_.end() && it->second.gw == gw && it->second.gh == gh) return &it->second;
    if (it != targets_.end()) ReleaseTarget(it);
    Target t;
    t.depth = depth;
    t.gw = gw;
    t.gh = gh;
#if defined(SH_GAME_SH3_PC)
    const bool is_backbuf_sized = (gw == guest_w_ && gh == guest_h_);
    const uint32_t rt_ref_h = std::max(gh, (gw * 3u) / 4u);
    if (!is_backbuf_sized && !depth && gw >= 1024u && gh >= 512u && rt_ref_h > sh3_max_rt_h_) {
        sh3_max_rt_h_ = rt_ref_h;
        // Release any stale 480p backbuffer targets so the next backbuffer bind upgrades to match
        // the user's in-game high-res Rendering Resolution (1024x512 / 1024x1024 / 2048x1024 / 2048x2048)!
        std::vector<uint64_t> stale_bb;
        for (const auto& [k_bb, t_bb] : targets_) {
            if (t_bb.gw == guest_w_ && t_bb.gh == guest_h_) stale_bb.push_back(k_bb);
        }
        for (uint64_t k_bb : stale_bb) {
            auto bit = targets_.find(k_bb);
            if (bit != targets_.end()) ReleaseTarget(bit);
        }
    }
    if (is_backbuf_sized) {
        float bb_scale = scale_;
        if (sh3_max_rt_h_ >= 768u) {
            const uint32_t short_edge = std::min(swap_extent_.width, swap_extent_.height);
            const uint32_t target_h = std::min(short_edge > 0u ? short_edge : 1080u,
                                               std::min(sh3_max_rt_h_, 1080u));
            const float auto_scale = std::clamp(float(target_h) / float(std::max(1u, guest_h_)), 1.0f, 2.25f);
            bb_scale = std::max(bb_scale, auto_scale);
        }
        t.w = std::clamp<uint32_t>(uint32_t(std::lround(gw * bb_scale)), 1u, 2560u);
        t.h = std::clamp<uint32_t>(uint32_t(std::lround(gh * bb_scale)), 1u, 2048u);
    } else {
        // Cap offscreen RTs at 2048 max so combining SH3's 2048x2048 Rendering Resolution with
        // 150-200% Pause Menu scale stays crisp without allocating 64-128 MB 4096x4096 targets.
        t.w = std::clamp<uint32_t>(uint32_t(std::lround(gw * scale_)), 1u, 2048u);
        t.h = std::clamp<uint32_t>(uint32_t(std::lround(gh * scale_)), 1u, 2048u);
    }
#else
    t.w = std::max(1u, uint32_t(std::lround(gw * scale_)));
    t.h = std::max(1u, uint32_t(std::lround(gh * scale_)));
#endif
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                              (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    if (!CreateImage(t.img, depth ? depth_fmt_ : kBgra, t.w, t.h, 1, 1, 1, usage, VK_IMAGE_VIEW_TYPE_2D)) {
        LOGE("vulkan: no %ux%u target", t.w, t.h);
        return nullptr;
    }
    // a new target starts cleared
    Transition(t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (depth) {
        VkClearDepthStencilValue one{1, 0};
        VkImageSubresourceRange r{VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | (t.img.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)), 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(Cb(), t.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &one, 1, &r);
    } else {
        VkClearColorValue black{};
        VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(Cb(), t.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &r);
    }
    t.data = data;
    if (!depth) {
        t.bytes = GuestPitch(gw) * gh;
        t.epoch = DirtyEpoch(data);
        t.sig = MemSig(data, t.bytes);
    }
    Target& ref = targets_[key];
    ref = std::move(t);
    target_bloom_ |= TargetBloomBit(key);
    return &ref;
}

// BGRA pixels into a new w x h image, left readable
bool VulkanBackend::PixelImage(Image& im, const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h) {
    if (!CreateImage(im, kBgra, w, h, 1, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_VIEW_TYPE_2D))
        return false;
    Alloc a = Upload(VkDeviceSize(w) * h * 4, 16);
    if (!a.cpu) return false;
    for (uint32_t y = 0; y < h; y++) std::memcpy(a.cpu + size_t(y) * w * 4, &px[size_t(y) * pitch], w * 4);
    Transition(im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyBufferToImage(Cb(), a.buf, im.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    Transition(im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return true;
}

// CPU pixels of a colour surface into its target, scaled; after a Sync only the changed ones, over the picture
void VulkanBackend::UploadTarget(Target& t, const Surface& s) {
    TextureDesc d;
    if (!DescribeSurface(s, d) && !Describe(s.header, d)) return;
    if (Format(d.format).depth) return;
    uint32_t pitch;
    // LatchCpuChanges reads raw 32-bit BGRA8 at GuestPitch; only valid for 32-bit color formats (never YUY2/16-bit)
    bool is_bgra32 = (d.format == 0x12 || d.format == 0x1E || d.format == 0x06 || d.format == 0x07);
    bool over = is_bgra32 && !t.drawn && d.width == t.gw && d.height == t.gh &&
                t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        pitch = t.gw * 4;
        tex_px_ = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, tex_px_, pitch);
    }
    if (d.width == 0 || d.height == 0 || tex_px_.size() < size_t(d.height) * pitch) return;
    // Reuse a persistent per-frame VkImage so FMV cutscenes never allocate/destroy VkDeviceMemory every frame
    Image& tex = upload_tex_[frame_ % kFrames];
    if (!tex.image || tex.w != d.width || tex.h != d.height) {
        if (tex.image) Retire(tex);
        if (!CreateImage(tex, kBgra, d.width, d.height, 1, 1, 1,
                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         VK_IMAGE_VIEW_TYPE_2D))
            return;
    }
    Alloc a = Upload(VkDeviceSize(d.width) * d.height * 4, 16);
    if (!a.cpu) return;
    if (pitch == d.width * 4 && tex_px_.size() >= size_t(d.width) * d.height * 4) {
        std::memcpy(a.cpu, tex_px_.data(), size_t(d.width) * d.height * 4);
    } else {
        for (uint32_t y = 0; y < d.height; y++)
            std::memcpy(a.cpu + size_t(y) * d.width * 4, &tex_px_[size_t(y) * pitch], d.width * 4);
    }
    Transition(tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {d.width, d.height, 1}};
    vkCmdCopyBufferToImage(Cb(), a.buf, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    Transition(tex, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    float uv[4] = {0, 0, 1, 1};
    VkRect2D dst_rect = {{0, 0}, {t.w, t.h}};
    Blit(t.img, dst_rect, tex, uv, {.alpha = true, .over = over});
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// src over the rect of dst through the blit shader: its constants first, then the rendering
void VulkanBackend::BindBlitPipeline(VkPipeline pipe) {
    vkCmdBindPipeline(Cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    bound_pipe_ = pipe;
    // Full-screen pipelines only declare dynamic viewport and scissor. A guest
    // draw can resume in this same pass, so re-emit the other dynamic state.
    bound_dyn_valid_ = bound_blend_valid_ = bound_stencil_valid_ = false;
    bound_vb_count_ = 0;
}

void VulkanBackend::Blit(Image& dst, const VkRect2D& to, Image& src, const float uvrect[4], const BlitOptions& o) {
    float c[20] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3], o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f,
                   float(o.taps), o.mul, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1};
    Alloc cb = Constants(c, sizeof(c));
    const bool simple_blit = (o.taps <= 1 && !o.alpha && !o.over && o.mul == 1.0f);
    const char* blit_src = simple_blit ? (o.gamma ? kFastGammaBlitHlsl : kFastBlitHlsl) : kBlitHlsl;
    VkPipeline pipe = FullScreenPipeline(blit_src, "psmain", dst.fmt, VK_FORMAT_UNDEFINED, o.over);
    if (!pipe) return;
    Transition(src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    const VkImageView views[4] = {src.view, lut_.view, VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkSampler samplers[4] = {linear_, point_, point_, point_};
    VkDescriptorSet set = Set(views, samplers);
    if (!set) return;
    BeginRender(&dst, nullptr);
    BindBlitPipeline(pipe);
    BindSet(set, cb.off, cb.off);
    SetViewport(float(to.offset.x), float(to.offset.y), float(to.extent.width), float(to.extent.height));
    SetScissor(0, 0, int32_t(dst.w), int32_t(dst.h));
    vkCmdDraw(Cb(), 3, 1, 0, 0);
#ifdef SH_GAME_SH2
    if (sh2::trace::gpu.recording) ++sh2::trace::gpu.current.blits;
#endif
}

// a copy of the target to read while drawing to it
Image* VulkanBackend::Feedback(Target& t) {
    gpu::g_perf_feedback.fetch_add(1, std::memory_order_relaxed);
#ifdef SH_GAME_SH2
    if (sh2::trace::gpu.recording) ++sh2::trace::gpu.current.feedback;
#endif
    if (!t.fb && !CreateImage(t.fb, t.img.fmt, t.w, t.h, 1, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                              VK_IMAGE_VIEW_TYPE_2D))
        return nullptr;
    Transition(t.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    Transition(t.fb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageAspectFlags aspect = t.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCopy c{{aspect, 0, 0, 1}, {0, 0, 0}, {aspect, 0, 0, 1}, {0, 0, 0}, {t.w, t.h, 1}};
    vkCmdCopyImage(Cb(), t.img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.fb.image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    Transition(t.fb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return &t.fb;
}

// a depth buffer drawn as colour into another depth buffer's memory: copied as depth
bool VulkanBackend::DepthCopy(const State& s) {
    if (!s.rt.header || !s.textures[0]) return false;
    if (s.ps) {
        if (!s.ps->pc_bytecode.empty()) return false;
        if (!TextureModeSamples(s.rs[kRsPsTextureModes] & 0x1Fu)) return false;
    } else if (s.tss[0][kTssColorOp] <= 1u) {
        return false;
    }
    uint32_t dst_w = 0, dst_h = 0;
    SurfaceSize(s.rt, dst_w, dst_h);
    auto di = targets_.find(TargetMapKey(mem::VirtualFromPhysical(s.rt.data), true, dst_w, dst_h));
    if (di == targets_.end()) return false;
    TextureDesc d;
    if (!Describe(s.textures[0], d) || Format(d.format).depth || IsPackedVideo(d.format) || d.cube || d.depth != 1) return false;
#ifdef SH_GAME_SH4
    if (s.xmv_texture_data && d.data == s.xmv_texture_data) return false;
#endif
    auto si = targets_.find(TargetMapKey(d.data, true, d.width, d.height));
    if (si == targets_.end() || di == si) return false;
    Target& dst = di->second;
    Target& src = si->second;
    Alloc cb = Constants(nullptr, 0);
    VkPipeline pipe = FullScreenPipeline(kDepthHlsl, "psmain", VK_FORMAT_UNDEFINED, depth_fmt_, false);
    if (!pipe) return false;
    Transition(src.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    const VkImageView views[4] = {src.img.view, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkSampler samplers[4] = {depth_linear_ ? linear_ : point_, point_, point_, point_};
    VkDescriptorSet set = Set(views, samplers);
    if (!set) return false;
    BeginRender(nullptr, &dst.img);
    BindBlitPipeline(pipe);
    BindSet(set, cb.off, cb.off);
    SetViewport(0, 0, float(dst.w), float(dst.h));
    SetScissor(0, 0, int32_t(dst.w), int32_t(dst.h));
    vkCmdDraw(Cb(), 3, 1, 0, 0);
    dst.drawn = true;
    return true;
}

// src filtered into a new w x h BGRA image, left as a copy source
bool VulkanBackend::Shrink(Image& src, uint32_t w, uint32_t h, Image& down, uint32_t taps) {
    if (!down || down.w != w || down.h != h) {
        Retire(down);
        if (!CreateImage(down, kBgra, w, h, 1, 1, 1,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D))
            return false;
    }
    float uv[4] = {0, 0, 1, 1};
    Blit(down, {{0, 0}, {w, h}}, src, uv, {.alpha = true, .taps = taps});
    Transition(down, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    return true;
}

// the target as a guest sized BGRA copy source: itself, or shrunk into down
Image* VulkanBackend::CopySource(Target& t, Image& down) {
    if (t.depth) return nullptr;
    if (t.w != t.gw || t.h != t.gh) {
        uint32_t taps = uint32_t(std::ceil(float(t.w) / t.gw - 1e-3f));
        return Shrink(t.img, t.gw, t.gh, down, std::max(taps, 1u)) ? &down : nullptr;
    }
    Transition(t.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    return &t.img;
}

// a copy source to the CPU, rows packed; waits for the GPU
bool VulkanBackend::ReadBack(Image& im, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    Buffer rb;
    if (!CreateBuffer(rb, VkDeviceSize(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)) return false;
    VkBufferImageCopy c{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyImageToBuffer(Cb(), im.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buf, 1, &c);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(Cb(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    Submit(true, false);
    out.assign(rb.mem.map, rb.mem.map + size_t(w) * h * 4);
    Destroy(rb);
    return true;
}

// ---- draws

void VulkanBackend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh) {
    auto& fast = vs_fast_[sh.vkey & 63u];
    if (fast.m != VK_NULL_HANDLE && fast.key == sh.vkey) {
        sh.vh = fast.mod_h;
        sh.vs = fast.m;
        return;
    }
    if (auto it = shader_src_.find(sh.vkey); it != shader_src_.end()) {
        sh.vh = it->second;
        sh.vs = modules_[sh.vh];
        fast = {sh.vkey, sh.vh, sh.vs};
        return;
    }
    std::string src = VertexHlsl(s, a, sh);
    const char* entry = "main";
    if (a.topology == Topology::Points) {
        std::string points = PointsHlsl(src);
        if (!points.empty()) {
            src = std::move(points);
            entry = "main_points";
        }
    }
    sh.vs = Module(src, entry, br::shader::Stage::Vertex, sh.vh);
    shader_src_[sh.vkey] = sh.vh;
    fast = {sh.vkey, sh.vh, sh.vs};
}

void VulkanBackend::EnsurePixelShader(const State& s, const PixelKey& pk, DrawShaders& sh) {
    const uint64_t skey = sh.pkey ^ kPixelKeySalt;
    auto& fast = ps_fast_[skey & 63u];
    if (fast.m != VK_NULL_HANDLE && fast.key == skey) {
        sh.ph = fast.mod_h;
        sh.ps = fast.m;
        return;
    }
    if (auto it = shader_src_.find(skey); it != shader_src_.end()) {
        sh.ph = it->second;
        sh.ps = modules_[sh.ph];
        fast = {skey, sh.ph, sh.ps};
        return;
    }
    std::string hlsl = (pk.pc_ps_hash && s.ps && !s.ps->pc_bytecode.empty())
                           ? PcPixelHlsl(pk, s.ps->pc_bytecode)
                           : PixelHlsl(pk);
    sh.ps = Module(hlsl, "main", br::shader::Stage::Pixel, sh.ph);
    shader_src_[skey] = sh.ph;
    fast = {skey, sh.ph, sh.ps};
}

constexpr float kUpscaledMin = 1.01f;

VkImageView VulkanBackend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                             DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    if (&t == draw_ds_) return VK_NULL_HANDLE;
    bool feedback = &t == draw_rt_;
    stages.rt[stage] = true;
    if (!t.depth && LatchCpuWrite(t)) {
        Surface su;
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    Target* rt = draw_rt_;
    float k = float(t.w) / (t.gw * stages.k[stage]);
    bool blur = rt && t.gw < guest_w_ && rt->gw < guest_w_;
    if (!t.depth && t.gw < guest_w_) stages.small = true;
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
    // On PC titles (especially SH3 PC), blitting a high-res 3D scene RT (1024x1024 / 2048x2048)
    // onto the 640x480 backbuffer must stay razor-sharp: never apply Xbox SH2's 3-texel kGlowBoxTexels
    // box blur (kTexWide) to full-scene composites when scale_ > 1.0x!
    const bool allow_wide = blur;
#else
    const bool allow_wide = (blur || t.gw > rt->gw || t.gh > rt->gh);
#endif
    if (!t.depth && box && k > kUpscaledMin && rt && rt != &t && allow_wide) {
        stages.wide[stage] = k;
        stages.blur[stage] = blur;
        info.flags |= kTexWide;
    }
    stages.fmt[stage] = t.img.fmt;
    if (feedback) {
        Image* fb = Feedback(t);
        return fb ? fb->view : VK_NULL_HANDLE;
    }
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    Transition(t.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return t.img.view;
}

bool VulkanBackend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key, bool use_r5g6b5) {
    Retire(tx.img);
#if defined(SH_GAME_SH3_PC)
    // Driver handles may be recycled on Options reset or cache eviction.
    atlas_image_ = VK_NULL_HANDLE;
#endif
    tx = Tex{};
    tx.d = d;
    bool bc = fi.compressed;
    bool use_etc2 = bc && etc2_ok_ && d.depth == 1 &&
                    (fi.host == Host::BC1 || fi.host == Host::BC2 || fi.host == Host::BC3);
    tx.transcode_etc2 = use_etc2;
    tx.decode = bc && !bc_ && !use_etc2;
    tx.decode_565 = tx.decode && fi.host == Host::BC1 && use_r5g6b5 && r5g6b5_ok_;
    switch (fi.host) {
        case Host::BC1: tx.fmt = use_etc2 ? VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK; break;
        case Host::BC2: tx.fmt = use_etc2 ? VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK : VK_FORMAT_BC2_UNORM_BLOCK; break;
        case Host::BC3: tx.fmt = use_etc2 ? VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK; break;
        case Host::R32F: tx.fmt = VK_FORMAT_R32_SFLOAT; break;
        default: tx.fmt = kBgra; break;
    }
    if (tx.decode) tx.fmt = tx.decode_565 ? VK_FORMAT_R5G6B5_UNORM_PACK16 : kBgra;
    uint32_t w = d.width, h = d.height;
    tx.levels = d.levels;
    if (bc && ((w & 3) || (h & 3))) {
        w = (w + 3) & ~3u;
        h = (h + 3) & ~3u;
        tx.levels = 1;
    }
    VkImageViewType vt = d.cube ? VK_IMAGE_VIEW_TYPE_CUBE : d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
    if (!CreateImage(tx.img, tx.fmt, w, h, d.cube ? 1 : d.depth, d.cube ? 6 : 1, tx.levels,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, vt, d.cube)) {
        textures_.erase(key);
        tex_fast_.fill({});
        return false;
    }
    return true;
}

void VulkanBackend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p,
                                  const uint32_t* colours, bool streaming_video) {
    gpu::g_perf_tex_up.fetch_add(1, std::memory_order_relaxed);
#ifdef SH_GAME_SH2
    if (sh2::trace::gpu.recording) {
        auto& batch = sh2::trace::gpu.current;
        ++batch.uploads;
        batch.tex_data = d.data;
        batch.tex_fmt = d.format;
        batch.tex_w = d.width;
        batch.tex_h = d.height;
        batch.tex_levels = tx.levels;
    }
#endif
    // Use the frame's pre-pass upload_cb whenever this texture has not yet been sampled or uploaded
    // in the current frame: avoids calling EndRender() mid-frame and prevents Mali/Adreno TBDR tile flushes!
    const uint64_t cur_frame = presents_ + 1;
    const bool inline_video = mali11_compat_ && (IsPackedVideo(d.format) || streaming_video);
    const bool use_upload_cb = !inline_video && (tx.sampled_frame != cur_frame && tx.upload_frame != cur_frame);
    VkCommandBuffer cmd = Cb();
    auto barrier_on = [&](VkCommandBuffer c, Image& im, VkImageLayout to) {
        const bool repeat_write = (im.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && to == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        if (im.layout == to && !repeat_write) return;
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        VkPipelineStageFlags src, dst;
        LayoutMasks(im.layout, src, b.srcAccessMask);
        LayoutMasks(to, dst, b.dstAccessMask);
        if (im.layout == VK_IMAGE_LAYOUT_UNDEFINED) src = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        b.oldLayout = im.layout;
        b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = im.image;
        b.subresourceRange = {im.depth ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | (im.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0))
                                       : VK_IMAGE_ASPECT_COLOR_BIT,
                              0, im.levels, 0, im.layers};
        vkCmdPipelineBarrier(c, src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
        im.layout = to;
    };
    if (use_upload_cb) {
        Frame& f = CurrentFrame();
        if (!f.upload_begun) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            CheckGpu(vkBeginCommandBuffer(f.upload_cb, &bi), "begin uploads");
            f.upload_begun = true;
        }
        cmd = f.upload_cb;
        barrier_on(cmd, tx.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    } else {
        Transition(tx.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    }
    uint32_t faces = d.cube ? 6 : 1;
    std::vector<uint8_t>& px = tex_px_;
    std::vector<uint8_t>& decoded = tex_dec_;
    bool bc = fi.compressed && !tx.decode;
    uint32_t block = fi.host == Host::BC1 ? 8 : 16;
    for (uint32_t f = 0; f < faces; f++)
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            DecodeLevel(d, l, f, p, colours, px, pitch);
#if defined(SH_GAME_SH2)
            if (!l && !f && fi.host == Host::BC2 && !d.cube && d.depth == 1) {
                tx.cutout_atlas = Sh2CutoutAtlas(px.data(), d.width, d.height);
                tx.logged_cutout_passes = 0;
                if (tx.cutout_atlas && br::logger::IsVerbose())
                    LOGD("sh2: cutout atlas %08X %ux%u mask=%04X", d.data, d.width, d.height, tx.cutout_atlas);
            }
#endif
            uint32_t mw = std::max(tx.img.w >> l, 1u), mh = std::max(tx.img.h >> l, 1u), md = std::max(tx.img.d >> l, 1u);
            const std::vector<uint8_t>* src = &px;
            if (tx.transcode_etc2) {
                int mode = (fi.host == Host::BC1) ? 1 : (fi.host == Host::BC2 ? 2 : 3);
                br::etc2::TranscodeDxtToEtc2(mode, px, pitch, mw, mh, md, decoded);
                pitch = std::max(1u, (mw + 3u) / 4u) * block;
                src = &decoded;
            } else if (tx.decode) {
                if (tx.decode_565) {
                    DecodeDxt1To565(px, pitch, mw, mh, md, decoded);
                    pitch = mw * 2;
                } else {
                    DecodeDxt(fi.host, px, pitch, mw, mh, md, decoded);
                    pitch = mw * 4;
                }
                src = &decoded;
            }
            // rows as Vulkan reads them packed: block rows for DXT, 2B/4B texel rows else
            uint32_t bpp = tx.decode_565 ? 2u : 4u;
            uint32_t row = bc ? std::max(1u, (mw + 3) / 4) * block : mw * bpp;
            uint32_t rows = bc ? std::max(1u, (mh + 3) / 4) : mh;
            size_t src_rows = pitch ? src->size() / pitch / md : 0;
            uint32_t first_row = 0;
#if defined(SH_GAME_SH3_PC)
            // Glyph writes touch ~30 rows. Compare the decoded data exactly;
            // a sampled hash can miss a cell. Graphics queues support unit
            // transfer granularity. Keep the normal path for BC, mips and YUV.
            const bool atlas = d.linear && !fi.compressed && fi.bits == 32 && !d.cube &&
                tx.levels == 1 && mw == 512 && mh == 512 && md == 1 && pitch == row &&
                src->size() == size_t(row) * rows;
            if (atlas && atlas_image_ == tx.img.image && atlas_pixels_.size() == src->size()) {
                auto same_row = [&](uint32_t y) {
                    const size_t off = size_t(y) * row;
                    return !std::memcmp(atlas_pixels_.data() + off, src->data() + off, row);
                };
                while (first_row < rows && same_row(first_row)) ++first_row;
                if (first_row == rows) continue;
                while (rows > first_row && same_row(rows - 1)) --rows;
                rows -= first_row;
            }
#endif
            Alloc a = Upload(VkDeviceSize(row) * rows * md, 16);
            if (!a.cpu) continue;
            if (use_upload_cb && !CurrentFrame().upload_begun) {
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                CheckGpu(vkBeginCommandBuffer(CurrentFrame().upload_cb, &bi), "resume uploads");
                CurrentFrame().upload_begun = true;
                cmd = CurrentFrame().upload_cb;
            }
            if (pitch == row && ((md == 1 && src_rows >= first_row + rows) || src_rows == rows)) {
                std::memcpy(a.cpu, src->data() + size_t(first_row) * row, size_t(row) * rows * md);
            } else {
                for (uint32_t z = 0; z < md; z++)
                    for (uint32_t y = 0; y < rows; y++) {
                        uint8_t* dst = a.cpu + (size_t(z) * rows + y) * row;
                        if (y < src_rows) std::memcpy(dst, &(*src)[(size_t(z) * src_rows + y) * pitch], std::min(pitch, row));
                        else std::memset(dst, 0, row);
                    }
            }
            VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, l, f, 1}, {0, 0, 0}, {mw, mh, md}};
#if defined(SH_GAME_SH3_PC)
            if (atlas) {
                c.imageOffset.y = int32_t(first_row);
                c.imageExtent.height = rows;
                atlas_pixels_.resize(src->size());
                std::memcpy(atlas_pixels_.data() + size_t(first_row) * row,
                            src->data() + size_t(first_row) * row, size_t(rows) * row);
                atlas_image_ = tx.img.image;
                if (rows < mh) LOG_FIRST(4, "SH3: partial atlas upload %u/%u rows", rows, mh);
            }
#endif
            vkCmdCopyBufferToImage(cmd, a.buf, tx.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        }
    if (use_upload_cb) {
        barrier_on(cmd, tx.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        tx.upload_frame = cur_frame;
    } else {
        Transition(tx.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
}

VkImageView VulkanBackend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                            DrawTextures& stages, bool streaming_video) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const bool is_video = IsPackedVideo(d.format) || streaming_video;
    const uint32_t slot = (mali11_compat_ && is_video) ? (1u + uint32_t(frame_ % kFrames)) : palette.va;
    const uint64_t key = uint64_t(slot) << 32 | d.data;
    auto& tf = tex_fast_[((key >> 5) ^ (key >> 19)) & 63u];
    Tex* tp = (tf.t && tf.key == key) ? tf.t : nullptr;
    if (!tp) {
        tp = &textures_[key];
        tf = {key, tp};
    }
    Tex& tx = *tp;
    bool same = SameTexture(tx, d);
    const uint8_t* raw_p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
    if (!same) {
        bool opaque_bc1 = (!bc_ && !etc2_ok_ && r5g6b5_ok_ && fi.host == Host::BC1) && IsDxt1AllOpaque(d, raw_p);
        if (!CreateTexture(tx, d, fi, key, opaque_bc1)) return VK_NULL_HANDLE;
    }
    Tex& t = tx;
    bool check_upload = t.frame != presents_ + 1 || !same || t.palette != palette.hash;
#if defined(SH_GAME_SH3_PC)
    // SH3 fills individual 20x30 cells via LockRect even after the first bind.
    // A later draw in this frame must see new glyphs; UploadTexture handles
    // ordering against earlier samples on the main command buffer.
    if (!check_upload && d.width == 512 && d.height == 512 && d.linear && !fi.compressed)
        check_upload = t.dirty_epoch != DirtyEpoch(d.data);
#endif
    if (check_upload) {
        t.frame = presents_ + 1;
        uint64_t de = DirtyEpoch(d.data);
        bool pal_changed = (t.palette != palette.hash);
        bool ep_changed = (t.dirty_epoch != de);
        t.palette = palette.hash;
        t.dirty_epoch = de;
        // Static textures unchanged for 3+ frames with unchanged DirtyEpoch are spot-checked every 60 frames
        // instead of re-hashing RAM frequently on mobile memory buses.
        // Streaming YUV video textures (YUY2=0x24, UYVY=0x25) are updated every frame via guest LockRect
        // without MarkDirty, so always check their signature to avoid 1-second freezes after black intro frames.
        bool streaming_yuv = is_video;
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
        // PC Direct3D8 writes textures exclusively via LockRect/UnlockRect/UpdateTexture (which bump DirtyEpoch),
        // so once a static texture is uploaded, skip periodic full-RAM MemSig re-hashing to avoid mobile bus spikes.
        bool check_mem = !same || pal_changed || ep_changed || streaming_yuv || t.stable < 1;
#else
        bool check_mem = !same || pal_changed || ep_changed || streaming_yuv || t.stable < 1 || ((presents_ + key) % 240 == 0);
#endif
#if defined(SH_GAME_SH3_PC)
        // SH3's 512x512 glyph atlas is rewritten one 20x30 cell at a time via LockRect, which bumps
        // DirtyEpoch every cell. UploadTexture already compares decoded rows exactly against atlas_pixels_
        // and copies only the dirty span, so hashing the whole 1 MB atlas here on every cell is pure waste.
        const bool glyph_atlas = same && !pal_changed && ep_changed && d.width == 512 && d.height == 512 &&
            d.linear && !fi.compressed && fi.bits == 32 && !d.cube && t.levels == 1;
        if (glyph_atlas) {
            UploadTexture(t, d, fi, raw_p, palette.va ? palette.colours : nullptr);
        } else
#endif
#if defined(SH_GAME_SH4)
        // SH4 XMV FMVs call gpu::MarkDirty explicitly when XMVGetNextFrame completes a new 640x480 frame;
        // skip hashing 1.2 MB of guest RAM via MemSig on every single video frame!
        if (streaming_video && same && !pal_changed && ep_changed) {
            t.stable = 0;
            UploadTexture(t, d, fi, raw_p, palette.va ? palette.colours : nullptr, true);
        } else
#endif
        if (check_mem) {
            uint64_t sig = MemSig(d.data, TotalSize(d)) ^ de ^ palette.hash;
            if (sig != t.sig || !same) {
                // If an existing 16-bit R5G6B5 DXT1 texture is dynamically rewritten with 1-bit alpha blocks,
                // seamlessly promote it back to 32-bit BGRA so alpha cutouts are never lost.
                if (t.decode_565 && !IsDxt1AllOpaque(d, raw_p)) {
                    if (!CreateTexture(t, d, fi, key, false)) return VK_NULL_HANDLE;
                    t.frame = presents_ + 1;
                    t.palette = palette.hash;
                    t.dirty_epoch = de;
                }
                t.sig = sig;
                t.stable = 0;
                UploadTexture(t, d, fi, raw_p, palette.va ? palette.colours : nullptr, is_video);
            } else if (t.stable < 16) {
                t.stable++;
            }
        }
    }
    Transition(t.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    t.sampled_frame = presents_ + 1;
#if defined(SH_GAME_SH2)
    if (t.cutout_atlas) {
        stages.cutout[stage] = t.cutout_atlas;
        if (t.cutout_atlas != 0xFFFF) info.flags |= kTexCutoutTiles;
        const bool rgb = (SimpleState(s, kMColorWriteEnable) & 0x00010101u) != 0;
        const bool write_z = s.rs[kRsZEnable] && SimpleState(s, kMZWriteEnable);
        const uint32_t bit = 1u << (stage * 4 + rgb * 2 + write_z);
        if (!(t.logged_cutout_passes & bit) && br::logger::IsVerbose()) {
            t.logged_cutout_passes |= bit;
            stages.log_cutout[stage] = d.data;
        }
    }
#endif
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    stages.fmt[stage] = t.fmt;
    stages.levels[stage] = t.levels;
    return t.img.view;
}

VkImageView VulkanBackend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    info = {};
    stages.rt[stage] = false;
    stages.k[stage] = 1;
    stages.wide[stage] = 0;
    stages.fmt[stage] = kBgra;
    stages.levels[stage] = 1;
    stages.tex_w[stage] = 0;
    stages.tex_h[stage] = 0;
    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) return VK_NULL_HANDLE;
    stages.tex_w[stage] = d.width;
    stages.tex_h[stage] = d.height;
    stages.has_fmv |= d.format == 0x24 || d.format == 0x25;
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKind(d);
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
    // Windows PC Direct3D8 ALWAYS uses normalized [0..1] UV coordinates, even for linear surfaces!
    info.rect = false;
#else
    info.rect = d.linear;
#endif
    const uint64_t tkey = TargetMapKey(d.data, fi.depth, d.width, d.height);
    const uint64_t tbit = TargetBloomBit(tkey);
    bool is_xmv = false;
#ifdef SH_GAME_SH4
    is_xmv = (s.xmv_texture_data && d.data == s.xmv_texture_data);
#endif
    auto tit = (!is_xmv && (target_bloom_ & tbit) == tbit) ? targets_.find(tkey) : targets_.end();
    if (tit != targets_.end()) {
        // YUY2/UYVY (0x24/0x25) and 8-bit formats cannot be NV2A color render targets; if a freed render
        // target's contiguous address was reused for a Sofdec FMV YUY2 texture, evict the stale Target so
        // UploadTarget/LatchCpuChanges never misinterprets 16bpp YUY2 as 32bpp BGRA8 (green/magenta 2x2 bug).
        bool non_rt_fmt = (IsPackedVideo(d.format) || d.format == 0x0B || d.format == 0x00 ||
                           d.format == 0x13 || d.format == 0x19 || d.format == 0x1F);
        if (non_rt_fmt) {
            if (&tit->second != draw_rt_) ReleaseTarget(tit);
        } else if (!d.cube && d.depth == 1 && !fi.compressed) {
            return BindTargetTexture(s, stage, d, tit->second, true, stages);
        }
    }
    return BindGuestTexture(s, stage, d, fi, stages, is_xmv);
}

bool VulkanBackend::BindStageTextures(const State& s, DrawTextures& stages) {
    uint32_t active = 0;
    if (s.ps) {
        if (!s.ps->pc_bytecode.empty()) {
            // A stale binding may be a render target. Resolving it can end the
            // current tile pass or trigger a feedback copy for an unused stage.
            active = s.ps->pc_sampler_mask;
        } else {
            uint32_t modes = s.rs[kRsPsTextureModes];
            for (int i = 0; i < 4; i++) {
                uint32_t m = (modes >> (i * 5)) & 0x1Fu;
                if (m && m != 4u && m != 5u && m != 0xAu && m != 0x11u) active |= (1u << i);
            }
        }
    } else {
        for (int i = 0; i < 4; i++) {
            if (s.tss[size_t(i)][kTssColorOp] <= 1u) break;
            active |= (1u << i);
        }
    }
    stages.active_mask = active;
    for (int i = 0; i < 4; i++) {
        if ((active >> i) & 1u) {
            stages.view[i] = BindTexture(s, i, stages);
        } else {
            stages.info[i] = {};
            stages.rt[i] = false;
            stages.tex_w[i] = 0;
            stages.tex_h[i] = 0;
            stages.view[i] = dummy_[0].view;
        }
    }
    // a stage without a texture reads a black one of its kind
    for (int i = 0; i < 4; i++) {
        if (stages.view[i]) continue;
        uint8_t kind = stages.info[i].kind;
        stages.view[i] = dummy_[kind == kTex3D ? 1 : kind == kTexCube ? 2 : 0].view;
        if (stages.info[i].shadow) stages.info[i].shadow = 0;
    }
    return true;
}

constexpr float kDepth24Max = 16777215.0f;

void VulkanBackend::KeyDepthStencil(const State& s, const Assembled& a, PsoKey& k) {
    k.zen = s.rs[kRsZEnable] != 0;
    if (k.zen) {
        k.zwrite = SimpleState(s, kMZWriteEnable) != 0;
        k.zfunc = SimpleState(s, kMZFunc);
    }
    k.sten = s.rs[kRsStencilEnable] != 0;
    if (k.sten) {
        k.sfunc = SimpleState(s, kMStencilFunc);
        k.smask = SimpleState(s, kMStencilMask) & 0xFF;
        k.swmask = SimpleState(s, kMStencilWriteMask) & 0xFF;
        k.sfail = s.rs[kRsStencilFail];
        k.szfail = SimpleState(s, kMStencilZFail);
        k.spass = SimpleState(s, kMStencilPass);
    }
    if (a.topology == Topology::Triangles && SimpleState(s, kMSolidOffsetEnable)) {
        k.zbias = int32_t(std::lround(Bits(SimpleState(s, kMDepthOffset)) * kDepth24Max / s.zscale));
        k.zslope = Bits(SimpleState(s, kMSlopeScale)) * (draw_ds_ ? float(draw_ds_->w) / draw_ds_->gw : 1.0f);
    }
}

void VulkanBackend::BuildPipelineKey(const State& s, const Assembled& a, const DrawShaders& sh, PsoKey& k) {
    std::memset(&k, 0, sizeof(k));
    k.vs = sh.vh;
    k.ps = sh.ph;
    k.regs = a.regs;
    for (int r = 0; r < 16; r++)
        if ((a.regs >> r) & 1) {
            const VertexElement& e = a.elements[size_t(r)];
            k.elements[r] = e.format | uint32_t(e.buffer) << 8 | uint32_t(e.offset) << 16;
        }
    k.buffers = a.buffer_count;
    for (uint32_t i = 0; i < a.buffer_count; i++) k.strides[i] = a.buffers[i].stride;
    k.topo = uint32_t(a.topology) | (a.strip ? 0x10 : 0);
    k.has_rt = draw_rt_ != nullptr;
    k.has_ds = draw_ds_ != nullptr;
    k.rtfmt = draw_rt_ ? uint32_t(draw_rt_->img.fmt) : 0;
    KeyBlend(s, k);
    if (k.has_ds) KeyDepthStencil(s, a, k);
    KeyRasterizer(s, a, k);
}

void VulkanBackend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (DepthCopy(s)) return;
    Assembled& a = asm_;
    if (!Assemble(s, prim, start, count, indices, a, &supported_formats_)) return;
    if (mali11_compat_ && a.index_count && a.base_vertex < 0) {
        // Arm Mali-G57 r32p1 Vulkan 1.1 can fault on negative vkCmdDrawIndexed vertexOffset.
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
        if (a.index16) {
            // Fast NEON uint16_t index rebase to 0-based (zero CPU vertex format conversion!)
            RebaseIndices16(a);
        } else
#endif
        {
            static const std::array<bool, 256> kForceConvert{};
            if (!Assemble(s, prim, start, count, indices, a, &kForceConvert)) return;
        }
    }

    // the targets, CPU writes to them first
    Target* rt = EnsureTarget(s.rt, false);
    bool want_ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable];
    Target* ds = want_ds ? EnsureTarget(s.zs, true) : nullptr;
    // Mobile TBDR optimization: if this draw has ZEnable=0 & StencilEnable=0 (e.g. particles/trails/HUD),
    // keep the active depth target attached (both inside an existing pass AND when starting a new pass) so
    // interleaved ZEnable=0 / ZEnable=1 draws stay in ONE tile pass without full-screen DRAM flushes!
    if (!ds && rt && s.zs.header) {
        Target* cur_ds = FindTarget(s.zs, true);
        if (cur_ds && cur_ds->w >= rt->w && cur_ds->h >= rt->h &&
            (!rendering_ || (rend_color_ == &rt->img && rend_depth_ == &cur_ds->img))) {
            bool zs_sampled = false;
            for (uint32_t tex_hdr : s.textures) {
                if (tex_hdr && mem::VirtualFromPhysical(kernel::R32(tex_hdr + 4)) == cur_ds->data) {
                    zs_sampled = true;
                    break;
                }
            }
            if (!zs_sampled) ds = cur_ds;
        }
    }
    // Direct3D 8 allows attaching a depth/stencil buffer that is larger than or equal to the render target
    // (Vulkan permits larger attachments as long as attachment >= renderArea = rt size).
    if (rt && ds && (ds->w < rt->w || ds->h < rt->h)) ds = nullptr;
    if (!rt && !ds) return;
    if (rt && LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
    // the game's 2D is drawn narrower than a wide frame (Flatten): menus drawn over the last frame without a clear
    // would keep its pixels at the sides, so a frame sized target's first draw of each present finds them black;
    // 3D drawn after covers them again
    const float display_aspect = CurrentDisplayAspect();
    if (rt && rt->gw == guest_w_ && rt->gh == guest_h_ && rt->sides != presents_) {
        rt->sides = presents_;
        float narrow = 4.0f / 3.0f / display_aspect;
        if (br::config::Current().aspect_mode != 0 && display_aspect > 1.38f) {
            int32_t w = int32_t(guest_w_), h = int32_t(guest_h_), side = int32_t(float(w) * (1.0f - narrow) / 2.0f);
            int32_t rects[8] = {0, 0, side, h, w - side, 0, w, h};
            ClearTarget(*rt, s, 2, reinterpret_cast<const uint8_t*>(rects), kClearTarget, 0xFF000000u, 1.0f, 0);
        }
    }
    draw_rt_ = rt;
    draw_ds_ = ds;

    DrawShaders sh = ClassifyShaders(s, a);
    if (sh.prog) EnsureProgramHash(s);

    DrawTextures stages;
    if (!BindStageTextures(s, stages) || (!draw_rt_ && !draw_ds_)) return;
    GuestExtent size;
    SurfaceSize(draw_rt_ ? s.rt : s.zs, size.w, size.h);
    // Compute Flatten() on the original guest vertex layout before Compute/NEON replaces a.buffers/elements
    const float ext0 = Flatten(s, a, stages, sh.prog, size.w, size.h, guest_w_, guest_h_, display_aspect, overlays_);
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    if (stages.has_fmv) frame_has_video_ = true;
    const bool probing_now = (vk11_vs_mode_ == Vk11VsMode::Probing) ||
                             (vk11_vs_mode_ == Vk11VsMode::ComputeGpu && cs_probing_);
    if (mali11_compat_ && probing_now && sh.prog && draw_rt_ &&
        draw_rt_->w >= 256 && draw_rt_->h >= 240) {
        ++frame_world_vs_;
    }
    struct RawStreams {
        VertexBuffer buffers[16];
        VertexElement elements[16];
        uint32_t buffer_count = 0;
        uint32_t vertex_count = 0;
        uint16_t regs = 0;
        uint64_t decode = 0;
    } raw_vs;
    bool use_compute_vs = mali11_compat_ && vk11_vs_mode_ == Vk11VsMode::ComputeGpu && cs_ready_ && sh.prog && a.vertex_count > 0;
    bool use_neon_vs = !use_compute_vs && mali11_compat_ && vk11_vs_mode_ == Vk11VsMode::NeonFallback && sh.prog && a.vertex_count > 0;
    uint32_t compat_out_bytes = 0;
    VkPipeline cs_pipe = VK_NULL_HANDLE;
    if (use_compute_vs || use_neon_vs) {
        if (a.index_count && a.base_vertex < 0 && a.index16) {
            RebaseIndices16(a);
        } else if (a.index_count && a.base_vertex != 0) {
            static const std::array<bool, 256> kForceConvert{};
            if (!Assemble(s, prim, start, count, indices, a, &kForceConvert)) return;
        }
        raw_vs.buffer_count = a.buffer_count;
        raw_vs.vertex_count = a.vertex_count;
        raw_vs.regs = a.regs;
        raw_vs.decode = a.decode;
        for (uint32_t i = 0; i < a.buffer_count; ++i) raw_vs.buffers[i] = a.buffers[i];
        std::memcpy(raw_vs.elements, a.elements.data(), sizeof(raw_vs.elements));
        if (use_compute_vs) {
            const neon_vs::DecodedProgram& dp = nv2a_neon_.GetProgram(s);
            compute_vs::InputSig sig{};
            for (uint8_t ii = 0; ii < dp.num_inputs; ++ii) {
                const uint8_t r = dp.active_inputs[ii];
                if ((raw_vs.regs >> r) & 1u) {
                    const VertexElement& el = raw_vs.elements[r];
                    if (raw_vs.buffers[el.buffer].src) {
                        sig.fmt[r] = el.format;
                        sig.dec[r] = uint8_t((raw_vs.decode >> (r * 4)) & 15u);
                    }
                }
            }
            cs_pipe = EnsureComputePipeline(s, dp, sig);
            if (!cs_pipe) {
                use_compute_vs = false;
                use_neon_vs = true;
            }
        }
        sh.neon_mask = nv2a_neon_.PrepareLayout(s, a, compat_out_bytes);
        sh.neon_vs = true;
    }
#endif
    sh.vkey = VertexKey(s, a, sh);
    EnsureVertexShader(s, a, sh);
    PixelKey pk = MakePixelKey(s, stages.info);
    sh.pkey = FastKeyHash(&pk, sizeof(pk));
    EnsurePixelShader(s, pk, sh);
    if (!sh.vs || !sh.ps) return;

    PsoKey k;
    BuildPipelineKey(s, a, sh, k);
    PsoKey pso_k = k;
    if (dyn_state13_) {
        // Lists and strips can share a pipeline, but the topology class
        // (point/line/triangle) must still match on Vulkan 1.3.
        pso_k.topo &= 0xFu;
        pso_k.cull = 0;
        pso_k.ccw = 0;
        pso_k.zen = 0;
        pso_k.zwrite = 0;
        pso_k.zfunc = 0;
        pso_k.sten = 0;
        pso_k.sfunc = 0;
        pso_k.smask = 0;
        pso_k.swmask = 0;
        pso_k.sfail = 0;
        pso_k.szfail = 0;
        pso_k.spass = 0;
        pso_k.zbias = 0;
        pso_k.zslope = 0.0f;
        std::memset(pso_k.strides, 0, sizeof(pso_k.strides));
    }
    VkPipeline pipe = EnsurePipeline(pso_k, sh.vs, sh.ps);
    if (!pipe) return;

    // Reserve ring capacity up-front so no upload mid-draw splits a Compute dispatch from its graphics draw.
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    VkDeviceSize cs_out_align = 0;
    if (use_compute_vs) {
        uint64_t raw_vb_total = 0;
        bool stream_ok = true;
        for (uint32_t i = 0; i < raw_vs.buffer_count; ++i) {
            if (raw_vs.buffers[i].bytes > kUploadSize / 4) stream_ok = false;
            raw_vb_total += (uint64_t(raw_vs.buffers[i].bytes) + 31u) & ~15ull;
        }
        const uint64_t ib_bytes = a.index_count ? uint64_t(a.index_count) * (a.index16 ? 2u : 4u) : 0u;
        const uint64_t need_upload = 3u * kUboRange + raw_vb_total + sizeof(s.vattr) +
                                     sizeof(compute_vs::DrawMeta) + ib_bytes + 4096u;
        cs_out_align = (VkDeviceSize(std::max<uint32_t>(compat_out_bytes, 16u)) + 15u) & ~VkDeviceSize(15u);
        if (!stream_ok || need_upload >= kUploadSize || cs_out_align > kCsOutSize) {
            use_compute_vs = false;
            use_neon_vs = true;
        } else if (CurrentFrame().used + need_upload > kUploadSize ||
                   CurrentFrame().cs_out_used + cs_out_align > kCsOutSize) {
            Submit(true, false);
        }
    }
    if (!use_compute_vs && CurrentFrame().used + 2 * kUboRange + 1024 > kUploadSize) Submit(true, false);
#else
    // Only flush the upload ring if the two UBOs themselves would overflow f->upload.buf;
    // vertex/index buffers spill safely into per-frame staging buffers without stalling the GPU!
    if (CurrentFrame().used + 2 * kUboRange + 1024 > kUploadSize) Submit(true, false);
#endif
    // Avoid zero-filling & copying 1,632 bytes of unused fixed-function lighting/transform matrices
    // into uncached coherent DRAM on programmable draws (saves ~58% UBO bandwidth across SH2/SH3/SH4!).
    constexpr size_t kDcHead = offsetof(DrawConstants, wv);
    constexpr size_t kDcTailOff = offsetof(DrawConstants, rtshift);
    constexpr size_t kDcTailLen = sizeof(DrawConstants) - kDcTailOff;
    DrawConstants c;
    if (sh.fixed_transform) {
        std::memset(&c, 0, sizeof(c));
    } else {
        std::memset(&c, 0, kDcHead);
        std::memset(reinterpret_cast<uint8_t*>(&c) + kDcTailOff, 0, kDcTailLen);
    }
    FillSurfaceConstants(s, size, c);
    FillFogConstants(s, c);
    FillCombinerConstants(s, c);
    FillTextureConstants(s, stages, c);
#ifdef SH_GAME_SH2
    // Per-draw threshold and 4x4 mask; 16 bits fit exactly in float32.
    for (int i = 0; i < 4; ++i) {
        if (!stages.cutout[i]) continue;
        const bool enabled = !a.pretransformed && Sh2MapCutout(s, pk, i);
        c.bumpl[i][2] = enabled ? 0.5f : 0.0f;
        c.bumpl[i][3] = float(stages.cutout[i]);
        if (stages.log_cutout[i]) {
            LOGD("sh2: cutout draw tex=%08X stage=%d on=%d ps=%08X/%08X zwrite=%u color=%08X blend=%X/%X alpha=%X/%u",
                 stages.log_cutout[i], i, int(enabled), pk.final_abcd, pk.final_efg, k.zwrite, SimpleState(s, kMColorWriteEnable),
                 k.src, k.dst, SimpleState(s, kMAlphaFunc), SimpleState(s, kMAlphaRef) & 255u);
        }
    }
#endif
    c.ext[0] = ext0;
    if (sh.fixed_transform) {
        FillTransformConstants(s, size, c, c.ext[0] > 0.0f ? c.ext[0] : 1.0f);
        FillLightConstants(s, sh.fk, c);
    }
    std::memcpy(c.vattr, s.vattr.data(), sizeof(c.vattr));
    VkDeviceSize vc_off = 0;
    if (!sh.prog || sh.neon_vs) {
        // Fixed-function vertex shaders don't read b0 (s.vsc): avoid copying 3KB into uncached upload RAM!
        if (!dummy_vsc_valid_) {
            Alloc dv = Constants(s.vsc.data(), 16);
            dummy_vsc_off_ = dv.off;
            dummy_vsc_valid_ = true;
        }
        vc_off = dummy_vsc_off_;
#if defined(SH_GAME_CHAOS)
    } else if (vsc_cache_valid_ &&
               std::memcmp(&vsc_cache_[96], &s.vsc[96], 96 * sizeof(s.vsc[0])) == 0) {
        vc_off = vsc_cache_off_;
    } else {
        // Chaos indexes only the upper half. SH3 can use all 192 registers.
        constexpr size_t kHalfVsc = 96 * sizeof(s.vsc[0]);
        Alloc vc = Upload(kUboRange, kUboAlign);
        std::memcpy(vc.cpu + kHalfVsc, &s.vsc[96], kHalfVsc);
        std::memcpy(&vsc_cache_[96], &s.vsc[96], kHalfVsc);
        vsc_cache_off_ = vc.off;
        vsc_cache_valid_ = true;
        vc_off = vc.off;
    }
#else
    } else if (vsc_cache_valid_ && std::memcmp(vsc_cache_.data(), s.vsc.data(), sizeof(s.vsc)) == 0) {
        vc_off = vsc_cache_off_;
    } else {
        Alloc vc = Constants(s.vsc.data(), sizeof(s.vsc));
        std::memcpy(vsc_cache_.data(), s.vsc.data(), sizeof(s.vsc));
        vsc_cache_off_ = vc.off;
        vsc_cache_valid_ = true;
        vc_off = vc.off;
    }
#endif
    VkDeviceSize dc_off = 0;
    const bool dc_match = dc_cache_valid_ && (sh.fixed_transform
        ? (dc_cache_full_ && std::memcmp(&dc_cache_, &c, sizeof(c)) == 0)
        : (std::memcmp(&dc_cache_, &c, kDcHead) == 0 &&
           std::memcmp(reinterpret_cast<const uint8_t*>(&dc_cache_) + kDcTailOff,
                       reinterpret_cast<const uint8_t*>(&c) + kDcTailOff, kDcTailLen) == 0));
    if (dc_match) {
        dc_off = dc_cache_off_;
    } else if (sh.fixed_transform) {
        Alloc dc = Constants(&c, sizeof(c));
        std::memcpy(&dc_cache_, &c, sizeof(c));
        dc_cache_off_ = dc.off;
        dc_cache_valid_ = true;
        dc_cache_full_ = true;
        dc_off = dc.off;
    } else {
        Alloc dc = Upload(kUboRange, kUboAlign);
        std::memcpy(dc.cpu, &c, kDcHead);
        std::memcpy(dc.cpu + kDcTailOff, reinterpret_cast<const uint8_t*>(&c) + kDcTailOff, kDcTailLen);
        std::memcpy(&dc_cache_, &c, kDcHead);
        std::memcpy(reinterpret_cast<uint8_t*>(&dc_cache_) + kDcTailOff,
                    reinterpret_cast<const uint8_t*>(&c) + kDcTailOff, kDcTailLen);
        dc_cache_off_ = dc.off;
        dc_cache_valid_ = true;
        dc_cache_full_ = false;
        dc_off = dc.off;
    }
    VkBuffer vbufs[16];
    VkDeviceSize voffs[16];
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    if (use_compute_vs) {
        Frame& f = CurrentFrame();
        // 1) NV2A c[192] constants in f.upload (deduped via vsc_cache_)
        VkDeviceSize cs_vsc_off = 0;
        if (vsc_cache_valid_ && std::memcmp(vsc_cache_.data(), s.vsc.data(), sizeof(s.vsc)) == 0) {
            cs_vsc_off = vsc_cache_off_;
        } else {
            Alloc vc = Constants(s.vsc.data(), sizeof(s.vsc));
            std::memcpy(vsc_cache_.data(), s.vsc.data(), sizeof(s.vsc));
            vsc_cache_off_ = vc.off;
            vsc_cache_valid_ = true;
            cs_vsc_off = vc.off;
        }
        // 2) Fallback vattr[16] in f.upload (deduped via vattr_cache_)
        VkDeviceSize cs_vattr_off = 0;
        if (vattr_cache_valid_ && std::memcmp(vattr_cache_.data(), s.vattr.data(), sizeof(s.vattr)) == 0) {
            cs_vattr_off = vattr_cache_off_;
        } else {
            Alloc va = Upload(sizeof(s.vattr), 16);
            std::memcpy(va.cpu, s.vattr.data(), sizeof(s.vattr));
            std::memcpy(vattr_cache_.data(), s.vattr.data(), sizeof(s.vattr));
            vattr_cache_off_ = va.off;
            vattr_cache_valid_ = true;
            cs_vattr_off = va.off;
        }
        // 3) Upload raw guest vertex streams into f.upload (reusing vb_cache_ when in f.upload.buf)
        VkDeviceSize raw_voffs[16]{};
        for (uint32_t i = 0; i < raw_vs.buffer_count; ++i) {
            const VertexBuffer& b = raw_vs.buffers[i];
            bool is_temp = !a.vertices.empty() || (!a.gathered[i].empty() && b.src == a.gathered[i].data());
            if (!is_temp && b.src && b.bytes >= 64 && b.bytes <= kUploadSize / 4) {
                uint64_t head = 0, tail = 0;
                std::memcpy(&head, b.src, 8);
                std::memcpy(&tail, b.src + b.bytes - 8, 8);
                size_t slot_idx = ((reinterpret_cast<uintptr_t>(b.src) >> 4) ^ (b.bytes >> 3)) & 255u;
                VbCacheSlot& cs = vb_cache_[slot_idx];
                if (cs.gen == vb_cache_gen_ && cs.buf == f.upload.buf && cs.src == b.src &&
                    cs.bytes == b.bytes && cs.head == head && cs.tail == tail) {
                    raw_voffs[i] = cs.off;
                    continue;
                }
                Alloc v = Upload(b.bytes, 16);
                std::memcpy(v.cpu, b.src, b.bytes);
                cs = {b.src, b.bytes, head, tail, v.buf, v.off, vb_cache_gen_};
                raw_voffs[i] = v.off;
            } else {
                Alloc v = Upload(std::max<uint32_t>(b.bytes, 4u), 16);
                if (b.src && b.bytes) std::memcpy(v.cpu, b.src, b.bytes);
                raw_voffs[i] = v.off;
            }
        }
        // 4) Per-draw attribute base offsets & strides (128 bytes in f.upload)
        compute_vs::DrawMeta meta{};
        for (int r = 0; r < 16; ++r) {
            if (!((raw_vs.regs >> r) & 1u)) continue;
            const VertexElement& el = raw_vs.elements[r];
            meta.base_off[r] = uint32_t(raw_voffs[el.buffer] + el.offset);
            meta.stride[r] = raw_vs.buffers[el.buffer].stride;
        }
        Alloc ma = Upload(sizeof(meta), 16);
        std::memcpy(ma.cpu, &meta, sizeof(meta));
        // 5) Sub-allocate GPU-local output slice in f.cs_out and dispatch Compute in f.upload_cb
        const VkDeviceSize out_off = f.cs_out_used;
        f.cs_out_used += cs_out_align;
        if (!f.upload_begun) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            CheckGpu(vkBeginCommandBuffer(f.upload_cb, &bi), "begin compute uploads");
            f.upload_begun = true;
        }
        if (cs_pipe != bound_cs_pipe_) {
            vkCmdBindPipeline(f.upload_cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pipe);
            bound_cs_pipe_ = cs_pipe;
        }
        if (!f.cs_dispatched) {
            vkCmdBindDescriptorSets(f.upload_cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pipe_layout_,
                                    0, 1, &f.cs_set, 0, nullptr);
        }
        const compute_vs::PushConstants pc{
            raw_vs.vertex_count, uint32_t(out_off), uint32_t(cs_vsc_off),
            uint32_t(cs_vattr_off), uint32_t(ma.off), 0u};
        vkCmdPushConstants(f.upload_cb, cs_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(f.upload_cb, (raw_vs.vertex_count + 63u) / 64u, 1u, 1u);
        f.cs_dispatched = true;
        vbufs[0] = f.cs_out.buf;
        voffs[0] = out_off;
    } else if (sh.neon_vs) {
        Alloc v = Upload(std::max<uint32_t>(compat_out_bytes, 16u), 16);
        if (!v.cpu) return;
        nv2a_neon_.TransformInto(s, raw_vs.buffers, raw_vs.elements, raw_vs.regs, raw_vs.decode,
                                 raw_vs.vertex_count, reinterpret_cast<float*>(v.cpu));
        vbufs[0] = v.buf;
        voffs[0] = v.off;
    } else
#endif
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        bool is_temp = !a.vertices.empty() || (!a.gathered[i].empty() && b.src == a.gathered[i].data()) || sh.neon_vs;
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
        is_temp |= !b.revision;
        if (!is_temp && LookupOrCacheStaticGeo(b, vbufs[i], voffs[i])) {
            continue;
        }
#endif
        if (!is_temp && b.src && b.bytes >= 64 && b.bytes <= kUploadSize / 4) {
            uint64_t head = 0, tail = 0;
            std::memcpy(&head, b.src, 8);
            std::memcpy(&tail, b.src + b.bytes - 8, 8);
            size_t slot_idx = ((reinterpret_cast<uintptr_t>(b.src) >> 4) ^ (b.bytes >> 3)) & 255u;
            VbCacheSlot& cs = vb_cache_[slot_idx];
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
            if (cs.revision != b.revision) cs.gen = 0;
#endif
            if (cs.gen == vb_cache_gen_ && cs.src == b.src && cs.bytes == b.bytes && cs.head == head && cs.tail == tail) {
                vbufs[i] = cs.buf;
                voffs[i] = cs.off;
                continue;
            }
            Alloc v = Upload(b.bytes, 16);
            std::memcpy(v.cpu, b.src, b.bytes);
            cs = {b.src, b.bytes, head, tail, v.buf, v.off, vb_cache_gen_};
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
            cs.revision = b.revision;
#endif
            vbufs[i] = v.buf;
            voffs[i] = v.off;
        } else {
            Alloc v = Upload(std::max<uint32_t>(b.bytes, 4), 16);
            if (b.src && b.bytes) std::memcpy(v.cpu, b.src, b.bytes);
            vbufs[i] = v.buf;
            voffs[i] = v.off;
        }
    }
    Alloc ib{};
    if (a.index_count) {
        // The queue snapshots indices into recycled Batch::bytes. Neither that
        // address nor Assemble's scratch list identifies a persistent guest IB.
        const VkDeviceSize ibytes = VkDeviceSize(a.index_count) * (a.index16 ? 2 : 4);
        ib = Upload(ibytes, 4);
        if (!ib.cpu) return;
        std::memcpy(ib.cpu, a.index_src, ibytes);
    }
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
    bool clamp = false;
#else
    bool clamp = (!a.pretransformed && a.vertex_count > 32) ? false : (AnyStageWraps(s) && UnitTexcoords(a));
#endif
    VkSampler samplers[4];
    for (int i = 0; i < 4; i++)
        samplers[i] = (((stages.active_mask >> i) & 1u) && s.textures[size_t(i)]) ? StageSampler(s, i, stages, clamp) : point_;
    VkDescriptorSet set = Set(stages.view, samplers);
    if (!set) return;

    // the rendering
    const bool depth_writes = draw_ds_ && (k.zwrite || k.sten);
    BeginRender(draw_rt_ ? &draw_rt_->img : nullptr, draw_ds_ ? &draw_ds_->img : nullptr, depth_writes);
    if (draw_rt_) draw_rt_->drawn = true;
    if (draw_ds_ && want_ds) draw_ds_->drawn = true;
    if (pipe != bound_pipe_) {
        vkCmdBindPipeline(Cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        bound_pipe_ = pipe;
    }
    BindSet(set, vc_off, dc_off);
    Target& bt = draw_rt_ ? *draw_rt_ : *draw_ds_;
    float W = float(bt.w), H = float(bt.h);
    SetViewport(0, 0, W, H);
    float sc = W / size.w;
    auto map_x = [&](float gx) -> int32_t {
        if (c.ext[0] > 0.0f && c.ext[0] < 0.999f) {
            float half = float(size.w) * 0.5f;
            return int32_t(std::lround((half + (gx - half) * c.ext[0]) * sc));
        }
        return int32_t(gx * sc);
    };
    bool full_vp_x = (s.viewport.x == 0 && s.viewport.w >= size.w);
    int32_t x0 = full_vp_x ? 0 : map_x(float(s.viewport.x));
    int32_t y0 = int32_t(s.viewport.y * sc);
    int32_t x1 = full_vp_x ? int32_t(W) : map_x(float(s.viewport.x + s.viewport.w));
    int32_t y1 = int32_t((s.viewport.y + s.viewport.h) * sc);
    if (s.scissor_count) {
        bool full_sc_x = (s.scissors[0] <= 0 && s.scissors[2] >= int32_t(size.w));
        x0 = std::max(x0, full_sc_x ? 0 : map_x(float(s.scissors[0])));
        y0 = std::max(y0, int32_t(s.scissors[1] * sc));
        x1 = std::min(x1, full_sc_x ? int32_t(W) : map_x(float(s.scissors[2])));
        y1 = std::min(y1, int32_t(s.scissors[3] * sc));
    }
    SetScissor(std::clamp(x0, 0, int32_t(W)), std::clamp(y0, 0, int32_t(H)), std::clamp(x1, 0, int32_t(W)),
               std::clamp(y1, 0, int32_t(H)));
    uint32_t blend_argb = SimpleState(s, kMBlendColor);
    if (!bound_blend_valid_ || blend_argb != bound_blend_) {
        float bf[4];
        Color(blend_argb, bf);
        vkCmdSetBlendConstants(Cb(), bf);
        bound_blend_ = blend_argb;
        bound_blend_valid_ = true;
    }
    uint32_t sref = SimpleState(s, kMStencilRef) & 0xFF;
    if (!bound_stencil_valid_ || sref != bound_stencil_) {
        vkCmdSetStencilReference(Cb(), VK_STENCIL_FACE_FRONT_AND_BACK, sref);
        bound_stencil_ = sref;
        bound_stencil_valid_ = true;
    }
    if (dyn_state13_) {
        VkCommandBuffer cb = Cb();
        const bool first = !bound_dyn_valid_;
        if (first || k.topo != bound_topology_) {
            cmd_set_topology_(cb, PrimitiveTopology(k.topo));
            bound_topology_ = k.topo;
        }
        if (first || k.cull != bound_cull_) {
            cmd_set_cull_mode_(cb, k.cull ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE);
            bound_cull_ = k.cull;
        }
        if (first || k.ccw != bound_ccw_) {
            cmd_set_front_face_(cb, k.ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);
            bound_ccw_ = k.ccw;
        }
        if (first || k.zen != bound_zen_) {
            cmd_set_depth_test_enable_(cb, k.zen ? VK_TRUE : VK_FALSE);
            bound_zen_ = k.zen;
        }
        if (first || k.zwrite != bound_zwrite_) {
            cmd_set_depth_write_enable_(cb, k.zwrite ? VK_TRUE : VK_FALSE);
            bound_zwrite_ = k.zwrite;
        }
        if (first || k.zfunc != bound_zfunc_) {
            cmd_set_depth_compare_op_(cb, Cmp(k.zfunc));
            bound_zfunc_ = k.zfunc;
        }
        if (first || k.sten != bound_sten_) {
            cmd_set_stencil_test_enable_(cb, k.sten ? VK_TRUE : VK_FALSE);
            bound_sten_ = k.sten;
        }
        if (first || k.sfail != bound_sfail_ || k.spass != bound_spass_ || k.szfail != bound_szfail_ || k.sfunc != bound_sfunc_) {
            cmd_set_stencil_op_(cb, VK_STENCIL_FACE_FRONT_AND_BACK, StencilOp(k.sfail), StencilOp(k.spass), StencilOp(k.szfail), Cmp(k.sfunc));
            bound_sfail_ = k.sfail;
            bound_spass_ = k.spass;
            bound_szfail_ = k.szfail;
            bound_sfunc_ = k.sfunc;
        }
        if (first || k.smask != bound_smask_) {
            vkCmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, k.smask);
            bound_smask_ = k.smask;
        }
        if (first || k.swmask != bound_swmask_) {
            vkCmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, k.swmask);
            bound_swmask_ = k.swmask;
        }
        const bool zbias_en = (k.zbias != 0 || k.zslope != 0.0f);
        if (first || zbias_en != bound_zbias_en_) {
            cmd_set_depth_bias_enable_(cb, zbias_en ? VK_TRUE : VK_FALSE);
            bound_zbias_en_ = zbias_en;
        }
        if (first || (zbias_en && (k.zbias != bound_zbias_ || k.zslope != bound_zslope_))) {
            vkCmdSetDepthBias(cb, float(k.zbias), 0.0f, k.zslope);
            bound_zbias_ = k.zbias;
            bound_zslope_ = k.zslope;
        }
        bound_dyn_valid_ = true;
    }
    if (a.buffer_count) {
        if (dyn_state13_) {
            VkDeviceSize vstrides[16];
            bool vb_same = (a.buffer_count == bound_vb_count_);
            for (uint32_t i = 0; i < a.buffer_count; i++) {
                vstrides[i] = k.strides[i];
                if (vb_same && (vbufs[i] != bound_vbufs_[i] || voffs[i] != bound_voffs_[i] || vstrides[i] != bound_vstrides_[i])) {
                    vb_same = false;
                }
            }
            if (!vb_same) {
                cmd_bind_vertex_buffers2_(Cb(), 0, a.buffer_count, vbufs, voffs, nullptr, vstrides);
                bound_vb_count_ = a.buffer_count;
                for (uint32_t i = 0; i < a.buffer_count; i++) {
                    bound_vbufs_[i] = vbufs[i];
                    bound_voffs_[i] = voffs[i];
                    bound_vstrides_[i] = vstrides[i];
                }
            }
        } else {
            bool vb_same = (a.buffer_count == bound_vb_count_);
            for (uint32_t i = 0; i < a.buffer_count && vb_same; i++) {
                if (vbufs[i] != bound_vbufs_[i] || voffs[i] != bound_voffs_[i]) vb_same = false;
            }
            if (!vb_same) {
                vkCmdBindVertexBuffers(Cb(), 0, a.buffer_count, vbufs, voffs);
                bound_vb_count_ = a.buffer_count;
                for (uint32_t i = 0; i < a.buffer_count; i++) {
                    bound_vbufs_[i] = vbufs[i];
                    bound_voffs_[i] = voffs[i];
                }
            }
        }
    }
    if (a.index_count) {
        VkIndexType itype = a.index16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
        if (ib.buf != bound_ib_ || ib.off != bound_ib_off_ || itype != bound_ib_type_) {
            vkCmdBindIndexBuffer(Cb(), ib.buf, ib.off, itype);
            bound_ib_ = ib.buf;
            bound_ib_off_ = ib.off;
            bound_ib_type_ = itype;
        }
        vkCmdDrawIndexed(Cb(), a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        vkCmdDraw(Cb(), a.draw_count, 1, 0, 0);
    }
    gpu::g_perf_draws.fetch_add(1, std::memory_order_relaxed);
#ifdef SH_GAME_SH2
    if (sh2::trace::gpu.recording) {
        auto& batch = sh2::trace::gpu.current;
        sh2::trace::gpu.Record({k.vs, k.ps, batch.draws + 1, batch.passes, draw_rt_ ? draw_rt_->data : 0u,
                                draw_ds_ ? draw_ds_->data : 0u, bt.w, bt.h, prim, a.vertex_count, a.index_count,
                                stages.active_mask, uint32_t(stages.fmt[0]), stages.tex_w[0], stages.tex_h[0],
                                a.base_vertex, k.blend, k.wmask, k.zwrite});
    }
#endif
}

VkRect2D ScaledRect(const Target& t, int x0, int y0, int x1, int y1) {
    float sc = float(t.w) / t.gw;
    int32_t l = std::clamp(int32_t(x0 * sc), 0, int32_t(t.w)), tp = std::clamp(int32_t(y0 * sc), 0, int32_t(t.h));
    int32_t r = std::clamp(int32_t(x1 * sc), 0, int32_t(t.w)), b = std::clamp(int32_t(y1 * sc), 0, int32_t(t.h));
    return {{l, tp}, {uint32_t(std::max(r - l, 0)), uint32_t(std::max(b - tp, 0))}};
}

void VulkanBackend::ClearTarget(Target& t, const State& s, uint32_t count, const uint8_t* rects, uint32_t flags,
                                uint32_t color, float z, uint32_t stencil) {
    VkClearRect stack_rs[8];
    std::vector<VkClearRect> heap_rs;
    uint32_t rs_count = 0;
    auto add = [&](const VkRect2D& r) {
        if (!r.extent.width || !r.extent.height) return;
        if (rs_count < 8 && heap_rs.empty()) {
            stack_rs[rs_count++] = {r, 0, 1};
        } else {
            if (heap_rs.empty()) heap_rs.assign(stack_rs, stack_rs + rs_count);
            heap_rs.push_back({r, 0, 1});
            rs_count = uint32_t(heap_rs.size());
        }
    };
    if (count && rects) {
        for (uint32_t i = 0; i < count; i++) {
            int32_t r[4];
            std::memcpy(r, rects + size_t(i) * sizeof(r), sizeof(r));
            add(ScaledRect(t, r[0], r[1], r[2], r[3]));
        }
    } else {
        const auto& v = s.viewport;
        add(ScaledRect(t, int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h)));
    }
    t.drawn = true;
    if (rs_count == 0) return;
    const VkClearRect* rs_ptr = heap_rs.empty() ? stack_rs : heap_rs.data();
    VkClearAttachment ca{};
    if (t.depth) {
        ca.aspectMask = ((flags & kClearZ) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                        ((flags & kClearStencil) && t.img.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        if (!ca.aspectMask) return;
        ca.clearValue.depthStencil = {std::clamp(z, 0.0f, 1.0f), stencil & 0xFF};
        // The depth image may be larger than the color render area. Its clear
        // rectangles are in depth coordinates and must fit the current pass.
        if (!rendering_ || rend_depth_ != &t.img || rend_depth_ro_ ||
            (rend_color_ && (rend_color_->w < t.w || rend_color_->h < t.h)))
            BeginRender(nullptr, &t.img, true);
    } else {
        // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        if ((!count || !rects) && s.viewport.x == 0 && s.viewport.y == 0 &&
            s.viewport.w >= t.gw && s.viewport.h >= t.gh) {
            t.sides = presents_;
        }
        ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        Color(color, ca.clearValue.color.float32);
        if (!(rendering_ && rend_color_ == &t.img)) BeginRender(&t.img, nullptr);
    }
    vkCmdClearAttachments(Cb(), 1, &ca, rs_count, rs_ptr);
}

void VulkanBackend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                          float z, uint32_t stencil) {
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;

    // Clear compatible attachments in place rather than spilling the tile.
    if (rendering_ && (rt || ds) && (!rt || rend_color_ == &rt->img) &&
        (!ds || (rend_depth_ == &ds->img && !rend_depth_ro_))) {
        // Keep color-only and combined clears in the same tile pass too.
        // ClearTarget reopens a pass if a pending CPU upload ended it.
        if (rt) ClearTarget(*rt, s, count, rects, flags, color, z, stencil);
        if (ds) ClearTarget(*ds, s, count, rects, flags, color, z, stencil);
        return;
    }

    // Mobile TBDR optimization: full-target clears use VK_ATTACHMENT_LOAD_OP_CLEAR in a single combined pass
    // instead of splitting color & depth into separate LOAD_OP_LOAD passes (saves 3x tile load/store on Mali).
    if (!count || !rects) {
        Target* ref = rt ? rt : ds;
        if (ref) {
            const auto& v = s.viewport;
            bool full_vp = (v.x == 0 && v.y == 0 && v.w >= ref->gw && v.h >= ref->gh);
            Target* keep_rt = rt;
            if (!keep_rt && ds && s.rt.header) {
                Target* cur_rt = FindTarget(s.rt, false);
                if (cur_rt && cur_rt->w == ds->w && cur_rt->h == ds->h) keep_rt = cur_rt;
            }
            bool same_dims = (!keep_rt || !ds || (keep_rt->w == ds->w && keep_rt->h == ds->h));
            if (full_vp && same_dims) {
                if (rt && LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
                float rgba[4] = {};
                Color(color, rgba);
                bool cz = ds && (flags & kClearZ) != 0;
                bool cs = ds && (flags & kClearStencil) != 0 && ds->img.stencil;
                BeginRenderClear(keep_rt ? &keep_rt->img : nullptr, ds ? &ds->img : nullptr,
                                 rt != nullptr, cz, cs, rgba, std::clamp(z, 0.0f, 1.0f), stencil & 0xFF);
                if (rt) {
                    rt->drawn = true;
                    rt->sides = presents_;
                }
                if (ds) ds->drawn = true;
                return;
            }
        }
    }

    for (Target* t : {rt, ds})
        if (t) ClearTarget(*t, s, count, rects, flags, color, z, stencil);
}

void VulkanBackend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                         uint32_t dst_points) {
    Target* src_t = FindTarget(src, false);
    // pixels the CPU made: the copy happens in memory, textures and targets pick it up from there
    if (!src_t || !src_t->drawn) {
        if (!CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            LOG_FIRST(8, "vulkan: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Target* dst_t = EnsureTarget(dst, false);
    src_t = FindTarget(src, false);
    if (!dst_t || !src_t || src_t == dst_t) return;
    Transition(src_t->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    Transition(dst_t->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    float dst_scale = float(dst_t->w) / dst_t->gw;
    bool listed = count && src_rects;
    uint32_t n = listed ? count : 1;
    std::vector<VkImageCopy> regions;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t l = 0, t = 0, r = std::min(src_t->w, dst_t->w), b = std::min(src_t->h, dst_t->h), dx = 0, dy = 0;
        if (listed) {
            GuestRect g = ReadGuestRect(src_rects, i);
            l = ScaleUnsigned(g.left, dst_scale);
            t = ScaleUnsigned(g.top, dst_scale);
            r = std::min(ScaleUnsigned(g.right, dst_scale), src_t->w);
            b = std::min(ScaleUnsigned(g.bottom, dst_scale), src_t->h);
            dx = l;
            dy = t;
            if (dst_points) {
                int32_t px, py;
                ReadGuestPoint(dst_points, i, px, py);
                dx = ScaleUnsigned(px, dst_scale);
                dy = ScaleUnsigned(py, dst_scale);
            }
        }
        if (r <= l || b <= t || dx >= dst_t->w || dy >= dst_t->h) continue;
        r = std::min(r, l + dst_t->w - dx);
        b = std::min(b, t + dst_t->h - dy);
        regions.push_back({{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           {int32_t(l), int32_t(t), 0},
                           {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           {int32_t(dx), int32_t(dy), 0},
                           {r - l, b - t, 1}});
    }
    if (!regions.empty())
        vkCmdCopyImage(Cb(), src_t->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_t->img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(regions.size()), regions.data());
    dst_t->drawn = true;
}

// ---- read-backs

void VulkanBackend::Sync(uint32_t data, uint32_t) {
    auto it = targets_.find(ColorTargetKey(data));
    if (it == targets_.end() || !it->second.drawn) return;
    Target& t = it->second;
    Image down;
    Image* src = CopySource(t, down);
    std::vector<uint8_t> px;
    bool ok = src && ReadBack(*src, t.gw, t.gh, px);
    Destroy(down);  // ReadBack waited for the GPU
    if (!ok) return;
    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
}

void VulkanBackend::SyncLate(uint32_t data) {
    if (!DeliverLate(data)) Sync(data, 0);
    RecordLate(data);
}

bool VulkanBackend::DeliverLate(uint32_t data) {
    std::lock_guard lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    uint64_t done = Completed(), now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; i++) {
        bool finished = l.fence[i] && l.fence[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        if (finished && recent && (best < 0 || l.fence[i] > l.fence[best])) best = i;
    }
    if (best < 0) return false;
    if (l.fence[best] > l.delivered) {
        const uint8_t* p = l.rb[best].mem.map;
        uint32_t pitch = GuestPitch(l.gw);
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, p + size_t(y) * l.gw * 4, l.gw * 4);
        l.delivered = l.fence[best];
    }
    return true;
}

void VulkanBackend::RecordLate(uint32_t data) {
    auto it = targets_.find(ColorTargetKey(data));
    if (it == targets_.end()) return;
    Target& t = it->second;
    t.sig = MemSig(t.data, t.bytes);
    t.read.clear();
    std::lock_guard lock(late_lock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) {
        for (Buffer& b : l.rb) Retire(b);
        Retire(l.down);
        l = Late{};
        l.gw = t.gw;
        l.gh = t.gh;
    }
    uint32_t slot = l.next;
    if (l.fence[slot] > Completed()) return;
    Image* src = CopySource(t, l.down);
    if (!src) return;
    if (!l.rb[slot].buf && !CreateBuffer(l.rb[slot], VkDeviceSize(t.gw) * t.gh * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))
        return;
    EndRender();
    VkBufferImageCopy c{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {t.gw, t.gh, 1}};
    vkCmdCopyImageToBuffer(Cb(), src->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, l.rb[slot].buf, 1, &c);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(Cb(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    l.fence[slot] = value_ + 1;  // the next Submit carries it
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

// ---- present

// SUBOPTIMAL still owns a usable image. Android may keep returning it when
// the driver only accepts identity pre-rotation. Compare physical transforms,
// not the fallback we requested, and bound synchronous surface queries.
void VulkanBackend::CheckSurfaceTransform() {
    const auto now = std::chrono::steady_clock::now();
    if (swap_stale_ || now < next_transform_check_) return;
    next_transform_check_ = now + std::chrono::milliseconds(250);
    VkSurfaceCapabilitiesKHR caps{};
    const auto r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd_, surface_, &caps);
    if (r == VK_ERROR_SURFACE_LOST_KHR) surface_lost_ = true;
    if (r == VK_SUCCESS && caps.currentTransform != surface_transform_) swap_stale_ = true;
}

// Keep the recorded frame during window replacement. A failed acquire has not
// signalled the frame's binary semaphore, so retry it after resume.
bool VulkanBackend::AcquireImage(uint32_t& index) {
    unsigned retries = 0;
    for (;;) {
        if (!br::host::Foreground()) {
            retries = 0;
            SDL_Delay(50);
            continue;
        }
        if (TryAcquireImage(index)) return true;
        if (!br::host::Foreground()) continue;
        if (surface_ && swap_ && !surface_lost_ && !swap_stale_) return false;  // ordinary timeout
        if (++retries > 250) StopRenderer(VK_ERROR_SURFACE_LOST_KHR, "restore window");
        SDL_Delay(20);
    }
}

bool VulkanBackend::TryAcquireImage(uint32_t& index) {
    if (!surface_ || surface_lost_ || br::host::SurfaceEpoch() != surface_epoch_) {
        if (surface_) {
            LOGI("vulkan: new surface (%s)", surface_lost_ ? "lost" : "new window");
            if (pipelines_.size() > saved_.pipelines) SavePipelineCache(true);
        }
        if (swap_) CheckGpu(vkQueueWaitIdle(queue_), "idle before surface release");
        DestroySwapchain();
        if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
        if (!CreateSurface()) return false;
        swap_stale_ = true;
    }
    // Avoid calling vkGetPhysicalDeviceSurfaceCapabilitiesKHR() every frame: on Android it triggers a
    // synchronous SurfaceFlinger Binder IPC roundtrip that causes random 8-25ms frame-pacing spikes!
    // Check local SDL window dimensions instead; vkAcquireNextImageKHR reports OUT_OF_DATE on resize.
    int w = 0, h = 0;
    br::host::WindowPixels(w, h);
    if (!swap_ || swap_stale_ || (w > 0 && h > 0 && (w != last_win_w_ || h != last_win_h_)) ||
        app::Get().vsync != vsync_) {
        if (!CreateSwapchain()) return false;
    }
    // a bounded wait: a window Android is taking away may never hand an image back
    constexpr uint64_t kAcquireTimeout = 500'000'000;
    for (int tries = 0; tries < 2; tries++) {
        VkResult r = vkAcquireNextImageKHR(dev_, swap_, kAcquireTimeout, CurrentFrame().acquire, VK_NULL_HANDLE, &index);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            acquire_timeouts_ = 0;
            if (r == VK_SUBOPTIMAL_KHR) CheckSurfaceTransform();
            return true;
        }
        if (r == VK_TIMEOUT || r == VK_NOT_READY) {
            if (!br::host::Foreground()) return false;
            if (++acquire_timeouts_ == 3) {
                LOGR("vulkan: three foreground acquire timeouts, frame=%llu", (unsigned long long)presents_);
#ifdef SH_GAME_SH4
                // Recover once if the Android producer stops returning buffers.
                // Preserve the user's vsync setting and avoid a rebuild loop.
                if (!fifo_fallback_ && profile_.kind == br::gpu_profile::Kind::MaliLegacy) {
                    fifo_fallback_ = true;
                    swap_stale_ = true;
                }
#endif
            }
            return false;
        }
        if (r == VK_ERROR_SURFACE_LOST_KHR) {
            surface_lost_ = true;
            return false;
        }
        if (r != VK_ERROR_OUT_OF_DATE_KHR) StopRenderer(r, "acquire image");
        swap_stale_ = true;
        if (!CreateSwapchain()) return false;
    }
    return false;
}

void VulkanBackend::DrawFrame(Target* t, uint32_t index) {
    EndRender();
    // Logical display dimensions (un-swapped when Android pre-rotation swaps physical swapchain W/H)
    const bool rot90 = (swap_transform_ == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
                        swap_transform_ == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR);
    float pw = float(swap_extent_.width), ph = float(swap_extent_.height);
    float lw = rot90 ? ph : pw;
    float lh = rot90 ? pw : ph;
    float aspect = br::host::DisplayAspect(lw / std::max(lh, 1.0f));
    float vw = std::min(lw, lh * aspect), vh = vw / aspect;
    float mx = (lw - vw) * 0.5f, my = (lh - vh) * 0.5f;
    // Physical letterbox viewport & 2x2 NDC pre-rotation matrix matching swap_transform_
    float vp_x = rot90 ? my : mx;
    float vp_y = rot90 ? mx : my;
    float vp_w = rot90 ? vh : vw;
    float vp_h = rot90 ? vw : vh;
    float c[20] = {0, 0, 1, 1, gamma_ ? 1.0f : 0.0f, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1};
    if (swap_transform_ == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR) {
        c[16] = 0.0f; c[17] = 1.0f; c[18] = -1.0f; c[19] = 0.0f;
    } else if (swap_transform_ == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR) {
        c[16] = -1.0f; c[17] = 0.0f; c[18] = 0.0f; c[19] = -1.0f;
    } else if (swap_transform_ == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR) {
        c[16] = 0.0f; c[17] = -1.0f; c[18] = 1.0f; c[19] = 0.0f;
    }
    const auto& cfg = br::config::Current();
    uint32_t filter = cfg.post_filter;
    bool fxaa = cfg.fxaa;
    bool post = t && (filter > 0 || fxaa);
    if (post) {
        c[8] = 1.0f / float(std::max(t->w, 1u));
        c[9] = 1.0f / float(std::max(t->h, 1u));
        c[10] = (filter == 4) ? float(std::max(t->w, 1u)) : float(t->gh ? t->gh : guest_h_);
        c[11] = float(std::max(t->h, 1u));
        c[12] = float(filter);
        c[13] = fxaa ? 1.0f : 0.0f;
    }
    // Constants may flush a full ring via Submit(true, false). Only the final
    // submission waits for acquire, so record every swap image access after it.
    Alloc cbuf = Constants(c, sizeof(c));
    VkCommandBuffer cb = Cb();
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = swap_images_[index];
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
    const char* blit_src = post ? kPresentHlsl : (gamma_ ? kFastGammaBlitHlsl : kFastBlitHlsl);
    VkPipeline pipe = t ? FullScreenPipeline(blit_src, filter == 4 ? "psfsr" : "psmain", swap_fmt_, VK_FORMAT_UNDEFINED, false)
                        : VK_NULL_HANDLE;
    // A failed optional shader must not turn every present into a black clear.
    if (t && !pipe && blit_src != kFastBlitHlsl) {
        LOG_FIRST(1, "vulkan: present shader unavailable, using plain blit");
        pipe = FullScreenPipeline(kFastBlitHlsl, "psmain", swap_fmt_, VK_FORMAT_UNDEFINED, false);
    }
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (pipe) {
        Transition(t->img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        const VkImageView views[4] = {t->img.view, lut_.view, VK_NULL_HANDLE, VK_NULL_HANDLE};
        const VkSampler samplers[4] = {linear_, point_, point_, point_};
        set = Set(views, samplers);
        if (!set) pipe = VK_NULL_HANDLE;
    }
#ifdef SH_GAME_SH4
    if (!pipe || presents_ == 0 || presents_ == 120 || presents_ == 600) {
        LOG_FIRST(8, "SH4 present: frame=%llu source=%08X size=%ux%u drawn=%d filter=%u pipeline=%d set=%d image=%u",
                  (unsigned long long)presents_, t ? t->data : 0, t ? t->w : 0, t ? t->h : 0,
                  int(t && t->drawn), filter, int(pipe != VK_NULL_HANDLE), int(set != VK_NULL_HANDLE), index);
    }
#endif
    bool covers_all = pipe && (vw >= lw - 1.0f && vh >= lh - 1.0f);
    VkRenderingAttachmentInfoKHR ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    ca.imageView = swap_views_[index];
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = covers_all ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0, 0, 0, 1}};
    VkRenderingInfoKHR ri{VK_STRUCTURE_TYPE_RENDERING_INFO_KHR};
    ri.renderArea = {{0, 0}, swap_extent_};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    if (dynamic_) {
        begin_rendering_(cb, &ri);
    } else {
        VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        bi.renderPass = Pass(swap_fmt_, VK_FORMAT_UNDEFINED, covers_all ? 8u : 1u);
        bi.framebuffer = Framebuffer(swap_fmt_, VK_FORMAT_UNDEFINED, swap_views_[index], VK_NULL_HANDLE,
                                     swap_extent_.width, swap_extent_.height);
        bi.renderArea = ri.renderArea;
        bi.clearValueCount = covers_all ? 0u : 1u;
        bi.pClearValues = covers_all ? nullptr : &ca.clearValue;
        vkCmdBeginRenderPass(cb, &bi, VK_SUBPASS_CONTENTS_INLINE);
    }
    if (pipe) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        BindSet(set, cbuf.off, cbuf.off);
        SetViewport(vp_x, vp_y, vp_w, vp_h);
        SetScissor(0, 0, int32_t(pw), int32_t(ph));
        vkCmdDraw(cb, 3, 1, 0, 0);
    }
    RenderUi();
    if (dynamic_)
        end_rendering_(cb);
    else
        vkCmdEndRenderPass(cb);
    b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = 0;
    b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &b);
}

void VulkanBackend::RenderUi() {}

void VulkanBackend::UploadGammaRamp() {
    ramp_dirty_ = false;
    Alloc a = Upload(256 * 4, 16);
    bool identity = true;
    auto lift = [](uint8_t v) -> uint8_t {
#if !defined(SH_GAME_CHAOS)
        // Gentle shadow-friendly gamma lift (CRT -> mobile IPS/OLED) for SH2/SH3/SH4:
        // preserves pure black (0->0) and white (255->255) without washing out horror corridors.
        if (v == 0 || v == 255) return v;
        float f = std::pow(float(v) / 255.0f, 0.86f);
        return uint8_t(std::clamp(int(std::lround(f * 255.0f)), 0, 255));
#else
        return v;
#endif
    };
    for (int i = 0; i < 256; i++) {
        uint8_t* p = a.cpu + i * 4;
        uint8_t r = lift(ramp_[i]);
        uint8_t g = lift(ramp_[256 + i]);
        uint8_t b = lift(ramp_[512 + i]);
        p[0] = b;
        p[1] = g;
        p[2] = r;
        p[3] = 255;
        identity &= r == i && g == i && b == i;
    }
    gamma_ = !identity;
    Transition(lut_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {256, 1, 1}};
    vkCmdCopyBufferToImage(Cb(), a.buf, lut_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

// textures kept by count and by bytes: without BC (PowerVR, Mali) DXT is decoded to BGRA, 4 to 8 times its size, and a
// thousand of those ran a phone out of memory within minutes (#17)
void VulkanBackend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 120;
    constexpr size_t kTexturesKept = 1280;  // keep recent room/camera textures resident to avoid CPU DXT re-decode hitches
    constexpr uint64_t kIdleFrames = 1800;  // 30s grace window before evicting unused textures
    if (presents_ % kSweepEvery != 0) return;
    VkDeviceSize textureBudget = 320ull << 20;
    if (memory_budget_) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 heaps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &budget};
        vkGetPhysicalDeviceMemoryProperties2(pd_, &heaps);
        for (uint32_t i = 0; i < heaps.memoryProperties.memoryHeapCount; ++i) {
            if (!(heaps.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
            const auto limit = budget.heapBudget[i];
            if (!limit) continue;
            // Shared RAM pressure: age out cold images, never active room textures.
            if (budget.heapUsage[i] >= limit - limit / 8) {
                textureBudget = 128ull << 20;
                LOG_FIRST(4, "vulkan: low heap headroom, reducing cold texture cache");
            }
        }
    }
    VkDeviceSize bytes = 0;
    for (const auto& [key, t] : textures_) bytes += t.img.mem.size;
    if (textures_.size() <= kTexturesKept && bytes <= textureBudget) return;
    std::vector<std::pair<uint64_t, uint64_t>> lru;  // last frame drawn, key
    bool erased = false;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + kIdleFrames < presents_) {
            bytes -= it->second.img.mem.size;
            Retire(it->second.img);
            it = textures_.erase(it);
            erased = true;
        } else {
            lru.push_back({it->second.frame, it->first});
            ++it;
        }
    }
    if (bytes <= textureBudget) {
        if (erased) tex_fast_.fill({});
        return;
    }
    // still over: the least recently drawn go, but none drawn in the last second; those are made again when drawn
    std::sort(lru.begin(), lru.end());
    for (const auto& [frame, key] : lru) {
        if (bytes <= textureBudget || frame + kSweepEvery >= presents_) break;
        auto it = textures_.find(key);
        bytes -= it->second.img.mem.size;
        Retire(it->second.img);
        textures_.erase(it);
        erased = true;
    }
    if (erased) tex_fast_.fill({});
}

void VulkanBackend::ApplySettings() {
    float want = app::RenderScale(guest_h_);
    if (std::fabs(want - scale_) <= 1e-4f) return;
    Submit(true, false);
    for (auto& [key, t] : targets_) {
        Retire(t.img);
        Retire(t.fb);
    }
    targets_.clear();
    target_bloom_ = 0;
    draw_rt_ = draw_ds_ = nullptr;
#if defined(SH_GAME_SH3_PC)
    sh3_max_rt_h_ = 0;
#endif
    scale_ = want;
    LOGI("vulkan: settings applied (scale=%.3f)", scale_);
}

void VulkanBackend::SavePipelineCache(bool force, bool recipes_only) {
    const auto& dir = br::storage::Paths().shader_cache;
    if (dir.empty()) return;
    if (cache_write_.valid()) {
        if (cache_write_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        saved_ = cache_write_.get();
    }
    const bool dirty = history_.size() != saved_.recipes;
    const bool driver_dirty = pipelines_.size() > saved_.pipelines;
    if (!dirty && (recipes_only || !driver_dirty)) return;

    // Vulkan cache access stays on the owning thread. Only immutable copies
    // go to the single file writer; it never touches the device or backend.
    size_t size = 0;
    std::vector<char> blob;
    // A driver may replace entries without changing the blob length. Save
    // changed content on the slower checkpoint, not on each recipe update.
    bool queried = !recipes_only && (force || driver_dirty) &&
                   vkGetPipelineCacheData(dev_, cache_, &size, nullptr) == VK_SUCCESS;
    if (queried && size) {
        blob.resize(size);
        queried = vkGetPipelineCacheData(dev_, cache_, &size, blob.data()) == VK_SUCCESS;
        blob.resize(queried ? size : 0);
    }
    if (!dirty && blob.empty()) {
        if (queried) saved_.pipelines = pipelines_.size();
        return;
    }
    cache_write_ = std::async(std::launch::async, [path = HistoryPath(), driver = dir / "pipelines.bin",
            keys = dirty ? history_ : std::vector<PsoKey>{}, blob = std::move(blob),
            count = pipelines_.size(), queried, progress = saved_]() mutable {
        auto write = [](const std::filesystem::path& dest, const void* data, size_t bytes, bool checksum) {
            auto tmp = dest;
            tmp += ".tmp";
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (checksum) {
                const uint64_t hash = FastKeyHash(data, bytes);
                out.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
            }
            out.write(static_cast<const char*>(data), std::streamsize(bytes));
            out.close();
            std::error_code ec;
            if (out) std::filesystem::rename(tmp, dest, ec);
            return out && !ec;
        };
        if (!keys.empty() && write(path, keys.data(), keys.size() * sizeof(PsoKey), true))
            progress.recipes = keys.size();
        if (queried && (blob.empty() || write(driver, blob.data(), blob.size(), false))) {
            progress.pipelines = count;
        }
        return progress;
    });
}

void VulkanBackend::Present(const Surface& front) {
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
    if (ramp_dirty_) UploadGammaRamp();
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
    const bool want_probe = (vk11_vs_mode_ == Vk11VsMode::Probing) ||
                            (vk11_vs_mode_ == Vk11VsMode::ComputeGpu && cs_probing_);
    const uint32_t probe_min_vs = (vk11_vs_mode_ == Vk11VsMode::ComputeGpu) ? 4u : 40u;
    if (mali11_compat_ && want_probe && frame_world_vs_ >= probe_min_vs && !frame_has_video_ &&
        t && t->img.image && t->w >= 64 && t->h >= 64) {
        Frame& cur = CurrentFrame();
        if (!cur.probe_buf.buf) {
            CreateBuffer(cur.probe_buf, 16u * 16u * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        }
        if (cur.probe_buf.buf) {
            EndRender();
            Transition(t->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy pc{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                 {int32_t(t->w / 2u - 8u), int32_t(t->h / 2u - 8u), 0}, {16u, 16u, 1u}};
            vkCmdCopyImageToBuffer(Cb(), t->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur.probe_buf.buf, 1, &pc);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(Cb(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            cur.probe_pending = true;
            cur.probe_world_vs = frame_world_vs_;
        }
    }
    frame_world_vs_ = 0;
    frame_has_video_ = false;
#endif
    uint32_t index = 0;
    auto at0 = std::chrono::steady_clock::now();
    const bool shown = AcquireImage(index);
    uint64_t acq_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - at0).count());
    if (shown) {
        present_index_ = index;
        DrawFrame(t, index);
    }
    Submit(false, shown);
    present_value_[presents_ % (kFrames + 1)].store(value_);
    if (shown) {
        auto pt0 = std::chrono::steady_clock::now();
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &swap_done_[index];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swap_;
        pi.pImageIndices = &index;
        VkResult r = vkQueuePresentKHR(queue_, &pi);
        if (r == VK_SUBOPTIMAL_KHR) CheckSurfaceTransform();
        acq_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - pt0).count());
        if (r == VK_ERROR_OUT_OF_DATE_KHR) swap_stale_ = true;
        else if (r == VK_ERROR_SURFACE_LOST_KHR) surface_lost_ = true;
        else if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) StopRenderer(r, "present");
    }
    gpu::g_perf_acq_ns.fetch_add(acq_ns, std::memory_order_relaxed);
    presents_++;
    overlays_.NextFrame(presents_, float(guest_w_), float(guest_h_));
    presents_seen_.store(presents_);
    frame_++;
    Frame& next = CurrentFrame();
    ResetFrame(next);
    CheckGpu(vkResetCommandPool(dev_, next.pool, 0), "reset frame commands");
    Begin();
    ReleaseOldTextures();
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
        if (time_bits_) g_gpu_load = float(std::min(100.0, gpu_ns_ / (el * 1e7)));
        gpu_ns_ = 0;
    }
    // Keep small startup recipes even when the game closes shortly after
    // entering a room. Query the driver much less often on the render thread.
    if (presents_ % 600 == 0 && draw_misses_) {
        LOGR("vulkan: guest PSO hits=%llu misses=%llu synchronous creation=%.2f ms",
             (unsigned long long)draw_hits_, (unsigned long long)draw_misses_, compile_us_ / 1000.0);
        draw_hits_ = draw_misses_ = compile_us_ = 0;
    }
    if (presents_ == 300 || presents_ % 600 == 0) SavePipelineCache(presents_ == 300);
    else if (presents_ % 60 == 0 && history_.size() != saved_.recipes) SavePipelineCache(false, true);
    ApplySettings();
}

// the slot is not reused before the caller's wait: the title runs at most one present ahead
void VulkanBackend::WaitGpuFrame(uint64_t n) { WaitValue(present_value_[n % (kFrames + 1)].load()); }

VulkanBackend* g_vulkan = nullptr;

}  // namespace

std::unique_ptr<Backend> CreateBackend() {
    auto backend = std::make_unique<VulkanBackend>();
    g_vulkan = backend.get();
    return backend;
}

void WaitGpuFrame(uint64_t n) {
    if (g_vulkan) g_vulkan->WaitGpuFrame(n);
}

}  // namespace gpu
