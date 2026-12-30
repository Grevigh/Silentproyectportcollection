#pragma once
// Fast O(1) BC1/BC2/BC3 (DXT1/DXT3/DXT5) -> Mobile Hardware ETC2/EAC Block Transcoder.
// On mobile GPUs without hardware BC decompression (ARM Mali, PowerVR, Stock Adreno without BC),
// transcoding DXT1 -> VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK (8 B/block = 0.5 B/px, 8x smaller than BGRA8)
// and DXT2/3/4/5 -> VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK (16 B/block = 1 B/px, 4x smaller than BGRA8)
// preserves exact 1:1 block dimensions while cutting VRAM usage and texture L2/DRAM bandwidth by 4x-8x.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#if (defined(SH_GAME_SH2) || defined(SH_GAME_SH4)) && (defined(__aarch64__) || defined(__ARM_NEON))
#include <arm_neon.h>
#define BR_ETC2_NEON 1
#else
#define BR_ETC2_NEON 0
#endif

namespace br::etc2 {

namespace detail {

static constexpr int kEtc1Mod[8][4] = {
    {  2,   8,  -2,   -8 },
    {  5,  17,  -5,  -17 },
    {  9,  29,  -9,  -29 },
    { 13,  42, -13,  -42 },
    { 18,  60, -18,  -60 },
    { 24,  80, -24,  -80 },
    { 33, 106, -33, -106 },
    { 47, 183, -47, -183 },
};

// ETC2 punchthrough (opaque=0) modifier table: index 2 = transparent black, index 1 = 0
static constexpr int kEtc2PtMod[8][4] = {
    {  0,   8, 0,   -8 },
    {  0,  17, 0,  -17 },
    {  0,  29, 0,  -29 },
    {  0,  42, 0,  -42 },
    {  0,  60, 0,  -60 },
    {  0,  80, 0,  -80 },
    {  0, 106, 0, -106 },
    {  0, 183, 0, -183 },
};

static constexpr int kEacMod[16][8] = {
    { -3, -6,  -9, -15, 2, 5, 8, 14 },
    { -3, -7, -10, -13, 2, 6, 9, 12 },
    { -2, -5,  -8, -13, 1, 4, 7, 12 },
    { -2, -4,  -6, -13, 1, 3, 5, 12 },
    { -3, -6,  -8, -12, 2, 5, 7, 11 },
    { -3, -7,  -9, -11, 2, 6, 8, 10 },
    { -4, -7,  -8, -11, 3, 6, 7, 10 },
    { -3, -5,  -8, -11, 2, 4, 7, 10 },
    { -2, -6,  -8, -10, 1, 5, 7,  9 },
    { -2, -5,  -8, -10, 1, 4, 7,  9 },
    { -2, -4,  -8, -10, 1, 3, 7,  9 },
    { -2, -5,  -7, -10, 1, 4, 6,  9 },
    { -3, -4,  -7, -10, 2, 3, 6,  9 },
    { -1, -2,  -3, -10, 0, 1, 2,  9 },
    { -4, -6,  -8,  -9, 3, 5, 7,  8 },
    { -3, -5,  -7,  -9, 2, 4, 6,  8 },
};

inline int Clamp8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }
inline int Ext4To8(int v) { v &= 15; return (v << 4) | v; }
inline int Ext5To8(int v) { v &= 31; return (v << 3) | (v >> 2); }
inline uint32_t Div3(uint32_t x) { return (x * 43691u) >> 17; }
inline uint32_t Div5(uint32_t x) { return (x * 13108u) >> 16; }
inline uint32_t Div7(uint32_t x) { return (x * 9363u) >> 16; }

inline void Unpack565(uint16_t c, uint8_t& r, uint8_t& g, uint8_t& b) {
    uint32_t r5 = (c >> 11) & 31u;
    uint32_t g6 = (c >> 5) & 63u;
    uint32_t b5 = c & 31u;
    r = uint8_t((r5 << 3) | (r5 >> 2));
    g = uint8_t((g6 << 2) | (g6 >> 4));
    b = uint8_t((b5 << 3) | (b5 >> 2));
}

inline int PickEtc1Cw(int half_span) {
    if (half_span <=  12) return 0;
    if (half_span <=  23) return 1;
    if (half_span <=  35) return 2;
    if (half_span <=  51) return 3;
    if (half_span <=  70) return 4;
    if (half_span <=  93) return 5;
    if (half_span <= 144) return 6;
    return 7;
}

inline void ClampDiff5(int& a, int& b) {
    int d = b - a;
    if (d > 3) {
        int mid = (a + b) >> 1;
        a = std::clamp(mid - 1, 0, 28);
        b = a + 3;
    } else if (d < -4) {
        int mid = (a + b) >> 1;
        a = std::clamp(mid + 2, 4, 31);
        b = a - 4;
    }
}

inline void EncodeEacAlpha(const uint8_t src16[16], uint8_t dst[8]) {
#if BR_ETC2_NEON
    const uint8x16_t vsrc = vld1q_u8(src16);
    const uint8_t vmin = vminvq_u8(vsrc);
    const uint8_t vmax = vmaxvq_u8(vsrc);
    if (vmin == vmax) {
        dst[0] = vmin;
        dst[1] = 13u;  // mult=0, tbl=13 (mod[4]=0 -> exact base)
        dst[2] = 0x92u; dst[3] = 0x49u; dst[4] = 0x24u;
        dst[5] = 0x92u; dst[6] = 0x49u; dst[7] = 0x24u;
        return;
    }
    const int span = int(vmax) - int(vmin);
    const int tbl = (span >= 120) ? 0 : 11;
    const int neg_min = kEacMod[tbl][3];
    const int pos_max = kEacMod[tbl][7];
    const int tbl_span = pos_max - neg_min;
    const int mult = std::clamp((span + tbl_span - 1) / tbl_span, 1, 15);
    const int base = Clamp8(int(vmin) - neg_min * mult);

    uint8x16_t best_err = vdupq_n_u8(255u);
    uint8x16_t best_m = vdupq_n_u8(0u);
    for (int m = 0; m < 8; ++m) {
        const uint8x16_t vdec = vdupq_n_u8(uint8_t(Clamp8(base + kEacMod[tbl][m] * mult)));
        const uint8x16_t err = vabdq_u8(vsrc, vdec);
        const uint8x16_t better = vcltq_u8(err, best_err);
        best_err = vbslq_u8(better, err, best_err);
        best_m = vbslq_u8(better, vdupq_n_u8(uint8_t(m)), best_m);
    }
    alignas(16) uint8_t idx16[16];
    vst1q_u8(idx16, best_m);
    uint64_t bits = 0ull;
    for (int x = 0; x < 4; ++x) {
        for (int y = 0; y < 4; ++y) {
            const int p = x * 4 + y;
            bits |= uint64_t(idx16[y * 4 + x]) << (45 - 3 * p);
        }
    }
    dst[0] = uint8_t(base);
    dst[1] = uint8_t((mult << 4) | tbl);
    for (int i = 0; i < 6; ++i) dst[2 + i] = uint8_t((bits >> (40 - 8 * i)) & 0xFFu);
#else
    uint8_t vmin = 255u, vmax = 0u;
    for (int i = 0; i < 16; ++i) {
        if (src16[i] < vmin) vmin = src16[i];
        if (src16[i] > vmax) vmax = src16[i];
    }
    if (vmin == vmax) {
        dst[0] = vmin;
        dst[1] = 13u;  // mult=0, tbl=13 (mod[4]=0 -> exact base)
        dst[2] = 0x92u; dst[3] = 0x49u; dst[4] = 0x24u;
        dst[5] = 0x92u; dst[6] = 0x49u; dst[7] = 0x24u;
        return;
    }
    int span = int(vmax) - int(vmin);
    int tbl = (span >= 120) ? 0 : 11;
    int neg_min = kEacMod[tbl][3];
    int pos_max = kEacMod[tbl][7];
    int tbl_span = pos_max - neg_min;
    int mult = std::clamp((span + tbl_span - 1) / tbl_span, 1, 15);
    int base = Clamp8(int(vmin) - neg_min * mult);

    int dec[8];
    for (int m = 0; m < 8; ++m) dec[m] = Clamp8(base + kEacMod[tbl][m] * mult);

    uint64_t bits = 0ull;
    for (int x = 0; x < 4; ++x) {
        for (int y = 0; y < 4; ++y) {
            int v = src16[y * 4 + x];
            int best_m = 0, best_err = 9999;
            for (int m = 0; m < 8; ++m) {
                int e = v - dec[m];
                if (e < 0) e = -e;
                if (e < best_err) { best_err = e; best_m = m; }
            }
            int p = x * 4 + y;
            bits |= uint64_t(best_m) << (45 - 3 * p);
        }
    }
    dst[0] = uint8_t(base);
    dst[1] = uint8_t((mult << 4) | tbl);
    for (int i = 0; i < 6; ++i) dst[2 + i] = uint8_t((bits >> (40 - 8 * i)) & 0xFFu);
#endif
}

// Khronos DFS 1.3 Differential/Individual + Punchthrough Differential encoder.
// Differential deltas are clamped to [-4..+3] so (c5_0 + dc) stays in [0..31],
// guaranteeing ETC2 T/H/Planar overflow modes never trigger accidentally.
inline void EncodeEtc2Color(const uint8_t px[16][4], bool punchthrough, bool has_transp,
                            const uint8_t ep0[3], const uint8_t ep1[3], uint8_t dst[8]) {
    if (!has_transp && ep0[0] == ep1[0] && ep0[1] == ep1[1] && ep0[2] == ep1[2]) {
        int r5 = (int(ep0[0]) * 31 + 127) / 255;
        int g5 = (int(ep0[1]) * 31 + 127) / 255;
        int b5 = (int(ep0[2]) * 31 + 127) / 255;
        int br = Ext5To8(r5), bg = Ext5To8(g5), bb = Ext5To8(b5);
        int lum_d = (int(ep0[0]) - br) + (int(ep0[1]) - bg) + (int(ep0[2]) - bb);
        uint16_t msb16 = (lum_d < 0) ? 0xFFFFu : 0x0000u;
        dst[0] = uint8_t(r5 << 3);
        dst[1] = uint8_t(g5 << 3);
        dst[2] = uint8_t(b5 << 3);
        dst[3] = 0x02u;  // cw0=0, cw1=0, diff/opaque=1, flip=0
        dst[4] = uint8_t(msb16 >> 8);
        dst[5] = uint8_t(msb16 & 0xFFu);
        dst[6] = 0u;
        dst[7] = 0u;
        return;
    }

    const bool transp_mode = (punchthrough && has_transp);
    uint32_t best_err = 0xFFFFFFFFu;
    uint8_t best_blk[8]{};

    for (int flip = 0; flip < 2; ++flip) {
        int sum[2][3] = {{0}};
        int cnt[2] = {0, 0};
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                int s = y * 4 + x;
                if (transp_mode && px[s][3] < 128u) continue;
                int sub = flip ? (y >= 2 ? 1 : 0) : (x >= 2 ? 1 : 0);
                sum[sub][0] += px[s][0];
                sum[sub][1] += px[s][1];
                sum[sub][2] += px[s][2];
                cnt[sub]++;
            }
        }
        if (transp_mode && cnt[0] == 0 && cnt[1] == 0) {
            // Fully transparent ETC2_RGB8A1 block: opaque=0, all indices = 2 (msb=1, lsb=0)
            dst[0] = dst[1] = dst[2] = dst[3] = 0u;
            dst[4] = 0xFFu; dst[5] = 0xFFu; dst[6] = 0u; dst[7] = 0u;
            return;
        }
        int avg[2][3] = {{0}};
        for (int sub = 0; sub < 2; ++sub) {
            int ss = (cnt[sub] > 0) ? sub : (1 - sub);
            int n = cnt[ss];
            avg[sub][0] = (sum[ss][0] + (n >> 1)) / n;
            avg[sub][1] = (sum[ss][1] + (n >> 1)) / n;
            avg[sub][2] = (sum[ss][2] + (n >> 1)) / n;
        }

        int r5_0 = (avg[0][0] * 31 + 127) / 255, r5_1 = (avg[1][0] * 31 + 127) / 255;
        int g5_0 = (avg[0][1] * 31 + 127) / 255, g5_1 = (avg[1][1] * 31 + 127) / 255;
        int b5_0 = (avg[0][2] * 31 + 127) / 255, b5_1 = (avg[1][2] * 31 + 127) / 255;
        int dr = r5_1 - r5_0, dg = g5_1 - g5_0, db = b5_1 - b5_0;
        bool can_diff = (dr >= -4 && dr <= 3 && dg >= -4 && dg <= 3 && db >= -4 && db <= 3);

        int base[2][3];
        uint8_t h0, h1, h2;
        bool use_diff = can_diff || punchthrough;
        if (use_diff) {
            if (!can_diff) {
                ClampDiff5(r5_0, r5_1);
                ClampDiff5(g5_0, g5_1);
                ClampDiff5(b5_0, b5_1);
                dr = r5_1 - r5_0; dg = g5_1 - g5_0; db = b5_1 - b5_0;
            }
            base[0][0] = Ext5To8(r5_0); base[1][0] = Ext5To8(r5_1);
            base[0][1] = Ext5To8(g5_0); base[1][1] = Ext5To8(g5_1);
            base[0][2] = Ext5To8(b5_0); base[1][2] = Ext5To8(b5_1);
            h0 = uint8_t((r5_0 << 3) | (dr & 7));
            h1 = uint8_t((g5_0 << 3) | (dg & 7));
            h2 = uint8_t((b5_0 << 3) | (db & 7));
        } else {
            int r4_0 = (avg[0][0] * 15 + 127) / 255, r4_1 = (avg[1][0] * 15 + 127) / 255;
            int g4_0 = (avg[0][1] * 15 + 127) / 255, g4_1 = (avg[1][1] * 15 + 127) / 255;
            int b4_0 = (avg[0][2] * 15 + 127) / 255, b4_1 = (avg[1][2] * 15 + 127) / 255;
            base[0][0] = Ext4To8(r4_0); base[1][0] = Ext4To8(r4_1);
            base[0][1] = Ext4To8(g4_0); base[1][1] = Ext4To8(g4_1);
            base[0][2] = Ext4To8(b4_0); base[1][2] = Ext4To8(b4_1);
            h0 = uint8_t((r4_0 << 4) | r4_1);
            h1 = uint8_t((g4_0 << 4) | g4_1);
            h2 = uint8_t((b4_0 << 4) | b4_1);
        }

        int max_dev[2] = {0, 0};
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                int s = y * 4 + x;
                if (transp_mode && px[s][3] < 128u) continue;
                int sub = flip ? (y >= 2 ? 1 : 0) : (x >= 2 ? 1 : 0);
                int d = ((int(px[s][0]) - base[sub][0]) +
                         (int(px[s][1]) - base[sub][1]) +
                         (int(px[s][2]) - base[sub][2])) / 3;
                if (d < 0) d = -d;
                if (d > max_dev[sub]) max_dev[sub] = d;
            }
        }
        int cw[2] = {PickEtc1Cw(max_dev[0]), PickEtc1Cw(max_dev[1])};
        const auto& mod_tbl = transp_mode ? kEtc2PtMod : kEtc1Mod;

        uint16_t msb16 = 0, lsb16 = 0;
        uint32_t err = 0;
#if BR_ETC2_NEON
        if (!transp_mode) {
            // Vectorized 8-pixel subblock scoring (2x8 NEON passes instead of 64 scalar RGB error loops)
            static constexpr uint8_t kSubOrder[2][16] = {
                {0, 1, 4, 5, 8, 9, 12, 13,  2, 3, 6, 7, 10, 11, 14, 15},   // flip=0 (left/right 2x4)
                {0, 1, 2, 3, 4, 5, 6, 7,    8, 9, 10, 11, 12, 13, 14, 15}, // flip=1 (top/bottom 4x2)
            };
            static constexpr uint8_t kBitPos[2][16] = {
                {0, 4, 1, 5, 2, 6, 3, 7,    8, 12, 9, 13, 10, 14, 11, 15},
                {0, 4, 8, 12, 1, 5, 9, 13,  2, 6, 10, 14, 3, 7, 11, 15},
            };
            for (int sub = 0; sub < 2; ++sub) {
                alignas(16) uint8_t sr[8], sg[8], sb[8];
                for (int k = 0; k < 8; ++k) {
                    const int s = kSubOrder[flip][sub * 8 + k];
                    sr[k] = px[s][0];
                    sg[k] = px[s][1];
                    sb[k] = px[s][2];
                }
                const int16x8_t vr = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(sr)));
                const int16x8_t vg = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(sg)));
                const int16x8_t vb = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(sb)));
                uint32x4_t best_lo = vdupq_n_u32(0xFFFFFFFFu);
                uint32x4_t best_hi = vdupq_n_u32(0xFFFFFFFFu);
                uint16x8_t best_id = vdupq_n_u16(0u);
                const int br = base[sub][0], bg = base[sub][1], bb = base[sub][2];
                for (int idx = 0; idx < 4; ++idx) {
                    const int m = mod_tbl[cw[sub]][idx];
                    const int16x8_t dr = vsubq_s16(vdupq_n_s16(int16_t(Clamp8(br + m))), vr);
                    const int16x8_t dg = vsubq_s16(vdupq_n_s16(int16_t(Clamp8(bg + m))), vg);
                    const int16x8_t db = vsubq_s16(vdupq_n_s16(int16_t(Clamp8(bb + m))), vb);
                    const uint32x4_t e_lo = vreinterpretq_u32_s32(vmlal_s16(vmlal_s16(
                        vmull_s16(vget_low_s16(dr), vget_low_s16(dr)),
                        vget_low_s16(dg), vget_low_s16(dg)), vget_low_s16(db), vget_low_s16(db)));
                    const uint32x4_t e_hi = vreinterpretq_u32_s32(vmlal_s16(vmlal_s16(
                        vmull_s16(vget_high_s16(dr), vget_high_s16(dr)),
                        vget_high_s16(dg), vget_high_s16(dg)), vget_high_s16(db), vget_high_s16(db)));
                    const uint32x4_t m_lo = vcltq_u32(e_lo, best_lo);
                    const uint32x4_t m_hi = vcltq_u32(e_hi, best_hi);
                    best_lo = vbslq_u32(m_lo, e_lo, best_lo);
                    best_hi = vbslq_u32(m_hi, e_hi, best_hi);
                    const uint16x8_t m16 = vcombine_u16(vmovn_u32(m_lo), vmovn_u32(m_hi));
                    best_id = vbslq_u16(m16, vdupq_n_u16(uint16_t(idx)), best_id);
                }
                err += vaddvq_u32(vaddq_u32(best_lo, best_hi));
                alignas(16) uint16_t ids[8];
                vst1q_u16(ids, best_id);
                for (int k = 0; k < 8; ++k) {
                    const uint16_t bit = uint16_t(1u << kBitPos[flip][sub * 8 + k]);
                    if (ids[k] & 2u) msb16 |= bit;
                    if (ids[k] & 1u) lsb16 |= bit;
                }
            }
        } else
#endif
        for (int x = 0; x < 4; ++x) {
            for (int y = 0; y < 4; ++y) {
                int s = y * 4 + x;
                int p = x * 4 + y;
                if (transp_mode && px[s][3] < 128u) {
                    // Punchthrough transparent pixel: (msb=1, lsb=0)
                    msb16 |= uint16_t(1u << p);
                    continue;
                }
                int sub = flip ? (y >= 2 ? 1 : 0) : (x >= 2 ? 1 : 0);
                int br = base[sub][0], bg = base[sub][1], bb = base[sub][2];
                int pr = px[s][0], pg = px[s][1], pb = px[s][2];
                int best_idx = 0;
                uint32_t best_pe = 0xFFFFFFFFu;
                for (int idx = 0; idx < 4; ++idx) {
                    if (transp_mode && idx == 2) continue;  // idx 2 is transparent in opaque=0 mode
                    int m = mod_tbl[cw[sub]][idx];
                    int drp = Clamp8(br + m) - pr;
                    int dgp = Clamp8(bg + m) - pg;
                    int dbp = Clamp8(bb + m) - pb;
                    uint32_t pe = uint32_t(drp * drp + dgp * dgp + dbp * dbp);
                    if (pe < best_pe) { best_pe = pe; best_idx = idx; }
                }
                err += best_pe;
                // ETC pixel index encoding: 0->(0,0), 1->(0,1), 2->(1,0), 3->(1,1)
                if (best_idx & 2) msb16 |= uint16_t(1u << p);
                if (best_idx & 1) lsb16 |= uint16_t(1u << p);
            }
        }
        if (err < best_err) {
            best_err = err;
            uint8_t diff_or_opaque = punchthrough ? (has_transp ? 0u : 1u) : (use_diff ? 1u : 0u);
            best_blk[0] = h0;
            best_blk[1] = h1;
            best_blk[2] = h2;
            best_blk[3] = uint8_t((cw[0] << 5) | (cw[1] << 2) | (diff_or_opaque << 1) | uint8_t(flip));
            best_blk[4] = uint8_t(msb16 >> 8);
            best_blk[5] = uint8_t(msb16 & 0xFFu);
            best_blk[6] = uint8_t(lsb16 >> 8);
            best_blk[7] = uint8_t(lsb16 & 0xFFu);
            if (err == 0u) break;
        }
    }
    std::memcpy(dst, best_blk, 8);
}

inline void Bc3AlphaPal(const uint8_t* blk, uint8_t pal[8], uint64_t& bits) {
    uint32_t a0 = blk[0], a1 = blk[1];
    pal[0] = uint8_t(a0);
    pal[1] = uint8_t(a1);
    if (a0 > a1) {
        pal[2] = uint8_t(Div7(6u * a0 + 1u * a1 + 3u));
        pal[3] = uint8_t(Div7(5u * a0 + 2u * a1 + 3u));
        pal[4] = uint8_t(Div7(4u * a0 + 3u * a1 + 3u));
        pal[5] = uint8_t(Div7(3u * a0 + 4u * a1 + 3u));
        pal[6] = uint8_t(Div7(2u * a0 + 5u * a1 + 3u));
        pal[7] = uint8_t(Div7(1u * a0 + 6u * a1 + 3u));
    } else {
        pal[2] = uint8_t(Div5(4u * a0 + 1u * a1 + 2u));
        pal[3] = uint8_t(Div5(3u * a0 + 2u * a1 + 2u));
        pal[4] = uint8_t(Div5(2u * a0 + 3u * a1 + 2u));
        pal[5] = uint8_t(Div5(1u * a0 + 4u * a1 + 2u));
        pal[6] = 0u;
        pal[7] = 255u;
    }
    bits = uint64_t(blk[2]) | (uint64_t(blk[3]) << 8) | (uint64_t(blk[4]) << 16) |
           (uint64_t(blk[5]) << 24) | (uint64_t(blk[6]) << 32) | (uint64_t(blk[7]) << 40);
}

}  // namespace detail

// Transcode packed BC1 (8 B/block) -> ETC2_R8G8B8A1 (8 B/block) or BC2/BC3 (16 B/block) -> ETC2_R8G8B8A8 (16 B/block).
// mode: 1 = BC1, 2 = BC2/DXT3, 3 = BC3/DXT5.
inline void TranscodeDxtToEtc2(int mode, const std::vector<uint8_t>& src, uint32_t src_pitch,
                               uint32_t w, uint32_t h, uint32_t d, std::vector<uint8_t>& out) {
    const uint32_t bw = std::max(1u, (w + 3u) / 4u);
    const uint32_t bh = std::max(1u, (h + 3u) / 4u);
    const size_t bsz = (mode == 1) ? 8u : 16u;
    const size_t dst_row = size_t(bw) * bsz;
    const size_t src_row = (src_pitch >= dst_row) ? size_t(src_pitch) : dst_row;
    const size_t total = dst_row * bh * d;
    out.resize(total);
    if (src.empty()) {
        std::memset(out.data(), 0, total);
        return;
    }

    const bool is_bc1 = (mode == 1);
    const bool is_bc2 = (mode == 2);
    const bool is_bc3 = (mode == 3);

    for (uint32_t z = 0; z < d; ++z) {
        const size_t src_slice_off = size_t(z) * bh * src_row;
        const size_t dst_slice_off = size_t(z) * bh * dst_row;
        for (uint32_t by = 0; by < bh; ++by) {
            const size_t srow_off = src_slice_off + size_t(by) * src_row;
            uint8_t* drow = out.data() + dst_slice_off + size_t(by) * dst_row;
            if (srow_off + bsz > src.size()) {
                std::memset(drow, 0, dst_row);
                continue;
            }
            for (uint32_t bx = 0; bx < bw; ++bx) {
                const size_t boff = srow_off + size_t(bx) * bsz;
                uint8_t* dst = drow + size_t(bx) * bsz;
                if (boff + bsz > src.size()) {
                    std::memset(dst, 0, bsz);
                    continue;
                }
                const uint8_t* blk = src.data() + boff;
                const uint8_t* cblk = is_bc1 ? blk : (blk + 8);
                uint16_t c0 = uint16_t(cblk[0] | (uint16_t(cblk[1]) << 8));
                uint16_t c1 = uint16_t(cblk[2] | (uint16_t(cblk[3]) << 8));
                uint32_t cbits = uint32_t(cblk[4]) | (uint32_t(cblk[5]) << 8) |
                                 (uint32_t(cblk[6]) << 16) | (uint32_t(cblk[7]) << 24);
                uint8_t ep0[3], ep1[3];
                detail::Unpack565(c0, ep0[0], ep0[1], ep0[2]);
                detail::Unpack565(c1, ep1[0], ep1[1], ep1[2]);

                uint8_t pal[4][4];
                pal[0][0] = ep0[0]; pal[0][1] = ep0[1]; pal[0][2] = ep0[2]; pal[0][3] = 255u;
                pal[1][0] = ep1[0]; pal[1][1] = ep1[1]; pal[1][2] = ep1[2]; pal[1][3] = 255u;
                bool has_transp = false;
                if (!is_bc1 || c0 > c1) {
                    pal[2][0] = uint8_t(detail::Div3(2u * ep0[0] + ep1[0] + 1u));
                    pal[2][1] = uint8_t(detail::Div3(2u * ep0[1] + ep1[1] + 1u));
                    pal[2][2] = uint8_t(detail::Div3(2u * ep0[2] + ep1[2] + 1u));
                    pal[2][3] = 255u;
                    pal[3][0] = uint8_t(detail::Div3(ep0[0] + 2u * ep1[0] + 1u));
                    pal[3][1] = uint8_t(detail::Div3(ep0[1] + 2u * ep1[1] + 1u));
                    pal[3][2] = uint8_t(detail::Div3(ep0[2] + 2u * ep1[2] + 1u));
                    pal[3][3] = 255u;
                } else {
                    pal[2][0] = uint8_t((uint32_t(ep0[0]) + ep1[0]) >> 1);
                    pal[2][1] = uint8_t((uint32_t(ep0[1]) + ep1[1]) >> 1);
                    pal[2][2] = uint8_t((uint32_t(ep0[2]) + ep1[2]) >> 1);
                    pal[2][3] = 255u;
                    pal[3][0] = pal[3][1] = pal[3][2] = pal[3][3] = 0u;
                }

                uint8_t px[16][4];
                for (int i = 0; i < 16; ++i) {
                    uint32_t idx = (cbits >> (2 * i)) & 3u;
                    px[i][0] = pal[idx][0];
                    px[i][1] = pal[idx][1];
                    px[i][2] = pal[idx][2];
                    px[i][3] = pal[idx][3];
                    if (is_bc1 && c0 <= c1 && idx == 3u) has_transp = true;
                }

                if (is_bc1) {
                    detail::EncodeEtc2Color(px, true, has_transp, ep0, ep1, dst);
                } else {
                    uint8_t a16[16];
                    if (is_bc2) {
                        for (int i = 0; i < 16; ++i) {
                            uint32_t a4 = (blk[i >> 1] >> ((i & 1) * 4)) & 0xFu;
                            a16[i] = uint8_t((a4 << 4) | a4);
                        }
                    } else if (is_bc3) {
                        uint8_t apal[8];
                        uint64_t abits = 0;
                        detail::Bc3AlphaPal(blk, apal, abits);
                        for (int i = 0; i < 16; ++i) a16[i] = apal[(abits >> (3 * i)) & 7u];
                    }
                    detail::EncodeEacAlpha(a16, dst);
                    detail::EncodeEtc2Color(px, false, false, ep0, ep1, dst + 8);
                }
            }
        }
    }
}

}  // namespace br::etc2
