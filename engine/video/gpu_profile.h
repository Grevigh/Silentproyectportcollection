#pragma once
// Mobile GPU & Vulkan driver classifier for SilentHillCollection-Android.
// Automatically tunes TBDR, hardware ETC2 transcoding, and async PSO compilation
// across ARM Mali (Bifrost / Valhall / 5th-Gen), Qualcomm Adreno (6xx/7xx/8xx),
// Mesa Turnip, Mesa PanVK, and Imagination PowerVR GPUs.

#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>

namespace br::gpu_profile {

enum class Kind : uint8_t {
    Generic = 0,
    MaliLegacy,   // Bifrost / Valhall Gen 1-2: G51, G52, G57, G68, G71, G72, G76, G77, G78
    MaliModern,   // Valhall Gen 3-4 / 5th-Gen: G610, G615, G710, G715, G720, G725, Immortalis
    PanVk,        // Mesa PanVK on ARM Mali (avoid SW-emulated BC RAM bloat -> prefer native ETC2)
    Adreno6xx,    // Qualcomm Stock Adreno 6xx
    Adreno7xx,    // Qualcomm Stock Adreno 7xx / 8xx
    Turnip,       // Mesa Freedreno Turnip
    PowerVr,      // Imagination PowerVR Rogue / B-Series (e.g. BXM-8-256)
};

struct Profile {
    Kind kind = Kind::Generic;
    const char* name = "Generic";
    bool is_tbdr = true;
    // Prefer hardware BC1..BC3 -> ETC2/EAC transcoding over SW BC decode or PanVK emulated BC
    bool prefer_etc2 = false;
    // Compile cold 3D PSOs asynchronously on a LITTLE-core background worker thread
    bool async_pso = true;
    // Allow VK_ATTACHMENT_STORE_OP_NONE on read-only depth passes when extension/1.3 is present
    bool allow_store_none = true;
};

inline bool ContainsCI(const char* hay, const char* needle) {
    if (!hay || !needle || !*needle) return false;
    size_t nlen = std::strlen(needle);
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               std::tolower(static_cast<unsigned char>(p[i])) ==
                   std::tolower(static_cast<unsigned char>(needle[i]))) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

inline Profile Classify(uint32_t vendor_id, uint32_t driver_id, const char* device_name, bool has_native_bc) {
    Profile p{};
    const char* name = device_name ? device_name : "";

    // VkDriverId constants: 8=Qualcomm proprietary, 9=ARM proprietary, 18=Turnip, 20=PanVK
    const bool is_turnip = (driver_id == 18u) || ContainsCI(name, "turnip");
    const bool is_panvk = (driver_id == 20u) || ContainsCI(name, "panvk");
    const bool is_arm = (vendor_id == 0x13B5u) || ContainsCI(name, "mali") || ContainsCI(name, "immortalis");
    const bool is_qcom = (vendor_id == 0x5143u) || ContainsCI(name, "adreno");
    const bool is_pvr = (vendor_id == 0x1010u) || ContainsCI(name, "powervr") || ContainsCI(name, "bxm");

    if (is_panvk) {
        p.kind = Kind::PanVk;
        p.name = "Mali-PanVK";
        p.is_tbdr = true;
        // PanVK emulates BC in software/compute on Mali, bloating RAM: always prefer native HW ETC2!
        p.prefer_etc2 = true;
        p.async_pso = true;
        return p;
    }

    if (is_turnip) {
        p.kind = Kind::Turnip;
        p.name = "Adreno-Turnip";
        p.is_tbdr = true;
        p.prefer_etc2 = !has_native_bc;
        p.async_pso = true;
        return p;
    }

    if (is_arm) {
        const bool modern = ContainsCI(name, "immortalis") ||
                            ContainsCI(name, "g610") || ContainsCI(name, "g615") || ContainsCI(name, "g620") ||
                            ContainsCI(name, "g710") || ContainsCI(name, "g715") || ContainsCI(name, "g720") ||
                            ContainsCI(name, "g725") || ContainsCI(name, "g925");
        p.kind = modern ? Kind::MaliModern : Kind::MaliLegacy;
        p.name = modern ? "Mali-Modern" : "Mali-Legacy";
        p.is_tbdr = true;
        p.prefer_etc2 = !has_native_bc;
        p.async_pso = true;
        return p;
    }

    if (is_qcom) {
        const bool gen7 = ContainsCI(name, "adreno (tm) 7") || ContainsCI(name, "adreno 7") ||
                          ContainsCI(name, "adreno (tm) 8") || ContainsCI(name, "adreno 8") ||
                          ContainsCI(name, "a7") || ContainsCI(name, "a8");
        p.kind = gen7 ? Kind::Adreno7xx : Kind::Adreno6xx;
        p.name = gen7 ? "Adreno-7xx+" : "Adreno-6xx";
        p.is_tbdr = true;
        p.prefer_etc2 = !has_native_bc;
        p.async_pso = true;
        return p;
    }

    if (is_pvr) {
        p.kind = Kind::PowerVr;
        p.name = "PowerVR";
        p.is_tbdr = true;
        p.prefer_etc2 = !has_native_bc;
        p.async_pso = true;
        return p;
    }

    p.kind = Kind::Generic;
    p.name = "Generic";
    p.is_tbdr = false;
    p.prefer_etc2 = !has_native_bc;
    p.async_pso = true;
    return p;
}

}  // namespace br::gpu_profile
