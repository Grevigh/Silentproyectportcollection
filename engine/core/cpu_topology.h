#pragma once
// 3-tier Android big.LITTLE CPU topology detection & thread affinity helper.
// Tier 1: /sys/devices/system/cpu/cpuN/cpu_capacity (Linux EAS capacity, 0..1024)
// Tier 2: /sys/devices/system/cpu/cpuN/cpufreq/{cpuinfo,scaling}_max_freq
// Tier 3: /sys/devices/system/cpu/cpuN/regs/identification/midr_el1 + /proc/cpuinfo (CPU part)
// Ensures heterogeneous SoCs whose big & LITTLE clusters share the same max clock (e.g. Unisoc T606)
// or restrict cpufreq sysfs via SELinux still accurately pin game + render threads to big cores
// and isolate background PSO/shader compiler threads to LITTLE cores.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __ANDROID__
#include <sched.h>
#include <unistd.h>
#endif

namespace br::topo {

constexpr int kMaxCpus = 32;

struct Topology {
    bool has_split = false;
    uint32_t big_mask = 0;
    uint32_t little_mask = 0;
    int ncpu = 1;
    int nbig = 0;
    int nlittle = 0;
    long max_cap = 0;
    long max_khz = 0;
    int little_cap_pct = 0;  // weakest LITTLE core as % of fastest core (0 if unavailable)
    const char* method = "uniform";
};

inline int CpuPartTier(uint32_t part) {
    switch (part) {
        // ARM / Qualcomm LITTLE efficiency cores
        case 0xD03u:  // Cortex-A53
        case 0xD05u:  // Cortex-A55
        case 0xD46u:  // Cortex-A510
        case 0xD80u:  // Cortex-A520
        case 0x801u:  // Kryo 2xx Silver
        case 0x803u:  // Kryo 3xx Silver
        case 0x805u:  // Kryo 4xx Silver
            return 1;
        // ARM / Qualcomm Mid / Big / Prime performance cores
        case 0xD07u:  // Cortex-A57
        case 0xD08u:  // Cortex-A72
        case 0xD09u:  // Cortex-A73
        case 0xD0Au:  // Cortex-A75
        case 0xD0Bu:  // Cortex-A76
        case 0xD0Du:  // Cortex-A77
        case 0xD0Eu:  // Cortex-A76AE
        case 0xD41u:  // Cortex-A78
        case 0xD42u:  // Cortex-A78AE
        case 0xD44u:  // Cortex-X1
        case 0xD47u:  // Cortex-A710
        case 0xD48u:  // Cortex-X2
        case 0xD4Bu:  // Cortex-A78C
        case 0xD4Du:  // Cortex-A715
        case 0xD4Eu:  // Cortex-X3
        case 0xD81u:  // Cortex-A720
        case 0xD82u:  // Cortex-X4
        case 0xD85u:  // Cortex-X925
        case 0xD87u:  // Cortex-A725
        case 0x800u:  // Kryo 2xx Gold
        case 0x802u:  // Kryo 3xx Gold
        case 0x804u:  // Kryo 4xx Gold
            return 2;
        default:
            return 0;
    }
}

#ifdef __ANDROID__
namespace detail {

inline long ReadSysfsLong(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    long v = 0;
    if (std::fscanf(f, "%ld", &v) != 1) v = 0;
    std::fclose(f);
    return v;
}

inline uint32_t ReadSysfsMidrPart(int cpu) {
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu);
    FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    unsigned long long midr = 0;
    if (std::fscanf(f, "%llx", &midr) != 1) midr = 0;
    std::fclose(f);
    return static_cast<uint32_t>((midr >> 4) & 0xFFFull);
}

inline void ParseProcCpuinfo(const char* buf, int ncpu, uint32_t* parts) {
    if (!buf || !parts || ncpu <= 0) return;
    int cur = -1;
    const char* p = buf;
    while (*p) {
        const char* eol = std::strchr(p, '\n');
        size_t len = eol ? size_t(eol - p) : std::strlen(p);
        if (len >= 9 && std::strncmp(p, "processor", 9) == 0) {
            const char* c = static_cast<const char*>(std::memchr(p, ':', len));
            if (c) {
                int idx = std::atoi(c + 1);
                cur = (idx >= 0 && idx < ncpu) ? idx : -1;
            }
        } else if (cur >= 0 && len >= 8 && std::strncmp(p, "CPU part", 8) == 0) {
            const char* c = static_cast<const char*>(std::memchr(p, ':', len));
            if (c && parts[cur] == 0u) {
                unsigned long v = std::strtoul(c + 1, nullptr, 0);
                if (v > 0ul && v <= 0xFFFul) parts[cur] = uint32_t(v);
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
}

inline bool ApplyMask(uint32_t mask, int ncpu) {
    if (!mask) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (ncpu > kMaxCpus) ncpu = kMaxCpus;
    for (int i = 0; i < ncpu; ++i) {
        if (mask & (1u << i)) CPU_SET(i, &set);
    }
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

}  // namespace detail

inline const Topology& Detect() {
    static const Topology topo = [] {
        Topology r{};
        int ncpu = int(sysconf(_SC_NPROCESSORS_CONF));
        if (ncpu <= 0) ncpu = 1;
        if (ncpu > kMaxCpus) ncpu = kMaxCpus;
        r.ncpu = ncpu;

        long cap[kMaxCpus]{};
        long khz[kMaxCpus]{};
        uint32_t part[kMaxCpus]{};
        bool missing_part = false;
        long max_cap = 0, min_cap = 0;
        long max_khz = 0, min_khz = 0;

        for (int i = 0; i < ncpu; ++i) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
            cap[i] = detail::ReadSysfsLong(path);
            if (cap[i] > 0) {
                if (cap[i] > max_cap) max_cap = cap[i];
                if (min_cap == 0 || cap[i] < min_cap) min_cap = cap[i];
            }
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
            khz[i] = detail::ReadSysfsLong(path);
            if (khz[i] <= 0) {
                std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", i);
                khz[i] = detail::ReadSysfsLong(path);
            }
            if (khz[i] > 0) {
                if (khz[i] > max_khz) max_khz = khz[i];
                if (min_khz == 0 || khz[i] < min_khz) min_khz = khz[i];
            }
            part[i] = detail::ReadSysfsMidrPart(i);
            if (part[i] == 0u) missing_part = true;
        }
        if (missing_part) {
            if (FILE* f = std::fopen("/proc/cpuinfo", "r")) {
                char buf[16384];
                size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
                buf[n] = '\0';
                std::fclose(f);
                detail::ParseProcCpuinfo(buf, ncpu, part);
            }
        }

        r.max_cap = max_cap;
        r.max_khz = max_khz;
        if (max_cap > 0 && min_cap > 0) {
            r.little_cap_pct = int((min_cap * 100L) / max_cap);
        }

        // Tier 1: Linux EAS cpu_capacity (at least 15% gap between big & LITTLE)
        if (max_cap > 0 && min_cap > 0 && min_cap * 100L < max_cap * 85L) {
            long thresh = (min_cap + max_cap) / 2;
            for (int i = 0; i < ncpu; ++i) {
                if (cap[i] >= thresh) { r.big_mask |= (1u << i); r.nbig++; }
                else { r.little_mask |= (1u << i); r.nlittle++; }
            }
            if (r.nbig > 0 && r.nlittle > 0) {
                r.has_split = true;
                r.method = "cpu_capacity";
                return r;
            }
            r.big_mask = r.little_mask = 0;
            r.nbig = r.nlittle = 0;
        }

        // Tier 2: cpufreq max_freq (at least 10% frequency difference)
        if (max_khz > 0 && min_khz > 0 && min_khz * 100L < max_khz * 90L) {
            long thresh = (min_khz + max_khz) / 2;
            for (int i = 0; i < ncpu; ++i) {
                if (khz[i] >= thresh) { r.big_mask |= (1u << i); r.nbig++; }
                else { r.little_mask |= (1u << i); r.nlittle++; }
            }
            if (r.nbig > 0 && r.nlittle > 0) {
                r.has_split = true;
                r.method = "cpufreq";
                return r;
            }
            r.big_mask = r.little_mask = 0;
            r.nbig = r.nlittle = 0;
        }

        // Tier 3: ARM/Qualcomm CPU part ID (MIDR / /proc/cpuinfo)
        for (int i = 0; i < ncpu; ++i) {
            int tier = CpuPartTier(part[i]);
            if (tier == 2) { r.big_mask |= (1u << i); r.nbig++; }
            else if (tier == 1) { r.little_mask |= (1u << i); r.nlittle++; }
        }
        if (r.nbig > 0 && r.nlittle > 0) {
            r.has_split = true;
            r.method = "cpu_part";
            return r;
        }

        // Uniform / all-big fallback
        r.has_split = false;
        r.big_mask = (ncpu >= 32) ? 0xFFFFFFFFu : ((1u << ncpu) - 1u);
        r.little_mask = r.big_mask;
        r.nbig = ncpu;
        r.nlittle = 0;
        r.method = "uniform";
        return r;
    }();
    return topo;
}

inline bool PinBigCores() {
    const Topology& t = Detect();
    // Only pin hot threads to big cores when there are >=2 big cores and a genuine big/LITTLE split
    // (don't starve all-big SoCs like Dimensity 8500 where LITTLE cores are >= 65% of max capacity).
    if (!t.has_split || t.nbig < 2 || (t.little_cap_pct >= 65)) return false;
    return detail::ApplyMask(t.big_mask, t.ncpu);
}

inline bool PinLittleCores() {
    const Topology& t = Detect();
    if (!t.has_split || t.nlittle < 1) return false;
    return detail::ApplyMask(t.little_mask, t.ncpu);
}

#else
inline const Topology& Detect() {
    static const Topology t{};
    return t;
}
inline bool PinBigCores() { return false; }
inline bool PinLittleCores() { return false; }
#endif

}  // namespace br::topo
