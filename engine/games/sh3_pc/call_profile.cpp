#include "call_profile.h"

#include <algorithm>
#include <array>
#include <ctime>

#include "core/log.h"
#include "cpu/x86_ops.h"

namespace {
struct Pair {
    uint32_t site, target, hits;
    uint64_t ns;
};

// Only the thread running Pace opts in. Aggregate after return so an unwind
// needs no cleanup and nested calls can be sampled independently.
struct Window {
    std::array<Pair, 512> pairs;
    uint32_t calls, dropped, used;

    void Add(uint32_t site, uint32_t target, uint64_t ns) {
        const uint32_t hash = (site ^ (target * 0x9e3779b9u)) * 0x85ebca6bu;
        for (unsigned i = 0; i < 16; ++i) {
            Pair& p = pairs[((hash >> 23) + i) % pairs.size()];
            if (!p.hits) {
                p = {site, target, 1, ns};
                ++used;
                return;
            }
            if (p.site == site && p.target == target) {
                ++p.hits;
                p.ns += ns;
                return;
            }
        }
        ++dropped;
    }
};
thread_local Window window{};
thread_local bool active = false;
thread_local uint64_t clock_ns = 0;
thread_local uint32_t epoch = 0, rng = 0xa341316cu, countdown = 1;

uint64_t ThreadNs() {
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) return 0;
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

const char* Kind(uint32_t target) {
    if (target >= 0xfe000000u) return "kernel";
    if (target >= 0xfd000000u) return "host";
    return "guest";
}
}  // namespace

void x86_profile_call(X86Context& ctx, uint8_t* base, uint32_t target, uint32_t site) {
    if (!active) return x86_icall(ctx, base, target);
    ++window.calls;
    if (--countdown) return x86_icall(ctx, base, target);
    // Jitter avoids repeatedly selecting the same draw in a regular loop.
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    countdown = 1 + (rng & 1023u);
    const auto start_epoch = epoch;
    const auto start = ThreadNs();
    x86_icall(ctx, base, target);
    const auto end = ThreadNs();
    if (epoch != start_epoch) return;  // e.g. Present closed the window
    if (start && end >= start) window.Add(site, target, (end - start) - std::min(end - start, clock_ns));
    else ++window.dropped;
}

void sh3::EnableCallProfile(bool enabled) {
    if (active == enabled) return;
    active = enabled;
    ++epoch;
    window = {};
    if (enabled) {
        // Estimate the timer floor without subtracting dispatch itself.
        clock_ns = 0;
        for (int i = 0; i < 16; ++i) {
            const auto start = ThreadNs();
            const auto end = ThreadNs();
            if (start && end > start && (!clock_ns || end - start < clock_ns)) clock_ns = end - start;
        }
    }
}

void sh3::ReportCallProfile() {
    if (!active) return;
    ++epoch;
    Pair *frequent = nullptr, *costly = nullptr;
    uint32_t samples = 0;
    for (auto& p : window.pairs) {
        if (!p.hits) continue;
        samples += p.hits;
        if (!frequent || p.hits > frequent->hits) frequent = &p;
        if (!costly || p.ns > costly->ns) costly = &p;
    }
    LOGR("icall: calls=%u samples=%u pairs=%u dropped=%u clock_ns=%llu", window.calls, samples, window.used,
         window.dropped, static_cast<unsigned long long>(clock_ns));
    auto report = [](const char* label, const Pair& p) {
        uint32_t total = 0;
        for (const auto& q : window.pairs) if (q.site == p.site) total += q.hits;
        LOGR("icall: %s ret=%08X target=%08X %s hits=%u/%u cpu_us=%.1f avg_us=%.3f",
             label, p.site, p.target, Kind(p.target), p.hits, total, p.ns / 1e3, p.ns / 1e3 / p.hits);
    };
    if (frequent) report(frequent == costly ? "freq+cpu" : "freq", *frequent);
    if (costly && costly != frequent) report("cpu", *costly);
    window = {};
}
