#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>

#include "core/log.h"
#include "core/logger.h"

namespace sh2::trace {

// The guest can be ahead of the renderer. Snapshot its progress, never read
// live guest memory from the Vulkan error path.
inline std::atomic<uint64_t> guest{0};
inline void NoteGuest(uint32_t present, uint32_t flags) {
    guest.store((uint64_t(present) << 32) | flags, std::memory_order_relaxed);
}

struct Draw {
    uint64_t vs, ps;
    uint32_t number, pass, rt, ds, width, height, prim, vertices, indices, stages, format, tex_w, tex_h;
    int32_t base;
    uint32_t blend, mask, zwrite;
};

struct Batch {
    uint64_t signal = 0, frame = 0, guest_sample = 0, bytes = 0, signature = 0;
    uint32_t draws = 0, passes = 0, uploads = 0, feedback = 0, blits = 0, compiles = 0;
    uint32_t tex_data = 0, tex_fmt = 0, tex_w = 0, tex_h = 0, tex_levels = 0;
    int32_t image = -1;
    bool flush = false, prepass = false;
    // A small rolling tail plus the first draw, without copying an entire frame.
    Draw first{}, tail[4]{}, changed{};

    void Record(const Draw& d) {
        if (!draws) first = d;
        tail[draws++ % 4] = d;
        signature = (signature ^ d.vs ^ (d.ps << 1) ^ d.vertices ^ (uint64_t(d.indices) << 32)
                     ^ d.stages ^ (uint64_t(d.format) << 16)) * 1099511628211ull;
    }
};

// Only the recording thread touches current. Fence polling can also run on
// the guest thread, so publish submitted batches under a separate short lock.
class History {
public:
    Batch current{};
    bool recording = false;

    void Begin(bool eligible) {
        const bool enable = eligible && br::logger::IsVerbose();
        if (enable != recording) {
            std::lock_guard lock(mutex_);
            used_ = next_ = 0;
            flags_ = 0;
            previous_.fill(0);
            frame_keys_.fill(0);
            recording = enable;
            if (enable) LOGD("gpu-diag: SH2 Mali Vulkan 1.1 trace active; guest sample may lead GPU");
        }
        if (recording) current = {};
    }

    void Record(const Draw& draw) {
        current.Record(draw);
        // Bounded, approximate set: a collision may report a familiar draw
        // as a candidate. Compare attachment sizes, not rotating buffer IDs.
        uint64_t key = draw.vs ^ (draw.ps * 0x9e3779b97f4a7c15ull) ^ (uint64_t(draw.width) << 32)
                       ^ draw.height ^ (uint64_t(draw.format) << 16) ^ (uint64_t(draw.ds != 0) << 63);
        const size_t slot = (key ^ (key >> 32)) & (frame_keys_.size() - 1);
        frame_keys_[slot] = key;
        if (!current.changed.number && previous_[slot] != key) current.changed = draw;
    }

    void Submitted(uint64_t signal, uint64_t frame, uint64_t bytes, int32_t image, bool flush, bool prepass) {
        if (!recording) return;
        current.signal = signal;
        current.frame = frame;
        current.bytes = bytes;
        current.image = image;
        current.flush = flush;
        current.prepass = prepass;
        current.guest_sample = guest.load(std::memory_order_relaxed);
        {
            std::lock_guard lock(mutex_);
            history_[next_] = current;
            next_ = (next_ + 1) % history_.size();
            if (used_ < history_.size()) ++used_;
        }
        const uint32_t flags = uint32_t(current.guest_sample);
        if (flags != flags_) {
            flags_ = flags;
            cut_start_ = frame;
            LOGD("gpu-diag: flags=%02X guest=%u render=%llu submit=%llu", flags,
                 uint32_t(current.guest_sample >> 32), U(frame), U(signal));
        }
        // Periodic breadcrumbs also survive a hard hang without a returned VkResult.
        if (!flush && (frame % 300 == 0 || (flags && frame - cut_start_ < 90 && (frame - cut_start_) % 10 == 0))) {
            Summary(current, "queued");
            logx::Flush();
        }
        if (!flush) {
            previous_ = frame_keys_;
            frame_keys_.fill(0);
        }
    }

    void Completed(uint64_t signal) { completed_.store(signal, std::memory_order_relaxed); }
    void Waiting(uint64_t signal) { waiting_.store(signal, std::memory_order_relaxed); }

    void Dump(const char* operation, int result) {
        if (!br::logger::IsVerbose()) return;
        std::lock_guard lock(mutex_);
        if (!used_ || dumped_) return;
        dumped_ = true;
        const auto done = completed_.load(std::memory_order_relaxed);
        LOGD("gpu-diag: failure=%s result=%d completed=%llu waiting=%llu (unconfirmed != faulting)",
             operation, result, U(done), U(waiting_.load(std::memory_order_relaxed)));
        for (size_t i = 0; i < used_; ++i) {
            const auto& b = history_[(next_ + history_.size() - used_ + i) % history_.size()];
            Summary(b, b.signal <= done ? "complete" : "unconfirmed");
            if (b.signal <= done || !b.draws) continue;
            if (b.changed.number) Detail(b.changed, "candidate");
            if (b.draws > 4) Detail(b.first);
            for (uint32_t j = b.draws > 4 ? b.draws - 4 : 0; j < b.draws; ++j) Detail(b.tail[j % 4]);
        }
    }

private:
    static unsigned long long U(uint64_t v) { return static_cast<unsigned long long>(v); }
    static void Summary(const Batch& b, const char* status) {
        LOGD("gpu-diag: %s submit=%llu render=%llu guest=%u flags=%02X image=%d flush=%d prepass=%d "
             "draw=%u pass=%u blit=%u feedback=%u newPSO=%u ring=%llu uploads=%u lastTex=%08X/%02X/%ux%u/m%u sig=%016llX",
             status, U(b.signal), U(b.frame), uint32_t(b.guest_sample >> 32), uint32_t(b.guest_sample),
             b.image, int(b.flush), int(b.prepass), b.draws, b.passes, b.blits, b.feedback, b.compiles,
             U(b.bytes), b.uploads, b.tex_data, b.tex_fmt, b.tex_w, b.tex_h, b.tex_levels, U(b.signature));
    }
    static void Detail(const Draw& d, const char* kind = "sample") {
        LOGD("gpu-diag: %s draw=%u pass=%u rt=%08X ds=%08X %ux%u vs=%016llX ps=%016llX prim=%u v=%u i=%u "
             "base=%d stages=%X t0=vk%u/%ux%u blend=%u mask=%X zw=%u", kind, d.number, d.pass, d.rt, d.ds,
             d.width, d.height, U(d.vs), U(d.ps), d.prim, d.vertices, d.indices, d.base, d.stages,
             d.format, d.tex_w, d.tex_h, d.blend, d.mask, d.zwrite);
    }
    std::mutex mutex_;
    std::array<uint64_t, 256> previous_{}, frame_keys_{};
    std::array<Batch, 8> history_{};
    size_t next_ = 0, used_ = 0;
    uint32_t flags_ = 0;
    uint64_t cut_start_ = 0;
    std::atomic<uint64_t> completed_{0}, waiting_{0};
    bool dumped_ = false;
};

inline History gpu;
}  // namespace sh2::trace
