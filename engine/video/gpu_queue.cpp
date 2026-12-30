// The Vulkan backend on a thread of its own. The title's render thread records each call with what the console
// takes at call time (state changes, resource headers, indices, rects) and goes on; vertex, texture and surface memory
// are read when the draw runs, as the console's GPU reads them after the call returns. The XDK's fences, busy checks
// and locks wait for that.
#include <arm_neon.h>
#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/diag.h"
#include "core/log.h"
#include "core/perf_hint.h"
#include "gpu/backend.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

// commands handed over at once, so the render thread keeps close behind and a wait is short
constexpr uint32_t kBatchCommands = 64;

// resource headers the render thread reads: common, data, lock, format, size
constexpr uint32_t kHeaderBytes = 20;
constexpr uint32_t kHeaderSlot = 32;
constexpr uint32_t kHeaderRing = 1u << 20;  // guest memory for header copies; a copy is renewed after half a ring
constexpr uint32_t kVbRingSize = 8u << 20;  // 8 MB rotating snapshot ring for dynamic VBs (eliminates SH2/SH4 WaitResource stalls!)
constexpr uint32_t kMaxSnapVbBytes = 256u * 1024u;

enum class WaitFor : uint8_t { ReadBack, Resource, Fence, Flush, Copy, Frame, Count };

enum class Op : uint8_t { State, Draw, Clear, Copy, Present, Sync, RecordLate, Flush, Gamma, ClearReport, GetReport };

struct Cmd {
    Op op;
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t c = 0;
    uint32_t d = 0;
    float f = 0;
    // data and size: bytes in Batch::bytes
    uint32_t data = 0;
    uint32_t size = 0;
    // index in Batch::vs / ps: the shader changed
    int32_t vs = -1;
    int32_t ps = -1;
    Surface s1;
    Surface s2;
};

struct Batch {
    uint64_t id = 0;
    std::vector<Cmd> cmds;
    std::vector<uint8_t> bytes;
    std::vector<std::shared_ptr<VertexShader>> vs;
    std::vector<std::shared_ptr<PixelShader>> ps;
};

// the plain data in State, around its shader pointers and the resource headers (sent as copies); of the transforms only
// view, projection, texture and world are drawn with, of the simple render states only those native/vulkan.cpp and
// MakePixelKey read: alpha test to depth offset, the combiner constants and the final combiner constants
struct Range {
    size_t off;
    size_t len;
};
size_t At(const State& s, const void* p) {
    return size_t(static_cast<const uint8_t*>(p) - reinterpret_cast<const uint8_t*>(&s));
}
// bytes of the simple render states from method first to method last
size_t SimpleBytes(uint32_t first, uint32_t last) { return size_t(last - first) + sizeof(uint32_t); }
std::vector<Range> CommonStateRanges() {
    static const State s;
    return {
        {At(s, &s.simple[kMAlphaTestEnable >> 2]), SimpleBytes(kMAlphaTestEnable, kMDepthOffset)},
        {At(s, &s.simple[kMPsConstant0 >> 2]), SimpleBytes(kMPsConstant0, kMPsAlphaOutputs - 4)},
        {At(s, &s.simple[kMPsFinalConstant0 >> 2]), SimpleBytes(kMPsFinalConstant0, kMPsFinalConstant1)},
        {At(s, &s.rs), At(s, &s.textures) - At(s, &s.rs)},
        {At(s, &s.index_buffer), At(s, &s.vs) - At(s, &s.index_buffer)},
        {At(s, &s.psc), At(s, &s.rt) - At(s, &s.psc)},
        {At(s, &s.scissor_count), At(s, &s.transforms) - At(s, &s.scissor_count)},
        {At(s, &s.light_enable), sizeof(State) - At(s, &s.light_enable)},
    };
}
Range VscStateRange() {
    static const State s;
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
    return {At(s, &s.vsc[kPcVsBase]), kPcVsCount * sizeof(s.vsc[0])};
#else
    return {At(s, &s.vsc), sizeof(s.vsc)};
#endif
}
std::vector<Range> FixedStateRanges() {
    static const State s;
    return {
        {At(s, &s.transforms[2]), 2 * sizeof(s.transforms[0])},
        {At(s, &s.transforms[16]), 4 * sizeof(s.transforms[0])},
        {At(s, &s.transforms[256]), sizeof(s.transforms[0])},
        {At(s, &s.material), At(s, &s.light_enable) - At(s, &s.material)},
    };
}

// equal bytes, 16 at a time: most of the state is compared on every draw
bool Same(const uint8_t* a, const uint8_t* b, size_t n) {
    size_t i = 0;
    uint8x16_t diff = vdupq_n_u8(0);
    for (; i + 16 <= n; i += 16) diff = vorrq_u8(diff, veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
    if (vmaxvq_u8(diff)) return false;
    return i == n || !std::memcmp(a + i, b + i, n - i);
}

constexpr size_t kPiece = 64;  // bytes compared and sent at once

// equal 64 byte pieces, the scan over the state on every draw
bool SamePiece(const uint8_t* a, const uint8_t* b) {
    uint8x16_t diff = vdupq_n_u8(0);
    for (size_t i = 0; i < kPiece; i += 16) diff = vorrq_u8(diff, veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
    return vmaxvq_u8(diff) == 0;
}

using Clock = std::chrono::steady_clock;
uint64_t Ns(Clock::time_point t) {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count());
}

class Threaded final : public Backend {
public:
    explicit Threaded(std::unique_ptr<Backend> inner)
        : inner_(std::move(inner)),
          ranges_(CommonStateRanges()),
          vsc_range_(VscStateRange()),
          ff_ranges_(FixedStateRanges()) {
        ring_ = mem::AllocSystem(kHeaderRing, 64);
        vb_ring_ = mem::AllocSystem(kVbRingSize, 64);
        cur_ = NewBatch();
        std::thread([this] { Run(); }).detach();
    }
    ~Threaded() override {
        {
            std::lock_guard lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        std::unique_lock lock(m_);
        // at exit the worker may be gone mid-batch: then the inner backend is left, not freed under it
        if (!done_cv_.wait_for(lock, std::chrono::milliseconds(500), [&] { return exited_; })) (void)inner_.release();
    }

    bool Init(uint32_t width, uint32_t height) override { return inner_->Init(width, height); }

    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override {
        auto t = Clock::now();
        // Adaptive Dynamic-VB Snapshotting: for any Vertex Buffer that the game previously blocked on via
        // WaitResource (D3D_BlockOnResource / BlockUntilNotBusy), snapshot the exact drawn vertex slice into
        // vb_ring_ right now so the CPU can overwrite the original VB immediately on the next frame with 0ms stall!
        std::array<State::Stream, 16> snap_streams;
        uint32_t snap_mask = 0;
        if (!dynamic_vbs_.empty() && vb_ring_ && count > 0) {
            bool any_dyn = false;
            for (const auto& st : s.streams) {
                if (st.vb && dynamic_vbs_.count(st.vb)) {
                    any_dyn = true;
                    break;
                }
            }
            if (any_dyn) {
                uint32_t first_v = start;
                uint32_t span = count;
                if (indices) {
                    uint16_t lo = 0xFFFFu, hi = 0u;
                    uint32_t i = 0;
                    if (count >= 8) {
                        uint16x8_t vlo = vdupq_n_u16(0xFFFFu);
                        uint16x8_t vhi = vdupq_n_u16(0u);
                        for (; i + 8 <= count; i += 8) {
                            uint16x8_t v = vld1q_u16(reinterpret_cast<const uint16_t*>(indices + i * 2));
                            vlo = vminq_u16(vlo, v);
                            vhi = vmaxq_u16(vhi, v);
                        }
                        lo = vminvq_u16(vlo);
                        hi = vmaxvq_u16(vhi);
                    }
                    for (; i < count; ++i) {
                        uint16_t v;
                        std::memcpy(&v, indices + i * 2, 2);
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                    first_v = uint32_t(lo) + s.base_vertex;
                    span = uint32_t(hi - lo) + 1u;
                }
                snap_streams = s.streams;
                for (size_t i = 0; i < 16; ++i) {
                    const auto& st = s.streams[i];
                    if (!st.vb || !dynamic_vbs_.count(st.vb)) continue;
                    uint32_t stride = st.stride ? st.stride : (s.vs ? s.vs->stream_stride[i] : 0u);
                    if (!stride || !span) continue;
                    uint64_t byte_off64 = uint64_t(first_v) * stride;
                    uint64_t byte_len64 = uint64_t(span) * stride;
                    if (byte_len64 == 0 || byte_len64 > kMaxSnapVbBytes || byte_off64 > 0x08000000ull) continue;
                    uint32_t byte_off = uint32_t(byte_off64);
                    uint32_t byte_len = uint32_t(byte_len64);
                    uint32_t src_va = mem::VirtualFromPhysical(kernel::R32(st.vb + 4));
                    if (!src_va || !mem::IsCommitted(src_va + byte_off) ||
                        !mem::IsCommitted(src_va + byte_off + byte_len - 1u)) {
                        continue;
                    }
                    uint32_t snap_va = AllocVbSnap(byte_len);
                    // Ensure snap_va - byte_off stays above physical RAM (<64MB) so VirtualFromPhysical(PhysicalFromVirtual) is identity
                    if (!snap_va || snap_va <= byte_off || (snap_va - byte_off) < 0x10000000u) continue;
                    std::memcpy(kernel::HostPtr(snap_va), kernel::HostPtr(src_va + byte_off), byte_len);
                    uint8_t hdr[12] = {};
                    std::memcpy(hdr, kernel::HostPtr(st.vb), 12);
#if defined(SH_GAME_SH3_PC) || defined(SH_GAME_CHAOS)
                    // The snapshot address is recycled independently of the source VB.
                    std::memset(hdr + 8, 0, 4);
#endif
                    uint32_t fake_pa = mem::PhysicalFromVirtual(snap_va - byte_off);
                    std::memcpy(hdr + 4, &fake_pa, 4);
                    snap_streams[i].vb = Scratch(hdr, 12);
                    snap_mask |= (1u << i);
                }
            }
        }
        const uint32_t samplers = s.ps ? s.ps->pc_sampler_mask : 0xFu;
        SendState(s, false, snap_mask ? &snap_streams : nullptr, snap_mask, samplers);
        Cmd c{Op::Draw};
        c.a = prim;
        c.b = start;
        c.c = count;
        if (indices) {
            c.d = 1;
            c.data = Put(indices, size_t(count) * 2);
        }
        cur_->cmds.push_back(c);
        for (size_t i = 0; i < s.textures.size(); ++i) {
            if (!(samplers & (1u << i))) continue;
            Use(s.textures[i]);
            Use(s.palettes[i]);
        }
        for (size_t i = 0; i < s.streams.size(); ++i) {
            if (!(snap_mask & (1u << i))) Use(s.streams[i].vb);
        }
        Use(s.rt.header);
        Use(s.zs.header);
        Written(s.rt);
        if (cur_->cmds.size() >= kBatchCommands) Submit();
        g_perf_capture_ns += Ns(t);
    }

    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override {
        auto t = Clock::now();
        SendState(s, true);
        Cmd c{Op::Clear};
        c.a = count;
        c.b = flags;
        c.c = color;
        c.d = stencil;
        c.f = z;
        if (count && rects) {
            c.data = Put(rects, size_t(count) * 16);
            c.size = count * 16;
        }
        cur_->cmds.push_back(c);
        Use(s.rt.header);
        Use(s.zs.header);
        if (flags & kClearTarget) Written(s.rt);
        g_perf_capture_ns += Ns(t);
    }

    // rects and points are taken now; the copy itself, CPU or GPU, runs in order like the console's
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
              uint32_t dst_points) override {
        auto t = Clock::now();
        Cmd c{Op::Copy};
        c.a = count;
        c.b = count && src_rects ? Scratch(kernel::HostPtr(src_rects), count * 16) : 0;
        c.c = count && dst_points ? Scratch(kernel::HostPtr(dst_points), count * 8) : 0;
        c.s1 = src;
        c.s1.header = Header(src.header);
        c.s2 = dst;
        c.s2.header = Header(dst.header);
        cur_->cmds.push_back(c);
        Use(src.header);
        Use(dst.header);
        Written(dst);
        g_perf_capture_ns += Ns(t);
    }

    void Present(const Surface& front) override {
        br::perf::JoinThread();
        auto t = Clock::now();
        // Flush pending draws into their own batch BEFORE queueing Op::Present so WaitResource() on
        // Frame N+1 unblocks as soon as Frame N's draws finish reading guest RAM — instead of stalling
        // 3-5ms waiting for AcquireImage / DrawFrame / vkQueuePresentKHR / ResetFrame!
        if (!cur_->cmds.empty()) Submit();
        Cmd c{Op::Present};
        c.s1 = front;
        c.s1.header = Header(front.header);
        cur_->cmds.push_back(c);
        Use(front.header);
        uint64_t id = Submit();
        g_perf_capture_ns += Ns(t);
        // Triple-buffered render pipelining (matches kFrames=3 in VulkanBackend): allows 1 frame in
        // flight on the render thread while the GPU finishes the prior frame, absorbing transient
        // mobile TBDR spikes without making the main thread miss VBlank (eliminates 33.3ms stutters!).
        Wait(prev_present_, WaitFor::Frame, nullptr);
        prev_present_ = last_present_;
        last_present_ = id;
    }

    void Sync(uint32_t data, uint32_t) override { ReadBack(data, false); }

    void SyncLate(uint32_t data) override {
        if (!inner_->DeliverLate(data)) {
            if (diag::Perf()) {
                LOG_FIRST(16, "render thread: no finished copy of %08X for a NOOVERWRITE lock, reading it back now", data);
            }
            written_.insert(data);
            ReadBack(data, true);
        }
        Cmd c{Op::RecordLate};
        c.a = data;
        cur_->cmds.push_back(c);
    }

    void Flush() override {
        cur_->cmds.push_back(Cmd{Op::Flush});
        Wait(Submit(), WaitFor::Flush, "flush");
    }

    void SetGamma(const uint8_t* ramp) override {
        Cmd c{Op::Gamma};
        c.data = Put(ramp, 768);
        cur_->cmds.push_back(c);
    }

    void ClearReport() override { cur_->cmds.push_back(Cmd{Op::ClearReport}); }
    void GetReport(uint32_t report) override {
        Cmd c{Op::GetReport};
        c.a = report;
        cur_->cmds.push_back(c);
    }

    uint32_t Fence() override { return uint32_t(cur_->id); }
    bool FencePending(uint32_t fence) override { return fence > done_.load(); }
    void WaitFence(uint32_t fence) override { Wait(fence, WaitFor::Fence, "fence"); }
    bool Busy(uint32_t resource) override {
        auto it = last_use_.find(resource);
        return it != last_use_.end() && it->second > done_.load();
    }
    void WaitResource(uint32_t resource) override {
        auto it = last_use_.find(resource);
        if (it != last_use_.end()) Wait(it->second, WaitFor::Resource, "resource");
        // Promote repeatedly-locked Vertex Buffers (D3DCOMMON_TYPE_VERTEXBUFFER == 0x00000) to adaptive
        // snapshot mode so subsequent frames never stall waiting for the render thread / Present!
        if (resource && vb_ring_ && mem::IsCommitted(resource) &&
            (kernel::R32(resource) & 0x70000u) == 0u && dynamic_vbs_.size() < 256u) {
            dynamic_vbs_.insert(resource);
        }
    }

private:
    Batch* NewBatch() {
        Batch* b;
        {
            std::lock_guard lock(m_);
            if (free_.empty()) {
                b = new Batch;
            } else {
                b = free_.back();
                free_.pop_back();
            }
        }
        b->id = ++next_id_;
        return b;
    }

    uint32_t Put(const void* p, size_t n) {
        size_t at = (cur_->bytes.size() + 3) & ~size_t(3);
        cur_->bytes.resize(at + n);
        std::memcpy(cur_->bytes.data() + at, p, n);
        return uint32_t(at);
    }

    void ReadBack(uint32_t data, bool late) {
        // only surfaces the GPU wrote since the last read-back hold anything newer than guest memory
        if (!written_.erase(data)) return;
        (late ? g_perf_sync_late : g_perf_sync_block)++;
        if (diag::Perf() && logged_.insert(uint64_t(data) << 1 | (late ? 1 : 0)).second) {
            const char* why = late ? "a NOOVERWRITE lock without a finished copy" : "a lock / BlockOnResource";
            LOGI("render thread: read-back of %08X for %s", data, why);
        }
        Cmd c{Op::Sync};
        c.a = data;
        cur_->cmds.push_back(c);
        Wait(Submit(), WaitFor::ReadBack, "read-back");
    }

    // bytes the render thread reads through a guest address, in the header ring
    uint32_t Scratch(const void* p, uint32_t n) {
        uint32_t size = (n + kHeaderSlot - 1) & ~(kHeaderSlot - 1);
        if (ring_pos_ % kHeaderRing + size > kHeaderRing) ring_pos_ += kHeaderRing - ring_pos_ % kHeaderRing;
        uint32_t at = ring_ + uint32_t(ring_pos_ % kHeaderRing);
        ring_pos_ += size;
        std::memcpy(kernel::HostPtr(at), p, n);
        return at;
    }

    uint32_t AllocVbSnap(uint32_t n) {
        constexpr uint32_t half = kVbRingSize / 2;
        if (!vb_ring_ || !n || n > half) return 0;
        const uint32_t size = (n + 63u) & ~63u;
        // Never straddle a half. Check the fence before recycling its first
        // byte, including an exact fit and a wrap that skips end padding.
        if (vb_half_used_ + size > half) {
            Wait(vb_half_id_, WaitFor::Frame, nullptr);
            vb_half_id_ = cur_->id;
            vb_half_start_ ^= half;
            vb_half_used_ = 0;
        }
        const uint32_t at = vb_ring_ + vb_half_start_ + vb_half_used_;
        vb_half_used_ += size;
        return at;
    }

    // A header as it is now. The console's push buffer takes a texture's format and address, and a surface's or vertex
    // buffer's address, when they are set; the title points the same header elsewhere before the GPU gets there.
    uint32_t Header(uint32_t header) {
        if (!header || !ring_) return header;
        // vertex buffer, index buffer and palette headers are 12 bytes: reading 20 can run off the end of the heap
        const uint32_t type = kernel::R32(header) & 0x70000;  // 0 vertex, 0x10000 index, 0x30000 palette
        uint8_t now[kHeaderBytes] = {};
        std::memcpy(now, kernel::HostPtr(header), type < 0x20000 || type == 0x30000 ? 12 : kHeaderBytes);
        Recent<HeaderCopy>& r = recent_headers_[(header >> 3) & 63];
        HeaderCopy& c = r.key == header ? *r.value : headers_[header];
        r = {header, &c};
        if (c.made && !std::memcmp(c.bytes, now, kHeaderBytes) && ring_pos_ - c.made < kHeaderRing / 2) return c.at;
        c.at = Scratch(now, kHeaderBytes);
        c.made = ring_pos_;
        std::memcpy(c.bytes, now, kHeaderBytes);
        return c.at;
    }

    void WriteDelta(size_t off, const void* value, size_t n) {
        std::memcpy(reinterpret_cast<uint8_t*>(&sent_) + off, value, n);
        uint32_t head[2] = {uint32_t(off), uint32_t(n)};
        size_t at = cur_->bytes.size();
        cur_->bytes.resize(at + 8 + n);
        std::memcpy(cur_->bytes.data() + at, head, 8);
        std::memcpy(cur_->bytes.data() + at + 8, value, n);
    }

    void Delta(const void* field, const void* value, size_t n) {
        if (!Same(static_cast<const uint8_t*>(field), static_cast<const uint8_t*>(value), n))
            WriteDelta(At(sent_, field), value, n);
    }

    // Compare each block once. Adjacent dirty blocks (e.g. bone matrices)
    // share one packet header and one memcpy on the render thread.
    void SendRange(const uint8_t* now, const Range& r) {
        const uint8_t* sent = reinterpret_cast<const uint8_t*>(&sent_);
        size_t off = r.off, first = off;
        const size_t end = r.off + r.len;
        for (; off + kPiece <= end; off += kPiece) {
            if (!SamePiece(sent + off, now + off)) continue;
            if (first < off) WriteDelta(first, now + first, off - first);
            first = off + kPiece;
        }
        if (off < end && !Same(sent + off, now + off, end - off)) off = end;
        if (first < off) WriteDelta(first, now + first, off - first);
    }

    // what changed since the last command, in 64 byte pieces
    void SendState(const State& s, bool is_clear = false, const std::array<State::Stream, 16>* snap_streams = nullptr,
                   uint32_t snap_mask = 0, uint32_t samplers = 0xFu) {
        const uint8_t* now = reinterpret_cast<const uint8_t*>(&s);
        Cmd c{Op::State};
        size_t first = cur_->bytes.size();
        for (const Range& r : ranges_) SendRange(now, r);
        if (!is_clear) {
            bool prog_vs = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
            if (prog_vs) {
                SendRange(now, vsc_range_);
            } else {
                for (const Range& r : ff_ranges_) SendRange(now, r);
            }
        }
        std::array<uint32_t, 4> textures{}, palettes{};
        for (size_t i = 0; i < textures.size(); i++) {
            if (!(samplers & (1u << i))) continue;
            textures[i] = Header(s.textures[i]);
            palettes[i] = Header(s.palettes[i]);
        }
        Delta(&sent_.textures, &textures, sizeof(textures));
        Delta(&sent_.palettes, &palettes, sizeof(palettes));
        auto streams = snap_streams ? *snap_streams : s.streams;
        for (size_t i = 0; i < streams.size(); ++i) {
            if (!(snap_mask & (1u << i))) streams[i].vb = Header(streams[i].vb);
        }
        Delta(&sent_.streams, &streams, sizeof(streams));
        Surface rt = s.rt;
        Surface zs = s.zs;
        rt.header = Header(rt.header);
        zs.header = Header(zs.header);
        Delta(&sent_.rt, &rt, sizeof(rt));
        Delta(&sent_.zs, &zs, sizeof(zs));
        if (s.vs.get() != sent_.vs.get()) {
            sent_.vs = s.vs;
            c.vs = int32_t(cur_->vs.size());
            cur_->vs.push_back(s.vs);
        }
        if (s.ps.get() != sent_.ps.get()) {
            sent_.ps = s.ps;
            c.ps = int32_t(cur_->ps.size());
            cur_->ps.push_back(s.ps);
        }
        if (cur_->bytes.size() == first && c.vs < 0 && c.ps < 0) return;
        c.data = uint32_t(first);
        c.size = uint32_t(cur_->bytes.size() - first);
        cur_->cmds.push_back(c);
    }

    // resources by guest header: the batch that last read them
    void Use(uint32_t header) {
        if (!header) return;
        Recent<uint64_t>& r = recent_uses_[(header >> 3) & 63];
        if (r.key != header) r = {header, &last_use_[header]};
        *r.value = cur_->id;
    }
    void Written(const Surface& s) {
        if (s.header) written_.insert(mem::VirtualFromPhysical(s.data));
    }

    uint64_t Submit() {
        uint64_t id = cur_->id;
        {
            std::lock_guard lock(m_);
            queue_.push_back(cur_);
        }
        cv_.notify_one();
        cur_ = NewBatch();
        return id;
    }

    void Wait(uint64_t id, WaitFor kind, const char* why) {
        if (!id || done_.load() >= id) return;
        if (id >= cur_->id) id = Submit();
        auto t = Clock::now();
        {
            std::unique_lock lock(m_);
            done_cv_.wait(lock, [&] { return done_.load() >= id; });
        }
        uint64_t ns = Ns(t);
        g_perf_wait_ns += ns;
        g_perf_wait_kind_ns[size_t(kind)] += ns;
        if (why) {
            g_perf_waits++;
            if (diag::Perf()) LOG_FIRST(32, "render thread: the title waited %.2f ms for a %s", ns / 1e6, why);
        }
    }

    void Run() {
        pthread_setname_np(pthread_self(), "render");
        br::perf::JoinThread();
        for (;;) {
            Batch* b;
            {
                std::unique_lock lock(m_);
                cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) break;
                b = queue_.front();
                queue_.pop_front();
            }
            auto rt = Clock::now();
            for (const Cmd& c : b->cmds) Execute(*b, c);
            g_perf_render_ns += Ns(rt);
            uint64_t id = b->id;
            b->cmds.clear();
            b->bytes.clear();
            b->vs.clear();
            b->ps.clear();
            {
                std::lock_guard lock(m_);
                free_.push_back(b);
                done_.store(id);
            }
            done_cv_.notify_all();
        }
        std::lock_guard lock(m_);
        exited_ = true;
        done_cv_.notify_all();
    }

    void Execute(const Batch& b, const Cmd& c) {
        const uint8_t* data = b.bytes.data() + c.data;
        switch (c.op) {
            case Op::State: {
                uint8_t* s = reinterpret_cast<uint8_t*>(&state_);
                for (const uint8_t* p = data; p < data + c.size;) {
                    uint32_t head[2];
                    std::memcpy(head, p, 8);
                    std::memcpy(s + head[0], p + 8, head[1]);
                    p += 8 + head[1];
                }
                if (c.vs >= 0) state_.vs = b.vs[size_t(c.vs)];
                if (c.ps >= 0) state_.ps = b.ps[size_t(c.ps)];
                break;
            }
            case Op::Draw: inner_->Draw(state_, c.a, c.b, c.c, c.d ? data : nullptr); break;
            case Op::Clear: inner_->Clear(state_, c.a, c.size ? data : nullptr, c.b, c.c, c.f, c.d); break;
            case Op::Copy: inner_->Copy(c.s1, c.s2, c.a, c.b, c.c); break;
            case Op::Present: inner_->Present(c.s1); break;
            case Op::Sync: inner_->Sync(c.a, 0); break;
            case Op::RecordLate: inner_->RecordLate(c.a); break;
            case Op::Flush: inner_->Flush(); break;
            case Op::Gamma: inner_->SetGamma(data); break;
            case Op::ClearReport: inner_->ClearReport(); break;
            case Op::GetReport: inner_->GetReport(c.a); break;
        }
    }

    std::unique_ptr<Backend> inner_;
    std::vector<Range> ranges_;
    Range vsc_range_;
    std::vector<Range> ff_ranges_;

    // the title's thread
    struct HeaderCopy {
        uint32_t at = 0;
        uint64_t made = 0;  // ring_pos_ after it was written
        uint8_t bytes[kHeaderBytes];
    };
    std::unordered_map<uint32_t, HeaderCopy> headers_;
    // the last few lookups, in front of the maps (their elements stay put)
    template <typename T>
    struct Recent {
        uint32_t key = 0;
        T* value = nullptr;
    };
    std::array<Recent<HeaderCopy>, 64> recent_headers_{};
    std::array<Recent<uint64_t>, 64> recent_uses_{};
    uint32_t ring_ = 0;
    uint64_t ring_pos_ = 0;
    uint32_t vb_ring_ = 0;
    uint32_t vb_half_start_ = 0, vb_half_used_ = 0;
    uint64_t vb_half_id_ = 0;
    std::unordered_set<uint32_t> dynamic_vbs_;
    Batch* cur_ = nullptr;
    State sent_;  // the state as the render thread will have it
    std::unordered_map<uint32_t, uint64_t> last_use_;
    std::unordered_set<uint32_t> written_;  // surfaces drawn since their last read-back, by data address
    std::unordered_set<uint64_t> logged_;   // perf diagnostic: read-backs named once, by address and kind
    uint64_t next_id_ = 0;
    uint64_t last_present_ = 0;
    uint64_t prev_present_ = 0;

    // the render thread
    State state_;

    std::mutex m_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::deque<Batch*> queue_;
    std::vector<Batch*> free_;
    std::atomic<uint64_t> done_{0};
    bool stop_ = false;
    bool exited_ = false;
};

}  // namespace

std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner) {
    return std::make_unique<Threaded>(std::move(inner));
}

}  // namespace gpu
