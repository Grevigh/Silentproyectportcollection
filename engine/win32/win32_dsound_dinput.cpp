// DirectSound8 + DirectInput8 COM bridge for SH3 PC on our unified SDL3 audio & input::Poll(0) runtime.
#include "win32/win32_bridge.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "audio/audio.h"
#include "core/config.h"
#include "core/input.h"
#include "core/log.h"
#include "kernel/memory.h"

namespace win32 {

namespace {

using kernel::R16;
using kernel::R32;
using kernel::W16;
using kernel::W32;

constexpr uint32_t DS_OK = 0;
constexpr uint32_t DSERR_INVALIDPARAM = 0x80070057u;
constexpr uint32_t DSERR_NOINTERFACE = 0x80004002u;
constexpr uint32_t DIERR_OBJECTNOTFOUND = 0x80070002u;

// ============================================================================
// DirectSound8 Real-Time Mixer (48 kHz Stereo Float via audio::StartOutput)
// ============================================================================

struct PcmBlock {
    uint32_t va = 0;
    uint32_t size = 0;
    explicit PcmBlock(uint32_t bytes) : size(bytes) {
        va = mem::AllocSystem(bytes, 16);
        if (va) std::memset(kernel::HostPtr(va), 0, bytes);
    }
    ~PcmBlock() {
        if (va) mem::FreeSystem(va);
    }
};

struct NotifyPoint {
    uint32_t offset = 0;  // byte offset, or 0xFFFFFFFF = DSBPN_OFFSETSTOP
    uint32_t event_handle = 0;
};

struct DsBuffer {
    uint32_t id = 0;
    uint32_t guest_va = 0;
    std::shared_ptr<PcmBlock> pcm;
    uint32_t pcm_va = 0;
    uint32_t pcm_size = 0;
    bool primary = false;
    uint16_t format_tag = 1;  // WAVE_FORMAT_PCM
    uint16_t channels = 2;
    uint32_t sample_rate = 44100;
    uint16_t bits_per_sample = 16;
    uint16_t block_align = 4;
    uint32_t frequency = 44100;
    int32_t volume_mb = 0;  // millibels: 0 = full, -10000 = silent
    int32_t pan_mb = 0;     // -10000..+10000
    float gain_l = 1.0f;
    float gain_r = 1.0f;
    bool playing = false;
    bool looping = false;
    double play_pos_frames = 0.0;
    uint32_t refcount = 1;
    std::vector<NotifyPoint> notifies;

    void UpdateGains() {
        float gain = (volume_mb <= -9999) ? 0.0f : std::pow(10.0f, float(volume_mb) / 2000.0f);
        float pan_l = (pan_mb > 0) ? std::pow(10.0f, -float(pan_mb) / 2000.0f) : 1.0f;
        float pan_r = (pan_mb < 0) ? std::pow(10.0f, float(pan_mb) / 2000.0f) : 1.0f;
        gain_l = gain * pan_l;
        gain_r = gain * pan_r;
    }
};

std::mutex g_ds_mutex;
std::unordered_map<uint32_t, std::shared_ptr<DsBuffer>> g_ds_buffers;
uint32_t g_next_ds_id = 1;
std::atomic<bool> g_audio_started{false};

uint32_t g_vt_ds8 = 0;
uint32_t g_vt_dsbuf = 0;
uint32_t g_vt_dsnotify = 0;
uint32_t g_vt_ds3dbuf = 0;
uint32_t g_vt_ds3dlistener = 0;

void MixDirectSound(float* out, uint32_t frames) {
    std::memset(out, 0, size_t(frames) * 2 * sizeof(float));
    const auto& cfg = br::config::Current();
    if (cfg.muted || cfg.master_volume == 0) return;
    const float master_gain = float(std::min<uint32_t>(cfg.master_volume, 100u)) * 0.01f;

    uint32_t events_to_signal[64];
    uint32_t event_count = 0;
    auto push_event = [&](uint32_t h) {
        if (h && event_count < 64u) events_to_signal[event_count++] = h;
    };

    {
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    for (auto& kv : g_ds_buffers) {
        auto& buf = kv.second;
        if (!buf || buf->primary || !buf->playing || !buf->pcm_va || buf->pcm_size == 0) continue;
        if (buf->block_align == 0 || buf->channels == 0) continue;
        const uint32_t total_frames = buf->pcm_size / buf->block_align;
        if (total_frames == 0) continue;

        const uint8_t* pcm = static_cast<const uint8_t*>(kernel::HostPtr(buf->pcm_va));
        if (!pcm) continue;

        const float gl = buf->gain_l * master_gain;
        const float gr = buf->gain_r * master_gain;
        const double step = double(buf->frequency ? buf->frequency : buf->sample_rate) / double(audio::kRate);
        const double old_pos = buf->play_pos_frames;
        double pos = old_pos;
        const bool looping = buf->looping;
        bool stopped_now = false;

        if (gl <= 1e-6f && gr <= 1e-6f) {
            // Silent playing buffer: advance play cursor cheaply without sampling PCM
            pos += step * double(frames);
            if (pos >= double(total_frames)) {
                if (looping) pos = std::fmod(pos, double(total_frames));
                else { buf->playing = false; pos = 0.0; stopped_now = true; }
            }
            buf->play_pos_frames = pos;
        } else if (buf->bits_per_sample == 16 && buf->channels == 2 && buf->block_align == 4) {
            // Fast path: 16-bit stereo PCM (BGM / Criware streams)
            const auto* s16 = reinterpret_cast<const int16_t*>(pcm);
            constexpr float kInv32768 = 1.0f / 32768.0f;
            const float sl_scale = gl * kInv32768;
            const float sr_scale = gr * kInv32768;
            for (uint32_t i = 0; i < frames; ++i) {
                uint32_t idx0 = uint32_t(pos);
                if (idx0 >= total_frames) {
                    if (looping) {
                        pos = std::fmod(pos, double(total_frames));
                        idx0 = uint32_t(pos);
                    } else {
                        buf->playing = false;
                        pos = 0.0;
                        stopped_now = true;
                        break;
                    }
                }
                uint32_t idx1 = idx0 + 1;
                if (idx1 >= total_frames) idx1 = looping ? 0 : idx0;
                const float frac = float(pos - double(idx0));
                const float l0 = float(s16[idx0 * 2 + 0]);
                const float r0 = float(s16[idx0 * 2 + 1]);
                const float l1 = float(s16[idx1 * 2 + 0]);
                const float r1 = float(s16[idx1 * 2 + 1]);
                out[i * 2 + 0] += (l0 + (l1 - l0) * frac) * sl_scale;
                out[i * 2 + 1] += (r0 + (r1 - r0) * frac) * sr_scale;
                pos += step;
            }
            buf->play_pos_frames = pos;
        } else if (buf->bits_per_sample == 16 && buf->channels == 1 && buf->block_align == 2) {
            // Fast path: 16-bit mono PCM (SFX / footsteps / voices)
            const auto* s16 = reinterpret_cast<const int16_t*>(pcm);
            constexpr float kInv32768 = 1.0f / 32768.0f;
            const float sl_scale = gl * kInv32768;
            const float sr_scale = gr * kInv32768;
            for (uint32_t i = 0; i < frames; ++i) {
                uint32_t idx0 = uint32_t(pos);
                if (idx0 >= total_frames) {
                    if (looping) {
                        pos = std::fmod(pos, double(total_frames));
                        idx0 = uint32_t(pos);
                    } else {
                        buf->playing = false;
                        pos = 0.0;
                        stopped_now = true;
                        break;
                    }
                }
                uint32_t idx1 = idx0 + 1;
                if (idx1 >= total_frames) idx1 = looping ? 0 : idx0;
                const float frac = float(pos - double(idx0));
                const float s = float(s16[idx0]) + (float(s16[idx1]) - float(s16[idx0])) * frac;
                out[i * 2 + 0] += s * sl_scale;
                out[i * 2 + 1] += s * sr_scale;
                pos += step;
            }
            buf->play_pos_frames = pos;
        } else {
            // Generic fallback (8-bit or non-standard block_align)
            auto read_sample = [&](uint32_t frame_idx, int ch) -> float {
                const uint8_t* p = pcm + size_t(frame_idx) * buf->block_align;
                const int c = (buf->channels == 1) ? 0 : ch;
                if (buf->bits_per_sample == 16) {
                    int16_t s = 0;
                    std::memcpy(&s, p + c * 2, 2);
                    return float(s) * (1.0f / 32768.0f);
                }
                if (buf->bits_per_sample == 8) {
                    return static_cast<float>(static_cast<int>(p[c]) - 128) * (1.0f / 128.0f);
                }
                return 0.0f;
            };
            for (uint32_t i = 0; i < frames; ++i) {
                uint32_t idx0 = uint32_t(pos);
                if (idx0 >= total_frames) {
                    if (looping) {
                        pos = std::fmod(pos, double(total_frames));
                        idx0 = uint32_t(pos);
                    } else {
                        buf->playing = false;
                        pos = 0.0;
                        stopped_now = true;
                        break;
                    }
                }
                uint32_t idx1 = idx0 + 1;
                if (idx1 >= total_frames) idx1 = looping ? 0 : idx0;
                float frac = float(pos - double(idx0));
                float sl = read_sample(idx0, 0) * (1.0f - frac) + read_sample(idx1, 0) * frac;
                float sr = (buf->channels == 1)
                               ? sl
                               : (read_sample(idx0, 1) * (1.0f - frac) + read_sample(idx1, 1) * frac);
                out[i * 2 + 0] += sl * gl;
                out[i * 2 + 1] += sr * gr;
                pos += step;
            }
            buf->play_pos_frames = pos;
        }

        if (!buf->notifies.empty()) {
            uint32_t old_byte = uint32_t(old_pos) * buf->block_align;
            uint32_t new_byte = uint32_t(buf->play_pos_frames) * buf->block_align;
            for (const auto& np : buf->notifies) {
                if (np.offset == 0xFFFFFFFFu) {
                    if (stopped_now) push_event(np.event_handle);
                } else {
                    bool crossed = stopped_now
                                       ? (np.offset >= old_byte && np.offset < buf->pcm_size)
                                       : (new_byte >= old_byte
                                              ? (np.offset >= old_byte && np.offset < new_byte)
                                              : (np.offset >= old_byte || np.offset < new_byte));
                    if (crossed) push_event(np.event_handle);
                }
            }
        }
    }
    }

    for (uint32_t i = 0; i < event_count; ++i) {
        win32::SignalEventHandle(events_to_signal[i]);
    }

    for (uint32_t i = 0; i < frames * 2; ++i) {
        out[i] = std::clamp(out[i], -1.0f, 1.0f);
    }
}

void EnsureAudioOutputStarted() {
    bool expected = false;
    if (g_audio_started.compare_exchange_strong(expected, true)) {
        audio::StartOutput(MixDirectSound);
    }
}

std::shared_ptr<DsBuffer> GetDsBuf(uint32_t self_va) {
    if (!self_va) return nullptr;
    uint32_t id = R32(self_va + 4);
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    auto it = g_ds_buffers.find(id);
    return it != g_ds_buffers.end() ? it->second : nullptr;
}

// Generic COM stub methods for 3D listener / 3D buffer
WIN32_STDCALL(ComStubQI, 3) {
    uint32_t self = a[0], out_pp = a[2];
    if (out_pp) W32(out_pp, self);
    return DS_OK;
}
WIN32_STDCALL(ComStubAddRef, 1) { return 2; }
WIN32_STDCALL(ComStubRelease, 1) { return 1; }
WIN32_STDCALL(ComStubOk1, 1) { (void)a; return DS_OK; }
WIN32_STDCALL(ComStubOk2, 2) { (void)a; return DS_OK; }
WIN32_STDCALL(ComStubOk3, 3) { (void)a; return DS_OK; }
WIN32_STDCALL(ComStubOk4, 4) { (void)a; return DS_OK; }
WIN32_STDCALL(ComStubOk5, 5) { (void)a; return DS_OK; }
WIN32_STDCALL(ComStubOk6, 6) { (void)a; return DS_OK; }
WIN32_STDCALL(ComStubOk8, 8) { (void)a; return DS_OK; }

// IDirectSoundNotify methods (4 methods: QI, AddRef, Release, SetNotificationPositions)
WIN32_STDCALL(DSN_AddRef, 1) {
    if (!a[0]) return 1;
    uint32_t rc = R32(a[0] + 8) + 1;
    W32(a[0] + 8, rc);
    return rc;
}
WIN32_STDCALL(DSN_Release, 1) {
    uint32_t self = a[0];
    if (!self) return 0;
    uint32_t rc = R32(self + 8);
    if (rc > 1) {
        W32(self + 8, rc - 1);
        return rc - 1;
    }
    mem::FreeSystem(self);
    return 0;
}
WIN32_STDCALL(DSN_SetNotificationPositions, 3) {
    auto b = GetDsBuf(a[0]);
    uint32_t count = a[1], arr_va = a[2];
    if (!b) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    b->notifies.clear();
    if (count && arr_va) {
        count = std::min<uint32_t>(count, 64u);
        b->notifies.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            NotifyPoint np;
            np.offset = R32(arr_va + i * 8u + 0u);
            np.event_handle = R32(arr_va + i * 8u + 4u);
            b->notifies.push_back(np);
        }
    }
    return DS_OK;
}

// IDirectSoundBuffer8 methods
WIN32_STDCALL(DSB_QueryInterface, 3) {
    uint32_t self = a[0], iid_va = a[1], out_pp = a[2];
    if (!out_pp) return DSERR_INVALIDPARAM;
    uint32_t d1 = iid_va ? R32(iid_va) : 0;
    // IID_IDirectSound3DBuffer = {279AFA86-...}, IID_IDirectSound3DListener = {279AFA84-...}
    if (d1 == 0x279AFA86u) {
        W32(out_pp, AllocComObject(g_vt_ds3dbuf, R32(self + 4)));
        return DS_OK;
    }
    if (d1 == 0x279AFA84u) {
        W32(out_pp, AllocComObject(g_vt_ds3dlistener, R32(self + 4)));
        return DS_OK;
    }
    // IID_IDirectSoundNotify = {B0210783-...}
    if (d1 == 0xB0210783u) {
        W32(out_pp, AllocComObject(g_vt_dsnotify, R32(self + 4)));
        return DS_OK;
    }
    // IID_IKsPropertySet = {31EFAC30-...} (EAX): cleanly decline so game uses standard DirectSound8
    if (d1 == 0x31EFAC30u) {
        W32(out_pp, 0u);
        return DSERR_NOINTERFACE;
    }
    // IID_IUnknown / IID_IDirectSoundBuffer / IID_IDirectSoundBuffer8
    if (d1 == 0x00000000u || d1 == 0x279AFA85u || d1 == 0x6825A449u) {
        W32(out_pp, self);
        if (auto b = GetDsBuf(self)) b->refcount++;
        return DS_OK;
    }
    W32(out_pp, 0u);
    return DSERR_NOINTERFACE;
}

WIN32_STDCALL(DSB_AddRef, 1) {
    if (auto b = GetDsBuf(a[0])) return ++b->refcount;
    return 1;
}

WIN32_STDCALL(DSB_Release, 1) {
    uint32_t self = a[0];
    if (!self) return 0;
    uint32_t id = R32(self + 4);
    std::shared_ptr<DsBuffer> victim;
    uint32_t rem = 0;
    {
        std::lock_guard<std::mutex> lk(g_ds_mutex);
        auto it = g_ds_buffers.find(id);
        if (it == g_ds_buffers.end()) return 0;
        if (--it->second->refcount == 0) {
            it->second->playing = false;
            victim = std::move(it->second);
            g_ds_buffers.erase(it);
        } else {
            rem = it->second->refcount;
        }
    }
    if (victim && victim->guest_va) {
        mem::FreeSystem(victim->guest_va);
    }
    return rem;
}

WIN32_STDCALL(DSB_GetCaps, 2) {
    auto b = GetDsBuf(a[0]);
    uint32_t caps_va = a[1];
    if (!b || !caps_va) return DSERR_INVALIDPARAM;
    uint32_t sz = R32(caps_va);
    if (sz >= 20) {
        W32(caps_va + 4, b->primary ? 0x1u : 0xE2u);
        W32(caps_va + 8, b->pcm_size);
        W32(caps_va + 12, 0);
        W32(caps_va + 16, 0);
    }
    return DS_OK;
}

WIN32_STDCALL(DSB_GetCurrentPosition, 3) {
    auto b = GetDsBuf(a[0]);
    uint32_t p_play = a[1], p_write = a[2];
    if (!b) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    uint32_t play_byte = 0;
    if (b->pcm_size > 0 && b->block_align > 0) {
        uint32_t frame = uint32_t(b->play_pos_frames) % std::max(1u, b->pcm_size / b->block_align);
        play_byte = frame * b->block_align;
    }
    uint32_t write_byte = b->pcm_size ? ((play_byte + std::min<uint32_t>(2048, b->pcm_size / 4)) % b->pcm_size) : 0;
    if (p_play) W32(p_play, play_byte);
    if (p_write) W32(p_write, write_byte);
    return DS_OK;
}

WIN32_STDCALL(DSB_GetFormat, 4) {
    auto b = GetDsBuf(a[0]);
    uint32_t wf_va = a[1], sz_avail = a[2], sz_written = a[3];
    if (!b) return DSERR_INVALIDPARAM;
    if (sz_written) W32(sz_written, 18);
    if (wf_va && sz_avail >= 16) {
        W16(wf_va + 0, b->format_tag);
        W16(wf_va + 2, b->channels);
        W32(wf_va + 4, b->sample_rate);
        W32(wf_va + 8, b->sample_rate * b->block_align);
        W16(wf_va + 12, b->block_align);
        W16(wf_va + 14, b->bits_per_sample);
        if (sz_avail >= 18) W16(wf_va + 16, 0);
    }
    return DS_OK;
}

WIN32_STDCALL(DSB_GetVolume, 2) {
    auto b = GetDsBuf(a[0]);
    if (b && a[1]) W32(a[1], uint32_t(b->volume_mb));
    return DS_OK;
}

WIN32_STDCALL(DSB_GetPan, 2) {
    auto b = GetDsBuf(a[0]);
    if (b && a[1]) W32(a[1], uint32_t(b->pan_mb));
    return DS_OK;
}

WIN32_STDCALL(DSB_GetFrequency, 2) {
    auto b = GetDsBuf(a[0]);
    if (b && a[1]) W32(a[1], b->frequency);
    return DS_OK;
}

WIN32_STDCALL(DSB_GetStatus, 2) {
    auto b = GetDsBuf(a[0]);
    if (!b || !a[1]) return DSERR_INVALIDPARAM;
    uint32_t st = 0;
    if (b->playing) {
        st |= 1u;  // DSBSTATUS_PLAYING
        if (b->looping) st |= 4u;  // DSBSTATUS_LOOPING
    }
    W32(a[1], st);
    return DS_OK;
}

WIN32_STDCALL(DSB_Initialize, 3) { (void)a; return DS_OK; }

WIN32_STDCALL(DSB_Lock, 8) {
    auto b = GetDsBuf(a[0]);
    uint32_t offset = a[1], bytes = a[2];
    uint32_t pp1 = a[3], pb1 = a[4], pp2 = a[5], pb2 = a[6], flags = a[7];
    if (!b || !b->pcm_va || b->pcm_size == 0) return DSERR_INVALIDPARAM;
    if (flags & 0x2u) {  // DSBLOCK_ENTIREBUFFER
        offset = 0;
        bytes = b->pcm_size;
    }
    if (flags & 0x1u) {  // DSBLOCK_FROMWRITECURSOR
        std::lock_guard<std::mutex> lk(g_ds_mutex);
        uint32_t frame = uint32_t(b->play_pos_frames) % std::max(1u, b->pcm_size / std::max<uint16_t>(1, b->block_align));
        offset = (frame * b->block_align) % b->pcm_size;
    }
    offset %= b->pcm_size;
    if (bytes > b->pcm_size) bytes = b->pcm_size;
    uint32_t part1 = std::min(bytes, b->pcm_size - offset);
    uint32_t part2 = bytes - part1;
    if (pp1) W32(pp1, b->pcm_va + offset);
    if (pb1) W32(pb1, part1);
    if (pp2) W32(pp2, part2 ? b->pcm_va : 0);
    if (pb2) W32(pb2, part2);
    return DS_OK;
}

WIN32_STDCALL(DSB_Play, 4) {
    auto b = GetDsBuf(a[0]);
    uint32_t flags = a[3];
    if (!b) return DSERR_INVALIDPARAM;
    EnsureAudioOutputStarted();
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    b->playing = true;
    b->looping = (flags & 1u) != 0;
    return DS_OK;
}

WIN32_STDCALL(DSB_SetCurrentPosition, 2) {
    auto b = GetDsBuf(a[0]);
    if (!b) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    uint32_t pos = a[1];
    if (b->pcm_size) pos %= b->pcm_size;
    b->play_pos_frames = b->block_align ? double(pos / b->block_align) : 0.0;
    return DS_OK;
}

WIN32_STDCALL(DSB_SetFormat, 2) {
    auto b = GetDsBuf(a[0]);
    uint32_t wf_va = a[1];
    if (!b || !wf_va) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    b->format_tag = R16(wf_va + 0);
    b->channels = std::max<uint16_t>(1, R16(wf_va + 2));
    b->sample_rate = std::max<uint32_t>(8000, R32(wf_va + 4));
    b->frequency = b->sample_rate;
    b->block_align = std::max<uint16_t>(1, R16(wf_va + 12));
    b->bits_per_sample = R16(wf_va + 14);
    if (!b->bits_per_sample) b->bits_per_sample = 16;
    return DS_OK;
}

WIN32_STDCALL(DSB_SetVolume, 2) {
    auto b = GetDsBuf(a[0]);
    if (!b) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    b->volume_mb = std::clamp(int32_t(a[1]), -10000, 0);
    b->UpdateGains();
    return DS_OK;
}

WIN32_STDCALL(DSB_SetPan, 2) {
    auto b = GetDsBuf(a[0]);
    if (!b) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    b->pan_mb = std::clamp(int32_t(a[1]), -10000, 10000);
    b->UpdateGains();
    return DS_OK;
}

WIN32_STDCALL(DSB_SetFrequency, 2) {
    auto b = GetDsBuf(a[0]);
    if (!b) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    uint32_t freq = a[1];
    b->frequency = (freq == 0) ? b->sample_rate : std::clamp(freq, 100u, 200000u);
    return DS_OK;
}

WIN32_STDCALL(DSB_Stop, 1) {
    auto b = GetDsBuf(a[0]);
    if (!b) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    b->playing = false;
    return DS_OK;
}

WIN32_STDCALL(DSB_Unlock, 5) { (void)a; return DS_OK; }
WIN32_STDCALL(DSB_Restore, 1) { (void)a; return DS_OK; }
WIN32_STDCALL(DSB_SetFX, 4) { (void)a; return DS_OK; }
WIN32_STDCALL(DSB_AcquireResources, 4) { (void)a; return DS_OK; }
WIN32_STDCALL(DSB_GetObjectInPath, 5) { (void)a; return DSERR_NOINTERFACE; }

// IDirectSound8 methods
WIN32_STDCALL(DS_QueryInterface, 3) {
    if (a[2]) W32(a[2], a[0]);
    return DS_OK;
}
WIN32_STDCALL(DS_AddRef, 1) { return 2; }
WIN32_STDCALL(DS_Release, 1) { return 1; }

WIN32_STDCALL(DS_CreateSoundBuffer, 4) {
    uint32_t desc_va = a[1], out_pp = a[2];
    if (!desc_va || !out_pp) return DSERR_INVALIDPARAM;
    uint32_t flags = R32(desc_va + 4);
    uint32_t bytes = R32(desc_va + 8);
    uint32_t wf_va = R32(desc_va + 16);

    auto b = std::make_shared<DsBuffer>();
    b->primary = (flags & 0x1u) != 0;  // DSBCAPS_PRIMARYBUFFER
    if (wf_va) {
        b->format_tag = R16(wf_va + 0);
        b->channels = std::max<uint16_t>(1, R16(wf_va + 2));
        b->sample_rate = std::max<uint32_t>(8000, R32(wf_va + 4));
        b->block_align = std::max<uint16_t>(1, R16(wf_va + 12));
        b->bits_per_sample = R16(wf_va + 14);
        if (!b->bits_per_sample) b->bits_per_sample = 16;
        b->frequency = b->sample_rate;
    } else {
        b->channels = 2;
        b->sample_rate = 44100;
        b->bits_per_sample = 16;
        b->block_align = 4;
        b->frequency = 44100;
    }
    if (!b->primary) {
        b->pcm_size = std::max<uint32_t>(bytes, 4096);
        b->pcm = std::make_shared<PcmBlock>(b->pcm_size);
        b->pcm_va = b->pcm->va;
    }
    b->UpdateGains();

    std::lock_guard<std::mutex> lk(g_ds_mutex);
    b->id = g_next_ds_id++;
    b->guest_va = AllocComObject(g_vt_dsbuf, b->id);
    g_ds_buffers[b->id] = b;
    W32(out_pp, b->guest_va);
    EnsureAudioOutputStarted();
    return DS_OK;
}

WIN32_STDCALL(DS_GetCaps, 2) {
    uint32_t caps_va = a[1];
    if (!caps_va) return DSERR_INVALIDPARAM;
    uint32_t sz = R32(caps_va);
    if (sz >= 96) {
        std::memset(kernel::HostPtr(caps_va + 4), 0, sz - 4);
        W32(caps_va + 4, 0x00000F1Fu);  // DSCAPS_PRIMARYSTEREO|PRIMARY16BIT|SECONDARY*
        W32(caps_va + 8, 8000);
        W32(caps_va + 12, 96000);
        W32(caps_va + 16, 1);
        W32(caps_va + 20, 64);
        W32(caps_va + 24, 64);
        W32(caps_va + 28, 64);
        W32(caps_va + 32, 32);
    }
    return DS_OK;
}

WIN32_STDCALL(DS_DuplicateSoundBuffer, 3) {
    auto orig = GetDsBuf(a[1]);
    uint32_t out_pp = a[2];
    if (!orig || !out_pp) return DSERR_INVALIDPARAM;
    auto b = std::make_shared<DsBuffer>(*orig);
    b->playing = false;
    b->play_pos_frames = 0.0;
    b->refcount = 1;
    std::lock_guard<std::mutex> lk(g_ds_mutex);
    b->id = g_next_ds_id++;
    b->guest_va = AllocComObject(g_vt_dsbuf, b->id);
    g_ds_buffers[b->id] = b;
    W32(out_pp, b->guest_va);
    return DS_OK;
}

WIN32_STDCALL(DS_SetCooperativeLevel, 3) { (void)a; return DS_OK; }
WIN32_STDCALL(DS_Compact, 1) { (void)a; return DS_OK; }
WIN32_STDCALL(DS_GetSpeakerConfig, 2) {
    if (a[1]) W32(a[1], 6);  // DSSPEAKER_STEREO
    return DS_OK;
}
WIN32_STDCALL(DS_SetSpeakerConfig, 2) { (void)a; return DS_OK; }
WIN32_STDCALL(DS_Initialize, 2) { (void)a; return DS_OK; }
WIN32_STDCALL(DS_VerifyCertification, 2) {
    if (a[1]) W32(a[1], 0);  // DS_CERTIFIED
    return DS_OK;
}

WIN32_STDCALL(DirectSoundCreate8, 3) {
    uint32_t out_pp = a[1];
    if (!out_pp) return DSERR_INVALIDPARAM;
    uint32_t obj = AllocComObject(g_vt_ds8, 1);
    W32(out_pp, obj);
    LOGI("win32/dsound: DirectSoundCreate8 -> 0x%08X", obj);
    return DS_OK;
}

// ============================================================================
// DirectInput8 COM Bridge (Keyboard + Gamepad fed by input::Poll(0))
// ============================================================================

enum DiDevKind : uint32_t {
    kDiKeyboard = 1,
    kDiMouse = 2,
    kDiGamepad = 3,
};

#ifdef SH_GAME_CHAOS
struct BufferedKeys {
    // DIDEVICEOBJECTDATA on 32-bit Windows, including uAppData.
    struct Event { uint32_t scan, data, time, sequence, app_data; };
    std::array<uint8_t, 256> last{};
    std::vector<Event> pending;
    uint32_t sequence = 0;
};
#endif

struct DiDevice {
    uint32_t id = 0;
    DiDevKind kind = kDiKeyboard;
    // Windows DirectInput8 default axis range is 0..65535 (center = 0x8000 = 32768).
    // Silent Hill 3 PC hardcodes `abs(axis - 0x8000)` in sub_0041333C!
    int32_t range_min = 0;
    int32_t range_max = 65535;
    uint32_t data_format_size = 256;
    bool acquired = false;
#ifdef SH_GAME_CHAOS
    std::shared_ptr<BufferedKeys> keys;
#endif
};

std::mutex g_di_mutex;
std::unordered_map<uint32_t, DiDevice> g_di_devs;
uint32_t g_next_di_id = 1;
uint32_t g_vt_di8 = 0;
uint32_t g_vt_didev8 = 0;

// DirectInput8 Pad Polling Cache:
// SH3's sub_004131B0 queries GetDeviceState 20-30 times per frame across all bound actions.
// Caching input::Poll(0) for 2 ms avoids 1,500+ SDL/mutex locks per second with zero added latency.
input::Pad PollPadCached() {
    using clock = std::chrono::steady_clock;
    static thread_local input::Pad s_pad{};
    static thread_local int64_t s_last_us = 0;
    int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                         clock::now().time_since_epoch())
                         .count();
    if (now_us - s_last_us >= 2000 || s_last_us == 0) {
        s_pad = input::Poll(0);
        s_last_us = now_us;
    }
    return s_pad;
}

void FillKeyboardFromPad(uint8_t* keys, const input::Pad& pad) {
    std::memset(keys, 0, 256);
#ifdef SH_GAME_CHAOS
    // Chaos Legion's Keyboard 1 layout (CL_UDCONF2.DAT).
    // During active 3D gameplay ([0x00ACAD58] == 0), the Left Stick drives Chaos Legion's native
    // 360-degree PS2 DualShock2 analog packet (sub_004316B0 -> sub_00432590), so keep arrow keys
    // bound to D-Pad only (preventing harsh 8-way digital snapping). In menus/title, allow both
    // D-Pad and Left Stick to navigate cleanly.
    auto press = [&](unsigned scan, bool down) { if (down) keys[scan] = 0x80; };
    const bool gameplay = mem::IsCommitted(0x00ACAD58u) && (kernel::R32(0x00ACAD58u) == 0u);
    constexpr int threshold = 11000;
    press(0xC8, (pad.buttons & 1) || (!gameplay && pad.ly > threshold));
    press(0xD0, (pad.buttons & 2) || (!gameplay && pad.ly < -threshold));
    press(0xCB, (pad.buttons & 4) || (!gameplay && pad.lx < -threshold));
    press(0xCD, (pad.buttons & 8) || (!gameplay && pad.lx > threshold));
    press(0x21, pad.analog[0] > 40);  // F: attack / accept
    press(0x1F, pad.analog[1] > 40);  // S: jump / customize
    press(0x39, pad.analog[2] > 40);  // Space: mode change (summon / dismiss)
    press(0x20, pad.analog[3] > 40);  // D: attack orders / cancel
    press(0xD3, pad.analog[4] > 40);  // Delete: force style
    press(0x12, pad.analog[5] > 40);  // E: lock on / shot
    press(0xD1, pad.analog[6] > 40);  // Page Down: change crest
    press(0x2A, pad.analog[7] > 40);  // Left Shift: strafe
    press(0x1C, pad.buttons & 0x10);  // Enter: pause
    press(0xCF, pad.buttons & 0x20);  // End: map
    press(0x11, (pad.buttons & 0x80) != 0);  // W: reset camera behind Sieg (R3 only; swipe/right-stick orbits freely)
#else
    // SH3 uses the joystick directly; keyboard emulation would double-step menus.
    (void)pad;
#endif
}

int32_t ScaleAxis(int16_t v, int32_t rmin, int32_t rmax, bool invert = false) {
    // Tight 8% deadzone prevents touch/thumbstick drift while staying super responsive.
    constexpr int32_t kDeadzone = 2500;
    int32_t av = std::abs(int32_t(v));
    if (av < kDeadzone) {
        return (rmin == 0 && rmax == 65535) ? 0x8000 : ((rmin + rmax) / 2);
    }
    double mag = std::clamp(double(av - kDeadzone) / double(32767 - kDeadzone), 0.0, 1.0);
    double sign = (v < 0) ? -1.0 : 1.0;
    if (invert) sign = -sign;

    if (rmin == 0 && rmax == 65535) {
        // SH3's sub_00415F50 hardcodes a deadzone of 0x2000 (8192) around 0x8000 (32768).
        // Remap [0..1] into [8300..32767] so analog movement responds immediately from the slightest tilt!
        double offset = 8300.0 + mag * (32767.0 - 8300.0);
        return std::clamp(int32_t(std::lround(32768.0 + sign * offset)), 0, 65535);
    }
    double mid = 0.5 * double(rmin + rmax);
    double half = 0.5 * double(rmax - rmin);
    return std::clamp(int32_t(std::lround(mid + sign * mag * half)), rmin, rmax);
}

void FillJoyStateFromPad(uint8_t* dst, uint32_t cb, const input::Pad& pad, const DiDevice& dev) {
    std::memset(dst, 0, cb);
    if (cb < 80) return;
    int32_t center = (dev.range_min == 0 && dev.range_max == 65535) ? 0x8000 : ((dev.range_min + dev.range_max) / 2);
    int32_t lx = ScaleAxis(pad.lx, dev.range_min, dev.range_max, false);
    int32_t ly = ScaleAxis(pad.ly, dev.range_min, dev.range_max, true);  // DI Y-down
    int32_t rx = ScaleAxis(pad.rx, dev.range_min, dev.range_max, false);
    int32_t ry = ScaleAxis(pad.ry, dev.range_min, dev.range_max, true);

    auto w32 = [&](uint32_t off, uint32_t val) {
        if (off + 4 <= cb) std::memcpy(dst + off, &val, 4);
    };
    w32(0, uint32_t(lx));      // lX   -> SH3 left_x  (0x20)
    w32(4, uint32_t(ly));      // lY   -> SH3 left_y  (0x21)
    w32(8, uint32_t(rx));      // lZ   -> SH3 right_x (0x22)
    w32(12, uint32_t(center)); // lRx  (centered 0x8000)
    w32(16, uint32_t(center)); // lRy  (centered 0x8000)
    w32(20, uint32_t(ry));     // lRz  -> SH3 right_y (0x23)
    w32(24, uint32_t(center)); // rglSlider[0] (centered)
    w32(28, uint32_t(center)); // rglSlider[1] (centered)

    // POV hat (hundredths of a degree, 0xFFFFFFFF = centered) -> SH3 POV0 (0x24)
    uint32_t pov = 0xFFFFFFFFu;
    bool u = (pad.buttons & 1) != 0, d = (pad.buttons & 2) != 0;
    bool l = (pad.buttons & 4) != 0, r = (pad.buttons & 8) != 0;
    if (u && r) pov = 4500;
    else if (r && d) pov = 13500;
    else if (d && l) pov = 22500;
    else if (l && u) pov = 31500;
    else if (u) pov = 0;
    else if (r) pov = 9000;
    else if (d) pov = 18000;
    else if (l) pov = 27000;
    w32(32, pov);
    w32(36, 0xFFFFFFFFu);
    w32(40, 0xFFFFFFFFu);
    w32(44, 0xFFFFFFFFu);

    // rgbButtons[32] at offset 48 — 1:1 exact match to SH3 PC default gamepad table (0x7214E4):
    //   pad.analog: [0]=A, [1]=B, [2]=X, [3]=Y, [4]=RB/R1, [5]=LB/L1, [6]=LT/L2, [7]=RT/R2
    //   pad.buttons: 0x01=Up, 0x02=Down, 0x04=Left, 0x08=Right, 0x10=Start, 0x20=Back, 0x40=L3, 0x80=R3
    if (cb >= 48 + 16) {
        // When SH3's virtual mouse cursor owns a puzzle/UI screen (and user is NOT actively pressing
        // D-Pad/Left Stick), A/X/B/R1 drive VK_LBUTTON/VK_RBUTTON cleanly without double-clicking.
        const bool dpad_or_ls = ((pad.buttons & 0x0Fu) != 0) ||
                                (std::abs(int(pad.lx)) > 10000) ||
                                (std::abs(int(pad.ly)) > 10000);
        const bool vcursor = !dpad_or_ls && win32::IsVirtualCursorActive();
        dst[48 + 0]  = pad.analog[3] > 40 ? 0x80 : 0;                    // BTN[0]  -> Map (Y)
        dst[48 + 1]  = (!vcursor && pad.analog[0] > 40) ? 0x80 : 0;      // BTN[1]  -> Action / Enter (A)
        dst[48 + 2]  = (!vcursor && pad.analog[2] > 40) ? 0x80 : 0;      // BTN[2]  -> Dash/Run / Cancel (X)
        dst[48 + 3]  = (!vcursor && pad.analog[1] > 40) ? 0x80 : 0;      // BTN[3]  -> Flashlight (B)
        dst[48 + 4]  = pad.analog[6] > 40 ? 0x80 : 0;                    // BTN[4]  -> Search View / Camera (L2/LT)
        dst[48 + 5]  = pad.analog[7] > 40 ? 0x80 : 0;                    // BTN[5]  -> Ready Weapon / Aim (R2/RT)
        dst[48 + 6]  = pad.analog[5] > 40 ? 0x80 : 0;                    // BTN[6]  -> Strafe Left / Step L (L1/LB)
        dst[48 + 7]  = (!vcursor && pad.analog[4] > 40) ? 0x80 : 0;      // BTN[7]  -> Strafe Right / Step R (R1/RB)
        dst[48 + 8]  = (pad.buttons & 0x20) ? 0x80 : 0; // BTN[8]  -> Item / Inventory / Skip (Back/Select)
        dst[48 + 9]  = (pad.buttons & 0x10) ? 0x80 : 0; // BTN[9]  -> Pause (Start)
        dst[48 + 10] = (pad.buttons & 0x40) ? 0x80 : 0; // BTN[10] -> Sub Equip / Block / Reload (L3)
        dst[48 + 11] = (pad.buttons & 0x80) ? 0x80 : 0; // BTN[11] -> Zoom (R3)
        dst[48 + 12] = (pad.buttons & 0x01) ? 0x80 : 0; // BTN[12] -> Front Move (D-Pad Up)
        dst[48 + 13] = (pad.buttons & 0x08) ? 0x80 : 0; // BTN[13] -> Right Turn (D-Pad Right)
        dst[48 + 14] = (pad.buttons & 0x02) ? 0x80 : 0; // BTN[14] -> Back Move (D-Pad Down)
        dst[48 + 15] = (pad.buttons & 0x04) ? 0x80 : 0; // BTN[15] -> Left Turn (D-Pad Left)
    }
}

DiDevice* GetDiDev(uint32_t self_va) {
    if (!self_va) return nullptr;
    uint32_t id = R32(self_va + 4);
    auto it = g_di_devs.find(id);
    return it != g_di_devs.end() ? &it->second : nullptr;
}

// IDirectInputDevice8A methods
WIN32_STDCALL(DID_GetCapabilities, 2) {
    uint32_t caps_va = a[1];
    if (!caps_va) return DSERR_INVALIDPARAM;
    std::lock_guard<std::mutex> lk(g_di_mutex);
    DiDevice* d = GetDiDev(a[0]);
    uint32_t sz = R32(caps_va);
    if (sz >= 44) {
        std::memset(kernel::HostPtr(caps_va + 4), 0, sz - 4);
        W32(caps_va + 4, 0x1u);  // DIDC_ATTACHED
        if (d && d->kind == kDiGamepad) {
            W32(caps_va + 8, 0x00000115u);  // DI8DEVTYPE_GAMEPAD
            W32(caps_va + 12, 4);           // dwAxes (lX, lY, lZ, lRz)
            W32(caps_va + 16, 16);          // dwButtons (BTN[0..15])
            W32(caps_va + 20, 1);           // dwPOVs (POV0)
        } else if (d && d->kind == kDiMouse) {
            W32(caps_va + 8, 0x00000112u);  // DI8DEVTYPE_MOUSE
            W32(caps_va + 12, 3);
            W32(caps_va + 16, 3);
        } else {
            W32(caps_va + 8, 0x00000413u);  // DI8DEVTYPE_KEYBOARD
            W32(caps_va + 16, 128);
        }
    }
    return DS_OK;
}

WIN32_STDCALL(DID_EnumObjects, 4) { (void)a; return DS_OK; }

WIN32_STDCALL(DID_GetProperty, 3) {
    uint32_t prop = a[1], hdr_va = a[2];
    std::lock_guard<std::mutex> lk(g_di_mutex);
    DiDevice* d = GetDiDev(a[0]);
    if (d && hdr_va && prop == 4) {  // DIPROP_RANGE
        W32(hdr_va + 16, uint32_t(d->range_min));
        W32(hdr_va + 20, uint32_t(d->range_max));
    }
    return DS_OK;
}

WIN32_STDCALL(DID_SetProperty, 3) {
    uint32_t prop = a[1], hdr_va = a[2];
    std::lock_guard<std::mutex> lk(g_di_mutex);
    DiDevice* d = GetDiDev(a[0]);
    if (d && hdr_va && prop == 4) {  // DIPROP_RANGE
        d->range_min = int32_t(R32(hdr_va + 16));
        d->range_max = int32_t(R32(hdr_va + 20));
    }
    return DS_OK;
}

WIN32_STDCALL(DID_Acquire, 1) {
    std::lock_guard<std::mutex> lk(g_di_mutex);
    if (auto* d = GetDiDev(a[0])) d->acquired = true;
    return DS_OK;
}

WIN32_STDCALL(DID_Unacquire, 1) {
    std::lock_guard<std::mutex> lk(g_di_mutex);
    if (auto* d = GetDiDev(a[0])) d->acquired = false;
    return DS_OK;
}

WIN32_STDCALL(DID_GetDeviceState, 3) {
    uint32_t cb = a[1], data_va = a[2];
    if (!data_va || cb == 0) return DSERR_INVALIDPARAM;
    DiDevice dev_copy;
    {
        std::lock_guard<std::mutex> lk(g_di_mutex);
        DiDevice* d = GetDiDev(a[0]);
        if (!d) return DSERR_INVALIDPARAM;
        dev_copy = *d;
    }
    uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data_va));
    if (dev_copy.kind == kDiGamepad) {
        FillJoyStateFromPad(dst, cb, PollPadCached(), dev_copy);
    } else if (dev_copy.kind == kDiKeyboard && cb >= 256) {
#ifdef SH_GAME_CHAOS
        FillKeyboardFromPad(dst, PollPadCached());
#else
        FillKeyboardFromPad(dst, input::Pad{});
#endif
    } else {
        std::memset(dst, 0, cb);
    }
    return DS_OK;
}

WIN32_STDCALL(DID_GetObjectInfo, 4) {
    uint32_t self = a[0], out_va = a[1], obj = a[2], how = a[3];
    DiDevice* d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_di_mutex);
        d = GetDiDev(self);
    }
    if (d && d->kind == kDiGamepad && how == 1u /*DIPH_BYOFFSET*/) {
        // Only advertise the real axes (lX=0, lY=4, lZ=8, lRz=20), POV0 (32), and BTN[0..15] (48..63)
        // so SH3's sub_004150C0 never wastes time or misreads unmapped axes/buttons.
        bool valid = (obj == 0 || obj == 4 || obj == 8 || obj == 20 || obj == 32 || (obj >= 48 && obj < 64));
        if (!valid) return DIERR_OBJECTNOTFOUND;
        if (out_va) {
            uint32_t sz = R32(out_va);
            if (sz >= 32) {
                std::memset(kernel::HostPtr(out_va + 4), 0, sz - 4);
                W32(out_va + 20, obj);  // dwOfs
                uint32_t dtype = (obj <= 20) ? 0x00000002u /*DIDFT_ABSAXIS*/
                               : (obj == 32) ? 0x00000010u /*DIDFT_POV*/
                                             : 0x00000004u /*DIDFT_PSHBUTTON*/;
                W32(out_va + 24, dtype);
            }
        }
    }
    return DS_OK;
}

WIN32_STDCALL(DID_GetDeviceData, 5) {
#ifdef SH_GAME_CHAOS
    // Chaos Legion 004303E8 peeks the count with a null destination, then
    // 00430445 consumes that many 20-byte events. The guest tracks holds.
    if (!a[3]) return DSERR_INVALIDPARAM;
    const auto pad = PollPadCached();
    std::lock_guard<std::mutex> lk(g_di_mutex);
    auto* d = GetDiDev(a[0]);
    if (!d) return DSERR_INVALIDPARAM;
    if (d->kind == kDiKeyboard) {
        const uint32_t stride = a[1];
        if (stride != 16 && stride != sizeof(BufferedKeys::Event)) return DSERR_INVALIDPARAM;
        if (!d->keys) d->keys = std::make_shared<BufferedKeys>();
        auto& keys = *d->keys;
        std::array<uint8_t, 256> now;
        FillKeyboardFromPad(now.data(), pad);
        if (now != keys.last) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            for (uint32_t scan = 0; scan < now.size(); ++scan) {
                if (now[scan] == keys.last[scan]) continue;
                if (keys.pending.size() == 255) keys.pending.erase(keys.pending.begin());
                keys.pending.push_back({scan, now[scan], uint32_t(ms), ++keys.sequence, 0});
            }
            keys.last = now;
        }
        const uint32_t n = std::min(R32(a[3]), uint32_t(keys.pending.size()));
        if (a[2]) {
            for (uint32_t i = 0; i < n; ++i)
                std::memcpy(kernel::HostPtr(a[2] + i * stride), &keys.pending[i], stride);
        }
        if (!(a[4] & 1u)) keys.pending.erase(keys.pending.begin(), keys.pending.begin() + n);
        W32(a[3], n);
        return DS_OK;
    }
#endif
    if (a[3]) W32(a[3], 0);
    return DS_OK;
}

WIN32_STDCALL(DID_SetDataFormat, 2) {
    uint32_t fmt_va = a[1];
    std::lock_guard<std::mutex> lk(g_di_mutex);
    if (auto* d = GetDiDev(a[0]); d && fmt_va) {
        d->data_format_size = R32(fmt_va + 12);  // DIDATAFORMAT::dwDataSize (16 is dwNumObjs)
    }
    return DS_OK;
}

WIN32_STDCALL(DID_GetDeviceInfo, 2) {
    uint32_t info_va = a[1];
    if (!info_va) return DSERR_INVALIDPARAM;
    uint32_t sz = R32(info_va);
    if (sz >= 40) {
        std::memset(kernel::HostPtr(info_va + 4), 0, sz - 4);
        W32(info_va + 36, 0x00000115u);
    }
    return DS_OK;
}

// IDirectInput8A methods
WIN32_STDCALL(DI_CreateDevice, 4) {
    uint32_t guid_va = a[1], out_pp = a[2];
    if (!out_pp) return DSERR_INVALIDPARAM;
    uint32_t d1 = guid_va ? R32(guid_va) : 0;
    DiDevKind kind = kDiGamepad;
    // GUID_SysKeyboard = {6F1D2B61-...}, GUID_SysMouse = {6F1D2B60-...}
    if (d1 == 0x6F1D2B61u) kind = kDiKeyboard;
    else if (d1 == 0x6F1D2B60u) kind = kDiMouse;

    std::lock_guard<std::mutex> lk(g_di_mutex);
    uint32_t id = g_next_di_id++;
    DiDevice dev;
    dev.id = id;
    dev.kind = kind;
    g_di_devs[id] = dev;
    uint32_t obj = AllocComObject(g_vt_didev8, id);
    W32(out_pp, obj);
    LOGI("win32/dinput: CreateDevice(d1=0x%08X kind=%u) -> 0x%08X", d1, uint32_t(kind), obj);
    return DS_OK;
}

WIN32_STDCALL(DI_EnumDevices, 5) {
#ifdef SH_GAME_CHAOS
    // Both touch and physical pads already feed Keyboard 1. Don't also
    // expose SH3's joystick mapping to the 80-byte poll at 00430605.
    return DS_OK;
#else
    uint32_t dev_type = a[1], cb_va = a[2], ref_va = a[3];
    if (!cb_va) return DS_OK;
    // Enumerate our virtual gamepad when game asks for ALL (0) or GAMECTRL (4)
    if (dev_type == 0 || dev_type == 4 || (dev_type & 0xFF) == 0x15) {
        static uint32_t s_inst_va = 0;
        if (!s_inst_va) {
            s_inst_va = mem::AllocSystem(580);
            std::memset(kernel::HostPtr(s_inst_va), 0, 580);
            W32(s_inst_va + 0, 580);          // dwSize
            W32(s_inst_va + 4, 0x53483350u);  // guidInstance ("SH3P")
            W32(s_inst_va + 20, 0x53483350u); // guidProduct
            W32(s_inst_va + 36, 0x00000115u); // DI8DEVTYPE_GAMEPAD
            std::strcpy(static_cast<char*>(kernel::HostPtr(s_inst_va + 40)), "Silent Hill Collection Pad");
            std::strcpy(static_cast<char*>(kernel::HostPtr(s_inst_va + 300)), "Silent Hill Collection Pad");
        }
        // Call guest callback(lpddi, pvRef) with stdcall convention
        kernel::CallGuest(ctx, cb_va, {s_inst_va, ref_va});
    }
    return DS_OK;
#endif
}

WIN32_STDCALL(DirectInput8Create, 5) {
    uint32_t out_pp = a[3];
    if (!out_pp) return DSERR_INVALIDPARAM;
    uint32_t obj = AllocComObject(g_vt_di8, 1);
    W32(out_pp, obj);
    LOGI("win32/dinput: DirectInput8Create -> 0x%08X", obj);
    return DS_OK;
}

}  // namespace

void RegisterDSoundDInputImports() {
    // Build COM vtables once
    static X86Func* const kDs8Vt[] = {
        thunk_DS_QueryInterface, thunk_DS_AddRef, thunk_DS_Release,
        thunk_DS_CreateSoundBuffer, thunk_DS_GetCaps, thunk_DS_DuplicateSoundBuffer,
        thunk_DS_SetCooperativeLevel, thunk_DS_Compact, thunk_DS_GetSpeakerConfig,
        thunk_DS_SetSpeakerConfig, thunk_DS_Initialize, thunk_DS_VerifyCertification,
    };
    g_vt_ds8 = MakeComVtable(kDs8Vt, std::size(kDs8Vt));

    static X86Func* const kDsBufVt[] = {
        thunk_DSB_QueryInterface, thunk_DSB_AddRef, thunk_DSB_Release,
        thunk_DSB_GetCaps, thunk_DSB_GetCurrentPosition, thunk_DSB_GetFormat,
        thunk_DSB_GetVolume, thunk_DSB_GetPan, thunk_DSB_GetFrequency,
        thunk_DSB_GetStatus, thunk_DSB_Initialize, thunk_DSB_Lock,
        thunk_DSB_Play, thunk_DSB_SetCurrentPosition, thunk_DSB_SetFormat,
        thunk_DSB_SetVolume, thunk_DSB_SetPan, thunk_DSB_SetFrequency,
        thunk_DSB_Stop, thunk_DSB_Unlock, thunk_DSB_Restore,
        thunk_DSB_SetFX, thunk_DSB_AcquireResources, thunk_DSB_GetObjectInPath,
    };
    g_vt_dsbuf = MakeComVtable(kDsBufVt, std::size(kDsBufVt));

    static X86Func* const kDsNotifyVt[] = {
        thunk_ComStubQI, thunk_DSN_AddRef, thunk_DSN_Release,
        thunk_DSN_SetNotificationPositions,
    };
    g_vt_dsnotify = MakeComVtable(kDsNotifyVt, std::size(kDsNotifyVt));

    static X86Func* const kDs3dBufVt[] = {
        thunk_ComStubQI, thunk_ComStubAddRef, thunk_ComStubRelease,
        thunk_ComStubOk2, thunk_ComStubOk3, thunk_ComStubOk2, thunk_ComStubOk2, thunk_ComStubOk2,
        thunk_ComStubOk2, thunk_ComStubOk2, thunk_ComStubOk2, thunk_ComStubOk3, thunk_ComStubOk4,
        thunk_ComStubOk3, thunk_ComStubOk3, thunk_ComStubOk3, thunk_ComStubOk3, thunk_ComStubOk5,
        thunk_ComStubOk5, thunk_ComStubOk5,
    };
    g_vt_ds3dbuf = MakeComVtable(kDs3dBufVt, std::size(kDs3dBufVt));

    static X86Func* const kDs3dListenerVt[] = {
        thunk_ComStubQI, thunk_ComStubAddRef, thunk_ComStubRelease,
        thunk_ComStubOk2, thunk_ComStubOk2, thunk_ComStubOk2, thunk_ComStubOk3, thunk_ComStubOk2,
        thunk_ComStubOk2, thunk_ComStubOk2, thunk_ComStubOk3, thunk_ComStubOk3, thunk_ComStubOk3,
        thunk_ComStubOk8, thunk_ComStubOk5, thunk_ComStubOk3, thunk_ComStubOk5, thunk_ComStubOk1,
    };
    g_vt_ds3dlistener = MakeComVtable(kDs3dListenerVt, std::size(kDs3dListenerVt));

    static X86Func* const kDi8Vt[] = {
        thunk_ComStubQI, thunk_ComStubAddRef, thunk_ComStubRelease,
        thunk_DI_CreateDevice, thunk_DI_EnumDevices, thunk_ComStubOk2,
        thunk_ComStubOk3, thunk_ComStubOk3, thunk_ComStubOk4,
        thunk_ComStubOk5, thunk_ComStubOk5,
    };
    g_vt_di8 = MakeComVtable(kDi8Vt, std::size(kDi8Vt));

    static X86Func* const kDiDev8Vt[] = {
        thunk_ComStubQI, thunk_ComStubAddRef, thunk_ComStubRelease,        // 0..2  IUnknown
        thunk_DID_GetCapabilities,                                         // 3  (2)
        thunk_DID_EnumObjects,                                             // 4  (4)
        thunk_DID_GetProperty,                                             // 5  (3)
        thunk_DID_SetProperty,                                             // 6  (3)
        thunk_DID_Acquire,                                                 // 7  (1)
        thunk_DID_Unacquire,                                               // 8  (1)
        thunk_DID_GetDeviceState,                                          // 9  (3)
        thunk_DID_GetDeviceData,                                           // 10 (5)
        thunk_DID_SetDataFormat,                                           // 11 (2)
        thunk_ComStubOk2,                                                  // 12 SetEventNotification (2)
        thunk_ComStubOk3,                                                  // 13 SetCooperativeLevel (3)
        thunk_DID_GetObjectInfo,                                           // 14 GetObjectInfo (4)
        thunk_DID_GetDeviceInfo,                                           // 15 (2)
        thunk_ComStubOk3,                                                  // 16 RunControlPanel (3)
        thunk_ComStubOk4,                                                  // 17 Initialize (4)
        thunk_ComStubOk5,                                                  // 18 CreateEffect (5)
        thunk_ComStubOk4,                                                  // 19 EnumEffects (4)
        thunk_ComStubOk3,                                                  // 20 GetEffectInfo (3)
        thunk_ComStubOk2,                                                  // 21 GetForceFeedbackState (2)
        thunk_ComStubOk2,                                                  // 22 SendForceFeedbackCommand (2)
        thunk_ComStubOk3,                                                  // 23 EnumCreatedEffectObjects (3)
        thunk_ComStubOk2,                                                  // 24 Escape (2)
        thunk_ComStubOk1,                                                  // 25 Poll (1)
        thunk_ComStubOk4,                                                  // 26 SendDeviceData (4)
        thunk_ComStubOk4,                                                  // 27 EnumEffectsInFile (4)
        thunk_ComStubOk5,                                                  // 28 WriteEffectToFile (5)
        thunk_ComStubOk4,                                                  // 29 BuildActionMap (4)
        thunk_ComStubOk4,                                                  // 30 SetActionMap (4)
        thunk_ComStubOk2,                                                  // 31 GetImageInfo (2)
    };
    g_vt_didev8 = MakeComVtable(kDiDev8Vt, std::size(kDiDev8Vt));

    // DirectSound8 exports (SH3 imports DSOUND.dll ordinal #11 = DirectSoundCreate8)
    RegisterImportOrdinal("dsound.dll", 11, thunk_DirectSoundCreate8);
    RegisterImportOrdinal("dsound.dll", 1, thunk_DirectSoundCreate8);
    RegisterImport("dsound.dll", "DirectSoundCreate8", thunk_DirectSoundCreate8);
    RegisterImport("dsound.dll", "DirectSoundCreate", thunk_DirectSoundCreate8);

    // DirectInput8 export
    RegisterImport("dinput8.dll", "DirectInput8Create", thunk_DirectInput8Create);
}

}  // namespace win32
