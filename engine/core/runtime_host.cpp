#include "core/runtime_host.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

#include "app/app.h"
#include "core/config.h"
#include "core/log.h"
#include "core/perf_hint.h"
#include "core/storage.h"
#include "gpu/backend.h"
#ifdef SH_GAME_SH3_PC
#include "core/logger.h"
#include "games/sh3_pc/call_profile.h"
#endif

namespace br::host {

namespace {
SDL_Window* g_window = nullptr;
std::atomic<bool> g_foreground{true};
std::atomic<uint32_t> g_surface_epoch{1};
std::recursive_mutex g_ui_lock;
app::Settings g_app_settings;

// Telemetry sliding window & 60Hz full-speed simulation clock
auto g_last_fps_ts = std::chrono::steady_clock::now();
auto g_last_frame_ts = std::chrono::steady_clock::now();
uint32_t g_render_counter = 0;
uint32_t g_sim_counter = 0;
auto g_next_pace = std::chrono::steady_clock::now();
bool g_pace_init = false;
std::atomic<bool> g_skip_render{false};
// Audio and worker threads can also block on VBlank. Only a wait by the
// presenting thread can stand in for that thread's frame limiter.
thread_local bool g_vblank_paced = false;
uint32_t g_consec_skips = 0;
uint64_t g_tick_index = 0;
}  // namespace

void SetWindow(SDL_Window* win) { g_window = win; }
SDL_Window* Window() { return g_window; }

void WindowPixels(int& w, int& h) {
    w = 1280;
    h = 720;
    if (g_window) SDL_GetWindowSizeInPixels(g_window, &w, &h);
    if (w <= 0) w = 1280;
    if (h <= 0) h = 720;
}

void SetForeground(bool fg) { g_foreground.store(fg, std::memory_order_release); }
bool Foreground() { return g_foreground.load(std::memory_order_acquire); }
void BumpSurfaceEpoch() { g_surface_epoch.fetch_add(1, std::memory_order_acq_rel); }
uint32_t SurfaceEpoch() { return g_surface_epoch.load(std::memory_order_acquire); }

float DisplayAspect(float surface_aspect) {
    uint32_t mode = br::config::Current().aspect_mode;
    if (mode == static_cast<uint32_t>(br::config::AspectMode::Original4x3)) return 4.0f / 3.0f;
    if (mode == static_cast<uint32_t>(br::config::AspectMode::Widescreen16x9)) return 16.0f / 9.0f;
    return std::max(surface_aspect, 1.0f);  // FillScreen
}

void RecordPresentedFrame(bool rendered) {
    auto now = std::chrono::steady_clock::now();
    float dt_ms = std::chrono::duration<float, std::milli>(now - g_last_frame_ts).count();
    g_last_frame_ts = now;

    auto& tel = br::config::Telemetry();
    tel.frame_ms.store(dt_ms, std::memory_order_relaxed);
    if (rendered) {
        tel.frames_presented.fetch_add(1, std::memory_order_relaxed);
        g_render_counter++;
    }
    g_sim_counter++;

    double span = std::chrono::duration<double>(now - g_last_fps_ts).count();
    if (span >= 0.5) {
        tel.fps.store(static_cast<float>(g_render_counter / span), std::memory_order_relaxed);
        tel.sim_fps.store(static_cast<float>(g_sim_counter / span), std::memory_order_relaxed);
        g_render_counter = 0;
        g_sim_counter = 0;
        g_last_fps_ts = now;
    }
}

}  // namespace br::host

// SDK app:: runtime implementation wired cleanly into our modular br::host & br::config
namespace app {

Settings& Get() { return br::host::g_app_settings; }
void Load() { br::config::Load(); }
void Save() { br::config::Save(); }

void LogSettings() {
    const auto& c = br::config::Current();
    LOGR("cfg: scale=%u%% aspect=%u fps=%u vsync=%d skip=%d aniso=%u filter=%u fxaa=%d vol=%u%%",
         c.render_scale, c.aspect_mode, c.fps_limit, int(c.vsync), int(c.frame_skip),
         c.anisotropy, c.post_filter, int(c.fxaa), c.master_volume);
}

void LogSystem() {
    int w = 0, h = 0;
    br::host::WindowPixels(w, h);
    LOGR("sys: Android arm64 Vulkan 1.1+ | surface %dx%d | project=%s",
         w, h, br::storage::Paths().project_dir.string().c_str());
    LogSettings();
}

void ApplyDisplay() {}

Mode Desktop() {
    int w = 0, h = 0;
    br::host::WindowPixels(w, h);
    return {uint32_t(w), uint32_t(h)};
}

Mode Output() { return Desktop(); }

float RenderScale(uint32_t guest_height) {
    if (!guest_height) return 1.0f;
    // Scale directly relative to guest 480p so 100% = native 640x480 (1.0x), 150% = 720p (1.5x), 200% = 960p (2.0x).
    // Previously this scaled relative to phone screen height, silently forcing 1.5x–2.25x (2.25x–5x pixels) on 720p/1080p phones.
    uint32_t pct = std::clamp(br::config::Current().render_scale, 50u, 250u);
    return std::clamp(static_cast<float>(pct) / 100.0f, 0.5f, 2.5f);
}

bool Widescreen() {
    return br::config::Current().aspect_mode != static_cast<uint32_t>(br::config::AspectMode::Original4x3);
}

std::filesystem::path ExeDir() { return br::storage::Paths().project_dir; }

bool FindGame(GameFiles& game) {
    std::string err;
    if (!br::storage::MountAndLoadXbe(game.xbe, err)) return false;
    game.dir = br::storage::Paths().project_dir;
    return true;
}

int Instance() { return 0; }
void* Window() { return br::host::Window(); }
bool OpenSplash() { return false; }
void SplashFirstFrame() {}
void CloseSplash() {}
void OpenGameWindow(bool) {}
bool StartHandover() { return false; }
bool HandingOver() { return false; }
void FinishHandover() {}
std::recursive_mutex& UiLock() { return br::host::g_ui_lock; }

bool SkipRenderFrame() {
    return br::host::g_skip_render.load(std::memory_order_relaxed);
}

void NotifyVBlankWait() {
    br::host::g_vblank_paced = true;
}

void Pace() {
    using clock = std::chrono::steady_clock;
    static auto s_win_start = clock::now();
    static auto s_prev = clock::now();
    // Pause guest simulation & rendering completely while backgrounded (Recents / screen off)
    // so the SoC cools down to 0% CPU/GPU instead of burning battery off-screen!
    if (!br::host::Foreground()) {
        while (!br::host::Foreground()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        br::host::g_pace_init = false;
        s_prev = clock::now();
        s_win_start = s_prev;
    }
    static uint32_t s_ticks = 0, s_rendered = 0, s_over = 0;
    static double s_sum_ms = 0, s_max_ms = 0, s_slept_ms = 0;
    static uint64_t s_prev_ren_ns = 0, s_prev_wait_ns = 0, s_prev_gpuw_ns = 0, s_prev_acq_ns = 0;
    static uint64_t s_prev_wk[6] = {};
    static uint32_t s_prev_pso = 0, s_prev_drw = 0, s_prev_rp = 0, s_prev_fb = 0, s_prev_tex = 0;

    const bool was_skipped = br::host::g_skip_render.load(std::memory_order_relaxed);
#ifdef SH_GAME_SH3_PC
    sh3::EnableCallProfile(br::logger::IsVerbose());
#endif
    br::host::RecordPresentedFrame(!was_skipped);

    const auto& cfg = br::config::Current();
    const uint32_t cap = cfg.fps_limit;
    const bool use_skip = cfg.frame_skip;
    const bool vblank_paced = br::host::g_vblank_paced;
    br::host::g_vblank_paced = false;
    br::host::g_tick_index++;

    double sleep_ms = 0;
    bool overran = false;
    bool skip_next = false;

    if (cap != 0) {
        // Support 30, 60, 90, and up to 120 FPS cleanly; when frame_skip is ON at <= 30 FPS keep 60Hz logic.
        const uint32_t sim_hz = (cap > 60u) ? std::clamp(cap, 60u, 120u)
                                            : (use_skip ? 60u : std::clamp(cap, 15u, 60u));
        const auto sim_period = std::chrono::nanoseconds(1000000000ll / sim_hz);
        auto now = clock::now();
        if (vblank_paced && sim_hz >= 60u) {
            // Title already paced itself cleanly via BlockUntilVerticalBlank at target Hz:
            // do NOT sleep a second time or the two 60Hz clocks beat against each other into 33.3ms/50ms spikes!
            br::host::g_next_pace = now;
            br::host::g_pace_init = true;
            const auto elapsed = now - s_prev;
            overran = elapsed > sim_period + std::chrono::microseconds(2500);
            // A native 30 Hz movie deliberately spends two blanks per frame.
            // Only drop a draw for a longer stall, never two in a row.
            skip_next = use_skip && cap == 60 && !was_skipped &&
                        elapsed > 2 * sim_period + std::chrono::microseconds(2500);
            br::host::g_consec_skips = skip_next;
        } else {
            if (!br::host::g_pace_init) {
                br::host::g_next_pace = now;
                br::host::g_pace_init = true;
            }
            br::host::g_next_pace += sim_period;

            if (br::host::g_next_pace > now) {
                // Hybrid sleep-then-spin with compact 400us spin window: hits 16.67ms smoothly
                // while cutting Cortex-X4/big-core busy-spin power & heat by >70% vs 1.5ms spin!
                constexpr auto kSpinMargin = std::chrono::microseconds(400);
                auto wake = br::host::g_next_pace - kSpinMargin;
                if (wake > now) {
                    std::this_thread::sleep_until(wake);
                }
                while (clock::now() < br::host::g_next_pace) {
                    std::this_thread::yield();
                }
                sleep_ms = std::chrono::duration<double, std::milli>(clock::now() - now).count();
                br::host::g_consec_skips = 0;
            } else {
                auto lag_us = std::chrono::duration_cast<std::chrono::microseconds>(now - br::host::g_next_pace).count();
                if (lag_us > 2000) {
                    // Re-anchor deadline smoothly when a real spike occurs so Pace() never phase-fights
                    // into repeated 33.3ms double-waits!
                    overran = true;
#if defined(SH_GAME_SH2) || defined(SH_GAME_SH4)
                    // Recover small scheduling slips over the next tick. Bound
                    // catch-up after a shader compile or a surface transition.
                    br::host::g_next_pace = std::max(br::host::g_next_pace, now - sim_period / 4);
#else
                    br::host::g_next_pace = now;
#endif
                }
                // Smart Auto Frame Skip: only skip 1 frame when genuinely behind by >= 1 full frame period
                if (use_skip && cap > 30 && cap <= 60 && lag_us >= std::chrono::duration_cast<std::chrono::microseconds>(sim_period).count() && br::host::g_consec_skips == 0) {
                    skip_next = true;
                    br::host::g_consec_skips = 1;
                } else {
                    br::host::g_consec_skips = 0;
                }
            }
        }

        // In 30 FPS + Frame Skip ON: clean alternating 1:1 skip (30fps display, strict 60.0Hz real-time speed)
        if (use_skip && cap <= 30) {
            skip_next = ((br::host::g_tick_index & 1u) != 0);
        }
    } else {
        // Unlimited FPS: no limiter sleep, no forced skip
        br::host::g_pace_init = false;
        br::host::g_consec_skips = 0;
        skip_next = false;
    }

    br::host::g_skip_render.store(skip_next, std::memory_order_relaxed);

    auto done = clock::now();
    double frame_ms = std::chrono::duration<double, std::milli>(done - s_prev).count();
    s_prev = done;
    // Report TRUE active pipeline busy time (wall frame minus idle sleep) to Android ADPF:
    // - Fast SoCs (Poco F6 with 10ms sleep) report ~6ms -> stay cool & avoid max-turbo overheating!
    // - Loaded SoCs (TECNO KN3 in heavy scenes with 0ms sleep) report >=17ms -> full CPU+GPU boost!
    if (br::host::Foreground()) {
        double active_ms = std::max(1.0, frame_ms - sleep_ms);
        br::perf::ReportFrame(static_cast<int64_t>(active_ms * 1e6), static_cast<int>(cap));
    }
    s_ticks++;
    if (!was_skipped) s_rendered++;
    s_sum_ms += frame_ms;
    s_max_ms = std::max(s_max_ms, frame_ms);
    s_slept_ms += sleep_ms;
    if (overran) s_over++;
    double span = std::chrono::duration<double>(done - s_win_start).count();
    if (span >= 2.0) {
        const double target_hz = (cap > 60u) ? double(cap)
                                             : ((cap != 0 && !use_skip && cap <= 30) ? double(cap) : 60.0);
        const uint64_t ren_ns = gpu::g_perf_render_ns.load(std::memory_order_relaxed);
        const uint64_t wait_ns = gpu::g_perf_wait_ns.load(std::memory_order_relaxed);
        const uint64_t gpuw_ns = gpu::g_perf_gpu_wait_ns.load(std::memory_order_relaxed);
        const uint64_t acq_ns = gpu::g_perf_acq_ns.load(std::memory_order_relaxed);
        const uint32_t pso_now = gpu::g_perf_pso_created.load(std::memory_order_relaxed);
        const uint32_t drw_now = gpu::g_perf_draws.load(std::memory_order_relaxed);
        const uint32_t rp_now = gpu::g_perf_passes.load(std::memory_order_relaxed);
        const uint32_t fb_now = gpu::g_perf_feedback.load(std::memory_order_relaxed);
        const uint32_t tex_now = gpu::g_perf_tex_up.load(std::memory_order_relaxed);
        const double inv_ren = 1.0 / (1e6 * std::max(1u, s_rendered));
        const double inv_tik = 1.0 / (1e6 * std::max(1u, s_ticks));
        const double ren_ms = double(ren_ns - s_prev_ren_ns) * inv_ren;
        const double gpuw_ms = double(gpuw_ns - s_prev_gpuw_ns) * inv_ren;
        const double acq_ms = double(acq_ns - s_prev_acq_ns) * inv_ren;
        const double rec_ms = std::max(0.0, ren_ms - gpuw_ms - acq_ms);
        const double wait_ms = double(wait_ns - s_prev_wait_ns) * inv_tik;
        double wk_ms[6];
        for (int k = 0; k < 6; ++k) {
            uint64_t cur = gpu::g_perf_wait_kind_ns[k].load(std::memory_order_relaxed);
            wk_ms[k] = double(cur - s_prev_wk[k]) * inv_tik;
            s_prev_wk[k] = cur;
        }
        const uint32_t pso_d = pso_now - s_prev_pso;
        const uint32_t drw_pf = (drw_now - s_prev_drw) / std::max(1u, s_rendered);
        const uint32_t rp_pf = (rp_now - s_prev_rp) / std::max(1u, s_rendered);
        const uint32_t fb_pf = (fb_now - s_prev_fb) / std::max(1u, s_rendered);
        const uint32_t tex_d = tex_now - s_prev_tex;
        s_prev_ren_ns = ren_ns;
        s_prev_wait_ns = wait_ns;
        s_prev_gpuw_ns = gpuw_ns;
        s_prev_acq_ns = acq_ns;
        s_prev_pso = pso_now;
        s_prev_drw = drw_now;
        s_prev_rp = rp_now;
        s_prev_fb = fb_now;
        s_prev_tex = tex_now;
        LOGR("perf: %.1f fps (%.1f ticks/s %.0f%%) cap=%u skip=%d scale=%u%% | avg %.1f ms max %.1f ms | sleep %.1f ms | ren %.1f ms (gpu %.1f rec %.1f acq %.1f) | wait %.1f ms (rb=%.1f res=%.1f fnc=%.1f fls=%.1f frm=%.1f) | drw %u rp %u fb %u tex %u pso %u | over %u/%u",
             s_rendered / span, s_ticks / span, (s_ticks / span) * (100.0 / target_hz), cap, int(use_skip), cfg.render_scale,
             s_sum_ms / s_ticks, s_max_ms, s_slept_ms / s_ticks,
             ren_ms, gpuw_ms, rec_ms, acq_ms,
             wait_ms, wk_ms[0], wk_ms[1], wk_ms[2], wk_ms[3], wk_ms[5],
             drw_pf, rp_pf, fb_pf, tex_d, pso_d, s_over, s_ticks);
#ifdef SH_GAME_SH3_PC
        sh3::ReportCallProfile();
#endif
        s_win_start = done;
        s_ticks = s_rendered = s_over = 0;
        s_sum_ms = s_max_ms = s_slept_ms = 0;
    }
}

}  // namespace app
