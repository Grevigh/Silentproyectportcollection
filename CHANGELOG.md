# Changelog

All notable changes to **Silent Hill Collection Android** are documented here.

## [v1.6.0] - 2026-12-30

### Bonus Game: Chaos Legion (Now Fully Playable — 55–60 FPS!)
- **Unlocked PLAY Button**: Promoted Chaos Legion from WIP dev-test to a fully playable bonus title in the launcher.
- **9× GPU Speedup via Direct-to-Backbuffer Fast Path**: Uses Capcom's built-in single-pass backbuffer renderer when Realtime Shadows are off — drops Vulkan render passes from `47–72` down to `1` per frame (`2–3 ms` render time, 55–60 FPS even during Boss fights & Ultimates).
- **Zero-Stall Loading & Cutscenes**: Added an in-memory per-directory Android FUSE index cache + background pre-warm for `IHT/` (1,499 files), `BG/`, `model/`, `TIM/`, and `sound/` in the Win32 file resolver — eliminates the 3.5-second / 1 FPS stalls during Stage 1 loading, opening cutscenes, and boss spawns.
- **Full Draw Distance & Widescreen Frustum Culling**: Restored normal PC `zFar = 1024.0` in Direct-to-Backbuffer mode (fixes mid-ground archways & buildings disappearing when backing up) and widened both CPU frustum cullers (`sub_005471A0`, `sub_004EC9D0`) for 16:9 and 20:9/Fill ultrawide screens.
- **True 360° Analog & Wall-Safe Touch Orbit Camera**: Injected continuous 360° DualShock 2 analog stick input (`sub_004316B0`), native wall-safe touch swipe yaw/pitch orbit (`sub_004E43F0`), natural up/down pitch orientation, and an **Auto-Follow Camera** toggle.
- **Visual & Crash Fixes**: Guarded PS2 GS framebuffer-feedback effects (`sub_00488780`) so Ultimates never bleach the stage white in Direct-to-Backbuffer mode, guarded bundled `libvorbis` `floor1_inverse2` (`sub_0056F300`) against OOB lookup `SIGSEGV` crashes during stage loads, and hardened PAC/mesh relocation checks.

### Silent Hill 2 & Silent Hill 4 (Mali-G57 Vulkan 1.1 & Rendering)
- **Pure-GPU Vulkan 1.1 Compute Vertex Engine (Mali-G57 `r32p1` / Helio G99)**: Runs NV2A vertex shaders natively on the GPU via Vulkan 1.1 Compute Shaders (`nv2a_compute.h`, SPIR-V cache `v12` with `PushConstant` cbuffer) with automatic 16×16 verification and 4-wide ARM64 NEON work-stealing fallback — fixes black screens, grey/missing worlds, and cutscene flickering on MediaTek Helio G99 / legacy Mali Vulkan 1.1 devices while restoring high frame rates.
- **Mali-G57 Cutscene & Depth Sync**: Preserves Xbox depth surfaces across size changes, keeps XMV video draws out of depth copies, and adds NEON-accelerated ETC2 transcoding.
- **SH2 Camera & Foliage**: Smoothed OTS shoulder swaps & wall zoom, guarded camera against clipping into James, and improved foliage atlas cutout handling.
- **Built-in Xbox ISO Integrity Checker (`CEK ISO`)**: Offline, cancellable SHA-256 verifier for SH2 & SH4 Xbox ISOs directly from the launcher.

### Silent Hill 3 (PC Engine)
- **Manual Touchpad Mouse & Puzzle Cursor**: Added a dedicated on-screen **Mouse** toggle button with relative touchpad cursor movement & click for point-and-click puzzles (keypads, bookshelves, menus).
- **Crisp Native Resolution Scaling**: Fixed unintended low-res blur classification on full-scene render targets and automatically upgrades backbuffer resolution when high-res internal targets are active.
- **Launcher Archive Mod Manager (`MODS`)**: Clean dark modal to import, select, and toggle isolated SH3 `.arc` mod packs alongside manual `mods/data/` overrides without touching original game files.

### Controls & Cross-Game Improvements
- **Physical Gamepad Analog L2/R2 Triggers**: Added Android `dispatchGenericMotionEvent` (`AXIS_LTRIGGER`/`AXIS_BRAKE`, `AXIS_RTRIGGER`/`AXIS_GAS`) and digital `KEYCODE_BUTTON_L2`/`R2` forwarding into `PadHub` so analog triggers work reliably across all 4 games.
- **Unified Launcher Polish**: Compact black launcher dialogs for ISO verification & SH3 mods, cleaner Android pause / Vulkan device-loss recovery, and exact Vulkan pipeline matching with background disk cache warmup.

---

## [v1.5.1] - 2026-12-29
- Set **Film Grain / Noise**, **SH3 Realtime Shadows**, and **Verbose Logging** to OFF by default for smoother mobile performance.
- Removed experimental Save Anywhere / overlay save states in favor of reliable native in-game saves.
- Updated launcher defaults, documentation, and credits.

---

## [v1.5.0] - 2026-12-28
- Added **Chaos Legion** (PC Windows x86 Static Recomp) initial bonus integration.
- Introduced **RPG Glass** translucent touch controls, **Hardware BC1–BC3 → ETC2/EAC** transcoding, **Swapchain Pre-Rotation (`preTransform`)**, **3-tier big.LITTLE CPU affinity**, **AMD FidelityFX FSR 1.0**, and **SH4 animation/cutscene timing sync**.
