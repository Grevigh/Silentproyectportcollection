#pragma once

#include <cstdint>

namespace br::perf {

// Register the calling thread (game thread / Vulkan render thread) with Android ADPF
// (APerformanceHintManager, Android 13+) AND pin it to big performance cores on big.LITTLE SoCs
// so the SoC scheduler never migrates hot threads onto slow Cortex-A55/A510 efficiency cores.
void JoinThread();

// Pin a background worker thread (e.g. async Vulkan PSO compiler) onto LITTLE efficiency cores
// so shader/pipeline compilation never steals CPU cycles from the game or render threads.
void PinBackgroundThread();

// Report actual frame work duration (nanoseconds) and target FPS (30/60/90; 0 = 60 default).
void ReportFrame(int64_t work_ns, int target_fps);

}  // namespace br::perf
