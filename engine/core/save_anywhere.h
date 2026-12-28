#pragma once

#include <atomic>
#include <chrono>
#include "core/config.h"
#include "core/log.h"

namespace br::save {
// Each game runs in its own process. Only the guest thread inspects game memory.
// A positive timestamp advertises an eligible tick; negative means one tap pending.
inline std::atomic<int64_t> ticket{0};
inline std::atomic<uint64_t> frame{0};

inline int64_t Now() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

inline bool Fresh(int64_t stamp) {
    return stamp > 0 && Now() - stamp < 150 &&
           config::Telemetry().frames_presented.load() - frame.load() <= 1;
}

// Encode the action and timestamp together so a duplicate tap cannot
// change the operation that the guest is about to consume.
inline bool Request(bool load = false) {
    auto stamp = ticket.load();
    while (Fresh(stamp)) {
        if (ticket.compare_exchange_weak(stamp, -(stamp * 2 + int(load)))) return true;
    }
    LOGI("Save Anywhere: gameplay unavailable or already requested");
    return false;
}

enum class Action { None, Save, Load };
inline Action Tick(bool eligible) {
    auto previous = ticket.exchange(0);
    if (previous < 0) {
        if (eligible && Fresh(-previous / 2))
            return (-previous & 1) ? Action::Load : Action::Save;
        LOGI("Save Anywhere: expired or game state changed");
    }
    if (eligible) {
        frame.store(config::Telemetry().frames_presented.load());
        ticket.store(Now());
    }
    return Action::None;
}
}  // namespace br::save
