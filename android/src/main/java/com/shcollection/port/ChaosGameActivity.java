package com.shcollection.port;

/**
 * Isolated native process (:chaos) hosting libchaosrecomp.so (Chaos Legion PC Native x86->ARM64 Vulkan Bonus Game).
 */
public final class ChaosGameActivity extends GameActivity {
    @Override
    protected String getGameId() {
        return ProjectStorage.GAME_CHAOS;
    }

    @Override
    protected String getGameDisplayName() {
        return "Chaos Legion";
    }

    @Override
    protected String getNativeLibName() {
        return "chaosrecomp";
    }
}
