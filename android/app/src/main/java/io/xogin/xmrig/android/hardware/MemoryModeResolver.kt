package io.xogin.xmrig.android.hardware

import io.xogin.xmrig.android.data.model.RandomXMode

data class ResolvedMemoryMode(
    val effectiveMode: String,
    val isFullMode: Boolean,
    val reason: String
)

object MemoryModeResolver {
    const val MODE_FAST = "fast"
    const val MODE_LIGHT = "light"

    /** Minimum total physical RAM required for RandomX fast (full) dataset mode. */
    const val MIN_TOTAL_RAM_FULL_BYTES = 6L * 1024L * 1024L * 1024L

    /** Minimum available RAM required for RandomX fast (full) dataset mode (~2.54 GiB). */
    const val MIN_AVAIL_RAM_FULL_BYTES = 2600L * 1024L * 1024L

    fun resolve(
        requested: RandomXMode,
        totalRamBytes: Long,
        availRamBytes: Long
    ): ResolvedMemoryMode {
        return when (requested) {
            RandomXMode.LIGHT -> ResolvedMemoryMode(
                effectiveMode = MODE_LIGHT,
                isFullMode = false,
                reason = "Light mode explicitly selected by profile"
            )

            RandomXMode.FAST -> ResolvedMemoryMode(
                effectiveMode = MODE_FAST,
                isFullMode = true,
                reason = "Fast (full dataset) mode explicitly selected by profile"
            )

            RandomXMode.AUTO -> {
                val hasEnoughTotal = totalRamBytes >= MIN_TOTAL_RAM_FULL_BYTES
                val hasEnoughAvail = availRamBytes >= MIN_AVAIL_RAM_FULL_BYTES
                if (hasEnoughTotal && hasEnoughAvail) {
                    ResolvedMemoryMode(
                        effectiveMode = MODE_FAST,
                        isFullMode = true,
                        reason = "Auto: enough memory for full RandomX dataset (total=${totalRamBytes}B, avail=${availRamBytes}B)"
                    )
                } else {
                    val cause = when {
                        !hasEnoughTotal && !hasEnoughAvail -> "total and available RAM below thresholds"
                        !hasEnoughTotal -> "total RAM below 6 GiB"
                        else -> "available RAM below 2.6 GB"
                    }
                    ResolvedMemoryMode(
                        effectiveMode = MODE_LIGHT,
                        isFullMode = false,
                        reason = "Auto: $cause (total=${totalRamBytes}B, avail=${availRamBytes}B); using light mode"
                    )
                }
            }
        }
    }
}
