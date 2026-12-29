package io.xogin.xmrig.android

import io.xogin.xmrig.android.data.model.RandomXMode
import io.xogin.xmrig.android.hardware.MemoryModeResolver
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MemoryModeResolverTest {

    private val gib = 1024L * 1024L * 1024L
    private val mib = 1024L * 1024L

    @Test
    fun thresholds_matchSpecifiedConstants() {
        assertEquals(6L * gib, MemoryModeResolver.MIN_TOTAL_RAM_FULL_BYTES)
        assertEquals(2600L * mib, MemoryModeResolver.MIN_AVAIL_RAM_FULL_BYTES)
    }

    @Test
    fun auto_fourGigabytesTotal_selectsLight() {
        val result = MemoryModeResolver.resolve(RandomXMode.AUTO, 4 * gib, 3 * gib)
        assertEquals("light", result.effectiveMode)
        assertFalse(result.isFullMode)
        assertTrue(result.reason.isNotBlank())
    }

    @Test
    fun auto_sixGigabytesTotalWithEnoughAvail_selectsFast() {
        val result = MemoryModeResolver.resolve(RandomXMode.AUTO, 6 * gib, 2600L * mib)
        assertEquals("fast", result.effectiveMode)
        assertTrue(result.isFullMode)
        assertTrue(result.reason.isNotBlank())
    }

    @Test
    fun auto_exactBoundariesAreInclusive() {
        val atTotalThreshold = MemoryModeResolver.resolve(
            RandomXMode.AUTO,
            MemoryModeResolver.MIN_TOTAL_RAM_FULL_BYTES,
            MemoryModeResolver.MIN_AVAIL_RAM_FULL_BYTES
        )
        assertEquals("fast", atTotalThreshold.effectiveMode)
        assertTrue(atTotalThreshold.isFullMode)

        val oneByteBelowTotal = MemoryModeResolver.resolve(
            RandomXMode.AUTO,
            MemoryModeResolver.MIN_TOTAL_RAM_FULL_BYTES - 1L,
            8 * gib
        )
        assertEquals("light", oneByteBelowTotal.effectiveMode)
        assertFalse(oneByteBelowTotal.isFullMode)

        val oneByteBelowAvail = MemoryModeResolver.resolve(
            RandomXMode.AUTO,
            12 * gib,
            MemoryModeResolver.MIN_AVAIL_RAM_FULL_BYTES - 1L
        )
        assertEquals("light", oneByteBelowAvail.effectiveMode)
        assertFalse(oneByteBelowAvail.isFullMode)
    }

    @Test
    fun auto_eightAndTwelveGigabytes_reflectAvailableRam() {
        val eightFast = MemoryModeResolver.resolve(RandomXMode.AUTO, 8 * gib, 4 * gib)
        assertEquals("fast", eightFast.effectiveMode)
        assertTrue(eightFast.isFullMode)

        val eightLowAvail = MemoryModeResolver.resolve(RandomXMode.AUTO, 8 * gib, 2 * gib)
        assertEquals("light", eightLowAvail.effectiveMode)
        assertFalse(eightLowAvail.isFullMode)

        val twelveFast = MemoryModeResolver.resolve(RandomXMode.AUTO, 12 * gib, 6 * gib)
        assertEquals("fast", twelveFast.effectiveMode)
        assertTrue(twelveFast.isFullMode)

        val twelveLowAvail = MemoryModeResolver.resolve(RandomXMode.AUTO, 12 * gib, 1 * gib)
        assertEquals("light", twelveLowAvail.effectiveMode)
        assertFalse(twelveLowAvail.isFullMode)
    }

    @Test
    fun forcedModes_overrideRamThresholds() {
        val forcedFast = MemoryModeResolver.resolve(RandomXMode.FAST, 4 * gib, 1 * gib)
        assertEquals("fast", forcedFast.effectiveMode)
        assertTrue(forcedFast.isFullMode)
        assertTrue(forcedFast.reason.isNotBlank())

        val forcedLight = MemoryModeResolver.resolve(RandomXMode.LIGHT, 12 * gib, 8 * gib)
        assertEquals("light", forcedLight.effectiveMode)
        assertFalse(forcedLight.isFullMode)
        assertTrue(forcedLight.reason.isNotBlank())
    }
}
