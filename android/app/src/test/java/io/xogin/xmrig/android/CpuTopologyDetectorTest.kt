package io.xogin.xmrig.android

import io.xogin.xmrig.android.data.model.CpuPreset
import io.xogin.xmrig.android.hardware.CoreCluster
import io.xogin.xmrig.android.hardware.CpuTopologyDetector
import io.xogin.xmrig.android.hardware.selectCoreIdsForPreset
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CpuTopologyDetectorTest {

    private val triClusterFreqs = mapOf(
        0 to 1_800_000L,
        1 to 1_800_000L,
        2 to 1_800_000L,
        3 to 1_800_000L,
        4 to 2_800_000L,
        5 to 2_800_000L,
        6 to 2_800_000L,
        7 to 3_300_000L
    )

    private val bigLittleFreqs = mapOf(
        0 to 1_800_000L,
        1 to 1_800_000L,
        2 to 1_800_000L,
        3 to 1_800_000L,
        4 to 2_800_000L,
        5 to 2_800_000L,
        6 to 2_800_000L,
        7 to 2_800_000L
    )

    @Test
    fun detect_oneThreeFourTriCluster_mapsPrimePerformanceEfficiency() {
        val topology = CpuTopologyDetector(
            cpuIdsProvider = { triClusterFreqs.keys.toList() },
            maxFreqKhzReader = { triClusterFreqs[it] }
        ).detect()

        assertEquals(8, topology.cores.size)
        assertEquals(listOf(0, 1, 2, 3), topology.coresInCluster(CoreCluster.EFFICIENCY))
        assertEquals(listOf(4, 5, 6), topology.coresInCluster(CoreCluster.PERFORMANCE))
        assertEquals(listOf(7), topology.coresInCluster(CoreCluster.PRIME))
        assertTrue(topology.cores.none { it.cluster == CoreCluster.UNIFORM })
        assertEquals(1_800_000L, topology.cores.first { it.coreId == 0 }.maxFreqKhz)
        assertEquals(3_300_000L, topology.cores.first { it.coreId == 7 }.maxFreqKhz)
    }

    @Test
    fun detect_eightCoreBigLittle_mapsTwoClusters() {
        val topology = CpuTopologyDetector(
            cpuIdsProvider = { bigLittleFreqs.keys.toList() },
            maxFreqKhzReader = { bigLittleFreqs[it] }
        ).detect()

        assertEquals(listOf(0, 1, 2, 3), topology.coresInCluster(CoreCluster.EFFICIENCY))
        assertEquals(listOf(4, 5, 6, 7), topology.coresInCluster(CoreCluster.PERFORMANCE))
        assertTrue(topology.coresInCluster(CoreCluster.PRIME).isEmpty())
        assertTrue(topology.coresInCluster(CoreCluster.UNIFORM).isEmpty())
    }

    @Test
    fun detect_uniformFrequencies_mapsAllToUniform() {
        val freqs = (0..7).associateWith { 2_000_000L }
        val topology = CpuTopologyDetector(
            cpuIdsProvider = { freqs.keys.toList() },
            maxFreqKhzReader = { freqs[it] }
        ).detect()

        assertEquals(listOf(0, 1, 2, 3, 4, 5, 6, 7), topology.coresInCluster(CoreCluster.UNIFORM))
        assertTrue(topology.coresInCluster(CoreCluster.EFFICIENCY).isEmpty())
    }

    @Test
    fun detect_sysfsUnreadable_fallsBackToAvailableProcessorsUniform() {
        val topology = CpuTopologyDetector(
            cpuIdsProvider = { listOf(0, 1, 2, 3) },
            maxFreqKhzReader = { null }
        ).detect()

        assertEquals(4, topology.cores.size)
        assertTrue(topology.cores.all { it.cluster == CoreCluster.UNIFORM })
    }

    @Test
    fun selectCoreIds_presetsOnTriCluster() {
        val topology = CpuTopologyDetector(
            cpuIdsProvider = { triClusterFreqs.keys.toList() },
            maxFreqKhzReader = { triClusterFreqs[it] }
        ).detect()

        assertEquals(
            listOf(0, 1, 2, 3),
            selectCoreIdsForPreset(topology, CpuPreset.ECO, emptyList())
        )
        assertEquals(
            listOf(4, 5, 6, 7),
            selectCoreIdsForPreset(topology, CpuPreset.BALANCED, emptyList())
        )
        assertEquals(
            (0..7).toList(),
            selectCoreIdsForPreset(topology, CpuPreset.MAX, emptyList())
        )
        assertEquals(
            listOf(5, 7),
            selectCoreIdsForPreset(topology, CpuPreset.CUSTOM, listOf(7, 5, 99, 5))
        )
    }

    @Test
    fun selectCoreIds_customEmptyFallsBackToBalanced() {
        val topology = CpuTopologyDetector.fromFrequencies(bigLittleFreqs)
        assertEquals(
            selectCoreIdsForPreset(topology, CpuPreset.BALANCED, emptyList()),
            selectCoreIdsForPreset(topology, CpuPreset.CUSTOM, emptyList())
        )
        assertEquals(
            listOf(4, 5, 6, 7),
            selectCoreIdsForPreset(topology, CpuPreset.CUSTOM, listOf(99))
        )
    }

    @Test
    fun selectCoreIds_uniformCores_splitsForEcoAndBalanced() {
        val uniform = CpuTopologyDetector.fromFrequencies(
            (0..7).associateWith { 2_000_000L }
        )

        val eco = selectCoreIdsForPreset(uniform, CpuPreset.ECO, emptyList())
        assertEquals(4, eco.size)
        assertEquals(eco, eco.distinct().sorted())

        val balanced = selectCoreIdsForPreset(uniform, CpuPreset.BALANCED, emptyList())
        assertEquals(6, balanced.size)
        assertTrue(balanced.isNotEmpty())

        assertEquals(
            (0..7).toList(),
            selectCoreIdsForPreset(uniform, CpuPreset.MAX, emptyList())
        )
    }
}
