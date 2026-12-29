package io.xogin.xmrig.android.hardware

import io.xogin.xmrig.android.data.model.CpuPreset
import java.io.File

enum class CoreCluster {
    PRIME,
    PERFORMANCE,
    EFFICIENCY,
    UNIFORM
}

data class CpuCoreInfo(
    val coreId: Int,
    val maxFreqKhz: Long,
    val cluster: CoreCluster
)

data class CpuTopology(
    val cores: List<CpuCoreInfo>
) {
    val coreIds: List<Int> get() = cores.map { it.coreId }

    /**
     * Returns the IDs of a given cluster, or an empty list if none match.
     */
    fun coresInCluster(cluster: CoreCluster): List<Int> =
        cores.filter { it.cluster == cluster }.map { it.coreId }
}

/**
 * Detects the CPU core topology from Android/Linux sysfs.
 *
 * The file readers are injectable so that the clustering logic can be unit tested
 * on a plain JVM without touching the host filesystem.
 */
class CpuTopologyDetector(
    private val cpuIdsProvider: () -> List<Int> = { readOnlineCpuIds() },
    private val maxFreqKhzReader: (Int) -> Long? = { readMaxFreqKhz(it) }
) {
    fun detect(): CpuTopology {
        val ids = runCatching { cpuIdsProvider() }
            .getOrDefault(emptyList())
            .filter { it >= 0 }
            .distinct()
            .sorted()

        val effectiveIds = if (ids.isEmpty()) {
            (0 until Runtime.getRuntime().availableProcessors().coerceAtLeast(1)).toList()
        } else {
            ids
        }

        val frequencies = LinkedHashMap<Int, Long>()
        for (id in effectiveIds) {
            val freq = runCatching { maxFreqKhzReader(id) }.getOrNull()
            if (freq != null && freq > 0L) {
                frequencies[id] = freq
            }
        }

        if (frequencies.isEmpty()) {
            return buildUniform(effectiveIds)
        }

        val minKnownFreq = frequencies.values.minOrNull() ?: 0L
        val complete = effectiveIds.associateWith { id -> frequencies[id] ?: minKnownFreq }
        return buildClustered(complete)
    }

    companion object {
        fun default(): CpuTopology = CpuTopologyDetector().detect()

        /**
         * Builds a topology from an explicit map of coreId -> max frequency (kHz).
         */
        fun fromFrequencies(frequenciesByCore: Map<Int, Long>): CpuTopology {
            if (frequenciesByCore.isEmpty()) {
                return buildUniform((0 until Runtime.getRuntime().availableProcessors().coerceAtLeast(1)).toList())
            }
            return buildClustered(frequenciesByCore)
        }

        fun selectCoreIdsForPreset(
            topology: CpuTopology,
            preset: CpuPreset,
            customCoreIds: List<Int>
        ): List<Int> = selectCoreIdsInternal(topology, preset, customCoreIds)
    }
}

private fun buildUniform(ids: List<Int>): CpuTopology {
    val sorted = ids.distinct().sorted()
    return CpuTopology(sorted.map { CpuCoreInfo(coreId = it, maxFreqKhz = 0L, cluster = CoreCluster.UNIFORM) })
}

private fun buildClustered(frequenciesByCore: Map<Int, Long>): CpuTopology {
    if (frequenciesByCore.isEmpty()) {
        return CpuTopology(emptyList())
    }

    val distinctFrequencies = frequenciesByCore.values.distinct().sorted()
    val lowest = distinctFrequencies.first()
    val highest = distinctFrequencies.last()

    val cores = frequenciesByCore.entries
        .sortedBy { it.key }
        .map { (coreId, freq) ->
            val cluster = when {
                distinctFrequencies.size <= 1 -> CoreCluster.UNIFORM
                distinctFrequencies.size == 2 -> if (freq == lowest) CoreCluster.EFFICIENCY else CoreCluster.PERFORMANCE
                freq == lowest -> CoreCluster.EFFICIENCY
                freq == highest -> CoreCluster.PRIME
                else -> CoreCluster.PERFORMANCE
            }
            CpuCoreInfo(coreId = coreId, maxFreqKhz = freq, cluster = cluster)
        }

    return CpuTopology(cores)
}

/**
 * Selects the CPU core IDs (logical CPU indices) for the requested scheduling preset.
 */
fun selectCoreIdsForPreset(
    topology: CpuTopology,
    preset: CpuPreset,
    customCoreIds: List<Int>
): List<Int> = selectCoreIdsInternal(topology, preset, customCoreIds)

private fun selectCoreIdsInternal(
    topology: CpuTopology,
    preset: CpuPreset,
    customCoreIds: List<Int>
): List<Int> {
    val allCores = topology.cores
    val allIds = allCores.map { it.coreId }.distinct().sorted()
    if (allIds.isEmpty()) {
        return emptyList()
    }

    return when (preset) {
        CpuPreset.ECO -> {
            val efficiency = allCores
                .filter { it.cluster == CoreCluster.EFFICIENCY }
                .map { it.coreId }
                .distinct()
                .sorted()
            if (efficiency.isNotEmpty()) {
                efficiency
            } else {
                val target = (allIds.size / 2).coerceAtLeast(1)
                allIds.take(target)
            }
        }

        CpuPreset.BALANCED -> {
            val performance = allCores
                .filter { it.cluster == CoreCluster.PERFORMANCE || it.cluster == CoreCluster.PRIME }
                .map { it.coreId }
                .distinct()
                .sorted()
            if (performance.isNotEmpty()) {
                performance
            } else {
                val target = if (allIds.size >= 4) {
                    ((allIds.size * 3) / 4).coerceAtLeast(1)
                } else {
                    allIds.size
                }
                allIds.take(target)
            }
        }

        CpuPreset.MAX -> allIds

        CpuPreset.CUSTOM -> {
            val validIds = allIds.toSet()
            val custom = customCoreIds
                .filter { it in validIds }
                .distinct()
                .sorted()
            if (custom.isNotEmpty()) {
                custom
            } else {
                selectCoreIdsInternal(topology, CpuPreset.BALANCED, emptyList())
            }
        }
    }
}

private val CPU_DIR_REGEX = Regex("cpu(\\d+)")

private fun readOnlineCpuIds(): List<Int> {
    val cpuRoot = File("/sys/devices/system/cpu")
    val dirs = cpuRoot.listFiles() ?: return emptyList()
    val ids = mutableListOf<Int>()
    for (dir in dirs) {
        val match = CPU_DIR_REGEX.matchEntire(dir.name) ?: continue
        val id = match.groupValues[1].toIntOrNull() ?: continue
        val onlineFile = File(dir, "online")
        if (onlineFile.exists()) {
            val online = runCatching { onlineFile.readText().trim() }.getOrNull()
            if (online == "0") {
                continue
            }
        }
        ids.add(id)
    }
    return ids.sorted()
}

private fun readMaxFreqKhz(coreId: Int): Long? {
    val file = File("/sys/devices/system/cpu/cpu$coreId/cpufreq/cpuinfo_max_freq")
    val raw = runCatching { file.readText().trim() }.getOrNull() ?: return null
    return raw.toLongOrNull()
}
