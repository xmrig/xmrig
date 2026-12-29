package io.xogin.xmrig.android.data.config

import io.xogin.xmrig.android.data.model.MinerStats
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.longOrNull

data class ParsedBenchmarkResult(
    val durationSec: Double,
    val hashrateHps: Double,
    val hashSum: String
)

object MinerStatsParser {

    private val json = Json { ignoreUnknownKeys = true }

    private val BENCH_DONE_REGEX = Regex(
        """benchmark finished in\s+([0-9]+(?:\.[0-9]+)?)\s+seconds\s+\(([0-9]+(?:\.[0-9]+)?)\s*h/s\)\s+hash sum\s*=\s*([0-9A-Fa-f]+)""",
        RegexOption.IGNORE_CASE
    )

    fun parseSummary(rawJson: String, timestampMs: Long = System.currentTimeMillis()): MinerStats {
        if (rawJson.isBlank()) return MinerStats(timestampMs = timestampMs)
        val root = runCatching { json.parseToJsonElement(rawJson) as? JsonObject }.getOrNull()
            ?: return MinerStats(timestampMs = timestampMs)

        val hashrateObj = root["hashrate"] as? JsonObject
        val totalArr = hashrateObj?.get("total") as? JsonArray
        val h10 = totalArr?.getOrNull(0).asDoubleOrZero()
        val h60 = totalArr?.getOrNull(1).asDoubleOrZero()
        val h15m = totalArr?.getOrNull(2).asDoubleOrZero()
        val highest = hashrateObj?.get("highest").asDoubleOrZero()

        val backendsArr = root["backends"] as? JsonArray
        val firstBackend = (backendsArr?.firstOrNull { elem ->
            (elem as? JsonObject)?.get("type").asStringOrEmpty() == "cpu"
        } ?: backendsArr?.firstOrNull()) as? JsonObject
        val threadRates = parseThreadHashrates(hashrateObj, firstBackend)

        val resultsObj = root["results"] as? JsonObject
        val connObj = root["connection"] as? JsonObject
        val cpuObj = root["cpu"] as? JsonObject
        val hugePagesArr = (root["hugepages"] as? JsonArray)
            ?: (firstBackend?.get("hugepages") as? JsonArray)
        val resourcesObj = root["resources"] as? JsonObject
        val memObj = resourcesObj?.get("memory") as? JsonObject

        val sharesAccepted = resultsObj?.get("shares_good").asLongOrZero()
            .let { if (it > 0L) it else connObj?.get("accepted").asLongOrZero() }
        val sharesTotal = resultsObj?.get("shares_total").asLongOrZero()
            .let { if (it > 0L) it else (sharesAccepted + connObj?.get("rejected").asLongOrZero()) }
        val sharesRejected = connObj?.get("rejected")?.asLongOrNull()
            ?: (sharesTotal - sharesAccepted).coerceAtLeast(0L)

        val difficulty = resultsObj?.get("diff_current")?.asDoubleOrNull()
            ?: connObj?.get("diff")?.asDoubleOrNull()
            ?: 0.0

        val tlsElem = connObj?.get("tls")
        val tlsActive = when {
            tlsElem == null || tlsElem is JsonNull -> false
            tlsElem is JsonPrimitive -> tlsElem.booleanOrNull
                ?: (tlsElem.isString && tlsElem.content.isNotBlank() &&
                    !tlsElem.content.equals("false", ignoreCase = true) &&
                    !tlsElem.content.equals("null", ignoreCase = true))
            else -> false
        }

        val algo = root["algo"].asStringOrEmpty()
            .ifBlank { connObj?.get("algo").asStringOrEmpty() }
            .ifBlank { firstBackend?.get("algo").asStringOrEmpty() }
            .ifBlank { (root["algorithms"] as? JsonArray)?.firstOrNull().asStringOrEmpty() }

        return MinerStats(
            version = root["version"].asStringOrEmpty(),
            algo = algo,
            workerId = root["worker_id"].asStringOrEmpty(),
            uptimeSec = root["uptime"].asLongOrZero(),
            paused = root["paused"].asBooleanOrFalse(),
            hashrate10s = h10,
            hashrate60s = h60,
            hashrate15m = h15m,
            hashrateHighest = highest,
            threadHashrates = threadRates,
            sharesAccepted = sharesAccepted,
            sharesTotal = sharesTotal,
            sharesRejected = sharesRejected,
            difficulty = difficulty,
            pool = connObj?.get("pool").asStringOrEmpty(),
            pingMs = connObj?.get("ping").asIntOrZero(),
            tls = tlsActive,
            cpuBrand = cpuObj?.get("brand").asStringOrEmpty(),
            cpuAes = cpuObj?.get("aes").asBooleanOrFalse(),
            cpuCores = cpuObj?.get("cores").asIntOrZero(),
            cpuThreads = cpuObj?.get("threads").asIntOrZero(),
            hugePagesAllocated = hugePagesArr?.getOrNull(0).asIntOrZero(),
            hugePagesTotal = hugePagesArr?.getOrNull(1).asIntOrZero(),
            rssBytes = memObj?.get("resident_set_memory").asLongOrZero(),
            donateLevel = root["donate_level"].asIntOrZero(),
            timestampMs = timestampMs
        )
    }

    fun parseCpuInfoBrandAndAes(rawJson: String): Triple<String, Boolean, Int> {
        val root = runCatching { json.parseToJsonElement(rawJson).jsonObject }.getOrNull()
            ?: return Triple("ARM64 CPU", false, Runtime.getRuntime().availableProcessors())
        val brand = root["brand"].asStringOrEmpty().ifBlank { "ARM64 CPU" }
        val aes = root["aes"].asBooleanOrFalse()
        val threads = root["threads"].asIntOrZero().coerceAtLeast(1)
        return Triple(brand, aes, threads)
    }

    fun parseBenchmarkResult(plainLine: String): ParsedBenchmarkResult? =
        parseBenchmarkFinishedLine(plainLine)

    fun parseBenchmarkFinishedLine(plainLine: String): ParsedBenchmarkResult? {
        val match = BENCH_DONE_REGEX.find(plainLine) ?: return null
        val duration = match.groupValues[1].toDoubleOrNull() ?: return null
        val hashrate = match.groupValues[2].toDoubleOrNull() ?: return null
        val hashSum = match.groupValues[3].uppercase()
        return ParsedBenchmarkResult(
            durationSec = duration,
            hashrateHps = hashrate,
            hashSum = hashSum
        )
    }

    private fun parseThreadHashrates(
        hashrateObj: JsonObject?,
        cpuBackend: JsonObject?
    ): List<Double> {
        val directThreads = hashrateObj?.get("threads") as? JsonArray
        if (directThreads != null && directThreads.isNotEmpty()) {
            return directThreads.map { extractThreadRate(it) }
        }
        val backendThreads = cpuBackend?.get("threads") as? JsonArray ?: return emptyList()
        return backendThreads.map { extractThreadRate(it) }
    }

    private fun extractThreadRate(elem: JsonElement): Double = when (elem) {
        is JsonArray -> elem.getOrNull(0).asDoubleOrZero()
        is JsonObject -> {
            val hr = elem["hashrate"]
            if (hr is JsonArray) hr.getOrNull(0).asDoubleOrZero() else hr.asDoubleOrZero()
        }
        else -> elem.asDoubleOrZero()
    }

    private fun JsonElement?.asStringOrEmpty(): String =
        if (this is JsonPrimitive && this !is JsonNull) content else ""

    private fun JsonElement?.asDoubleOrNull(): Double? =
        if (this is JsonPrimitive && this !is JsonNull) doubleOrNull else null

    private fun JsonElement?.asDoubleOrZero(): Double = asDoubleOrNull() ?: 0.0

    private fun JsonElement?.asLongOrNull(): Long? =
        if (this is JsonPrimitive && this !is JsonNull) longOrNull else null

    private fun JsonElement?.asLongOrZero(): Long = asLongOrNull() ?: 0L

    private fun JsonElement?.asIntOrZero(): Int =
        if (this is JsonPrimitive && this !is JsonNull) intOrNull ?: 0 else 0

    private fun JsonElement?.asBooleanOrFalse(): Boolean =
        if (this is JsonPrimitive && this !is JsonNull) booleanOrNull ?: false else false
}
