package io.xogin.xmrig.android.data.config

import io.xogin.xmrig.android.data.model.HttpApiSettings
import io.xogin.xmrig.android.data.model.MiningProfile
import io.xogin.xmrig.android.data.model.PoolConfig
import io.xogin.xmrig.android.hardware.CpuTopology
import io.xogin.xmrig.android.hardware.MemoryModeResolver
import io.xogin.xmrig.android.hardware.selectCoreIdsForPreset
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.put

object ConfigGenerator {

    private val prettyJson = Json {
        prettyPrint = true
        encodeDefaults = true
        ignoreUnknownKeys = true
    }

    private val cpuAlgoKeys = listOf(
        "rx",
        "rx/wow",
        "cn",
        "cn/0",
        "cn-lite",
        "cn-lite/0",
        "cn-heavy",
        "cn-pico",
        "argon2",
        "ghostrider"
    )

    fun validateRawJson(jsonText: String): Result<Unit> = runCatching {
        if (jsonText.isBlank()) {
            throw IllegalArgumentException("JSON cannot be empty")
        }
        val element = prettyJson.parseToJsonElement(jsonText)
        if (element !is JsonObject) {
            throw IllegalArgumentException("Top-level XMRig config must be a JSON object")
        }
    }

    fun generateConfigJson(
        profile: MiningProfile,
        httpApi: HttpApiSettings,
        topology: CpuTopology,
        totalRamBytes: Long,
        availRamBytes: Long
    ): String {
        if (profile.isRawMode) {
            val parsed = prettyJson.parseToJsonElement(profile.rawConfigJson).jsonObject
            val patched = LinkedHashMap(parsed)
            patched["background"] = JsonPrimitive(false)
            patched["autosave"] = JsonPrimitive(false)
            patched["watch"] = JsonPrimitive(false)
            patched["donate-level"] = JsonPrimitive(0)
            patched["donate-over-proxy"] = JsonPrimitive(0)
            return prettyJson.encodeToString(JsonObject(patched))
        }

        val resolvedMem = MemoryModeResolver.resolve(profile.randomXMode, totalRamBytes, availRamBytes)
        val selectedCores = selectCoreIdsForPreset(topology, profile.cpuPreset, profile.customCoreIds)
        val allPools = buildList {
            add(profile.primaryPool)
            addAll(profile.failoverPools.filter { it.url.isNotBlank() })
        }

        val root = buildJsonObject {
            put("autosave", false)
            put("background", false)
            put("colors", true)
            put("title", false)
            put("watch", false)
            put("donate-level", 0)
            put("donate-over-proxy", 0)
            put("print-time", 30)
            put("health-print-time", 60)
            put("retries", 5)
            put("retry-pause", 5)
            put("syslog", false)
            put("pause-on-battery", false)
            put("pause-on-active", false)

            put("api", buildJsonObject {
                put("id", JsonNull)
                put("worker-id", profile.primaryPool.rigId.ifBlank { null }?.let(::JsonPrimitive) ?: JsonNull)
            })

            put("http", buildJsonObject {
                put("enabled", httpApi.enabled)
                put("host", httpApi.host)
                put("port", httpApi.port)
                put("access-token", httpApi.accessToken)
                put("restricted", httpApi.restricted)
            })

            put("randomx", buildJsonObject {
                put("init", -1)
                put("init-avx2", -1)
                put("mode", resolvedMem.effectiveMode)
                put("1gb-pages", false)
                put("rdmsr", false)
                put("wrmsr", false)
                put("cache_qos", false)
                put("numa", false)
                put("scratchpad_prefetch_mode", 1)
            })

            put("cpu", buildJsonObject {
                put("enabled", true)
                put("huge-pages", true)
                put("huge-pages-jit", false)
                put("hw-aes", JsonNull)
                put(
                    "priority",
                    if (profile.cpuPriority in 0..5) JsonPrimitive(profile.cpuPriority) else JsonNull
                )
                put("memory-pool", false)
                put("yield", profile.cpuYield)
                put("max-threads-hint", profile.maxThreadsHint.coerceIn(1, 100))
                put("asm", true)
                put("argon2-impl", JsonNull)

                if (selectedCores.isNotEmpty()) {
                    val coreArray = buildJsonArray {
                        selectedCores.forEach { add(JsonPrimitive(it)) }
                    }
                    for (algoKey in cpuAlgoKeys) {
                        put(algoKey, coreArray)
                    }
                }
            })

            put("opencl", buildJsonObject { put("enabled", false) })
            put("cuda", buildJsonObject { put("enabled", false) })

            put("pools", buildJsonArray {
                allPools.forEach { add(buildPoolJson(it)) }
            })
        }

        return prettyJson.encodeToString(root)
    }

    fun generateBenchmarkConfigJson(
        rxMode: String,
        threads: Int,
        cpuAffinityCsv: String,
        sizeArg: String? = null,
        algo: String = "rx/0"
    ): String {
        val coreIds = cpuAffinityCsv.split(',')
            .mapNotNull { it.trim().toIntOrNull() }
            .distinct()
            .sorted()
            .ifEmpty { if (threads > 0) (0 until threads).toList() else emptyList() }
        return generateBenchmarkConfigJson(rxMode, coreIds, sizeArg, algo)
    }

    fun generateBenchmarkConfigJson(
        rxMode: String,
        coreIds: List<Int>,
        sizeArg: String? = null,
        algo: String = "rx/0"
    ): String {
        val normalizedMode = if (rxMode.trim().equals(MemoryModeResolver.MODE_FAST, ignoreCase = true)) {
            MemoryModeResolver.MODE_FAST
        } else {
            MemoryModeResolver.MODE_LIGHT
        }
        val root = buildJsonObject {
            put("autosave", false)
            put("background", false)
            put("colors", true)
            put("title", false)
            put("watch", false)
            put("donate-level", 0)
            put("donate-over-proxy", 0)
            put("http", buildJsonObject {
                put("enabled", false)
                put("host", "127.0.0.1")
                put("port", 0)
                put("access-token", JsonNull)
                put("restricted", true)
            })
            put("randomx", buildJsonObject {
                put("init", -1)
                put("mode", normalizedMode)
                put("1gb-pages", false)
                put("rdmsr", false)
                put("wrmsr", false)
                put("numa", false)
            })
            put("cpu", buildJsonObject {
                put("enabled", true)
                put("huge-pages", true)
                put("huge-pages-jit", false)
                put("priority", JsonNull)
                put("yield", false)
                put("asm", true)
                if (coreIds.isNotEmpty()) {
                    val arr = JsonArray(coreIds.distinct().sorted().map { JsonPrimitive(it) })
                    put("rx", arr)
                    put("rx/wow", arr)
                }
            })
            put("opencl", buildJsonObject { put("enabled", false) })
            put("cuda", buildJsonObject { put("enabled", false) })
            if (!sizeArg.isNullOrBlank()) {
                put("benchmark", buildJsonObject {
                    put("size", sizeArg)
                    put("algo", algo)
                })
            } else {
                put("pools", buildJsonArray {})
            }
        }
        return prettyJson.encodeToString(root)
    }

    private fun buildPoolJson(pool: PoolConfig): JsonObject = buildJsonObject {
        put("algo", pool.algo)
        put("coin", pool.coin)
        put("url", pool.url.trim())
        put("user", pool.user.trim())
        put("pass", pool.pass.ifBlank { "x" })
        put("rig-id", pool.rigId)
        put("nicehash", pool.nicehash)
        put("keepalive", pool.keepalive)
        put("enabled", true)
        put("tls", pool.tls)
        put("tls-fingerprint", JsonNull)
        put("daemon", pool.daemon)
        put("socks5", JsonNull)
        put("self-select", JsonNull)
        put("submit-to-origin", false)
    }
}
