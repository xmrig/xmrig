package io.xogin.xmrig.android.data.model

import kotlinx.serialization.Serializable

@Serializable
enum class EngineState(val code: Int) {
    IDLE(0),
    STARTING(1),
    RUNNING(2),
    PAUSED(3),
    STOPPING(4),
    ERROR(5);

    companion object {
        fun fromCode(code: Int): EngineState = entries.firstOrNull { it.code == code } ?: IDLE
    }
}

@Serializable
enum class PauseReason(val code: Int) {
    NONE(0),
    USER(1),
    THERMAL(2),
    BATTERY_LOW(3),
    NOT_CHARGING(4),
    NO_WIFI(5);

    companion object {
        fun fromCode(code: Int): PauseReason = entries.firstOrNull { it.code == code } ?: NONE
    }
}

@Serializable
enum class RandomXMode {
    AUTO,
    FAST,
    LIGHT
}

@Serializable
enum class CpuPreset {
    ECO,
    BALANCED,
    MAX,
    CUSTOM
}

@Serializable
enum class ThemePreference {
    SYSTEM,
    DARK,
    LIGHT
}

@Serializable
enum class LanguagePreference {
    SYSTEM,
    EN,
    ZH
}

@Serializable
data class PoolConfig(
    val url: String,
    val user: String,
    val pass: String = "x",
    val rigId: String = "",
    val algo: String = "rx/0",
    val coin: String = "",
    val tls: Boolean = true,
    val keepalive: Boolean = true,
    val nicehash: Boolean = false,
    val daemon: Boolean = false
)

@Serializable
data class PoolTemplate(
    val id: String,
    val displayName: String,
    val url: String,
    val algo: String,
    val coin: String,
    val tls: Boolean,
    val notes: String
)

val BuiltInPoolTemplates: List<PoolTemplate> = listOf(
    PoolTemplate(
        id = "moneroocean",
        displayName = "MoneroOcean",
        url = "gulf.moneroocean.stream:10128",
        algo = "rx/0",
        coin = "XMR",
        tls = true,
        notes = "Multi-algorithm pool with automatic profit switching"
    ),
    PoolTemplate(
        id = "supportxmr",
        displayName = "SupportXMR",
        url = "pool.supportxmr.com:443",
        algo = "rx/0",
        coin = "XMR",
        tls = true,
        notes = "Community Monero pool with global TLS endpoint"
    ),
    PoolTemplate(
        id = "hashvault",
        displayName = "HashVault",
        url = "pool.hashvault.pro:443",
        algo = "rx/0",
        coin = "XMR",
        tls = true,
        notes = "Stable Monero pool with low-latency TLS endpoint"
    ),
    PoolTemplate(
        id = "p2pool_local",
        displayName = "P2Pool Local",
        url = "127.0.0.1:3333",
        algo = "rx/0",
        coin = "XMR",
        tls = false,
        notes = "Local P2Pool node stratum endpoint (full side-chain)"
    ),
    PoolTemplate(
        id = "p2pool_mini",
        displayName = "P2Pool Mini",
        url = "127.0.0.1:37889",
        algo = "rx/0",
        coin = "XMR",
        tls = false,
        notes = "Local P2Pool mini side-chain stratum endpoint"
    ),
    PoolTemplate(
        id = "herominers_zephyr",
        displayName = "HeroMiners Zephyr",
        url = "zephyr.herominers.com:1123",
        algo = "rx/0",
        coin = "ZEPH",
        tls = true,
        notes = "HeroMiners pool for Zephyr (RandomX)"
    ),
    PoolTemplate(
        id = "flockpool_ghostrider",
        displayName = "Flockpool GhostRider/RTM",
        url = "rtm.flockpool.com:5555",
        algo = "gr",
        coin = "RTM",
        tls = false,
        notes = "Flockpool Raptoreum GhostRider endpoint"
    ),
    PoolTemplate(
        id = "nanopool_xmr",
        displayName = "Nanopool XMR",
        url = "xmr-eu1.nanopool.org:14433",
        algo = "rx/0",
        coin = "XMR",
        tls = true,
        notes = "Nanopool European Monero TLS endpoint"
    )
)

@Serializable
data class MiningProfile(
    val id: Long = 0,
    val name: String,
    val isRawMode: Boolean = false,
    val rawConfigJson: String = "",
    val primaryPool: PoolConfig,
    val failoverPools: List<PoolConfig> = emptyList(),
    val randomXMode: RandomXMode = RandomXMode.AUTO,
    val cpuPreset: CpuPreset = CpuPreset.BALANCED,
    val customCoreIds: List<Int> = emptyList(),
    val cpuPriority: Int = -1,
    val cpuYield: Boolean = true,
    val maxThreadsHint: Int = 100,
    val updatedAtMs: Long = System.currentTimeMillis()
)

@Serializable
data class GuardrailSettings(
    val thermalEnabled: Boolean = true,
    val thermalPauseTempC: Int = 42,
    val thermalResumeTempC: Int = 37,
    val chargeOnly: Boolean = false,
    val lowBatteryPauseEnabled: Boolean = true,
    val lowBatteryPercent: Int = 20,
    val wifiOnly: Boolean = false,
    val acquireWakeLock: Boolean = true,
    val bootAutoStart: Boolean = false
)

@Serializable
data class HttpApiSettings(
    val enabled: Boolean = false,
    val host: String = "127.0.0.1",
    val port: Int = 8080,
    val accessToken: String = "",
    val restricted: Boolean = true
)

@Serializable
data class AppSettings(
    val activeProfileId: Long? = null,
    val guardrails: GuardrailSettings = GuardrailSettings(),
    val httpApi: HttpApiSettings = HttpApiSettings(),
    val theme: ThemePreference = ThemePreference.DARK,
    val language: LanguagePreference = LanguagePreference.SYSTEM
)

@Serializable
data class MinerStats(
    val version: String = "",
    val algo: String = "",
    val workerId: String = "",
    val uptimeSec: Long = 0L,
    val paused: Boolean = false,
    val hashrate10s: Double = 0.0,
    val hashrate60s: Double = 0.0,
    val hashrate15m: Double = 0.0,
    val hashrateHighest: Double = 0.0,
    val threadHashrates: List<Double> = emptyList(),
    val sharesAccepted: Long = 0L,
    val sharesTotal: Long = 0L,
    val sharesRejected: Long = 0L,
    val difficulty: Double = 0.0,
    val pool: String = "",
    val pingMs: Int = 0,
    val tls: Boolean = false,
    val cpuBrand: String = "",
    val cpuAes: Boolean = false,
    val cpuCores: Int = 0,
    val cpuThreads: Int = 0,
    val hugePagesAllocated: Int = 0,
    val hugePagesTotal: Int = 0,
    val rssBytes: Long = 0L,
    val donateLevel: Int = 0,
    val timestampMs: Long = System.currentTimeMillis()
)

@Serializable
data class LogEntry(
    val id: Long,
    val timestampMs: Long,
    val level: Int,
    val ansiLine: String,
    val plainLine: String
)

@Serializable
data class BenchmarkRecord(
    val id: Long = 0,
    val timestampMs: Long,
    val sizeLabel: String,
    val algo: String,
    val rxMode: String,
    val threads: Int,
    val hashrateHps: Double,
    val durationSec: Double,
    val hashSum: String,
    val cpuBrand: String,
    val verified: Boolean
)

@Serializable
data class DeviceTelemetry(
    val batteryTempC: Float,
    val batteryPercent: Int,
    val isCharging: Boolean,
    val isWifiConnected: Boolean,
    val thermalStatus: Int,
    val totalRamBytes: Long,
    val availRamBytes: Long
)
