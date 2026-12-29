package io.xogin.xmrig.android

import io.xogin.xmrig.android.data.config.ConfigGenerator
import io.xogin.xmrig.android.data.model.CpuPreset
import io.xogin.xmrig.android.data.model.HttpApiSettings
import io.xogin.xmrig.android.data.model.MiningProfile
import io.xogin.xmrig.android.data.model.PoolConfig
import io.xogin.xmrig.android.data.model.RandomXMode
import io.xogin.xmrig.android.hardware.CpuTopologyDetector
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ConfigGeneratorTest {

    private val gib = 1024L * 1024L * 1024L
    private val json = Json { ignoreUnknownKeys = true }

    private fun bigLittleTopology() = CpuTopologyDetector.fromFrequencies(
        mapOf(
            0 to 1_800_000L,
            1 to 1_800_000L,
            2 to 1_800_000L,
            3 to 1_800_000L,
            4 to 2_800_000L,
            5 to 2_800_000L,
            6 to 2_800_000L,
            7 to 2_800_000L
        )
    )

    private fun baseProfile(
        randomXMode: RandomXMode = RandomXMode.AUTO,
        cpuPreset: CpuPreset = CpuPreset.BALANCED,
        customCoreIds: List<Int> = emptyList()
    ) = MiningProfile(
        name = "Test",
        primaryPool = PoolConfig(
            url = "pool.supportxmr.com:443",
            user = "44AFFq5kSiGBoZ4NMDwYtN18obc8AemS33DBLWs3H7otXft3XjrpDtQGv7SqSsaBYBb98uNbr2VBBEt7f2wfn3RVGQBEP3A",
            pass = "worker1",
            rigId = "phone",
            algo = "rx/0",
            coin = "XMR",
            tls = true,
            keepalive = true,
            nicehash = false,
            daemon = false
        ),
        failoverPools = listOf(
            PoolConfig(
                url = "pool.hashvault.pro:443",
                user = "44AFFq5k",
                tls = true
            )
        ),
        randomXMode = randomXMode,
        cpuPreset = cpuPreset,
        customCoreIds = customCoreIds
    )

    private fun generate(
        profile: MiningProfile = baseProfile(),
        httpApi: HttpApiSettings = HttpApiSettings(),
        totalRamBytes: Long = 8 * gib,
        availRamBytes: Long = 4 * gib
    ): String = ConfigGenerator.generateConfigJson(
        profile = profile,
        httpApi = httpApi,
        topology = bigLittleTopology(),
        totalRamBytes = totalRamBytes,
        availRamBytes = availRamBytes
    )

    @Test
    fun formMode_alwaysDisablesDonationsAndDangerousBackgroundFlags() {
        val root = json.parseToJsonElement(generate()).jsonObject
        assertEquals(0, root["donate-level"]!!.jsonPrimitive.int)
        assertEquals(0, root["donate-over-proxy"]!!.jsonPrimitive.int)
        assertFalse(root["autosave"]!!.jsonPrimitive.boolean)
        assertFalse(root["background"]!!.jsonPrimitive.boolean)
        assertFalse(root["title"]!!.jsonPrimitive.boolean)
        assertFalse(root["watch"]!!.jsonPrimitive.boolean)
        assertTrue(root["colors"]!!.jsonPrimitive.boolean)
    }

    @Test
    fun randomXMode_autoSelectsFastOrLightFromRamAndForcedOverridesApply() {
        val fastRoot = json.parseToJsonElement(
            generate(totalRamBytes = 8 * gib, availRamBytes = 4 * gib)
        ).jsonObject
        assertEquals(
            "fast",
            fastRoot["randomx"]!!.jsonObject["mode"]!!.jsonPrimitive.content
        )

        val lowTotalRoot = json.parseToJsonElement(
            generate(totalRamBytes = 4 * gib, availRamBytes = 3 * gib)
        ).jsonObject
        assertEquals(
            "light",
            lowTotalRoot["randomx"]!!.jsonObject["mode"]!!.jsonPrimitive.content
        )

        val lowAvailRoot = json.parseToJsonElement(
            generate(totalRamBytes = 8 * gib, availRamBytes = 2 * gib)
        ).jsonObject
        assertEquals(
            "light",
            lowAvailRoot["randomx"]!!.jsonObject["mode"]!!.jsonPrimitive.content
        )

        val forcedLight = json.parseToJsonElement(
            generate(
                profile = baseProfile(randomXMode = RandomXMode.LIGHT),
                totalRamBytes = 12 * gib,
                availRamBytes = 6 * gib
            )
        ).jsonObject
        assertEquals(
            "light",
            forcedLight["randomx"]!!.jsonObject["mode"]!!.jsonPrimitive.content
        )

        val forcedFast = json.parseToJsonElement(
            generate(
                profile = baseProfile(randomXMode = RandomXMode.FAST),
                totalRamBytes = 4 * gib,
                availRamBytes = 1 * gib
            )
        ).jsonObject
        assertEquals(
            "fast",
            forcedFast["randomx"]!!.jsonObject["mode"]!!.jsonPrimitive.content
        )
    }

    @Test
    fun cpuAffinityArrays_matchSelectedCoreIdsForEverySupportedAlgorithm() {
        val root = json.parseToJsonElement(generate()).jsonObject
        val cpu = root["cpu"]!!.jsonObject
        assertTrue(cpu["enabled"]!!.jsonPrimitive.boolean)
        assertTrue(cpu["huge-pages"]!!.jsonPrimitive.boolean)
        assertFalse(cpu["huge-pages-jit"]!!.jsonPrimitive.boolean)
        assertTrue(cpu["yield"]!!.jsonPrimitive.boolean)
        assertTrue(cpu["priority"] is kotlinx.serialization.json.JsonNull)
        assertEquals(100, cpu["max-threads-hint"]!!.jsonPrimitive.int)

        val algorithms = listOf(
            "rx", "rx/wow", "cn", "cn/0", "cn-lite", "cn-heavy",
            "cn-pico", "argon2", "ghostrider"
        )
        for (algo in algorithms) {
            val ids = cpu[algo]!!.jsonArray.map { it.jsonPrimitive.int }
            assertEquals("affinity for $algo", listOf(4, 5, 6, 7), ids)
        }

        val ecoRoot = json.parseToJsonElement(
            generate(profile = baseProfile(cpuPreset = CpuPreset.ECO))
        ).jsonObject
        assertEquals(
            listOf(0, 1, 2, 3),
            ecoRoot["cpu"]!!.jsonObject["rx"]!!.jsonArray.map { it.jsonPrimitive.int }
        )

        val customRoot = json.parseToJsonElement(
            generate(
                profile = baseProfile(
                    cpuPreset = CpuPreset.CUSTOM,
                    customCoreIds = listOf(7, 2, 99, 2)
                )
            )
        ).jsonObject
        assertEquals(
            listOf(2, 7),
            customRoot["cpu"]!!.jsonObject["cn"]!!.jsonArray.map { it.jsonPrimitive.int }
        )
    }

    @Test
    fun httpApiAndPools_reflectConfiguredSettings() {
        val httpApi = HttpApiSettings(
            enabled = true,
            host = "0.0.0.0",
            port = 8081,
            accessToken = "secret-token",
            restricted = false
        )
        val root = json.parseToJsonElement(generate(httpApi = httpApi)).jsonObject
        val http = root["http"]!!.jsonObject
        assertTrue(http["enabled"]!!.jsonPrimitive.boolean)
        assertEquals("0.0.0.0", http["host"]!!.jsonPrimitive.content)
        assertEquals(8081, http["port"]!!.jsonPrimitive.int)
        assertEquals("secret-token", http["access-token"]!!.jsonPrimitive.content)
        assertFalse(http["restricted"]!!.jsonPrimitive.boolean)

        val pools = root["pools"]!!.jsonArray
        assertEquals(2, pools.size)
        val primary = pools[0].jsonObject
        assertEquals("pool.supportxmr.com:443", primary["url"]!!.jsonPrimitive.content)
        assertEquals("worker1", primary["pass"]!!.jsonPrimitive.content)
        assertEquals("phone", primary["rig-id"]!!.jsonPrimitive.content)
        assertEquals("rx/0", primary["algo"]!!.jsonPrimitive.content)
        assertEquals("XMR", primary["coin"]!!.jsonPrimitive.content)
        assertTrue(primary["tls"]!!.jsonPrimitive.boolean)
        assertTrue(primary["keepalive"]!!.jsonPrimitive.boolean)
        assertFalse(primary["nicehash"]!!.jsonPrimitive.boolean)
        assertFalse(primary["daemon"]!!.jsonPrimitive.boolean)
        assertTrue(primary["enabled"]!!.jsonPrimitive.boolean)

        val failover = pools[1].jsonObject
        assertEquals("pool.hashvault.pro:443", failover["url"]!!.jsonPrimitive.content)
        assertTrue(failover["enabled"]!!.jsonPrimitive.boolean)

        val opencl = root["opencl"]!!.jsonObject
        val cuda = root["cuda"]!!.jsonObject
        assertFalse(opencl["enabled"]!!.jsonPrimitive.boolean)
        assertFalse(cuda["enabled"]!!.jsonPrimitive.boolean)
    }

    @Test
    fun formMode_failoverWithBlankUrlIsOmitted() {
        val profile = baseProfile().copy(
            failoverPools = listOf(
                PoolConfig(url = " ", user = "wallet"),
                PoolConfig(url = "pool.hashvault.pro:443", user = "wallet")
            )
        )
        val root = json.parseToJsonElement(generate(profile = profile)).jsonObject
        assertEquals(2, root["pools"]!!.jsonArray.size)
    }

    @Test
    fun rawMode_enforcesSafetyOverridesAndPreservesCustomFields() {
        val raw = """
            {
              "donate-level": 5,
              "donate-over-proxy": 2,
              "background": true,
              "autosave": true,
              "watch": true,
              "custom-field": "keep-me",
              "pools": [{"url": "127.0.0.1:3333", "user": "wallet"}]
            }
        """.trimIndent()
        val profile = MiningProfile(
            name = "Raw",
            isRawMode = true,
            rawConfigJson = raw,
            primaryPool = PoolConfig(url = "", user = "")
        )
        val output = generate(profile = profile)
        assertTrue(output.contains("\n"))
        val root = json.parseToJsonElement(output).jsonObject

        assertEquals(0, root["donate-level"]!!.jsonPrimitive.int)
        assertEquals(0, root["donate-over-proxy"]!!.jsonPrimitive.int)
        assertFalse(root["background"]!!.jsonPrimitive.boolean)
        assertFalse(root["autosave"]!!.jsonPrimitive.boolean)
        assertFalse(root["watch"]!!.jsonPrimitive.boolean)
        assertEquals("keep-me", root["custom-field"]!!.jsonPrimitive.content)
        assertEquals(1, root["pools"]!!.jsonArray.size)
    }

    @Test
    fun validateRawJson_acceptsOnlyJsonObjects() {
        assertTrue(ConfigGenerator.validateRawJson("""{"pools": []}""").isSuccess)
        assertTrue(ConfigGenerator.validateRawJson("{}").isSuccess)
        assertTrue(ConfigGenerator.validateRawJson("").isFailure)
        assertTrue(ConfigGenerator.validateRawJson("not json").isFailure)
        assertTrue(ConfigGenerator.validateRawJson("[1, 2, 3]").isFailure)
        assertTrue(ConfigGenerator.validateRawJson("null").isFailure)
    }

    @Test
    fun benchmarkConfig_containsZeroDonateAndSelectedAffinity() {
        val output = ConfigGenerator.generateBenchmarkConfigJson(
            rxMode = "light",
            coreIds = listOf(4, 5, 6, 7)
        )
        val root = json.parseToJsonElement(output).jsonObject
        assertEquals(0, root["donate-level"]!!.jsonPrimitive.int)
        assertEquals(0, root["donate-over-proxy"]!!.jsonPrimitive.int)
        assertEquals("light", root["randomx"]!!.jsonObject["mode"]!!.jsonPrimitive.content)
        val rx = root["cpu"]!!.jsonObject["rx"]!!.jsonArray.map { it.jsonPrimitive.int }
        assertEquals(listOf(4, 5, 6, 7), rx)
    }
}
