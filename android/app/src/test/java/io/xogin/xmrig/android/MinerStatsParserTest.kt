package io.xogin.xmrig.android

import io.xogin.xmrig.android.data.config.MinerStatsParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MinerStatsParserTest {

    @Test
    fun parseSummary_handlesFullXmrigPayloadWithNullsSafely() {
        val summaryJson = """
            {
              "id": "abc",
              "worker_id": "android-phone",
              "uptime": 321,
              "version": "6.27.0",
              "algo": "rx/0",
              "paused": false,
              "donate_level": 0,
              "hashrate": {
                "total": [1450.5, 1420.2, null],
                "highest": 1510.25,
                "threads": [[360.0, 350.0, 340.0], [null, null, null], [362.5]]
              },
              "results": {
                "diff_current": 50000,
                "shares_good": 12,
                "shares_total": 15
              },
              "connection": {
                "pool": "pool.supportxmr.com:443",
                "ping": 38,
                "tls": "TLSv1.3",
                "accepted": 12,
                "rejected": 3
              },
              "cpu": {
                "brand": "ARM Cortex-A720",
                "aes": true,
                "cores": 8,
                "threads": 4
              },
              "hugepages": [0, 4],
              "resources": {
                "memory": {
                  "free": 1024,
                  "total": 8192,
                  "resident_set_memory": 268435456
                }
              }
            }
        """.trimIndent()

        val stats = MinerStatsParser.parseSummary(summaryJson, timestampMs = 999L)

        assertEquals("6.27.0", stats.version)
        assertEquals("rx/0", stats.algo)
        assertEquals("android-phone", stats.workerId)
        assertEquals(321L, stats.uptimeSec)
        assertFalse(stats.paused)
        assertEquals(1450.5, stats.hashrate10s, 0.001)
        assertEquals(1420.2, stats.hashrate60s, 0.001)
        assertEquals(0.0, stats.hashrate15m, 0.001)
        assertEquals(1510.25, stats.hashrateHighest, 0.001)
        assertEquals(listOf(360.0, 0.0, 362.5), stats.threadHashrates)
        assertEquals(12L, stats.sharesAccepted)
        assertEquals(15L, stats.sharesTotal)
        assertEquals(3L, stats.sharesRejected)
        assertEquals(50000.0, stats.difficulty, 0.001)
        assertEquals("pool.supportxmr.com:443", stats.pool)
        assertEquals(38, stats.pingMs)
        assertTrue(stats.tls)
        assertEquals("ARM Cortex-A720", stats.cpuBrand)
        assertTrue(stats.cpuAes)
        assertEquals(8, stats.cpuCores)
        assertEquals(4, stats.cpuThreads)
        assertEquals(0, stats.hugePagesAllocated)
        assertEquals(4, stats.hugePagesTotal)
        assertEquals(268435456L, stats.rssBytes)
        assertEquals(0, stats.donateLevel)
        assertEquals(999L, stats.timestampMs)
    }

    @Test
    fun parseSummary_computesRejectedSharesWhenOnlyTotalsPresent() {
        val stats = MinerStatsParser.parseSummary(
            """{"results":{"shares_good":7,"shares_total":10},"connection":{"algo":"rx/wow","tls":true,"ping":12}}"""
        )
        assertEquals(7L, stats.sharesAccepted)
        assertEquals(10L, stats.sharesTotal)
        assertEquals(3L, stats.sharesRejected)
        assertEquals("rx/wow", stats.algo)
        assertTrue(stats.tls)
        assertEquals(12, stats.pingMs)
    }

    @Test
    fun parseSummary_readsThreadHashratesFromBackendsArrayAndNullHighest() {
        val json = """
            {
              "version": "6.27.0",
              "algorithms": ["rx/0"],
              "hashrate": {"total": [null, null, null], "highest": null},
              "backends": [
                {
                  "algo": "rx/0",
                  "hugepages": [2, 4],
                  "threads": [
                    {"affinity": 4, "hashrate": [100.5, 99.0, 98.0]},
                    {"affinity": 5, "hashrate": [null, null, null]}
                  ]
                }
              ],
              "cpu": {"brand": "Test CPU", "aes": false, "cores": 4, "threads": 2}
            }
        """.trimIndent()
        val stats = MinerStatsParser.parseSummary(json)
        assertEquals("rx/0", stats.algo)
        assertEquals(0.0, stats.hashrate10s, 0.001)
        assertEquals(0.0, stats.hashrateHighest, 0.001)
        assertEquals(listOf(100.5, 0.0), stats.threadHashrates)
        assertEquals(2, stats.hugePagesAllocated)
        assertEquals(4, stats.hugePagesTotal)
        assertEquals("Test CPU", stats.cpuBrand)
        assertFalse(stats.cpuAes)
    }

    @Test
    fun parseSummary_malformedOrBlankInputReturnsLenientDefaults() {
        val blank = MinerStatsParser.parseSummary("", timestampMs = 1234L)
        assertEquals(0.0, blank.hashrate10s, 0.0)
        assertEquals(1234L, blank.timestampMs)

        val malformed = MinerStatsParser.parseSummary("{not valid json", timestampMs = 5678L)
        assertEquals("", malformed.version)
        assertEquals(0L, malformed.sharesTotal)
        assertEquals(5678L, malformed.timestampMs)

        val wrongShape = MinerStatsParser.parseSummary("[1,2,3]", timestampMs = 42L)
        assertEquals(42L, wrongShape.timestampMs)
    }

    @Test
    fun parseBenchmarkResult_parsesPrefixedXmrigLogLine() {
        val line = "[2026-12-29 22:00:00.123]  bench    benchmark finished in 12.345 seconds (8100.5 h/s) hash sum = 0123456789abcdef"
        val result = MinerStatsParser.parseBenchmarkResult(line)
        assertNotNull(result)
        assertEquals(12.345, result!!.durationSec, 0.0001)
        assertEquals(8100.5, result.hashrateHps, 0.01)
        assertEquals("0123456789ABCDEF", result.hashSum)
    }

    @Test
    fun parseBenchmarkResult_returnsNullForOrdinaryLogLines() {
        assertNull(MinerStatsParser.parseBenchmarkResult("miner speed 10s/60s/15m 1450.5 1420.2 n/a H/s"))
        assertNull(MinerStatsParser.parseBenchmarkResult(""))
        assertNull(MinerStatsParser.parseBenchmarkResult("benchmark finished in abc seconds"))
    }
}
