package io.xogin.xmrig.android

import io.xogin.xmrig.android.data.config.AnsiLogParser
import io.xogin.xmrig.android.data.config.AnsiSpan
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AnsiLogParserTest {

    @Test
    fun plainText_producesSingleDefaultSpan() {
        val spans = AnsiLogParser.parse("plain log line")
        assertEquals(listOf(AnsiSpan("plain log line", null, false)), spans)
    }

    @Test
    fun boldAndColors_areParsedAndReset() {
        val line = "\u001B[1;32m* \u001B[0m\u001B[1;37mCPU \u001B[0mCortex-A720"
        val spans = AnsiLogParser.parse(line)

        assertEquals(3, spans.size)

        assertEquals("* ", spans[0].text)
        assertTrue(spans[0].bold)
        assertEquals(0x00CD00L, spans[0].fgColorHex)

        assertEquals("CPU ", spans[1].text)
        assertTrue(spans[1].bold)
        assertEquals(0xE5E5E5L, spans[1].fgColorHex)

        assertEquals("Cortex-A720", spans[2].text)
        assertFalse(spans[2].bold)
        assertNull(spans[2].fgColorHex)

        assertEquals("* CPU Cortex-A720", AnsiLogParser.stripAnsi(line))
    }

    @Test
    fun standardAndBrightPaletteCodes_mapToExpectedHex() {
        assertEquals(0xCD0000L, AnsiLogParser.parse("\u001B[31mR").single().fgColorHex)
        assertEquals(0x0000EEL, AnsiLogParser.parse("\u001B[34mB").single().fgColorHex)
        assertEquals(0xFF0000L, AnsiLogParser.parse("\u001B[91mR").single().fgColorHex)
        assertEquals(0xFFFFFFL, AnsiLogParser.parse("\u001B[97mW").single().fgColorHex)
        assertEquals(null, AnsiLogParser.parse("\u001B[31mR\u001B[39mD").last().fgColorHex)
    }

    @Test
    fun extended256AndTrueColorSequences_areParsed() {
        val c196 = AnsiLogParser.parse("\u001B[38;5;196mX").single()
        assertEquals("X", c196.text)
        assertEquals(0xFF0000L, c196.fgColorHex)

        val c232 = AnsiLogParser.parse("\u001B[38;5;232mG").single()
        assertEquals(0x080808L, c232.fgColorHex)

        val trueColor = AnsiLogParser.parse("\u001B[38;2;10;20;30mT").single()
        assertEquals(0x0A141EL, trueColor.fgColorHex)
    }

    @Test
    fun backgroundCodesAreIgnoredAndBoldCanBeTurnedOff() {
        val spans = AnsiLogParser.parse("\u001B[1m\u001B[44mA\u001B[22mB")
        assertEquals(2, spans.size)
        assertEquals("A", spans[0].text)
        assertTrue(spans[0].bold)
        assertNull(spans[0].fgColorHex)
        assertEquals("B", spans[1].text)
        assertFalse(spans[1].bold)
    }

    @Test
    fun adjacentSpansWithSameStyle_areMerged() {
        val spans = AnsiLogParser.parse("\u001B[32mAB\u001B[32mCD")
        assertEquals(1, spans.size)
        assertEquals("ABCD", spans[0].text)
        assertEquals(0x00CD00L, spans[0].fgColorHex)
    }

    @Test
    fun emptyAndAnsiOnlyLines_returnNoText() {
        assertTrue(AnsiLogParser.parse("").isEmpty())
        assertTrue(AnsiLogParser.parse("\u001B[0m\u001B[32m").isEmpty())
        assertEquals("", AnsiLogParser.stripAnsi("\u001B[1;33m"))
    }
}
