package io.xogin.xmrig.android.data.config

data class AnsiSpan(
    val text: String,
    val fgColorHex: Long? = null,
    val bold: Boolean = false
)

/**
 * Pure Kotlin parser for ANSI SGR escape sequences (`\u001B[...m`).
 * Emits standard 24-bit RGB hex values (0xRRGGBB) with full support for standard,
 * bright, 256-color (38;5;n), and 24-bit TrueColor (38;2;r;g;b) sequences.
 */
object AnsiLogParser {

    private val CSI_REGEX = Regex("""\u001B\[([0-9;]*)m""")

    private val STANDARD_COLORS = longArrayOf(
        0x000000L, // 30 black
        0xCD0000L, // 31 red
        0x00CD00L, // 32 green
        0xCDCD00L, // 33 yellow
        0x0000EEL, // 34 blue
        0xCD00CDL, // 35 magenta
        0x00CDCDL, // 36 cyan
        0xE5E5E5L  // 37 white
    )

    private val BRIGHT_COLORS = longArrayOf(
        0x7F7F7FL, // 90 bright black / gray
        0xFF0000L, // 91 bright red
        0x00FF00L, // 92 bright green
        0xFFFF00L, // 93 bright yellow
        0x5C5CFFL, // 94 bright blue
        0xFF00FFL, // 95 bright magenta
        0x00FFFFL, // 96 bright cyan
        0xFFFFFFL  // 97 bright white
    )

    fun parse(ansiLine: String): List<AnsiSpan> {
        if (ansiLine.isEmpty()) return emptyList()

        val result = mutableListOf<AnsiSpan>()
        var currentColor: Long? = null
        var currentBold = false
        var cursor = 0

        fun appendText(segment: String) {
            if (segment.isEmpty()) return
            val last = result.lastOrNull()
            if (last != null && last.fgColorHex == currentColor && last.bold == currentBold) {
                result[result.lastIndex] = last.copy(text = last.text + segment)
            } else {
                result.add(AnsiSpan(segment, currentColor, currentBold))
            }
        }

        for (match in CSI_REGEX.findAll(ansiLine)) {
            if (match.range.first > cursor) {
                appendText(ansiLine.substring(cursor, match.range.first))
            }

            val codesRaw = match.groupValues[1]
            val codes = if (codesRaw.isEmpty()) listOf(0) else codesRaw.split(';').mapNotNull { it.toIntOrNull() }
            var i = 0
            while (i < codes.size) {
                when (val code = codes[i]) {
                    0 -> {
                        currentColor = null
                        currentBold = false
                    }
                    1 -> currentBold = true
                    22 -> currentBold = false
                    in 30..37 -> currentColor = STANDARD_COLORS[code - 30]
                    39 -> currentColor = null
                    in 90..97 -> currentColor = BRIGHT_COLORS[code - 90]
                    38 -> {
                        if (i + 2 < codes.size && codes[i + 1] == 5) {
                            currentColor = xterm256ToRgb(codes[i + 2])
                            i += 2
                        } else if (i + 4 < codes.size && codes[i + 1] == 2) {
                            val r = codes[i + 2].coerceIn(0, 255).toLong()
                            val g = codes[i + 3].coerceIn(0, 255).toLong()
                            val b = codes[i + 4].coerceIn(0, 255).toLong()
                            currentColor = (r shl 16) or (g shl 8) or b
                            i += 4
                        }
                    }
                }
                i++
            }
            cursor = match.range.last + 1
        }

        if (cursor < ansiLine.length) {
            appendText(ansiLine.substring(cursor))
        }

        return result
    }

    fun stripAnsi(ansiLine: String): String = CSI_REGEX.replace(ansiLine, "")

    private fun xterm256ToRgb(idx: Int): Long {
        val n = idx.coerceIn(0, 255)
        return when {
            n < 8 -> STANDARD_COLORS[n]
            n < 16 -> BRIGHT_COLORS[n - 8]
            n < 232 -> {
                val c = n - 16
                val r = cubeComponent(c / 36)
                val g = cubeComponent((c / 6) % 6)
                val b = cubeComponent(c % 6)
                (r shl 16) or (g shl 8) or b
            }
            else -> {
                val gray = (8 + (n - 232) * 10).toLong()
                (gray shl 16) or (gray shl 8) or gray
            }
        }
    }

    private fun cubeComponent(v: Int): Long = if (v == 0) 0L else (55 + v * 40).toLong()
}
