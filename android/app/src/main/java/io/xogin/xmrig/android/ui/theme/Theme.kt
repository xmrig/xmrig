package io.xogin.xmrig.android.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import io.xogin.xmrig.android.data.model.ThemePreference

object XmrigPalette {
    val AmberPrimary = Color(0xFFFF7A1A)
    val AmberLight = Color(0xFFFFA04D)
    val CyanAccent = Color(0xFF22D3EE)
    val EmeraldActive = Color(0xFF10B981)
    val CrimsonAlert = Color(0xFFEF4444)
    val GoldPaused = Color(0xFFF59E0B)

    val DarkBackground = Color(0xFF0F1419)
    val DarkSurface = Color(0xFF161E26)
    val DarkSurfaceElevated = Color(0xFF1E2934)
    val DarkOutline = Color(0xFF2B3948)
    val DarkTextPrimary = Color(0xFFF1F5F9)
    val DarkTextSecondary = Color(0xFF94A3B8)

    val TerminalBg = Color(0xFF0A0E13)

    val LightBackground = Color(0xFFF4F6F9)
    val LightSurface = Color(0xFFFFFFFF)
    val LightSurfaceElevated = Color(0xFFE9EEF4)
    val LightOutline = Color(0xFFCBD5E1)
    val LightTextPrimary = Color(0xFF0F172A)
    val LightTextSecondary = Color(0xFF475569)
}

private val XmrigDarkColorScheme = darkColorScheme(
    primary = XmrigPalette.AmberPrimary,
    onPrimary = Color(0xFF1C0E00),
    primaryContainer = Color(0xFF4A2100),
    onPrimaryContainer = Color(0xFFFFDCC2),
    secondary = XmrigPalette.CyanAccent,
    onSecondary = Color(0xFF00242A),
    secondaryContainer = Color(0xFF0B3A45),
    onSecondaryContainer = Color(0xFFCFFAFE),
    tertiary = XmrigPalette.EmeraldActive,
    onTertiary = Color(0xFF002116),
    background = XmrigPalette.DarkBackground,
    onBackground = XmrigPalette.DarkTextPrimary,
    surface = XmrigPalette.DarkSurface,
    onSurface = XmrigPalette.DarkTextPrimary,
    surfaceVariant = XmrigPalette.DarkSurfaceElevated,
    onSurfaceVariant = XmrigPalette.DarkTextSecondary,
    outline = XmrigPalette.DarkOutline,
    error = XmrigPalette.CrimsonAlert,
    onError = Color.White
)

private val XmrigLightColorScheme = lightColorScheme(
    primary = Color(0xFFD95B00),
    onPrimary = Color.White,
    primaryContainer = Color(0xFFFFE5D0),
    onPrimaryContainer = Color(0xFF3E1700),
    secondary = Color(0xFF0284C7),
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFE0F2FE),
    onSecondaryContainer = Color(0xFF082F49),
    tertiary = Color(0xFF059669),
    onTertiary = Color.White,
    background = XmrigPalette.LightBackground,
    onBackground = XmrigPalette.LightTextPrimary,
    surface = XmrigPalette.LightSurface,
    onSurface = XmrigPalette.LightTextPrimary,
    surfaceVariant = XmrigPalette.LightSurfaceElevated,
    onSurfaceVariant = XmrigPalette.LightTextSecondary,
    outline = XmrigPalette.LightOutline,
    error = Color(0xFFDC2626),
    onError = Color.White
)

val MonoNumberStyle = TextStyle(
    fontFamily = FontFamily.Monospace,
    fontFeatureSettings = "tnum"
)

private val XmrigTypography = Typography(
    displaySmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Bold,
        fontSize = 34.sp,
        lineHeight = 40.sp,
        fontFeatureSettings = "tnum"
    ),
    titleLarge = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 26.sp
    ),
    titleMedium = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp
    ),
    bodyMedium = TextStyle(
        fontSize = 14.sp,
        lineHeight = 20.sp
    ),
    labelMedium = TextStyle(
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp
    )
)

@Composable
fun XmrigAndroidTheme(
    themePreference: ThemePreference,
    content: @Composable () -> Unit
) {
    val useDark = when (themePreference) {
        ThemePreference.DARK -> true
        ThemePreference.LIGHT -> false
        ThemePreference.SYSTEM -> isSystemInDarkTheme()
    }
    MaterialTheme(
        colorScheme = if (useDark) XmrigDarkColorScheme else XmrigLightColorScheme,
        typography = XmrigTypography,
        content = content
    )
}
