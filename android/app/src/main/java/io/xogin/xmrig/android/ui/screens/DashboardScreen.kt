package io.xogin.xmrig.android.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Bolt
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.Thermostat
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.xogin.xmrig.android.R
import io.xogin.xmrig.android.data.model.EngineState
import io.xogin.xmrig.android.data.model.PauseReason
import io.xogin.xmrig.android.ui.MainUiState
import io.xogin.xmrig.android.ui.theme.MonoNumberStyle
import io.xogin.xmrig.android.ui.theme.XmrigPalette
import java.util.Locale

@Composable
fun DashboardScreen(
    state: MainUiState,
    onStartMining: () -> Unit,
    onPauseMining: () -> Unit,
    onResumeMining: () -> Unit,
    onStopMining: () -> Unit,
    onOpenProfiles: () -> Unit,
    modifier: Modifier = Modifier
) {
    val isActive = state.engineState == EngineState.RUNNING ||
        state.engineState == EngineState.STARTING ||
        state.engineState == EngineState.PAUSED
    val isPaused = state.engineState == EngineState.PAUSED
    val walletMissing = state.activeProfile?.let { !it.isRawMode && it.primaryPool.user.isBlank() } ?: true

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Header row: App title + status pill
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column {
                Text(
                    text = stringResource(R.string.app_name),
                    style = MaterialTheme.typography.titleLarge
                )
                Text(
                    text = "XMRig v${state.xmrigVersion} • ${state.cpuBrand}",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            EngineStatusBadge(state.engineState)
        }

        // Wallet missing warning banner
        if (walletMissing) {
            Surface(
                color = XmrigPalette.GoldPaused.copy(alpha = 0.14f),
                shape = RoundedCornerShape(12.dp),
                border = BorderStroke(1.dp, XmrigPalette.GoldPaused.copy(alpha = 0.4f)),
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(onClick = onOpenProfiles)
            ) {
                Row(
                    modifier = Modifier.padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Warning,
                        contentDescription = null,
                        tint = XmrigPalette.GoldPaused,
                        modifier = Modifier.size(20.dp)
                    )
                    Text(
                        text = stringResource(R.string.dash_configure_wallet_hint),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurface
                    )
                }
            }
        }

        // Pause reason banner when paused by guardrail or user
        if (isPaused && state.pauseReason != PauseReason.NONE) {
            Surface(
                color = XmrigPalette.CrimsonAlert.copy(alpha = 0.14f),
                shape = RoundedCornerShape(12.dp),
                border = BorderStroke(1.dp, XmrigPalette.CrimsonAlert.copy(alpha = 0.4f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Thermostat,
                        contentDescription = null,
                        tint = XmrigPalette.CrimsonAlert,
                        modifier = Modifier.size(20.dp)
                    )
                    Text(
                        text = pauseReasonText(state.pauseReason),
                        style = MaterialTheme.typography.bodyMedium,
                        fontWeight = FontWeight.Medium
                    )
                }
            }
        }

        // Hero Hashrate Card + Sparkline Chart
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.6f))
        ) {
            Column(
                modifier = Modifier.padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.Top
                ) {
                    Column {
                        Text(
                            text = stringResource(R.string.dash_hashrate_current),
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Spacer(Modifier.height(4.dp))
                        Text(
                            text = formatHashrate(state.stats.hashrate10s),
                            style = MaterialTheme.typography.displaySmall,
                            color = if (state.engineState == EngineState.RUNNING) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.onSurface
                            }
                        )
                    }
                    Surface(
                        color = MaterialTheme.colorScheme.surfaceVariant,
                        shape = RoundedCornerShape(10.dp),
                        modifier = Modifier.clickable(onClick = onOpenProfiles)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Tune,
                                contentDescription = null,
                                modifier = Modifier.size(16.dp),
                                tint = MaterialTheme.colorScheme.secondary
                            )
                            Text(
                                text = state.activeProfile?.name ?: stringResource(R.string.dash_no_profile),
                                style = MaterialTheme.typography.labelMedium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }

                // 60s / 15m / Peak row
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    MiniStat(stringResource(R.string.dash_hashrate_60s), formatHashrate(state.stats.hashrate60s))
                    MiniStat(stringResource(R.string.dash_hashrate_15m), formatHashrate(state.stats.hashrate15m))
                    MiniStat(stringResource(R.string.dash_hashrate_peak), formatHashrate(state.stats.hashrateHighest))
                }

                // Live Hashrate Canvas Sparkline
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        text = stringResource(R.string.dash_hashrate_chart),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    HashrateSparklineChart(
                        points = state.hashrateHistory,
                        lineColor = MaterialTheme.colorScheme.secondary,
                        gridColor = MaterialTheme.colorScheme.outline.copy(alpha = 0.4f),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(92.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f))
                            .padding(8.dp)
                    )
                }

                // Controls Row
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    if (!isActive) {
                        Button(
                            onClick = onStartMining,
                            modifier = Modifier
                                .weight(1f)
                                .height(48.dp),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Icon(Icons.Rounded.PlayArrow, contentDescription = null)
                            Spacer(Modifier.width(6.dp))
                            Text(stringResource(R.string.action_start), fontWeight = FontWeight.SemiBold)
                        }
                    } else {
                        FilledTonalButton(
                            onClick = if (isPaused) onResumeMining else onPauseMining,
                            modifier = Modifier
                                .weight(1f)
                                .height(48.dp),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Icon(
                                imageVector = if (isPaused) Icons.Rounded.PlayArrow else Icons.Rounded.Pause,
                                contentDescription = null
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = stringResource(if (isPaused) R.string.action_resume else R.string.action_pause),
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                        Button(
                            onClick = onStopMining,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = XmrigPalette.CrimsonAlert,
                                contentColor = Color.White
                            ),
                            modifier = Modifier
                                .weight(1f)
                                .height(48.dp),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Icon(Icons.Rounded.Stop, contentDescription = null)
                            Spacer(Modifier.width(6.dp))
                            Text(stringResource(R.string.action_stop), fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            }
        }

        // Telemetry & Mining Metrics Grid (2 columns)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            MetricTile(
                title = stringResource(R.string.dash_shares),
                value = "${state.stats.sharesAccepted} / ${state.stats.sharesTotal}",
                subtitle = if (state.stats.sharesRejected > 0) "Rej: ${state.stats.sharesRejected}" else "Donate: 0%",
                modifier = Modifier.weight(1f)
            )
            MetricTile(
                title = stringResource(R.string.dash_difficulty),
                value = formatCompactNumber(state.stats.difficulty),
                subtitle = "${stringResource(R.string.dash_uptime)}: ${formatUptime(state.stats.uptimeSec)}",
                modifier = Modifier.weight(1f)
            )
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            MetricTile(
                title = stringResource(R.string.dash_thermal_battery),
                value = String.format(Locale.US, "%.1f°C • %d%%", state.telemetry.batteryTempC, state.telemetry.batteryPercent),
                subtitle = buildString {
                    append(if (state.telemetry.isCharging) "Charging" else "Battery")
                    append(" • ")
                    append(if (state.telemetry.isWifiConnected) "Wi-Fi" else "Cellular/Off")
                },
                icon = Icons.Rounded.Bolt,
                modifier = Modifier.weight(1f)
            )
            MetricTile(
                title = stringResource(R.string.dash_memory_mode),
                value = if (state.resolvedMemoryMode.isFullMode) "FAST (2.1 GB)" else "LIGHT (256 MB)",
                subtitle = "${formatGb(state.telemetry.availRamBytes)} / ${formatGb(state.telemetry.totalRamBytes)} free",
                icon = Icons.Rounded.Memory,
                modifier = Modifier.weight(1f)
            )
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            MetricTile(
                title = stringResource(R.string.dash_pool),
                value = state.stats.pool.ifBlank { state.activeProfile?.primaryPool?.url.orEmpty().ifBlank { "—" } },
                subtitle = buildString {
                    append(if (state.stats.tls || state.activeProfile?.primaryPool?.tls == true) "TLS" else "Plain")
                    if (state.stats.pingMs > 0) append(" • ${state.stats.pingMs} ms")
                },
                modifier = Modifier.weight(1f)
            )
            MetricTile(
                title = stringResource(R.string.dash_algorithm),
                value = state.stats.algo.ifBlank { state.activeProfile?.primaryPool?.algo.orEmpty().ifBlank { "rx/0" } },
                subtitle = buildString {
                    val threads = state.stats.threadHashrates.size.takeIf { it > 0 } ?: state.stats.cpuThreads
                    append("${stringResource(R.string.dash_threads)}: $threads")
                    if (state.stats.rssBytes > 0) {
                        append(" • ${formatMb(state.stats.rssBytes)}")
                    }
                },
                modifier = Modifier.weight(1f)
            )
        }
    }
}

@Composable
private fun EngineStatusBadge(state: EngineState) {
    val (bg, fg, labelRes) = when (state) {
        EngineState.RUNNING -> Triple(XmrigPalette.EmeraldActive.copy(alpha = 0.16f), XmrigPalette.EmeraldActive, R.string.state_running)
        EngineState.STARTING -> Triple(XmrigPalette.CyanAccent.copy(alpha = 0.16f), XmrigPalette.CyanAccent, R.string.state_starting)
        EngineState.PAUSED -> Triple(XmrigPalette.GoldPaused.copy(alpha = 0.16f), XmrigPalette.GoldPaused, R.string.state_paused)
        EngineState.STOPPING -> Triple(XmrigPalette.GoldPaused.copy(alpha = 0.16f), XmrigPalette.GoldPaused, R.string.state_stopping)
        EngineState.ERROR -> Triple(XmrigPalette.CrimsonAlert.copy(alpha = 0.16f), XmrigPalette.CrimsonAlert, R.string.state_error)
        EngineState.IDLE -> Triple(MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant, R.string.state_idle)
    }

    Surface(
        color = bg,
        shape = RoundedCornerShape(999.dp),
        border = BorderStroke(1.dp, fg.copy(alpha = 0.35f))
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .clip(CircleShape)
                    .background(fg)
            )
            Text(
                text = stringResource(labelRes),
                style = MaterialTheme.typography.labelMedium,
                color = fg,
                fontWeight = FontWeight.SemiBold
            )
        }
    }
}

@Composable
private fun MiniStat(label: String, value: String) {
    Column {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
        Text(
            text = value,
            style = MonoNumberStyle.copy(fontSize = 14.sp, fontWeight = FontWeight.SemiBold),
            color = MaterialTheme.colorScheme.onSurface
        )
    }
}

@Composable
private fun MetricTile(
    title: String,
    value: String,
    subtitle: String,
    modifier: Modifier = Modifier,
    icon: androidx.compose.ui.graphics.vector.ImageVector? = null
) {
    OutlinedCard(
        modifier = modifier,
        shape = RoundedCornerShape(14.dp),
        colors = CardDefaults.outlinedCardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.55f))
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                if (icon != null) {
                    Icon(
                        imageVector = icon,
                        contentDescription = null,
                        modifier = Modifier.size(14.dp),
                        tint = MaterialTheme.colorScheme.secondary
                    )
                }
                Text(
                    text = title,
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Text(
                text = value,
                style = MonoNumberStyle.copy(fontSize = 14.sp, fontWeight = FontWeight.SemiBold),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.labelMedium.copy(fontSize = 11.sp),
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun HashrateSparklineChart(
    points: List<Double>,
    lineColor: Color,
    gridColor: Color,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        if (w <= 0f || h <= 0f) return@Canvas

        // Subtle horizontal guide lines
        for (i in 1..2) {
            val y = h * i / 3f
            drawLine(gridColor, Offset(0f, y), Offset(w, y), strokeWidth = 1f)
        }

        if (points.size < 2) return@Canvas

        val maxVal = (points.maxOrNull() ?: 1.0).coerceAtLeast(1.0)
        val minVal = (points.minOrNull() ?: 0.0).coerceAtLeast(0.0)
        val span = (maxVal - minVal).takeIf { it > 0.01 } ?: maxVal

        val stepX = w / (points.size - 1).coerceAtLeast(1)
        val strokePath = Path()
        val fillPath = Path()

        points.forEachIndexed { idx, v ->
            val x = idx * stepX
            val normalized = ((v - minVal) / span).toFloat().coerceIn(0f, 1f)
            val y = h - (normalized * (h * 0.85f) + h * 0.08f)
            if (idx == 0) {
                strokePath.moveTo(x, y)
                fillPath.moveTo(x, h)
                fillPath.lineTo(x, y)
            } else {
                strokePath.lineTo(x, y)
                fillPath.lineTo(x, y)
            }
        }
        fillPath.lineTo(w, h)
        fillPath.close()

        drawPath(
            path = fillPath,
            brush = Brush.verticalGradient(
                colors = listOf(lineColor.copy(alpha = 0.30f), Color.Transparent)
            )
        )
        drawPath(
            path = strokePath,
            color = lineColor,
            style = Stroke(width = 3f, cap = StrokeCap.Round, join = StrokeJoin.Round)
        )
    }
}

@Composable
private fun pauseReasonText(reason: PauseReason): String = when (reason) {
    PauseReason.NONE -> stringResource(R.string.pause_reason_none)
    PauseReason.USER -> stringResource(R.string.pause_reason_user)
    PauseReason.THERMAL -> stringResource(R.string.pause_reason_thermal)
    PauseReason.BATTERY_LOW -> stringResource(R.string.pause_reason_battery_low)
    PauseReason.NOT_CHARGING -> stringResource(R.string.pause_reason_not_charging)
    PauseReason.NO_WIFI -> stringResource(R.string.pause_reason_no_wifi)
}

fun formatHashrate(hps: Double): String = when {
    hps >= 1_000_000.0 -> String.format(Locale.US, "%.2f MH/s", hps / 1_000_000.0)
    hps >= 10_000.0 -> String.format(Locale.US, "%.2f kH/s", hps / 1_000.0)
    else -> String.format(Locale.US, "%.1f H/s", hps)
}

private fun formatCompactNumber(n: Double): String = when {
    n >= 1_000_000_000.0 -> String.format(Locale.US, "%.2fG", n / 1_000_000_000.0)
    n >= 1_000_000.0 -> String.format(Locale.US, "%.2fM", n / 1_000_000.0)
    n >= 1_000.0 -> String.format(Locale.US, "%.1fK", n / 1_000.0)
    n > 0.0 -> String.format(Locale.US, "%.0f", n)
    else -> "—"
}

private fun formatUptime(sec: Long): String {
    if (sec <= 0L) return "00:00:00"
    val h = sec / 3600
    val m = (sec % 3600) / 60
    val s = sec % 60
    return String.format(Locale.US, "%02d:%02d:%02d", h, m, s)
}

private fun formatGb(bytes: Long): String =
    String.format(Locale.US, "%.1f GB", bytes / (1024.0 * 1024.0 * 1024.0))

private fun formatMb(bytes: Long): String =
    String.format(Locale.US, "%.0f MB", bytes / (1024.0 * 1024.0))
