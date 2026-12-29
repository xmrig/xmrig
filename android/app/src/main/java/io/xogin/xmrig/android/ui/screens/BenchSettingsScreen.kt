package io.xogin.xmrig.android.ui.screens

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.PowerManager
import android.provider.Settings
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.BatterySaver
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.xogin.xmrig.android.BuildConfig
import io.xogin.xmrig.android.R
import io.xogin.xmrig.android.data.model.CpuPreset
import io.xogin.xmrig.android.data.model.EngineState
import io.xogin.xmrig.android.data.model.GuardrailSettings
import io.xogin.xmrig.android.data.model.HttpApiSettings
import io.xogin.xmrig.android.data.model.LanguagePreference
import io.xogin.xmrig.android.data.model.RandomXMode
import io.xogin.xmrig.android.data.model.ThemePreference
import io.xogin.xmrig.android.hardware.MemoryModeResolver
import io.xogin.xmrig.android.hardware.selectCoreIdsForPreset
import io.xogin.xmrig.android.ui.MainUiState
import io.xogin.xmrig.android.ui.theme.MonoNumberStyle
import io.xogin.xmrig.android.ui.theme.XmrigPalette
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt
import kotlin.math.sqrt

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun BenchSettingsScreen(
    state: MainUiState,
    onRunBenchmark: (sizeArg: String, cpuPreset: CpuPreset, rxMode: RandomXMode) -> Unit,
    onStopEngine: () -> Unit,
    onDeleteBenchmark: (Long) -> Unit,
    onUpdateGuardrails: (GuardrailSettings) -> Unit,
    onUpdateHttpApi: (HttpApiSettings) -> Unit,
    onUpdateTheme: (ThemePreference) -> Unit,
    onUpdateLanguage: (LanguagePreference) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val pm = remember { context.getSystemService(Context.POWER_SERVICE) as PowerManager }
    val ignoringBatteryOpt = remember(state.telemetry.batteryPercent) {
        pm.isIgnoringBatteryOptimizations(context.packageName)
    }

    val isBusy = state.engineState == EngineState.RUNNING ||
        state.engineState == EngineState.STARTING ||
        state.engineState == EngineState.PAUSED
    val g = state.settings.guardrails
    val http = state.settings.httpApi

    // Benchmark defaults to MAX (all cores) + AUTO memory mode so results reflect full device capability.
    var benchCpuPreset by rememberSaveable { mutableStateOf(CpuPreset.MAX) }
    var benchRxMode by rememberSaveable { mutableStateOf(RandomXMode.AUTO) }

    val customCores = state.activeProfile?.customCoreIds.orEmpty()
    val maxCores = remember(state.topology) {
        selectCoreIdsForPreset(state.topology, CpuPreset.MAX, emptyList())
    }
    val balancedCores = remember(state.topology) {
        selectCoreIdsForPreset(state.topology, CpuPreset.BALANCED, emptyList())
    }
    val ecoCores = remember(state.topology) {
        selectCoreIdsForPreset(state.topology, CpuPreset.ECO, emptyList())
    }
    val selectedBenchCores = remember(state.topology, benchCpuPreset, customCores) {
        selectCoreIdsForPreset(
            topology = state.topology,
            preset = benchCpuPreset,
            customCoreIds = if (benchCpuPreset == CpuPreset.CUSTOM) customCores else emptyList()
        )
    }
    val autoResolvedMem = remember(state.telemetry.totalRamBytes, state.telemetry.availRamBytes) {
        MemoryModeResolver.resolve(
            requested = RandomXMode.AUTO,
            totalRamBytes = state.telemetry.totalRamBytes,
            availRamBytes = state.telemetry.availRamBytes
        )
    }
    val benchResolvedMem = remember(benchRxMode, state.telemetry.totalRamBytes, state.telemetry.availRamBytes) {
        MemoryModeResolver.resolve(
            requested = benchRxMode,
            totalRamBytes = state.telemetry.totalRamBytes,
            availRamBytes = state.telemetry.availRamBytes
        )
    }

    var httpHost by remember(http.host) { mutableStateOf(http.host) }
    var httpPort by remember(http.port) { mutableStateOf(http.port.toString()) }
    var httpToken by remember(http.accessToken) { mutableStateOf(http.accessToken) }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        // 1. RandomX Benchmark Card
        SectionCard(title = stringResource(R.string.bench_title)) {
            Text(
                text = "${state.cpuBrand} • ${selectedBenchCores.size}/${state.topology.cores.size}T • AES: ${if (state.cpuAes) "ON" else "OFF"} • ${benchResolvedMem.effectiveMode.uppercase()}",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.secondary
            )

            if (isBusy) {
                LiveBenchmarkStatusPanel(
                    state = state,
                    resolvedRxMode = benchResolvedMem.effectiveMode
                )
                Button(
                    onClick = onStopEngine,
                    colors = ButtonDefaults.buttonColors(containerColor = XmrigPalette.CrimsonAlert, contentColor = Color.White),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Icon(Icons.Rounded.Stop, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text(stringResource(R.string.action_stop))
                }
            } else {
                Text(
                    text = stringResource(R.string.bench_preset_label),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    FilterChip(
                        selected = benchCpuPreset == CpuPreset.MAX,
                        onClick = { benchCpuPreset = CpuPreset.MAX },
                        label = { Text("MAX (${maxCores.size}T)", maxLines = 1) }
                    )
                    FilterChip(
                        selected = benchCpuPreset == CpuPreset.BALANCED,
                        onClick = { benchCpuPreset = CpuPreset.BALANCED },
                        label = { Text("BALANCED (${balancedCores.size}T)", maxLines = 1) }
                    )
                    FilterChip(
                        selected = benchCpuPreset == CpuPreset.ECO,
                        onClick = { benchCpuPreset = CpuPreset.ECO },
                        label = { Text("ECO (${ecoCores.size}T)", maxLines = 1) }
                    )
                    if (customCores.isNotEmpty()) {
                        FilterChip(
                            selected = benchCpuPreset == CpuPreset.CUSTOM,
                            onClick = { benchCpuPreset = CpuPreset.CUSTOM },
                            label = { Text("CUSTOM (${customCores.size}T)", maxLines = 1) }
                        )
                    }
                }

                Text(
                    text = stringResource(R.string.bench_mode_label),
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    FilterChip(
                        selected = benchRxMode == RandomXMode.AUTO,
                        onClick = { benchRxMode = RandomXMode.AUTO },
                        label = { Text("AUTO (${autoResolvedMem.effectiveMode.uppercase()})", maxLines = 1) }
                    )
                    FilterChip(
                        selected = benchRxMode == RandomXMode.FAST,
                        onClick = { benchRxMode = RandomXMode.FAST },
                        label = { Text("FAST (2.1GB)", maxLines = 1) }
                    )
                    FilterChip(
                        selected = benchRxMode == RandomXMode.LIGHT,
                        onClick = { benchRxMode = RandomXMode.LIGHT },
                        label = { Text("LIGHT (256MB)", maxLines = 1) }
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Button(
                        onClick = { onRunBenchmark("250K", benchCpuPreset, benchRxMode) },
                        modifier = Modifier.weight(1.15f),
                        shape = RoundedCornerShape(10.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 10.dp)
                    ) {
                        Icon(Icons.Rounded.Speed, contentDescription = null, modifier = Modifier.size(15.dp))
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = stringResource(R.string.bench_run_250k),
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                            fontSize = 13.sp
                        )
                    }
                    OutlinedButton(
                        onClick = { onRunBenchmark("500K", benchCpuPreset, benchRxMode) },
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(10.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 10.dp)
                    ) {
                        Text(
                            text = stringResource(R.string.bench_run_500k),
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                            fontSize = 13.sp
                        )
                    }
                    OutlinedButton(
                        onClick = { onRunBenchmark("1M", benchCpuPreset, benchRxMode) },
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(10.dp),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 10.dp)
                    ) {
                        Text(
                            text = stringResource(R.string.bench_run_1m),
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis,
                            fontSize = 13.sp
                        )
                    }
                }

                Text(
                    text = stringResource(R.string.bench_size_hint),
                    style = MaterialTheme.typography.labelMedium.copy(fontSize = 11.sp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            HorizontalDivider()
            BenchmarkReferenceLadder(state = state, isBusy = isBusy)

            HorizontalDivider()
            Text(
                text = stringResource(R.string.bench_history),
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            if (state.benchmarks.isEmpty()) {
                Text(
                    text = stringResource(R.string.bench_no_history),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                val dateFmt = remember { SimpleDateFormat("MM-dd HH:mm", Locale.getDefault()) }
                state.benchmarks.take(8).forEach { rec ->
                    val perThread = if (rec.threads > 0) rec.hashrateHps / rec.threads else 0.0
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                Text(
                                    text = "${formatHashrate(rec.hashrateHps)}  (${rec.sizeLabel} • ${rec.rxMode.uppercase()} • ${rec.threads}T)",
                                    style = MonoNumberStyle.copy(fontWeight = FontWeight.SemiBold, fontSize = 13.sp),
                                    color = MaterialTheme.colorScheme.primary
                                )
                                if (rec.verified) {
                                    Icon(
                                        imageVector = Icons.Rounded.CheckCircle,
                                        contentDescription = stringResource(R.string.bench_verified_badge),
                                        tint = XmrigPalette.EmeraldActive,
                                        modifier = Modifier.size(14.dp)
                                    )
                                }
                            }
                            Text(
                                text = "${String.format(Locale.US, "%.1fs", rec.durationSec)} • ${String.format(Locale.US, "%.0f H/s/T", perThread)} • ${dateFmt.format(Date(rec.timestampMs))}",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        IconButton(onClick = { onDeleteBenchmark(rec.id) }) {
                            Icon(Icons.Rounded.Delete, contentDescription = null, modifier = Modifier.size(18.dp))
                        }
                    }
                }
            }
        }

        // 2. Thermal & Power Guardrails
        SectionCard(title = stringResource(R.string.settings_guardrails)) {
            ToggleRow(
                label = stringResource(R.string.settings_thermal_enable),
                checked = g.thermalEnabled,
                onCheckedChange = { onUpdateGuardrails(g.copy(thermalEnabled = it)) }
            )
            if (g.thermalEnabled) {
                Text(
                    text = stringResource(R.string.settings_thermal_pause_temp, g.thermalPauseTempC),
                    style = MaterialTheme.typography.labelMedium
                )
                Slider(
                    value = g.thermalPauseTempC.toFloat(),
                    onValueChange = { raw ->
                        val p = raw.roundToInt().coerceIn(35, 55)
                        val r = g.thermalResumeTempC.coerceAtMost(p - 2)
                        onUpdateGuardrails(g.copy(thermalPauseTempC = p, thermalResumeTempC = r))
                    },
                    valueRange = 35f..55f,
                    steps = 19
                )
                Text(
                    text = stringResource(R.string.settings_thermal_resume_temp, g.thermalResumeTempC),
                    style = MaterialTheme.typography.labelMedium
                )
                Slider(
                    value = g.thermalResumeTempC.toFloat(),
                    onValueChange = { raw ->
                        val r = raw.roundToInt().coerceIn(30, (g.thermalPauseTempC - 2).coerceAtLeast(30))
                        onUpdateGuardrails(g.copy(thermalResumeTempC = r))
                    },
                    valueRange = 30f..50f,
                    steps = 19
                )
            }

            HorizontalDivider()
            ToggleRow(
                label = stringResource(R.string.settings_charge_only),
                checked = g.chargeOnly,
                onCheckedChange = { onUpdateGuardrails(g.copy(chargeOnly = it)) }
            )
            ToggleRow(
                label = stringResource(R.string.settings_low_battery_pause, g.lowBatteryPercent),
                checked = g.lowBatteryPauseEnabled,
                onCheckedChange = { onUpdateGuardrails(g.copy(lowBatteryPauseEnabled = it)) }
            )
            if (g.lowBatteryPauseEnabled) {
                Slider(
                    value = g.lowBatteryPercent.toFloat(),
                    onValueChange = { onUpdateGuardrails(g.copy(lowBatteryPercent = it.roundToInt().coerceIn(10, 50))) },
                    valueRange = 10f..50f,
                    steps = 7
                )
            }
            ToggleRow(
                label = stringResource(R.string.settings_wifi_only),
                checked = g.wifiOnly,
                onCheckedChange = { onUpdateGuardrails(g.copy(wifiOnly = it)) }
            )
        }

        // 3. Background & Unattended Mining
        SectionCard(title = stringResource(R.string.settings_background)) {
            ToggleRow(
                label = stringResource(R.string.settings_wakelock),
                checked = g.acquireWakeLock,
                onCheckedChange = { onUpdateGuardrails(g.copy(acquireWakeLock = it)) }
            )
            ToggleRow(
                label = stringResource(R.string.settings_boot_autostart),
                checked = g.bootAutoStart,
                onCheckedChange = { onUpdateGuardrails(g.copy(bootAutoStart = it)) }
            )
            OutlinedButton(
                onClick = {
                    val intent = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS).apply {
                        data = Uri.parse("package:${context.packageName}")
                    }
                    runCatching { context.startActivity(intent) }
                },
                enabled = !ignoringBatteryOpt,
                modifier = Modifier.fillMaxWidth()
            ) {
                Icon(Icons.Rounded.BatterySaver, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Text(
                    text = stringResource(
                        if (ignoringBatteryOpt) R.string.settings_battery_whitelisted
                        else R.string.settings_battery_whitelist
                    )
                )
            }
        }

        // 4. LAN HTTP API Server
        SectionCard(title = stringResource(R.string.settings_http_api)) {
            ToggleRow(
                label = stringResource(R.string.settings_http_enable),
                checked = http.enabled,
                onCheckedChange = { onUpdateHttpApi(http.copy(enabled = it)) }
            )
            if (http.enabled) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    OutlinedTextField(
                        value = httpHost,
                        onValueChange = {
                            httpHost = it
                            onUpdateHttpApi(http.copy(host = it.trim()))
                        },
                        label = { Text(stringResource(R.string.settings_http_host)) },
                        singleLine = true,
                        modifier = Modifier.weight(1.4f)
                    )
                    OutlinedTextField(
                        value = httpPort,
                        onValueChange = { raw ->
                            httpPort = raw.filter { it.isDigit() }
                            httpPort.toIntOrNull()?.let { p ->
                                onUpdateHttpApi(http.copy(port = p.coerceIn(1024, 65535)))
                            }
                        },
                        label = { Text(stringResource(R.string.settings_http_port)) },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        singleLine = true,
                        modifier = Modifier.weight(0.8f)
                    )
                }
                OutlinedTextField(
                    value = httpToken,
                    onValueChange = {
                        httpToken = it
                        onUpdateHttpApi(http.copy(accessToken = it))
                    },
                    label = { Text(stringResource(R.string.settings_http_token)) },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                ToggleRow(
                    label = stringResource(R.string.settings_http_restricted),
                    checked = http.restricted,
                    onCheckedChange = { onUpdateHttpApi(http.copy(restricted = it)) }
                )
            }
        }

        // 5. Appearance & Language
        SectionCard(title = stringResource(R.string.settings_appearance)) {
            Text(stringResource(R.string.settings_theme), style = MaterialTheme.typography.labelMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ThemePreference.entries.forEach { t ->
                    FilterChip(
                        selected = state.settings.theme == t,
                        onClick = { onUpdateTheme(t) },
                        label = { Text(t.name) }
                    )
                }
            }
            Text(stringResource(R.string.settings_language), style = MaterialTheme.typography.labelMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf(
                    LanguagePreference.SYSTEM to "System",
                    LanguagePreference.EN to "English",
                    LanguagePreference.ZH to "中文"
                ).forEach { (lang, label) ->
                    FilterChip(
                        selected = state.settings.language == lang,
                        onClick = { onUpdateLanguage(lang) },
                        label = { Text(label) }
                    )
                }
            }
        }

        // 6. About & License
        SectionCard(title = stringResource(R.string.settings_about)) {
            Text(
                text = "App ${BuildConfig.VERSION_NAME} • Engine XMRig v${state.xmrigVersion}",
                style = MonoNumberStyle.copy(fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
            )
            Text(
                text = stringResource(R.string.settings_about_desc),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun SectionCard(
    title: String,
    content: @Composable () -> Unit
) {
    OutlinedCard(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.outlinedCardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.55f))
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(text = title, style = MaterialTheme.typography.titleMedium)
            content()
        }
    }
}

@Composable
private fun ToggleRow(
    label: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.weight(1f).padding(end = 8.dp)
        )
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

@Composable
private fun LiveBenchmarkStatusPanel(
    state: MainUiState,
    resolvedRxMode: String
) {
    val liveRate = state.stats.hashrate10s
    val peakRate = maxOf(state.stats.hashrateHighest, liveRate)
    val activeThreads = state.stats.threadHashrates.size.takeIf { it > 0 } ?: state.stats.cpuThreads
    val targetHashes = parseTargetBenchHashes(state.activeEngineProfileName)
    val initSec = if (resolvedRxMode.equals("fast", ignoreCase = true)) 7L else 1L

    Surface(
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.7f),
        shape = RoundedCornerShape(12.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = state.activeEngineProfileName.ifBlank { stringResource(R.string.bench_running) },
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = XmrigPalette.GoldPaused,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                Text(
                    text = "${if (activeThreads > 0) "${activeThreads}T • " else ""}${String.format(Locale.US, "%.1f°C", state.telemetry.batteryTempC)} • ${formatShortDuration(state.stats.uptimeSec)}",
                    style = MonoNumberStyle.copy(fontSize = 11.sp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Bottom
            ) {
                Column {
                    Text(
                        text = stringResource(R.string.bench_live_rate),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Text(
                        text = if (liveRate > 0.0) formatHashrate(liveRate) else "-- H/s",
                        style = MonoNumberStyle.copy(fontWeight = FontWeight.Bold, fontSize = 22.sp),
                        color = MaterialTheme.colorScheme.primary
                    )
                }
                Column(horizontalAlignment = Alignment.End) {
                    Text(
                        text = stringResource(R.string.bench_peak_rate),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Text(
                        text = if (peakRate > 0.0) formatHashrate(peakRate) else "-- H/s",
                        style = MonoNumberStyle.copy(fontWeight = FontWeight.SemiBold, fontSize = 15.sp),
                        color = MaterialTheme.colorScheme.secondary
                    )
                }
            }

            if (liveRate <= 0.0) {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(3.dp)))
                Text(
                    text = stringResource(R.string.bench_initializing_dataset, resolvedRxMode.uppercase()),
                    style = MaterialTheme.typography.labelMedium.copy(fontSize = 11.sp),
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else if (targetHashes != null && targetHashes > 0.0) {
                val hashingSec = (state.stats.uptimeSec - initSec).coerceAtLeast(1L)
                val avgRate = if (state.stats.hashrate60s > 0.0) state.stats.hashrate60s else liveRate
                val estHashes = (hashingSec * avgRate).coerceAtMost(targetHashes * 0.99)
                val progress = (estHashes / targetHashes).toFloat().coerceIn(0.02f, 0.99f)
                val remSec = ((targetHashes - estHashes) / avgRate).toLong().coerceAtLeast(1L)

                LinearProgressIndicator(
                    progress = { progress },
                    modifier = Modifier.fillMaxWidth().height(6.dp).clip(RoundedCornerShape(3.dp))
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = "${(progress * 100f).roundToInt()}%",
                        style = MonoNumberStyle.copy(fontSize = 11.sp),
                        color = MaterialTheme.colorScheme.primary
                    )
                    Text(
                        text = stringResource(R.string.bench_est_remaining, formatShortDuration(remSec)),
                        style = MaterialTheme.typography.labelMedium.copy(fontSize = 11.sp),
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
        }
    }
}

private data class BenchmarkLadderItem(
    val label: String,
    val hps: Double,
    val isYours: Boolean = false,
    val subTag: String = ""
)

@Composable
private fun BenchmarkReferenceLadder(
    state: MainUiState,
    isBusy: Boolean
) {
    val bestRecord = remember(state.benchmarks) {
        state.benchmarks.maxByOrNull { it.hashrateHps }
    }
    val livePeak = maxOf(state.stats.hashrate10s, state.stats.hashrateHighest)
    val useLive = isBusy && livePeak > 0.0

    val myScoreHps = when {
        useLive -> livePeak
        bestRecord != null -> bestRecord.hashrateHps
        livePeak > 0.0 -> livePeak
        else -> 0.0
    }
    val mySubTag = when {
        useLive -> stringResource(R.string.bench_reference_live_tag)
        bestRecord != null -> stringResource(
            R.string.bench_reference_best_tag,
            bestRecord.threads,
            bestRecord.rxMode.uppercase()
        )
        livePeak > 0.0 -> stringResource(R.string.bench_reference_live_tag)
        else -> ""
    }

    val referenceItems = listOf(
        BenchmarkLadderItem(stringResource(R.string.bench_ref_r5), 6800.0),
        BenchmarkLadderItem(stringResource(R.string.bench_ref_m1), 2600.0),
        BenchmarkLadderItem(stringResource(R.string.bench_ref_d9300), 1850.0),
        BenchmarkLadderItem(stringResource(R.string.bench_ref_sd8g3), 1550.0),
        BenchmarkLadderItem(stringResource(R.string.bench_ref_sd8g2), 1250.0),
        BenchmarkLadderItem(stringResource(R.string.bench_ref_mid), 750.0)
    )

    val allItems = if (myScoreHps > 0.0) {
        (referenceItems + BenchmarkLadderItem(
            label = stringResource(R.string.bench_reference_yours),
            hps = myScoreHps,
            isYours = true,
            subTag = mySubTag
        )).sortedByDescending { it.hps }
    } else {
        referenceItems
    }

    val maxHps = maxOf(6800.0, myScoreHps)

    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = stringResource(R.string.bench_reference_title),
                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                color = MaterialTheme.colorScheme.onSurface
            )
            if (myScoreHps > 0.0) {
                Surface(
                    color = MaterialTheme.colorScheme.primaryContainer,
                    shape = RoundedCornerShape(8.dp)
                ) {
                    Text(
                        text = stringResource(tierLabelResForHashrate(myScoreHps)),
                        style = MaterialTheme.typography.labelMedium.copy(fontSize = 11.sp, fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                        maxLines = 1
                    )
                }
            }
        }

        if (myScoreHps <= 0.0) {
            Text(
                text = stringResource(R.string.bench_reference_empty_hint),
                style = MaterialTheme.typography.labelMedium.copy(fontSize = 11.sp),
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }

        allItems.forEach { item ->
            // Square-root scale keeps 750–2000 H/s mobile phones clearly distinguishable alongside 6800 H/s desktop CPUs.
            val fraction = (sqrt(item.hps.coerceAtLeast(1.0) / maxHps)).toFloat().coerceIn(0.06f, 1f)
            val barColor = if (item.isYours) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.secondary.copy(alpha = 0.55f)
            }
            Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = if (item.subTag.isNotBlank()) "${item.label} (${item.subTag})" else item.label,
                        style = MaterialTheme.typography.labelMedium.copy(
                            fontSize = 11.sp,
                            fontWeight = if (item.isYours) FontWeight.Bold else FontWeight.Normal
                        ),
                        color = if (item.isYours) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f).padding(end = 8.dp)
                    )
                    Text(
                        text = if (item.isYours) formatHashrate(item.hps) else "~${item.hps.roundToInt()} H/s",
                        style = MonoNumberStyle.copy(
                            fontSize = 11.sp,
                            fontWeight = if (item.isYours) FontWeight.Bold else FontWeight.Medium
                        ),
                        color = if (item.isYours) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface
                    )
                }
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(if (item.isYours) 8.dp else 5.dp)
                        .clip(RoundedCornerShape(4.dp))
                        .background(MaterialTheme.colorScheme.surfaceVariant)
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth(fraction)
                            .fillMaxHeight()
                            .clip(RoundedCornerShape(4.dp))
                            .background(barColor)
                    )
                }
            }
        }

        Text(
            text = stringResource(R.string.bench_reference_note),
            style = MaterialTheme.typography.labelMedium.copy(fontSize = 11.sp),
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )
    }
}

private fun parseTargetBenchHashes(activeProfileName: String): Double? {
    val upper = activeProfileName.uppercase(Locale.US)
    if (!upper.contains("BENCHMARK")) return null
    val match = Regex("""\b(\d+)\s*([KM])\b""").find(upper) ?: return null
    val num = match.groupValues[1].toDoubleOrNull() ?: return null
    return when (match.groupValues[2]) {
        "K" -> num * 1_000.0
        "M" -> num * 1_000_000.0
        else -> null
    }
}

private fun formatShortDuration(sec: Long): String {
    val s = sec.coerceAtLeast(0L)
    val m = s / 60
    val rem = s % 60
    return String.format(Locale.US, "%02d:%02d", m, rem)
}

private fun tierLabelResForHashrate(hps: Double): Int = when {
    hps >= 4500.0 -> R.string.bench_tier_desktop
    hps >= 2200.0 -> R.string.bench_tier_laptop
    hps >= 1450.0 -> R.string.bench_tier_top_android
    hps >= 950.0 -> R.string.bench_tier_flagship
    hps >= 450.0 -> R.string.bench_tier_mid
    else -> R.string.bench_tier_entry
}
