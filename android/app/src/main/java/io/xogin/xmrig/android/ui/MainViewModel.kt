package io.xogin.xmrig.android.ui

import android.app.Application
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.xogin.xmrig.android.XmrigApplication
import io.xogin.xmrig.android.data.config.ConfigGenerator
import io.xogin.xmrig.android.data.config.MinerStatsParser
import io.xogin.xmrig.android.data.model.AppSettings
import io.xogin.xmrig.android.data.model.BenchmarkRecord
import io.xogin.xmrig.android.data.model.CpuPreset
import io.xogin.xmrig.android.data.model.DeviceTelemetry
import io.xogin.xmrig.android.data.model.EngineState
import io.xogin.xmrig.android.data.model.GuardrailSettings
import io.xogin.xmrig.android.data.model.HttpApiSettings
import io.xogin.xmrig.android.data.model.LanguagePreference
import io.xogin.xmrig.android.data.model.LogEntry
import io.xogin.xmrig.android.data.model.MinerStats
import io.xogin.xmrig.android.data.model.MiningProfile
import io.xogin.xmrig.android.data.model.PauseReason
import io.xogin.xmrig.android.data.model.PoolConfig
import io.xogin.xmrig.android.data.model.RandomXMode
import io.xogin.xmrig.android.data.model.ThemePreference
import io.xogin.xmrig.android.hardware.CpuTopology
import io.xogin.xmrig.android.hardware.MemoryModeResolver
import io.xogin.xmrig.android.hardware.ResolvedMemoryMode
import io.xogin.xmrig.android.hardware.selectCoreIdsForPreset
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

data class MainUiState(
    val settings: AppSettings = AppSettings(),
    val profiles: List<MiningProfile> = emptyList(),
    val activeProfile: MiningProfile? = null,
    val benchmarks: List<BenchmarkRecord> = emptyList(),
    val engineState: EngineState = EngineState.IDLE,
    val pauseReason: PauseReason = PauseReason.NONE,
    val statusMessage: String = "",
    val activeEngineProfileName: String = "",
    val stats: MinerStats = MinerStats(),
    val hashrateHistory: List<Double> = emptyList(),
    val logs: List<LogEntry> = emptyList(),
    val telemetry: DeviceTelemetry = DeviceTelemetry(30f, 100, false, true, 0, 0L, 0L),
    val topology: CpuTopology = CpuTopology(emptyList()),
    val cpuBrand: String = "ARM64 CPU",
    val cpuAes: Boolean = true,
    val xmrigVersion: String = "6.27.0",
    val resolvedMemoryMode: ResolvedMemoryMode = ResolvedMemoryMode("light", false, "")
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val app = application as XmrigApplication
    private val profileRepo = app.profileRepository
    private val settingsRepo = app.settingsRepository
    private val benchmarkRepo = app.benchmarkRepository
    private val serviceClient = app.serviceClient
    private val telemetryMonitor = app.telemetryMonitor
    val cpuTopology: CpuTopology = app.cpuTopology

    private val _toastMessage = MutableSharedFlow<String>(extraBufferCapacity = 4)
    val toastMessage: SharedFlow<String> = _toastMessage.asSharedFlow()

    private val coreDataFlow = combine(
        settingsRepo.settingsFlow,
        profileRepo.profilesFlow,
        benchmarkRepo.recordsFlow,
        telemetryMonitor.telemetry
    ) { settings, profiles, benchmarks, telemetry ->
        val active = profiles.firstOrNull { it.id == settings.activeProfileId } ?: profiles.firstOrNull()
        CoreBundle(settings, profiles, active, benchmarks, telemetry)
    }

    private val engineFlow = combine(
        serviceClient.engineState,
        serviceClient.pauseReason,
        serviceClient.statusMessage,
        serviceClient.stats,
        serviceClient.hashrateHistory
    ) { state, reason, msg, stats, history ->
        EngineBundle(state, reason, msg, stats, history)
    }

    private val metaFlow = combine(
        serviceClient.logs,
        serviceClient.activeProfileName,
        serviceClient.cpuInfoJson,
        serviceClient.xmrigVersion
    ) { logs, activeName, cpuJson, version ->
        val (brand, aes, _) = MinerStatsParser.parseCpuInfoBrandAndAes(cpuJson)
        MetaBundle(logs, activeName, brand, aes, version)
    }

    val uiState: StateFlow<MainUiState> = combine(
        coreDataFlow,
        engineFlow,
        metaFlow
    ) { core, engine, meta ->
        val rxMode = core.activeProfile?.randomXMode ?: RandomXMode.AUTO
        val resolvedMem = MemoryModeResolver.resolve(
            requested = rxMode,
            totalRamBytes = core.telemetry.totalRamBytes,
            availRamBytes = core.telemetry.availRamBytes
        )
        MainUiState(
            settings = core.settings,
            profiles = core.profiles,
            activeProfile = core.activeProfile,
            benchmarks = core.benchmarks,
            engineState = engine.state,
            pauseReason = engine.reason,
            statusMessage = engine.message,
            activeEngineProfileName = meta.activeEngineProfileName,
            stats = engine.stats,
            hashrateHistory = engine.history,
            logs = meta.logs,
            telemetry = core.telemetry,
            topology = cpuTopology,
            cpuBrand = engine.stats.cpuBrand.ifBlank { meta.cpuBrand },
            cpuAes = if (engine.stats.cpuBrand.isNotBlank()) engine.stats.cpuAes else meta.cpuAes,
            xmrigVersion = meta.xmrigVersion,
            resolvedMemoryMode = resolvedMem
        )
    }.stateIn(
        scope = viewModelScope,
        started = SharingStarted.WhileSubscribed(5_000),
        initialValue = MainUiState(topology = cpuTopology)
    )

    init {
        viewModelScope.launch {
            val defaultId = profileRepo.ensureDefaultProfile()
            val currentSettings = settingsRepo.getSettingsOnce()
            if (currentSettings.activeProfileId == null) {
                settingsRepo.setActiveProfileId(defaultId)
            }
            applyLanguagePreference(currentSettings.language)
        }

        viewModelScope.launch {
            serviceClient.lastBenchmarkResult.collect { record ->
                benchmarkRepo.addRecord(record)
                _toastMessage.tryEmit(
                    "Benchmark ${record.sizeLabel} (${record.threads}T): ${String.format(java.util.Locale.US, "%.1f", record.hashrateHps)} H/s"
                )
            }
        }
    }

    fun selectProfile(id: Long) {
        viewModelScope.launch { settingsRepo.setActiveProfileId(id) }
    }

    fun saveProfile(profile: MiningProfile) {
        viewModelScope.launch {
            val id = profileRepo.saveProfile(profile)
            if (uiState.value.settings.activeProfileId == null || profile.id == 0L) {
                settingsRepo.setActiveProfileId(id)
            }
        }
    }

    fun duplicateProfile(profile: MiningProfile) {
        viewModelScope.launch {
            val id = profileRepo.duplicateProfile(profile)
            settingsRepo.setActiveProfileId(id)
        }
    }

    fun deleteProfile(id: Long) {
        viewModelScope.launch {
            profileRepo.deleteProfile(id)
            val remaining = profileRepo.getAllOnce()
            if (uiState.value.settings.activeProfileId == id) {
                settingsRepo.setActiveProfileId(remaining.firstOrNull()?.id)
            }
        }
    }

    fun importRawJsonAsProfile(name: String, rawJson: String): Result<Unit> {
        val validation = ConfigGenerator.validateRawJson(rawJson)
        if (validation.isFailure) return validation
        val profile = MiningProfile(
            name = name.ifBlank { "Imported JSON" },
            isRawMode = true,
            rawConfigJson = rawJson,
            primaryPool = PoolConfig(url = "", user = "")
        )
        saveProfile(profile)
        return Result.success(Unit)
    }

    fun exportProfileConfigJson(profile: MiningProfile): String {
        val state = uiState.value
        val telemetry = telemetryMonitor.refresh()
        return ConfigGenerator.generateConfigJson(
            profile = profile,
            httpApi = state.settings.httpApi,
            topology = cpuTopology,
            totalRamBytes = telemetry.totalRamBytes,
            availRamBytes = telemetry.availRamBytes
        )
    }

    fun startMining() {
        val state = uiState.value
        val profile = state.activeProfile ?: run {
            _toastMessage.tryEmit("Create or select a mining profile first.")
            return
        }

        if (!profile.isRawMode && profile.primaryPool.user.isBlank()) {
            _toastMessage.tryEmit("Wallet address is empty. Edit profile before mining.")
            return
        }
        if (profile.isRawMode) {
            val check = ConfigGenerator.validateRawJson(profile.rawConfigJson)
            if (check.isFailure) {
                _toastMessage.tryEmit("Invalid raw config.json: ${check.exceptionOrNull()?.message}")
                return
            }
        }

        val telemetry = telemetryMonitor.refresh()
        val configJson = ConfigGenerator.generateConfigJson(
            profile = profile,
            httpApi = state.settings.httpApi,
            topology = cpuTopology,
            totalRamBytes = telemetry.totalRamBytes,
            availRamBytes = telemetry.availRamBytes
        )

        serviceClient.startMining(
            configJson = configJson,
            profileName = profile.name,
            acquireWakeLock = state.settings.guardrails.acquireWakeLock,
            guardrails = state.settings.guardrails
        )
    }

    fun pauseMining() = serviceClient.pauseMining()
    fun resumeMining() = serviceClient.resumeMining()
    fun stopMining() = serviceClient.stopMining()
    fun printHashrateLog() = serviceClient.execCommand('h')
    fun clearLogs() = serviceClient.clearLogs()

    fun runBenchmark(
        sizeArg: String,
        cpuPreset: CpuPreset = CpuPreset.MAX,
        rxMode: RandomXMode = RandomXMode.AUTO,
        algo: String = "rx/0"
    ) {
        val state = uiState.value
        if (state.engineState != EngineState.IDLE && state.engineState != EngineState.ERROR) {
            _toastMessage.tryEmit("Stop active mining before running a benchmark.")
            return
        }
        val telemetry = telemetryMonitor.refresh()
        val profile = state.activeProfile
        val resolvedMem = MemoryModeResolver.resolve(
            requested = rxMode,
            totalRamBytes = telemetry.totalRamBytes,
            availRamBytes = telemetry.availRamBytes
        )
        val coreIds = selectCoreIdsForPreset(
            topology = cpuTopology,
            preset = cpuPreset,
            customCoreIds = if (cpuPreset == CpuPreset.CUSTOM) {
                profile?.customCoreIds ?: emptyList()
            } else {
                emptyList()
            }
        )
        serviceClient.startBenchmark(
            sizeArg = sizeArg,
            algo = algo,
            rxMode = resolvedMem.effectiveMode,
            threads = coreIds.size.coerceAtLeast(1),
            coreIds = coreIds,
            acquireWakeLock = state.settings.guardrails.acquireWakeLock
        )
    }

    fun updateGuardrails(guardrails: GuardrailSettings) {
        viewModelScope.launch {
            settingsRepo.setGuardrails(guardrails)
            serviceClient.updateGuardrails(guardrails)
        }
    }

    fun updateHttpApi(httpApi: HttpApiSettings) {
        viewModelScope.launch {
            settingsRepo.setHttpApi(httpApi)
        }
    }

    fun updateTheme(theme: ThemePreference) {
        viewModelScope.launch { settingsRepo.setTheme(theme) }
    }

    fun updateLanguage(language: LanguagePreference) {
        viewModelScope.launch {
            settingsRepo.setLanguage(language)
            applyLanguagePreference(language)
        }
    }

    fun deleteBenchmark(id: Long) {
        viewModelScope.launch { benchmarkRepo.deleteRecord(id) }
    }

    fun clearBenchmarks() {
        viewModelScope.launch { benchmarkRepo.clearAll() }
    }

    private fun applyLanguagePreference(language: LanguagePreference) {
        val locales = when (language) {
            LanguagePreference.SYSTEM -> LocaleListCompat.getEmptyLocaleList()
            LanguagePreference.EN -> LocaleListCompat.forLanguageTags("en")
            LanguagePreference.ZH -> LocaleListCompat.forLanguageTags("zh")
        }
        AppCompatDelegate.setApplicationLocales(locales)
    }

    private data class CoreBundle(
        val settings: AppSettings,
        val profiles: List<MiningProfile>,
        val activeProfile: MiningProfile?,
        val benchmarks: List<BenchmarkRecord>,
        val telemetry: DeviceTelemetry
    )

    private data class EngineBundle(
        val state: EngineState,
        val reason: PauseReason,
        val message: String,
        val stats: MinerStats,
        val history: List<Double>
    )

    private data class MetaBundle(
        val logs: List<LogEntry>,
        val activeEngineProfileName: String,
        val cpuBrand: String,
        val cpuAes: Boolean,
        val xmrigVersion: String
    )
}
