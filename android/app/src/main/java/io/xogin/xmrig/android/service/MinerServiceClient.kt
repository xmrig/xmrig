package io.xogin.xmrig.android.service

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log
import androidx.core.content.ContextCompat
import io.xogin.xmrig.android.data.config.MinerStatsParser
import io.xogin.xmrig.android.data.model.BenchmarkRecord
import io.xogin.xmrig.android.data.model.EngineState
import io.xogin.xmrig.android.data.model.GuardrailSettings
import io.xogin.xmrig.android.data.model.LogEntry
import io.xogin.xmrig.android.data.model.MinerStats
import io.xogin.xmrig.android.data.model.PauseReason
import io.xogin.xmrig.android.ipc.IMinerCallback
import io.xogin.xmrig.android.ipc.IMinerService
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.util.concurrent.atomic.AtomicLong

class MinerServiceClient(context: Context) {

    companion object {
        private const val TAG = "MinerServiceClient"
        private const val MAX_UI_LOGS = 1000
        private const val MAX_HISTORY_POINTS = 120
    }

    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    private val ioScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }
    private val nextLogId = AtomicLong(1L)

    @Volatile private var service: IMinerService? = null
    @Volatile private var pendingAction: ((IMinerService) -> Unit)? = null
    private var isBound = false

    private val _serviceConnected = MutableStateFlow(false)
    val serviceConnected: StateFlow<Boolean> = _serviceConnected.asStateFlow()

    private val _engineState = MutableStateFlow(EngineState.IDLE)
    val engineState: StateFlow<EngineState> = _engineState.asStateFlow()

    private val _pauseReason = MutableStateFlow(PauseReason.NONE)
    val pauseReason: StateFlow<PauseReason> = _pauseReason.asStateFlow()

    private val _statusMessage = MutableStateFlow("")
    val statusMessage: StateFlow<String> = _statusMessage.asStateFlow()

    private val _activeProfileName = MutableStateFlow("")
    val activeProfileName: StateFlow<String> = _activeProfileName.asStateFlow()

    private val _stats = MutableStateFlow(MinerStats())
    val stats: StateFlow<MinerStats> = _stats.asStateFlow()

    private val _hashrateHistory = MutableStateFlow<List<Double>>(emptyList())
    val hashrateHistory: StateFlow<List<Double>> = _hashrateHistory.asStateFlow()

    private val _logs = MutableStateFlow<List<LogEntry>>(emptyList())
    val logs: StateFlow<List<LogEntry>> = _logs.asStateFlow()

    private val _cpuInfoJson = MutableStateFlow("{}")
    val cpuInfoJson: StateFlow<String> = _cpuInfoJson.asStateFlow()

    private val _xmrigVersion = MutableStateFlow("6.27.0")
    val xmrigVersion: StateFlow<String> = _xmrigVersion.asStateFlow()

    private val _lastBenchmarkResult = MutableSharedFlow<BenchmarkRecord>(extraBufferCapacity = 4)
    val lastBenchmarkResult: SharedFlow<BenchmarkRecord> = _lastBenchmarkResult.asSharedFlow()

    private val callback = object : IMinerCallback.Stub() {
        override fun onLog(timestampMs: Long, level: Int, ansiLine: String, plainLine: String) {
            val entry = LogEntry(
                id = nextLogId.getAndIncrement(),
                timestampMs = timestampMs,
                level = level,
                ansiLine = ansiLine,
                plainLine = plainLine
            )
            _logs.update { current ->
                if (current.size >= MAX_UI_LOGS) {
                    current.drop(current.size - MAX_UI_LOGS + 1) + entry
                } else {
                    current + entry
                }
            }
        }

        override fun onStatsJson(summaryJson: String) {
            if (summaryJson.isBlank()) return
            val parsed = MinerStatsParser.parseSummary(summaryJson)
            _stats.value = parsed
            _hashrateHistory.update { list ->
                val next = list + parsed.hashrate10s
                if (next.size > MAX_HISTORY_POINTS) next.takeLast(MAX_HISTORY_POINTS) else next
            }
        }

        override fun onStateChanged(engineStateCode: Int, pauseReasonCode: Int, message: String) {
            val state = EngineState.fromCode(engineStateCode)
            _engineState.value = state
            _pauseReason.value = PauseReason.fromCode(pauseReasonCode)
            _statusMessage.value = message
            if (state == EngineState.IDLE) {
                _stats.update { it.copy(hashrate10s = 0.0, paused = false) }
            }
        }

        override fun onBenchmarkFinished(resultJson: String) {
            runCatching { json.decodeFromString<BenchmarkRecord>(resultJson) }
                .onSuccess { record -> _lastBenchmarkResult.tryEmit(record) }
        }
    }

    private val connection: ServiceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val svc = IMinerService.Stub.asInterface(binder)
            service = svc
            _serviceConnected.value = true

            ioScope.launch {
                runCatching {
                    svc.registerCallback(callback)
                    _xmrigVersion.value = svc.xmrigVersion.ifBlank { "6.27.0" }
                    _cpuInfoJson.value = svc.cpuInfoJson.ifBlank { "{}" }
                    _engineState.value = EngineState.fromCode(svc.engineState)
                    _pauseReason.value = PauseReason.fromCode(svc.pauseReason)
                    _activeProfileName.value = svc.activeProfileName.orEmpty()

                    val lastSummary = svc.lastStatsJson
                    if (!lastSummary.isNullOrBlank()) {
                        _stats.value = MinerStatsParser.parseSummary(lastSummary)
                    }

                    val plain = svc.recentLogsPlain ?: emptyArray()
                    val ansi = svc.recentLogsAnsi ?: emptyArray()
                    if (plain.isNotEmpty() && _logs.value.isEmpty()) {
                        val now = System.currentTimeMillis()
                        val hydrated = plain.indices.map { i ->
                            LogEntry(
                                id = nextLogId.getAndIncrement(),
                                timestampMs = now,
                                level = 6,
                                ansiLine = ansi.getOrNull(i) ?: plain[i],
                                plainLine = plain[i]
                            )
                        }
                        _logs.value = hydrated
                    }

                    val pending = pendingAction
                    pendingAction = null
                    pending?.invoke(svc)
                }.onFailure { err ->
                    Log.w(TAG, "Error syncing with MinerForegroundService", err)
                }
            }
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            service = null
            _serviceConnected.value = false
            _engineState.value = EngineState.IDLE
            _pauseReason.value = PauseReason.NONE
            mainHandler.post {
                if (isBound) {
                    runCatching { appContext.unbindService(connection) }
                    isBound = false
                }
                scheduleReconnect()
            }
        }

        override fun onBindingDied(name: ComponentName?) {
            service = null
            _serviceConnected.value = false
            _engineState.value = EngineState.IDLE
            _pauseReason.value = PauseReason.NONE
            unbind()
            scheduleReconnect()
        }
    }

    fun bind() {
        mainHandler.post {
            if (isBound) return@post
            val intent = Intent(appContext, MinerForegroundService::class.java)
            isBound = runCatching {
                appContext.bindService(
                    intent,
                    connection,
                    Context.BIND_AUTO_CREATE or Context.BIND_IMPORTANT
                )
            }.getOrDefault(false)
        }
    }

    fun unbind() {
        mainHandler.post {
            if (!isBound) return@post
            runCatching { service?.unregisterCallback(callback) }
            runCatching { appContext.unbindService(connection) }
            isBound = false
            service = null
            _serviceConnected.value = false
        }
    }

    private fun scheduleReconnect() {
        mainHandler.postDelayed({ bind() }, 800L)
    }

    fun startMining(
        configJson: String,
        profileName: String,
        acquireWakeLock: Boolean,
        guardrails: GuardrailSettings
    ) {
        val guardrailJson = json.encodeToString(guardrails)
        _hashrateHistory.value = emptyList()
        _activeProfileName.value = profileName

        val intent = Intent(appContext, MinerForegroundService::class.java)
        ContextCompat.startForegroundService(appContext, intent)

        withService { svc ->
            svc.startMining(configJson, profileName, acquireWakeLock, guardrailJson)
        }
    }

    fun startBenchmark(
        sizeArg: String,
        algo: String,
        rxMode: String,
        threads: Int,
        coreIds: List<Int>,
        acquireWakeLock: Boolean
    ) {
        _hashrateHistory.value = emptyList()
        _activeProfileName.value = "Benchmark $sizeArg"

        val intent = Intent(appContext, MinerForegroundService::class.java)
        ContextCompat.startForegroundService(appContext, intent)

        val csv = coreIds.joinToString(",")
        withService { svc ->
            svc.startBenchmark(sizeArg, algo, rxMode, threads, csv, acquireWakeLock)
        }
    }

    fun pauseMining() = withService { it.pauseMining() }
    fun resumeMining() = withService { it.resumeMining() }
    fun stopMining() = withService { it.stopMining() }

    fun updateGuardrails(guardrails: GuardrailSettings) {
        val encoded = json.encodeToString(guardrails)
        service?.let { svc ->
            ioScope.launch { runCatching { svc.updateGuardrails(encoded) } }
        }
    }

    fun execCommand(command: Char) {
        service?.let { svc ->
            ioScope.launch { runCatching { svc.execCommand(command.code.toByte()) } }
        }
    }

    fun clearLogs() {
        _logs.value = emptyList()
    }

    private fun withService(action: (IMinerService) -> Unit) {
        val current = service
        if (current != null) {
            ioScope.launch {
                runCatching { action(current) }.onFailure { err ->
                    Log.w(TAG, "Binder call failed; queuing retry", err)
                    pendingAction = action
                    bind()
                }
            }
        } else {
            pendingAction = action
            bind()
        }
    }
}
