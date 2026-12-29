package io.xogin.xmrig.android.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.RemoteCallbackList
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import io.xogin.xmrig.android.MainActivity
import io.xogin.xmrig.android.R
import io.xogin.xmrig.android.data.config.ConfigGenerator
import io.xogin.xmrig.android.data.config.MinerStatsParser
import io.xogin.xmrig.android.data.model.BenchmarkRecord
import io.xogin.xmrig.android.data.model.EngineState
import io.xogin.xmrig.android.data.model.GuardrailSettings
import io.xogin.xmrig.android.data.model.PauseReason
import io.xogin.xmrig.android.hardware.DeviceTelemetryMonitor
import io.xogin.xmrig.android.hardware.GuardrailEvaluator
import io.xogin.xmrig.android.ipc.IMinerCallback
import io.xogin.xmrig.android.ipc.IMinerService
import io.xogin.xmrig.android.nativeengine.XmrigNative
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.ArrayDeque
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Foreground Service hosting libxmrig.so directly via JNI inside the main app process
 * so Android OEM schedulers keep mining threads in the full `top-app` cpuset.
 */
class MinerForegroundService : Service() {

    companion object {
        private const val TAG = "MinerForegroundService"
        private const val CHANNEL_ID = "xmrig_miner_channel"
        private const val NOTIFICATION_ID = 1001
        private const val MAX_LOG_RING = 500
        private const val GUARDRAIL_POLL_MS = 5000L

        const val ACTION_AUTO_START = "io.xogin.xmrig.android.action.AUTO_START"
        const val ACTION_START_AUTO = ACTION_AUTO_START
        const val ACTION_PAUSE_TOGGLE = "io.xogin.xmrig.android.action.PAUSE_TOGGLE"
        const val ACTION_STOP = "io.xogin.xmrig.android.action.STOP"

        const val EXTRA_CONFIG_JSON = "extra_config_json"
        const val EXTRA_PROFILE_NAME = "extra_profile_name"
        const val EXTRA_ACQUIRE_WAKE_LOCK = "extra_acquire_wake_lock"
        const val EXTRA_GUARDRAIL_JSON = "extra_guardrail_json"
    }

    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val engineExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "xmrig-engine-thread").apply { isDaemon = false }
    }

    private val callbacks = RemoteCallbackList<IMinerCallback>()
    private val logLock = Any()
    private val recentPlainLogs = ArrayDeque<String>(MAX_LOG_RING)
    private val recentAnsiLogs = ArrayDeque<String>(MAX_LOG_RING)

    private val engineState = AtomicInteger(EngineState.IDLE.code)
    private val pauseReason = AtomicInteger(PauseReason.NONE.code)
    private val lastStatsJson = AtomicReference("")
    private val activeProfileName = AtomicReference("")

    @Volatile private var guardrails = GuardrailSettings()
    @Volatile private var userPaused = false
    @Volatile private var thermalPaused = false
    @Volatile private var isBenchmarkRun = false
    @Volatile private var benchSizeLabel = ""
    @Volatile private var benchAlgo = "rx/0"
    @Volatile private var benchRxMode = "light"
    @Volatile private var benchThreads = 0
    @Volatile private var benchResultDispatched = false
    @Volatile private var lastHashrate10s = 0.0
    @Volatile private var cachedCpuBrand = ""

    private var engineFuture: Future<*>? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var telemetryMonitor: DeviceTelemetryMonitor? = null
    private var lastNotifUpdateMs = 0L

    private val guardrailTicker = object : Runnable {
        override fun run() {
            if (isEngineActive()) {
                telemetryMonitor?.refresh()
                evaluateGuardrails()
                mainHandler.postDelayed(this, GUARDRAIL_POLL_MS)
            }
        }
    }

    private val nativeListener = object : XmrigNative.Listener {
        override fun onLog(timestampMs: Long, level: Int, ansiLine: String, plainLine: String) {
            synchronized(logLock) {
                if (recentPlainLogs.size >= MAX_LOG_RING) recentPlainLogs.removeFirst()
                if (recentAnsiLogs.size >= MAX_LOG_RING) recentAnsiLogs.removeFirst()
                recentPlainLogs.addLast(plainLine)
                recentAnsiLogs.addLast(ansiLine)
            }

            if (isBenchmarkRun && !benchResultDispatched) {
                val parsed = MinerStatsParser.parseBenchmarkFinishedLine(plainLine)
                if (parsed != null) {
                    benchResultDispatched = true
                    val brand = cachedCpuBrand.ifBlank {
                        MinerStatsParser.parseCpuInfoBrandAndAes(safeCpuInfoJson()).first
                    }
                    val hashVerified = when {
                        ansiLine.contains("\u001B[1;31m") -> false
                        ansiLine.contains("\u001B[1;32m") -> true
                        else -> !plainLine.contains("error", ignoreCase = true)
                    }
                    val record = BenchmarkRecord(
                        timestampMs = System.currentTimeMillis(),
                        sizeLabel = benchSizeLabel,
                        algo = benchAlgo,
                        rxMode = benchRxMode,
                        threads = benchThreads,
                        hashrateHps = parsed.hashrateHps,
                        durationSec = parsed.durationSec,
                        hashSum = parsed.hashSum,
                        cpuBrand = brand,
                        verified = hashVerified
                    )
                    val recordJson = json.encodeToString(record)
                    broadcastCallbacks { cb -> cb.onBenchmarkFinished(recordJson) }
                }
            }

            broadcastCallbacks { cb -> cb.onLog(timestampMs, level, ansiLine, plainLine) }
        }

        override fun onStatsJson(jsonStr: String) {
            lastStatsJson.set(jsonStr)
            val parsed = MinerStatsParser.parseSummary(jsonStr)
            lastHashrate10s = parsed.hashrate10s
            if (parsed.cpuBrand.isNotBlank()) {
                cachedCpuBrand = parsed.cpuBrand
            }
            if (isBenchmarkRun && parsed.cpuThreads > 0 && benchThreads == 0) {
                benchThreads = parsed.cpuThreads
            }

            val now = System.currentTimeMillis()
            if (now - lastNotifUpdateMs >= 2000L) {
                lastNotifUpdateMs = now
                updateNotification()
            }

            broadcastCallbacks { cb -> cb.onStatsJson(jsonStr) }
        }

        override fun onEngineStateChanged(state: Int, message: String) {
            engineState.set(state)
            if (state == EngineState.IDLE.code) {
                pauseReason.set(PauseReason.NONE.code)
                userPaused = false
                thermalPaused = false
                isBenchmarkRun = false
            }
            updateNotification()
            broadcastCallbacks { cb -> cb.onStateChanged(state, pauseReason.get(), message) }
        }
    }

    private val binder = object : IMinerService.Stub() {
        override fun registerCallback(callback: IMinerCallback?) {
            if (callback != null) {
                callbacks.register(callback)
            }
        }

        override fun unregisterCallback(callback: IMinerCallback?) {
            if (callback != null) {
                callbacks.unregister(callback)
            }
        }

        override fun startMining(
            configJson: String,
            profileName: String,
            acquireWakeLock: Boolean,
            guardrailJson: String
        ) {
            startMiningInternal(configJson, profileName, acquireWakeLock, guardrailJson)
        }

        override fun startBenchmark(
            sizeArg: String,
            algo: String,
            rxMode: String,
            threads: Int,
            cpuAffinityCsv: String,
            acquireWakeLock: Boolean
        ) {
            startBenchmarkInternal(sizeArg, algo, rxMode, threads, cpuAffinityCsv, acquireWakeLock)
        }

        override fun pauseMining() {
            userPaused = true
            this@MinerForegroundService.pauseReason.set(PauseReason.USER.code)
            XmrigNative.pause()
            updateNotification()
            broadcastCallbacks { cb ->
                cb.onStateChanged(EngineState.PAUSED.code, PauseReason.USER.code, "Paused by user")
            }
        }

        override fun resumeMining() {
            userPaused = false
            evaluateGuardrails(forceResumeIfClear = true)
        }

        override fun stopMining() {
            stopMiningInternal()
        }

        override fun updateGuardrails(guardrailJson: String) {
            parseGuardrails(guardrailJson)
            evaluateGuardrails()
        }

        override fun execCommand(command: Byte) {
            XmrigNative.execCommand(command)
        }

        override fun getEngineState(): Int = this@MinerForegroundService.engineState.get()
        override fun getPauseReason(): Int = this@MinerForegroundService.pauseReason.get()
        override fun getLastStatsJson(): String = this@MinerForegroundService.lastStatsJson.get()
        override fun getActiveProfileName(): String = this@MinerForegroundService.activeProfileName.get()
        override fun getCpuInfoJson(): String = safeCpuInfoJson()
        override fun getXmrigVersion(): String = runCatching { XmrigNative.getVersion() }.getOrDefault("6.27.0")

        override fun getRecentLogsPlain(): Array<String> = synchronized(logLock) {
            recentPlainLogs.toTypedArray()
        }

        override fun getRecentLogsAnsi(): Array<String> = synchronized(logLock) {
            recentAnsiLogs.toTypedArray()
        }
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        telemetryMonitor = DeviceTelemetryMonitor(this) {
            if (isEngineActive()) {
                evaluateGuardrails()
            }
        }.apply { start() }
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_AUTO_START -> {
                val cfg = intent.getStringExtra(EXTRA_CONFIG_JSON)
                val name = intent.getStringExtra(EXTRA_PROFILE_NAME).orEmpty()
                val wake = intent.getBooleanExtra(EXTRA_ACQUIRE_WAKE_LOCK, true)
                val guardJson = intent.getStringExtra(EXTRA_GUARDRAIL_JSON).orEmpty()
                if (!cfg.isNullOrBlank()) {
                    startMiningInternal(cfg, name, wake, guardJson)
                } else {
                    promoteToForeground()
                }
            }

            ACTION_PAUSE_TOGGLE -> {
                if (engineState.get() == EngineState.PAUSED.code) {
                    userPaused = false
                    evaluateGuardrails(forceResumeIfClear = true)
                } else if (engineState.get() == EngineState.RUNNING.code) {
                    userPaused = true
                    pauseReason.set(PauseReason.USER.code)
                    XmrigNative.pause()
                    updateNotification()
                    broadcastCallbacks { cb ->
                        cb.onStateChanged(EngineState.PAUSED.code, PauseReason.USER.code, "Paused by user")
                    }
                } else {
                    promoteToForeground()
                }
            }

            ACTION_STOP -> {
                stopMiningInternal()
            }

            else -> {
                // startForegroundService() with no action must still promote promptly.
                promoteToForeground()
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(guardrailTicker)
        telemetryMonitor?.stop()
        if (XmrigNative.isRunning()) {
            XmrigNative.stop()
        }
        releaseWakeLock()
        callbacks.kill()
        engineExecutor.shutdownNow()
        super.onDestroy()
    }

    private fun startMiningInternal(
        configJson: String,
        profileName: String,
        acquireWakeLock: Boolean,
        guardrailJson: String
    ) {
        if (XmrigNative.isRunning()) {
            Log.w(TAG, "Mining already active; ignoring duplicate start request")
            return
        }

        parseGuardrails(guardrailJson)
        activeProfileName.set(profileName)
        userPaused = false
        thermalPaused = false
        isBenchmarkRun = false
        lastHashrate10s = 0.0
        pauseReason.set(PauseReason.NONE.code)
        engineState.set(EngineState.STARTING.code)

        promoteToForeground()
        if (acquireWakeLock) {
            acquirePartialWakeLock()
        }

        val configFile = File(filesDir, "active_config.json")
        configFile.writeText(configJson, Charsets.UTF_8)

        mainHandler.removeCallbacks(guardrailTicker)
        mainHandler.postDelayed(guardrailTicker, GUARDRAIL_POLL_MS)

        engineFuture = engineExecutor.submit {
            val rc = runCatching {
                XmrigNative.start(
                    arrayOf("--config", configFile.absolutePath, "--no-title"),
                    nativeListener
                )
            }.onFailure { err ->
                Log.e(TAG, "Native XMRig start failed", err)
                engineState.set(EngineState.ERROR.code)
                broadcastCallbacks { cb ->
                    cb.onStateChanged(EngineState.ERROR.code, PauseReason.NONE.code, err.message ?: "Native error")
                }
            }.getOrDefault(-1)

            Log.i(TAG, "XMRig engine exited with code=$rc")
            onEngineThreadExited()
        }
    }

    private fun startBenchmarkInternal(
        sizeArg: String,
        algo: String,
        rxMode: String,
        threads: Int,
        cpuAffinityCsv: String,
        acquireWakeLock: Boolean
    ) {
        if (XmrigNative.isRunning()) {
            Log.w(TAG, "Engine already active; cannot launch benchmark")
            return
        }

        val coreIds = cpuAffinityCsv.split(',')
            .mapNotNull { it.trim().toIntOrNull() }
            .distinct()
            .sorted()

        activeProfileName.set("Benchmark $sizeArg ($algo)")
        userPaused = false
        thermalPaused = false
        isBenchmarkRun = true
        benchResultDispatched = false
        benchSizeLabel = sizeArg
        benchAlgo = algo
        benchRxMode = rxMode
        benchThreads = if (coreIds.isNotEmpty()) coreIds.size else threads
        lastHashrate10s = 0.0
        pauseReason.set(PauseReason.NONE.code)
        engineState.set(EngineState.STARTING.code)

        promoteToForeground()
        if (acquireWakeLock) {
            acquirePartialWakeLock()
        }

        val benchConfig = ConfigGenerator.generateBenchmarkConfigJson(
            rxMode = rxMode,
            coreIds = coreIds,
            sizeArg = sizeArg,
            algo = algo
        )
        val benchFile = File(filesDir, "bench_config.json")
        benchFile.writeText(benchConfig, Charsets.UTF_8)

        // Embed benchmark section in bench_config.json instead of CLI --bench so XMRig
        // does not override cpu.rx affinity or downgrade Android top-app thread priority.
        val args = mutableListOf(
            "--config", benchFile.absolutePath,
            "--no-title"
        )
        if (coreIds.isEmpty() && threads > 0) {
            args.add("-t")
            args.add(threads.toString())
        }

        engineFuture = engineExecutor.submit {
            val rc = runCatching {
                XmrigNative.start(args.toTypedArray(), nativeListener)
            }.onFailure { err ->
                Log.e(TAG, "Benchmark native run failed", err)
                engineState.set(EngineState.ERROR.code)
                broadcastCallbacks { cb ->
                    cb.onStateChanged(EngineState.ERROR.code, PauseReason.NONE.code, err.message ?: "Benchmark error")
                }
            }.getOrDefault(-1)

            Log.i(TAG, "XMRig benchmark exited with code=$rc")
            onEngineThreadExited()
        }
    }

    private fun stopMiningInternal() {
        mainHandler.removeCallbacks(guardrailTicker)
        if (XmrigNative.isRunning()) {
            engineState.set(EngineState.STOPPING.code)
            updateNotification()
            XmrigNative.stop()
            runCatching { engineFuture?.get(5, TimeUnit.SECONDS) }
        }
        onEngineThreadExited()
    }

    private fun onEngineThreadExited() {
        mainHandler.removeCallbacks(guardrailTicker)
        releaseWakeLock()
        engineState.set(EngineState.IDLE.code)
        pauseReason.set(PauseReason.NONE.code)
        lastHashrate10s = 0.0
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun evaluateGuardrails(forceResumeIfClear: Boolean = false) {
        if (!XmrigNative.isRunning()) {
            return
        }
        val state = engineState.get()
        if (state != EngineState.RUNNING.code && state != EngineState.PAUSED.code) {
            return
        }

        val snapshot = telemetryMonitor?.telemetry?.value ?: return
        // Keep the thermal hysteresis latch independent of a user pause.
        val thermalProbe = GuardrailEvaluator.evaluate(
            settings = guardrails,
            telemetry = snapshot,
            currentlyPausedByThermal = thermalPaused,
            currentlyPausedByUser = false
        )
        thermalPaused = (thermalProbe == PauseReason.THERMAL)
        val nextReason = if (userPaused) PauseReason.USER else thermalProbe

        val prevReason = PauseReason.fromCode(pauseReason.get())
        pauseReason.set(nextReason.code)

        if (nextReason != PauseReason.NONE) {
            if (state != EngineState.PAUSED.code || prevReason != nextReason) {
                XmrigNative.pause()
                updateNotification()
                broadcastCallbacks { cb ->
                    cb.onStateChanged(EngineState.PAUSED.code, nextReason.code, nextReason.name)
                }
            }
        } else if (state == EngineState.PAUSED.code || forceResumeIfClear) {
            XmrigNative.resume()
            updateNotification()
            broadcastCallbacks { cb ->
                cb.onStateChanged(EngineState.RUNNING.code, PauseReason.NONE.code, "Resumed")
            }
        }
    }

    private fun parseGuardrails(guardrailJson: String) {
        if (guardrailJson.isBlank()) return
        runCatching {
            guardrails = json.decodeFromString<GuardrailSettings>(guardrailJson)
        }
    }

    private fun isEngineActive(): Boolean {
        val st = engineState.get()
        return st == EngineState.STARTING.code ||
            st == EngineState.RUNNING.code ||
            st == EngineState.PAUSED.code
    }

    private fun safeCpuInfoJson(): String =
        runCatching { XmrigNative.getCpuInfoJson() }.getOrDefault("{}")

    private fun promoteToForeground() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            ServiceCompat.startForeground(
                this,
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun updateNotification() {
        if (!isEngineActive()) return
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.notify(NOTIFICATION_ID, buildNotification())
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val pauseToggleIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, MinerForegroundService::class.java).apply { action = ACTION_PAUSE_TOGGLE },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val stopIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, MinerForegroundService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val state = EngineState.fromCode(engineState.get())
        val profile = activeProfileName.get().ifBlank { getString(R.string.app_name) }
        val title = when (state) {
            EngineState.PAUSED -> getString(R.string.notif_title_paused, profile)
            EngineState.STARTING -> getString(R.string.notif_title_starting)
            else -> getString(R.string.notif_title_running, profile)
        }

        val tempC = telemetryMonitor?.telemetry?.value?.batteryTempC ?: 0f
        val reasonLabel = when (PauseReason.fromCode(pauseReason.get())) {
            PauseReason.NONE -> getString(R.string.pause_reason_none)
            PauseReason.USER -> getString(R.string.pause_reason_user)
            PauseReason.THERMAL -> getString(R.string.pause_reason_thermal)
            PauseReason.BATTERY_LOW -> getString(R.string.pause_reason_battery_low)
            PauseReason.NOT_CHARGING -> getString(R.string.pause_reason_not_charging)
            PauseReason.NO_WIFI -> getString(R.string.pause_reason_no_wifi)
        }

        val body = getString(
            R.string.notif_body_stats,
            String.format(Locale.US, "%.1f", lastHashrate10s),
            String.format(Locale.US, "%.1f", tempC),
            reasonLabel
        )

        val pauseLabel = if (state == EngineState.PAUSED) {
            getString(R.string.action_resume)
        } else {
            getString(R.string.action_pause)
        }

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_notification_miner)
            .setContentTitle(title)
            .setContentText(body)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openIntent)
            .addAction(0, pauseLabel, pauseToggleIntent)
            .addAction(0, getString(R.string.action_stop), stopIntent)
            .build()
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notif_channel_name),
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = getString(R.string.notif_channel_desc)
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    @Synchronized
    private fun acquirePartialWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "XMRigAndroid::MinerWakeLock").apply {
            setReferenceCounted(false)
            acquire()
        }
    }

    @Synchronized
    private fun releaseWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) {
                wakeLock?.release()
            }
        }
        wakeLock = null
    }

    private inline fun broadcastCallbacks(action: (IMinerCallback) -> Unit) {
        val count = callbacks.beginBroadcast()
        try {
            for (i in 0 until count) {
                runCatching { action(callbacks.getBroadcastItem(i)) }
            }
        } finally {
            callbacks.finishBroadcast()
        }
    }
}
