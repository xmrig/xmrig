package io.xogin.xmrig.android.hardware

import android.app.ActivityManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import io.xogin.xmrig.android.data.model.DeviceTelemetry
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Monitors live battery temperature, charge status, Wi-Fi state, Android 10+ ThermalStatus,
 * and system RAM metrics. Safe to instantiate in both `:app` and `:miner` processes.
 */
class DeviceTelemetryMonitor(
    context: Context,
    private val onTelemetryChanged: ((DeviceTelemetry) -> Unit)? = null
) {
    private val appContext = context.applicationContext
    private val powerManager = appContext.getSystemService(Context.POWER_SERVICE) as PowerManager
    private val activityManager = appContext.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
    private val connectivityManager = appContext.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager

    private val _telemetry = MutableStateFlow(readSnapshot())
    val telemetry: StateFlow<DeviceTelemetry> = _telemetry.asStateFlow()

    private var started = false
    private var thermalListener: Any? = null

    private val batteryReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            refresh(intent)
        }
    }

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) { refresh() }
        override fun onLost(network: Network) { refresh() }
        override fun onCapabilitiesChanged(network: Network, networkCapabilities: NetworkCapabilities) { refresh() }
    }

    fun start() {
        if (started) return
        started = true

        val stickyBattery = appContext.registerReceiver(
            batteryReceiver,
            IntentFilter(Intent.ACTION_BATTERY_CHANGED)
        )
        refresh(stickyBattery)

        runCatching {
            val request = NetworkRequest.Builder()
                .addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
                .build()
            connectivityManager.registerNetworkCallback(request, networkCallback)
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching {
                val listener = PowerManager.OnThermalStatusChangedListener { refresh() }
                powerManager.addThermalStatusListener(listener)
                thermalListener = listener
            }
        }
    }

    fun stop() {
        if (!started) return
        started = false
        runCatching { appContext.unregisterReceiver(batteryReceiver) }
        runCatching { connectivityManager.unregisterNetworkCallback(networkCallback) }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val listener = thermalListener as? PowerManager.OnThermalStatusChangedListener
            if (listener != null) {
                runCatching { powerManager.removeThermalStatusListener(listener) }
            }
            thermalListener = null
        }
    }

    fun refresh(batteryIntent: Intent? = null): DeviceTelemetry {
        val snap = readSnapshot(batteryIntent)
        _telemetry.value = snap
        onTelemetryChanged?.invoke(snap)
        return snap
    }

    fun readSnapshot(batteryIntent: Intent? = null): DeviceTelemetry {
        val intent = batteryIntent ?: runCatching {
            appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()

        val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 300) ?: 300
        val batteryTempC = tempTenths / 10f

        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, 100) ?: 100
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100)?.coerceAtLeast(1) ?: 100
        val batteryPct = ((level * 100) / scale).coerceIn(0, 100)

        val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val plugged = intent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
        val isCharging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL ||
            plugged != 0

        val activeNet = connectivityManager.activeNetwork
        val caps = activeNet?.let { connectivityManager.getNetworkCapabilities(it) }
        val isWifi = caps?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true ||
            caps?.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) == true

        val thermalStatus = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching { powerManager.currentThermalStatus }.getOrDefault(0)
        } else {
            0
        }

        val memInfo = ActivityManager.MemoryInfo()
        activityManager.getMemoryInfo(memInfo)

        return DeviceTelemetry(
            batteryTempC = batteryTempC,
            batteryPercent = batteryPct,
            isCharging = isCharging,
            isWifiConnected = isWifi,
            thermalStatus = thermalStatus,
            totalRamBytes = memInfo.totalMem,
            availRamBytes = memInfo.availMem
        )
    }

    companion object {
        fun readMemoryPair(context: Context): Pair<Long, Long> {
            val am = context.applicationContext.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val info = ActivityManager.MemoryInfo()
            am.getMemoryInfo(info)
            return info.totalMem to info.availMem
        }
    }
}
