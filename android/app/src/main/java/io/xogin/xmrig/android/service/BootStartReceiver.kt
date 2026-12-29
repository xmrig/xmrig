package io.xogin.xmrig.android.service

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import androidx.core.content.ContextCompat
import io.xogin.xmrig.android.data.config.ConfigGenerator
import io.xogin.xmrig.android.data.local.AppDatabase
import io.xogin.xmrig.android.data.local.ProfileRepository
import io.xogin.xmrig.android.data.local.SettingsRepository
import io.xogin.xmrig.android.hardware.CpuTopologyDetector
import io.xogin.xmrig.android.hardware.DeviceTelemetryMonitor
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

class BootStartReceiver : BroadcastReceiver() {

    companion object {
        private const val TAG = "BootStartReceiver"
        private val json = Json { encodeDefaults = true }
    }

    override fun onReceive(context: Context, intent: Intent?) {
        val action = intent?.action ?: return
        if (action != Intent.ACTION_BOOT_COMPLETED && action != Intent.ACTION_LOCKED_BOOT_COMPLETED) {
            return
        }

        val pendingResult = goAsync()
        CoroutineScope(SupervisorJob() + Dispatchers.IO).launch {
            try {
                val settingsRepo = SettingsRepository(context.applicationContext)
                val settings = settingsRepo.getSettingsOnce()
                if (!settings.guardrails.bootAutoStart) {
                    return@launch
                }

                val profileRepo = ProfileRepository(AppDatabase.getInstance(context).profileDao())
                val activeId = settings.activeProfileId
                val profile = (activeId?.let { profileRepo.getById(it) }
                    ?: profileRepo.getAllOnce().firstOrNull()) ?: return@launch

                val hasStartableConfig = if (profile.isRawMode) {
                    profile.rawConfigJson.isNotBlank() &&
                        ConfigGenerator.validateRawJson(profile.rawConfigJson).isSuccess
                } else {
                    profile.primaryPool.user.isNotBlank()
                }
                if (!hasStartableConfig) {
                    Log.w(TAG, "Skipping boot auto-start: active profile is not configured")
                    return@launch
                }

                val topology = CpuTopologyDetector.default()
                val (totalRam, availRam) = DeviceTelemetryMonitor.readMemoryPair(context)
                val configJson = ConfigGenerator.generateConfigJson(
                    profile = profile,
                    httpApi = settings.httpApi,
                    topology = topology,
                    totalRamBytes = totalRam,
                    availRamBytes = availRam
                )

                val guardrailJson = json.encodeToString(settings.guardrails)
                val serviceIntent = Intent(context.applicationContext, MinerForegroundService::class.java).apply {
                    setAction(MinerForegroundService.ACTION_AUTO_START)
                    putExtra(MinerForegroundService.EXTRA_CONFIG_JSON, configJson)
                    putExtra(MinerForegroundService.EXTRA_PROFILE_NAME, profile.name)
                    putExtra(MinerForegroundService.EXTRA_ACQUIRE_WAKE_LOCK, settings.guardrails.acquireWakeLock)
                    putExtra(MinerForegroundService.EXTRA_GUARDRAIL_JSON, guardrailJson)
                }
                ContextCompat.startForegroundService(context.applicationContext, serviceIntent)
                Log.i(TAG, "Auto-started XMRig profile '${profile.name}' after boot")
            } catch (t: Throwable) {
                Log.w(TAG, "Boot auto-start skipped due to error (user may still be locked)", t)
            } finally {
                pendingResult.finish()
            }
        }
    }
}
