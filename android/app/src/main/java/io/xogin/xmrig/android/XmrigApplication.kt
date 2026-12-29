package io.xogin.xmrig.android

import android.app.Application
import android.os.Build
import io.xogin.xmrig.android.data.local.AppDatabase
import io.xogin.xmrig.android.data.local.BenchmarkRepository
import io.xogin.xmrig.android.data.local.ProfileRepository
import io.xogin.xmrig.android.data.local.SettingsRepository
import io.xogin.xmrig.android.hardware.CpuTopology
import io.xogin.xmrig.android.hardware.CpuTopologyDetector
import io.xogin.xmrig.android.hardware.DeviceTelemetryMonitor
import io.xogin.xmrig.android.service.MinerServiceClient

class XmrigApplication : Application() {

    lateinit var database: AppDatabase
        private set
    lateinit var profileRepository: ProfileRepository
        private set
    lateinit var benchmarkRepository: BenchmarkRepository
        private set
    lateinit var settingsRepository: SettingsRepository
        private set
    lateinit var cpuTopology: CpuTopology
        private set
    lateinit var serviceClient: MinerServiceClient
        private set
    lateinit var telemetryMonitor: DeviceTelemetryMonitor
        private set

    override fun onCreate() {
        super.onCreate()
        if (isMinerProcess()) {
            return
        }

        database = AppDatabase.getInstance(this)
        profileRepository = ProfileRepository(database.profileDao())
        benchmarkRepository = BenchmarkRepository(database.benchmarkDao())
        settingsRepository = SettingsRepository(this)
        cpuTopology = CpuTopologyDetector.default()
        serviceClient = MinerServiceClient(this).apply { bind() }
        telemetryMonitor = DeviceTelemetryMonitor(this).apply { start() }
    }

    private fun isMinerProcess(): Boolean {
        val processName = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            getProcessName()
        } else {
            ""
        }
        return processName.endsWith(":miner")
    }
}
