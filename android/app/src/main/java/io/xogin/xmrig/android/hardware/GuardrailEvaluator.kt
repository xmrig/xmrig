package io.xogin.xmrig.android.hardware

import io.xogin.xmrig.android.data.model.DeviceTelemetry
import io.xogin.xmrig.android.data.model.GuardrailSettings
import io.xogin.xmrig.android.data.model.PauseReason

/**
 * Pure state/stateless guardrail decision engine.
 *
 * The only state is the hysteresis bit supplied by the caller
 * ([currentlyPausedByThermal]) and the user pause bit
 * ([currentlyPausedByUser]); no Android framework classes are referenced so
 * the evaluator can be unit tested on a plain JVM.
 */
object GuardrailEvaluator {
    // Mirror of PowerManager thermal status constants (API 29+).
    // Kept as literals so unit tests do not need Android framework stubs.
    private const val THERMAL_STATUS_NONE = 0
    private const val THERMAL_STATUS_LIGHT = 1
    private const val THERMAL_STATUS_MODERATE = 2
    private const val THERMAL_STATUS_SEVERE = 3
    private const val THERMAL_STATUS_CRITICAL = 4
    private const val THERMAL_STATUS_EMERGENCY = 5
    private const val THERMAL_STATUS_SHUTDOWN = 6

    fun evaluate(
        settings: GuardrailSettings,
        telemetry: DeviceTelemetry,
        currentlyPausedByThermal: Boolean,
        currentlyPausedByUser: Boolean
    ): PauseReason {
        // 1. User pause always wins.
        if (currentlyPausedByUser) {
            return PauseReason.USER
        }

        // 2. Thermal guardrail with hysteresis.
        if (settings.thermalEnabled) {
            if (currentlyPausedByThermal) {
                val resumed = telemetry.batteryTempC <= settings.thermalResumeTempC &&
                    telemetry.thermalStatus <= THERMAL_STATUS_MODERATE
                if (!resumed) {
                    return PauseReason.THERMAL
                }
            } else {
                val shouldPause = telemetry.batteryTempC >= settings.thermalPauseTempC ||
                    telemetry.thermalStatus >= THERMAL_STATUS_SEVERE
                if (shouldPause) {
                    return PauseReason.THERMAL
                }
            }
        }

        // 3. Charge-only mode.
        if (settings.chargeOnly && !telemetry.isCharging) {
            return PauseReason.NOT_CHARGING
        }

        // 4. Low battery pause (not applied while charging).
        if (settings.lowBatteryPauseEnabled &&
            !telemetry.isCharging &&
            telemetry.batteryPercent <= settings.lowBatteryPercent
        ) {
            return PauseReason.BATTERY_LOW
        }

        // 5. Wi-Fi-only mode.
        if (settings.wifiOnly && !telemetry.isWifiConnected) {
            return PauseReason.NO_WIFI
        }

        return PauseReason.NONE
    }
}
