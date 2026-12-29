package io.xogin.xmrig.android

import io.xogin.xmrig.android.data.model.DeviceTelemetry
import io.xogin.xmrig.android.data.model.GuardrailSettings
import io.xogin.xmrig.android.data.model.PauseReason
import io.xogin.xmrig.android.hardware.GuardrailEvaluator
import org.junit.Assert.assertEquals
import org.junit.Test

class GuardrailEvaluatorTest {

    private val gib = 1024L * 1024L * 1024L

    private fun settings(
        thermalEnabled: Boolean = true,
        chargeOnly: Boolean = false,
        lowBatteryPauseEnabled: Boolean = true,
        wifiOnly: Boolean = false
    ) = GuardrailSettings(
        thermalEnabled = thermalEnabled,
        thermalPauseTempC = 42,
        thermalResumeTempC = 37,
        chargeOnly = chargeOnly,
        lowBatteryPauseEnabled = lowBatteryPauseEnabled,
        lowBatteryPercent = 20,
        wifiOnly = wifiOnly
    )

    private fun telemetry(
        tempC: Float = 34f,
        batteryPercent: Int = 80,
        isCharging: Boolean = true,
        isWifiConnected: Boolean = true,
        thermalStatus: Int = 0
    ) = DeviceTelemetry(
        batteryTempC = tempC,
        batteryPercent = batteryPercent,
        isCharging = isCharging,
        isWifiConnected = isWifiConnected,
        thermalStatus = thermalStatus,
        totalRamBytes = 8 * gib,
        availRamBytes = 4 * gib
    )

    @Test
    fun healthyDevice_returnsNone() {
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(settings(), telemetry(), false, false)
        )
    }

    @Test
    fun userPause_takesPrecedenceOverEveryGuardrail() {
        val hotLowBatteryNoWifiNoCharge = telemetry(
            tempC = 60f,
            batteryPercent = 5,
            isCharging = false,
            isWifiConnected = false,
            thermalStatus = 4
        )
        val allRules = settings(chargeOnly = true, wifiOnly = true)
        assertEquals(
            PauseReason.USER,
            GuardrailEvaluator.evaluate(allRules, hotLowBatteryNoWifiNoCharge, true, true)
        )
    }

    @Test
    fun thermalGuardrail_pausesAtTemperatureOrSevereStatus() {
        assertEquals(
            PauseReason.THERMAL,
            GuardrailEvaluator.evaluate(settings(), telemetry(tempC = 42f), false, false)
        )
        assertEquals(
            PauseReason.THERMAL,
            GuardrailEvaluator.evaluate(settings(), telemetry(tempC = 45f), false, false)
        )
        assertEquals(
            PauseReason.THERMAL,
            GuardrailEvaluator.evaluate(settings(), telemetry(tempC = 30f, thermalStatus = 3), false, false)
        )
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(settings(), telemetry(tempC = 41.9f, thermalStatus = 2), false, false)
        )
    }

    @Test
    fun thermalHysteresis_staysPausedUntilBothTempAndStatusDrop() {
        // Above resume temp -> stay paused even though below pause threshold.
        assertEquals(
            PauseReason.THERMAL,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(tempC = 39f, thermalStatus = 0),
                currentlyPausedByThermal = true,
                currentlyPausedByUser = false
            )
        )
        // Temp at resume threshold but thermal status still severe -> stay paused.
        assertEquals(
            PauseReason.THERMAL,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(tempC = 37f, thermalStatus = 3),
                currentlyPausedByThermal = true,
                currentlyPausedByUser = false
            )
        )
        // Temp above resume threshold even with moderate status -> stay paused.
        assertEquals(
            PauseReason.THERMAL,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(tempC = 37.1f, thermalStatus = 2),
                currentlyPausedByThermal = true,
                currentlyPausedByUser = false
            )
        )
        // Both at/below resume boundaries -> clear.
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(tempC = 37f, thermalStatus = 2),
                currentlyPausedByThermal = true,
                currentlyPausedByUser = false
            )
        )
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(tempC = 36.5f, thermalStatus = 0),
                currentlyPausedByThermal = true,
                currentlyPausedByUser = false
            )
        )
    }

    @Test
    fun thermalDisabled_neverPausesForHeat() {
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(thermalEnabled = false),
                telemetry(tempC = 80f, thermalStatus = 5),
                currentlyPausedByThermal = false,
                currentlyPausedByUser = false
            )
        )
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(thermalEnabled = false),
                telemetry(tempC = 80f, thermalStatus = 5),
                currentlyPausedByThermal = true,
                currentlyPausedByUser = false
            )
        )
    }

    @Test
    fun chargeOnly_pausesWhenUnplugged() {
        assertEquals(
            PauseReason.NOT_CHARGING,
            GuardrailEvaluator.evaluate(
                settings(chargeOnly = true),
                telemetry(isCharging = false),
                false,
                false
            )
        )
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(chargeOnly = true),
                telemetry(isCharging = true),
                false,
                false
            )
        )
    }

    @Test
    fun lowBattery_pausesAtOrBelowThresholdOnlyWhenNotCharging() {
        assertEquals(
            PauseReason.BATTERY_LOW,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(batteryPercent = 20, isCharging = false),
                false,
                false
            )
        )
        assertEquals(
            PauseReason.BATTERY_LOW,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(batteryPercent = 10, isCharging = false),
                false,
                false
            )
        )
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(batteryPercent = 21, isCharging = false),
                false,
                false
            )
        )
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(),
                telemetry(batteryPercent = 10, isCharging = true),
                false,
                false
            )
        )
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(lowBatteryPauseEnabled = false),
                telemetry(batteryPercent = 5, isCharging = false),
                false,
                false
            )
        )
    }

    @Test
    fun wifiOnly_pausesWhenNotOnWifi() {
        assertEquals(
            PauseReason.NO_WIFI,
            GuardrailEvaluator.evaluate(
                settings(wifiOnly = true),
                telemetry(isWifiConnected = false),
                false,
                false
            )
        )
        assertEquals(
            PauseReason.NONE,
            GuardrailEvaluator.evaluate(
                settings(wifiOnly = true),
                telemetry(isWifiConnected = true),
                false,
                false
            )
        )
    }

    @Test
    fun priorityOrder_thermalThenNotChargingThenBatteryThenWifi() {
        val allRules = settings(chargeOnly = true, wifiOnly = true)
        val worst = telemetry(
            tempC = 50f,
            batteryPercent = 5,
            isCharging = false,
            isWifiConnected = false
        )
        assertEquals(
            PauseReason.THERMAL,
            GuardrailEvaluator.evaluate(allRules, worst, false, false)
        )

        val noChargeOrBatteryOrWifi = worst.copy(batteryTempC = 30f)
        assertEquals(
            PauseReason.NOT_CHARGING,
            GuardrailEvaluator.evaluate(allRules, noChargeOrBatteryOrWifi, false, false)
        )

        val chargeOnlyOff = allRules.copy(chargeOnly = false)
        assertEquals(
            PauseReason.BATTERY_LOW,
            GuardrailEvaluator.evaluate(chargeOnlyOff, noChargeOrBatteryOrWifi, false, false)
        )

        val lowBatteryOff = chargeOnlyOff.copy(lowBatteryPauseEnabled = false)
        assertEquals(
            PauseReason.NO_WIFI,
            GuardrailEvaluator.evaluate(lowBatteryOff, noChargeOrBatteryOrWifi, false, false)
        )
    }
}
