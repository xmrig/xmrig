package io.xogin.xmrig.android.nativeengine

object XmrigNative {
    const val STATE_IDLE = 0
    const val STATE_STARTING = 1
    const val STATE_RUNNING = 2
    const val STATE_PAUSED = 3
    const val STATE_STOPPING = 4
    const val STATE_ERROR = 5

    init {
        System.loadLibrary("xmrig")
    }

    interface Listener {
        fun onLog(timestampMs: Long, level: Int, ansiLine: String, plainLine: String)
        fun onStatsJson(json: String)
        fun onEngineStateChanged(state: Int, message: String)
    }

    external fun getVersion(): String
    external fun getCpuInfoJson(): String
    external fun isRunning(): Boolean
    external fun start(args: Array<String>, listener: Listener): Int
    external fun pause()
    external fun resume()
    external fun stop()
    external fun execCommand(command: Byte)
}
