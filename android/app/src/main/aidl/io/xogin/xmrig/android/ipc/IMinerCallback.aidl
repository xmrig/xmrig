package io.xogin.xmrig.android.ipc;

oneway interface IMinerCallback {
    void onLog(long timestampMs, int level, String ansiLine, String plainLine);
    void onStatsJson(String summaryJson);
    void onStateChanged(int engineState, int pauseReason, String message);
    void onBenchmarkFinished(String resultJson);
}
