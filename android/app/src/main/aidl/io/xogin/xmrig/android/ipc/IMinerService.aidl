package io.xogin.xmrig.android.ipc;

import io.xogin.xmrig.android.ipc.IMinerCallback;

interface IMinerService {
    void registerCallback(IMinerCallback callback);
    void unregisterCallback(IMinerCallback callback);
    void startMining(String configJson, String profileName, boolean acquireWakeLock, String guardrailJson);
    void startBenchmark(String sizeArg, String algo, String rxMode, int threads, String cpuAffinityCsv, boolean acquireWakeLock);
    void pauseMining();
    void resumeMining();
    void stopMining();
    void updateGuardrails(String guardrailJson);
    void execCommand(byte command);
    int getEngineState();
    int getPauseReason();
    String getLastStatsJson();
    String getActiveProfileName();
    String getCpuInfoJson();
    String getXmrigVersion();
    String[] getRecentLogsPlain();
    String[] getRecentLogsAnsi();
}
