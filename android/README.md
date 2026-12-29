# XMRig Android (`io.xogin.xmrig.android`)

Native Android application port of **XMRig v6.27.0** (zero Termux / shell wrapper dependency).

## Architecture Highlights

- **True Native NDK JNI Integration**: Compiles XMRig v6.27.0 core as a static library linked with static `libuv 1.53.0` and `LibreSSL 4.2.1` (TLS 1.3) into a self-contained `libxmrig.so` (`arm64-v8a`, 16 KB ELF page-aligned, `-O3 -funroll-loops -fmerge-all-constants`, `WITH_SECURE_JIT=OFF` for zero per-hash `mprotect` TLB shootdowns, `donate-level = 0`).
- **Main-Process `top-app` Foreground Service**: Runs `MinerForegroundService` inside the main app process so Android OEM schedulers (OriginOS, HyperOS, ColorOS, etc.) keep mining worker threads in the full `top-app` cpuset instead of throttling Prime/X4 cores in background/foreground-service cpusets, with persistent live notification controls (`Pause / Resume / Stop`).
- **Mobile-First Hardware Adaptation**:
  - Automatic RandomX `fast` (~2.1 GB) vs `light` (~256 MB) memory selection based on live device RAM (with manual override).
  - Automatic `big.LITTLE` / Prime+Perf+Efficiency CPU cluster detection via sysfs with Eco / Balanced / Max presets and visual per-core affinity checkboxes.
  - Thermal hysteresis auto-pause/resume (battery temp + Android 10+ `PowerManager.ThermalStatus`), charge-only, low-battery pause, Wi-Fi-only, Partial WakeLock, optional Boot auto-start, and optional LAN HTTP API.
- **Modern Jetpack Compose (Material 3) UI**:
  - Real-time Canvas hashrate chart, dual-mode Form + raw `config.json` profiles with failover pools, live ANSI-colored native log stream (`ILogBackend`), and English/Chinese bilingual UI.
  - Built-in **RandomX Benchmark Suite** (`250K / 500K / 1M` with official XMRig hash verification, independent default `MAX` all-core & `AUTO/FAST/LIGHT` mode selectors, live progress & ETA panel, and a RandomX `rx/0` performance reference ladder).

## Local Build Prerequisites

- JDK 21 (`JAVA_HOME` configured)
- Python 3.10+
- Android SDK 35 (`platforms;android-35`, `build-tools;35.0.1`), NDK `28.2.13676358`, CMake `3.31.6`

## Quick Start

1. Build native static dependencies (`libuv` + `LibreSSL`) for `arm64-v8a`:
   ```bash
   python android/scripts/build_deps.py --abi arm64-v8a
   ```
   *(Optional: pass `--abi arm64-v8a x86_64` and Gradle `-PincludeX86_64=true` to also run on an `x86_64` Android Emulator.)*

2. Run JVM unit tests and build APKs:
   ```bash
   cd android
   ./gradlew :app:testDebugUnitTest :app:assembleDebug :app:assembleRelease
   ```
   *(On Windows PowerShell use `.\gradlew.bat`.)*

3. Install on a connected Android 8.0+ (`arm64-v8a`) device:
   ```bash
   adb install -r android/app/build/outputs/apk/release/app-release.apk
   ```

## Release Signing (Optional)

Set the following environment variables before running `:app:assembleRelease`:
- `ANDROID_KEYSTORE_PATH`
- `ANDROID_KEYSTORE_PASSWORD`
- `ANDROID_KEY_ALIAS`
- `ANDROID_KEY_PASSWORD`

If unset, Release builds fall back to the local debug signing key for convenient sideload testing.

## JNI Shared Library Integration (`libxmrig.so`)

If you want to embed the prebuilt `libxmrig.so` (`arm64-v8a`) directly in another Android app, see **[`doc/ANDROID_JNI.md`](../doc/ANDROID_JNI.md)** for the complete exported JNI symbol table, callback contract, ProGuard rules, and Kotlin/Java usage examples.

## License

Licensed under **GPL-3.0**, matching upstream [XMRig](https://github.com/xmrig/xmrig).
