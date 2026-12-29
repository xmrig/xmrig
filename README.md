# XMRig Android

[![GitHub Release](https://img.shields.io/github/v/release/KD-xiong/xmrig?include_prereleases&label=Release)](https://github.com/KD-xiong/xmrig/releases)
[![GitHub Downloads](https://img.shields.io/github/downloads/KD-xiong/xmrig/total?label=Downloads)](https://github.com/KD-xiong/xmrig/releases)
[![Android CI](https://github.com/KD-xiong/xmrig/actions/workflows/android.yml/badge.svg?branch=android)](https://github.com/KD-xiong/xmrig/actions/workflows/android.yml)
[![License: GPL-3.0](https://img.shields.io/github/license/KD-xiong/xmrig)](LICENSE)

**True native Android application port of upstream [XMRig v6.27.0](https://github.com/xmrig/xmrig)** (`io.xogin.xmrig.android`) — standalone APK built with Android NDK JNI and Jetpack Compose (Material 3), with **zero Termux or shell-wrapper dependency** and **0% donate level**.

**基于上游 [XMRig v6.27.0](https://github.com/xmrig/xmrig) 移植的纯原生 Android 应用**（无 Termux / 无命令行外壳依赖，默认及引擎捐赠率已调为 **0%**）。

---

## Download / 下载安装

- **Latest Release APK (`arm64-v8a`, Android 8.0+ / API 26+)**: [GitHub Releases](https://github.com/KD-xiong/xmrig/releases)
- **Prebuilt JNI Shared Library (`libxmrig.so`, `arm64-v8a`)**: Also published in [GitHub Releases](https://github.com/KD-xiong/xmrig/releases) — see **[`doc/ANDROID_JNI.md`](doc/ANDROID_JNI.md)** for the full exported JNI symbol list and Kotlin/Java integration guide.
- Verify the downloaded files against the accompanying `.sha256` checksum files before use.

---

## Highlights / 核心特性

### Native Engine / 原生引擎与性能优化
- **Direct NDK JNI Integration (`libxmrig.so`)**: Compiles upstream XMRig `v6.27.0` core as a static library linked with static **`libuv 1.53.0`** and **`LibreSSL 4.2.1`** (TLS 1.3), 16 KB ELF page-aligned for Android 15+.
- **Full CPU Algorithm Support**: RandomX (`rx/0`, `rx/wow`, etc.), CryptoNight family, Argon2, and GhostRider.
- **0% Donate Level**: `kDefaultDonateLevel = 0` and `kMinimumDonateLevel = 0`, enforced in both form-generated and raw `config.json` profiles.
- **Mobile Performance Optimizations**:
  - Built with `-O3 -funroll-loops -fmerge-all-constants` and `WITH_SECURE_JIT=OFF` (eliminating per-hash kernel `mprotect` TLB shootdowns on ARM64 Android).
  - Main-process `top-app` `MinerForegroundService` so OEM schedulers (OriginOS, HyperOS, ColorOS, etc.) keep worker threads on full Prime/X4 cores instead of throttling them in background cpusets.

### Hardware Adaptation & Guardrails / 移动端硬件适配与保护
- **Smart RandomX Memory Mode**: Automatically chooses **`FAST` (~2.1 GB dataset)** when RAM permits (`>= 6 GB` total and `>= 2.6 GB` available) or **`LIGHT` (~256 MB)** otherwise, with manual override.
- **big.LITTLE Topology & Core Affinity**: Reads sysfs CPU frequency clusters (`PRIME` / `PERFORMANCE` / `EFFICIENCY`) with one-tap `ECO` / `BALANCED` / `MAX` presets and per-core checkboxes.
- **Thermal & Power Guardrails**: Hysteresis battery temperature pause/resume + Android 10+ `PowerManager.ThermalStatus`, charge-only mode, low-battery pause, Wi-Fi-only mode, Partial WakeLock, optional Boot auto-start, and optional LAN HTTP API.

### Modern UI & Benchmark / 现代化界面与跑分
- **Jetpack Compose (Material 3)** with Dark / Light / System themes and **English / 简体中文** bilingual UI:
  - **Dashboard / 总览**: Live 10s / 60s / 15m / peak hashrate, real-time Canvas sparkline chart, shares, difficulty, RAM, and temperature telemetry.
  - **Profiles / 配置**: Multi-profile Room storage, built-in pool templates, failover pools, and dual-mode **Form ↔ Raw `config.json`** editor with import/export.
  - **Logs / 日志**: Live ANSI-colored native XMRig log stream (`ILogBackend`) with level filter, keyword search, copy, and `'h'` hashrate dump.
  - **Benchmark & Settings / 跑分与设置**: Independent RandomX **`250K` / `500K` / `1M`** verified benchmarks (defaulting to full-core `MAX`), live progress & ETA panel, and a built-in **RandomX (`rx/0`) Performance Reference Ladder** to gauge your device against mobile and desktop CPUs.

---

## Build from Source / 从源码构建

See **[`android/README.md`](android/README.md)** for full prerequisites, local build commands, emulator `x86_64` option, and release signing instructions.

```bash
# 1. Build static native dependencies (libuv 1.53.0 + LibreSSL 4.2.1) for arm64-v8a
python android/scripts/build_deps.py --abi arm64-v8a

# 2. Run JVM unit tests and build Debug & Release APKs
cd android
./gradlew :app:testDebugUnitTest :app:assembleDebug :app:assembleRelease
```

---

## Upstream XMRig Compatibility / 上游兼容说明

Desktop XMRig builds (Windows, Linux, macOS, FreeBSD) remain intact on `master` and with only minimal upstream changes on `android`:
- `CMakeLists.txt` & `cmake/OpenSSL.cmake`: optional `XMRIG_BUILD_STATIC_LIB` target and Android NDK static dependency hooks.
- `src/donate.h`: default & minimum donate level set to `0`.
- `src/base/api/Api.h`: expose `Api::exec` for zero-TCP in-process `/2/summary` snapshots.
- `src/crypto/randomx/jit_compiler_a64_static.S`: `.hidden` visibility for AArch64 LUT symbol in `-shared` builds.
- `src/crypto/common/VirtualMemory.cpp`: reset `pool = nullptr` in `VirtualMemory::destroy()` for clean repeated in-process start/stop cycles.

---

## Credits & License / 致谢与开源协议

- Upstream engine by **[XMRig](https://github.com/xmrig/xmrig)** (`xmrig`, `SChernykh`, and contributors).
- Licensed under the **GNU General Public License v3.0 ([GPL-3.0](LICENSE))**.
