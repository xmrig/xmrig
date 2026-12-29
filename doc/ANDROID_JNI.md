# XMRig Android JNI Shared Library Guide (`libxmrig.so`)

本文档详细介绍预编译产物 **`libxmrig.so`**（基于上游 XMRig `v6.27.0`）的二进制规格、导出的全部 JNI 函数签名、回调契约、Kotlin / Java 集成示例、混淆配置与性能注意事项，方便其他 Android 开发者直接将 XMRig 原生引擎集成到自己的应用中。

---

## 1. 二进制规格 / Binary Specifications

可以从 [GitHub Releases](https://github.com/KD-xiong/xmrig/releases) 直接下载预编译的 `libxmrig-v1.0.0-xmrig6.27.0-arm64-v8a.so`（以及 `.sha256` 校验文件），或从 Release APK 的 `lib/arm64-v8a/libxmrig.so` 中提取。

| 属性 | 说明 |
| :--- | :--- |
| **SONAME** | `libxmrig.so` |
| **架构 (ABI)** | `arm64-v8a`（64 位 ARMv8-A / AArch64） |
| **最低 Android 版本** | Android 8.0 (`minSdk 26`) |
| **16 KB 页对齐** | 已启用（`-Wl,-z,max-page-size=16384`，所有 3 个 `LOAD` 段均为 `0x4000`，兼容 Android 15+） |
| **内置静态依赖** | `xmrig_core` (v6.27.0) + `libuv 1.53.0` + `LibreSSL 4.2.1` (TLS 1.3) + `libc++_static` |
| **系统动态依赖 (`NEEDED`)** | 仅 5 个 Android 系统库：`libandroid.so`、`liblog.so`、`libdl.so`、`libm.so`、`libc.so`（零外部 `.so` 依赖） |
| **引擎默认配置** | 全 CPU 算法（RandomX / CryptoNight / Argon2 / GhostRider）、TLS、HTTP API、Benchmark、`WITH_SECURE_JIT=OFF`、`-O3`、**捐赠率 `donate-level = 0`** |
| **开源协议** | GNU GPL-3.0 |

---

## 2. 导出函数与 JNI 符号清单 / Exported JNI Symbols

`libxmrig.so` 开启了 `-fvisibility=hidden -Wl,-Bsymbolic -Wl,--exclude-libs,ALL`，**仅导出以下 9 个符号**（通过 `llvm-nm -D --defined-only libxmrig.so` 验证）：

```text
T JNI_OnLoad
T Java_io_xogin_xmrig_android_nativeengine_XmrigNative_getVersion
T Java_io_xogin_xmrig_android_nativeengine_XmrigNative_getCpuInfoJson
T Java_io_xogin_xmrig_android_nativeengine_XmrigNative_isRunning
T Java_io_xogin_xmrig_android_nativeengine_XmrigNative_start
T Java_io_xogin_xmrig_android_nativeengine_XmrigNative_pause
T Java_io_xogin_xmrig_android_nativeengine_XmrigNative_resume
T Java_io_xogin_xmrig_android_nativeengine_XmrigNative_stop
T Java_io_xogin_xmrig_android_nativeengine_XmrigNative_execCommand
```

> **重要提示（静态 JNI 命名绑定）**：
> `libxmrig.so` 使用标准 JNI 静态符号命名规则（而非 `RegisterNatives` 动态注册）。如果你直接使用预编译的 `libxmrig.so`，你的桥接类**必须位于以下完全一致的包名与类名中**：
> - 包名：`io.xogin.xmrig.android.nativeengine`
> - 类/对象名：`XmrigNative`
>
> 如果需要修改包名，请修改 [xmrig_jni.cpp](../android/app/src/main/cpp/xmrig_jni.cpp) 中的函数前缀后重新编译。

### 2.1 函数签名与行为详解

| 函数名 | JNI 签名 | 线程安全性 | 返回值 / 说明 |
| :--- | :--- | :--- | :--- |
| `JNI_OnLoad` | *(JVM 自动调用)* | JVM 保证 | 缓存 `JavaVM*` 并注册 `pthread_key`，确保所有 native / libuv 线程退出时自动调用 `DetachCurrentThread`。 |
| `getVersion()` | `()Ljava/lang/String;` | 任意线程 | 返回内置 XMRig 版本号字符串（如 `"6.27.0"`）。 |
| `getCpuInfoJson()` | `()Ljava/lang/String;` | 任意线程 | 返回 XMRig 检测到的 CPU 信息 JSON（`brand`、`aes`、`cores`、`threads`、`arch` 等），无需启动引擎即可调用。 |
| `isRunning()` | `()Z` | 任意线程 | 返回引擎当前是否处于运行生命周期中（内部原子布尔值）。 |
| `start(args, listener)` | `([Ljava/lang/String;Lio/xogin/xmrig/android/nativeengine/XmrigNative$Listener;)I` | **独占阻塞** | **阻塞当前调用线程**运行完整 XMRig `libuv` 事件循环，直到 `stop()` 被调用、跑分结束或发生致命错误才返回。**严禁在主线程调用！** 同一进程内同一时刻只允许一个实例运行。 |
| `pause()` | `()V` | 任意线程 | 通过 `uv_async_t` 异步通知引擎暂停挖矿（`miner()->setEnabled(false)`），并触发一次 `STATE_PAUSED` 状态回调与快照推送。 |
| `resume()` | `()V` | 任意线程 | 通过 `uv_async_t` 异步通知引擎恢复挖矿（`miner()->setEnabled(true)`），并触发 `STATE_RUNNING` 状态回调与快照推送。 |
| `stop()` | `()V` | 任意线程 | 通过 `uv_async_t` 请求优雅停机（关闭定时器与事件循环、`controller->stop()`），使阻塞中的 `start()` 返回。 |
| `execCommand(command)` | `(B)V` | 任意线程 | 向 XMRig 控制台发送单字节交互指令（等同于桌面端按键）：`'h'` 打印实时算力、`'p'` 暂停、`'r'` 恢复、`'s'` 打印份额统计、`'c'` 打印矿池连接状态。 |

#### `start(args, listener)` 参数与返回值说明
- **`args: Array<String>`**：等价于 XMRig 命令行参数（不包含 `argv[0]`，JNI 内部会自动补上 `"xmrig"`），例如：
  - 挖矿：`arrayOf("--config", configFile.absolutePath, "--no-title")`
  - 跑分：推荐把 `"benchmark": {"size": "250K", "algo": "rx/0"}` 写进 `config.json`，然后仅传 `arrayOf("--config", benchFile.absolutePath, "--no-title")`（避免命令行 `--bench` 覆盖 `cpu.rx` 亲和性与线程优先级）。
- **返回码 (`Int`)**：
  - `0`：正常退出（手动 `stop()`、跑分自动结束或 `--dry-run`）。
  - `-1`：引擎已在运行，拒绝重入。
  - `-2`：`listener` 为空，或未找到所需的 3 个回调方法（常见于 R8/ProGuard 混淆了回调方法名）。
  - `2`：XMRig 配置无效（`controller->isReady()` 为 `false`）。
  - `-3` / `-4`：捕获到 C++ 异常 / 未知异常。
  - 其他非零值：`controller->init()` 返回的错误码。

### 2.2 回调接口契约 (`Listener`)

`start()` 内部通过 `env->GetObjectClass(listener)` + `GetMethodID` 动态查找以下 3 个回调方法（因此任何实现这些方法的类都可传入，推荐使用 `XmrigNative.Listener` 接口）：

| 回调方法 | JNI 签名 | 触发时机与说明 |
| :--- | :--- | :--- |
| `onLog(timestampMs, level, ansiLine, plainLine)` | `(JILjava/lang/String;Ljava/lang/String;)V` | XMRig 每输出一行日志触发一次（通过自定义 `xmrig::ILogBackend` 捕获，同时写入 Android `logcat` 标签 `XmrigNative`）。`ansiLine` 含 ANSI 颜色转义码，`plainLine` 为纯文本。`level` 对应 XMRig 日志等级（`0=EMERG, 1=ALERT, 2=CRIT, 3=ERR, 4=WARNING, 5=NOTICE, 6=INFO, 7=DEBUG`）。 |
| `onStatsJson(json)` | `(Ljava/lang/String;)V` | 引擎运行期间 **每秒触发一次**（及 `pause()` / `resume()` 时立刻触发），直接通过进程内 `controller->api()->exec()` 生成标准 XMRig `/2/summary` JSON 字符串（无需开启本地 HTTP 端口）。 |
| `onEngineStateChanged(state, message)` | `(ILjava/lang/String;)V` | 生命周期状态变化时触发。状态码常量：`0=IDLE`, `1=STARTING`, `2=RUNNING`, `3=PAUSED`, `4=STOPPING`, `5=ERROR`。 |

> **回调线程注意事项**：以上 3 个回调均在 **native / libuv 线程**中触发，请勿在回调里执行耗时阻塞操作，更新 UI 时请切回主线程（`Handler(Looper.getMainLooper())` 或 `MutableStateFlow`）。

---

## 3. 快速集成步骤 / Quick Integration Guide

### 步骤 1：放置 `.so` 文件

将下载的 `libxmrig-v1.0.0-xmrig6.27.0-arm64-v8a.so` 重命名为 **`libxmrig.so`**，放入 Android 工程的 `jniLibs` 目录：

```text
app/
└── src/
    └── main/
        └── jniLibs/
            └── arm64-v8a/
                └── libxmrig.so
```

并在 `app/build.gradle.kts` 中限定 ABI（避免打包不匹配的架构导致运行期 `UnsatisfiedLinkError`）：

```kotlin
android {
    defaultConfig {
        minSdk = 26
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }
    packaging {
        jniLibs {
            useLegacyPackaging = false // Android 15+ 16 KB 页对齐推荐配置
        }
    }
}
```

### 步骤 2：声明 JNI 桥接类（包名与类名不可更改）

#### Kotlin 版本
创建文件 `app/src/main/java/io/xogin/xmrig/android/nativeengine/XmrigNative.kt`：

```kotlin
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
```

#### Java 版本（如果你使用 Java 开发）
创建文件 `app/src/main/java/io/xogin/xmrig/android/nativeengine/XmrigNative.java`（注意 JNI 方法为静态或单例成员均可被 JNI 找到，Java 中推荐声明为 `public static native` 或通过单例调用，与 `JNIEXPORT ... (JNIEnv *, jobject)` 完全兼容）：

```java
package io.xogin.xmrig.android.nativeengine;

public final class XmrigNative {
    public static final int STATE_IDLE = 0;
    public static final int STATE_STARTING = 1;
    public static final int STATE_RUNNING = 2;
    public static final int STATE_PAUSED = 3;
    public static final int STATE_STOPPING = 4;
    public static final int STATE_ERROR = 5;

    static {
        System.loadLibrary("xmrig");
    }

    public interface Listener {
        void onLog(long timestampMs, int level, String ansiLine, String plainLine);
        void onStatsJson(String json);
        void onEngineStateChanged(int state, String message);
    }

    public static native String getVersion();
    public static native String getCpuInfoJson();
    public static native boolean isRunning();
    public static native int start(String[] args, Listener listener);
    public static native void pause();
    public static native void resume();
    public static native void stop();
    public static native void execCommand(byte command);
}
```

### 步骤 3：配置 ProGuard / R8 防混淆规则（必须！）

在 `app/proguard-rules.pro` 中添加以下规则，防止 Release 构建时 R8 裁剪或重命名 JNI 方法与回调方法（否则 `start()` 会返回 `-2`）：

```proguard
-keep class io.xogin.xmrig.android.nativeengine.XmrigNative { *; }
-keep interface io.xogin.xmrig.android.nativeengine.XmrigNative$Listener { *; }
-keep class * implements io.xogin.xmrig.android.nativeengine.XmrigNative$Listener { *; }
```

### 步骤 4：编写调用代码（后台线程启动 + 安全停止）

#### 示例 A：连接矿池挖矿

```kotlin
import android.content.Context
import android.util.Log
import io.xogin.xmrig.android.nativeengine.XmrigNative
import java.io.File
import java.util.concurrent.Executors

private val minerExecutor = Executors.newSingleThreadExecutor { Thread(it, "xmrig-engine") }

fun startPoolMining(context: Context, walletAddress: String) {
    if (XmrigNative.isRunning()) return

    val configJson = """
        {
          "autosave": false,
          "background": false,
          "colors": true,
          "title": false,
          "watch": false,
          "donate-level": 0,
          "randomx": {
            "init": -1,
            "mode": "auto",
            "1gb-pages": false,
            "rdmsr": false,
            "wrmsr": false,
            "numa": false
          },
          "cpu": {
            "enabled": true,
            "huge-pages": true,
            "huge-pages-jit": false,
            "priority": null,
            "yield": true,
            "asm": true
          },
          "opencl": { "enabled": false },
          "cuda": { "enabled": false },
          "pools": [
            {
              "algo": "rx/0",
              "url": "pool.supportxmr.com:443",
              "user": "$walletAddress",
              "pass": "x",
              "tls": true,
              "keepalive": true
            }
          ]
        }
    """.trimIndent()

    val configFile = File(context.filesDir, "xmrig_config.json").apply {
        writeText(configJson, Charsets.UTF_8)
    }

    val listener = object : XmrigNative.Listener {
        override fun onLog(timestampMs: Long, level: Int, ansiLine: String, plainLine: String) {
            Log.i("MyMiner", plainLine)
        }

        override fun onStatsJson(json: String) {
            // 每秒收到一次标准 /2/summary JSON，可解析 hashrate.total[0] 等字段
            Log.d("MyMinerStats", json)
        }

        override fun onEngineStateChanged(state: Int, message: String) {
            Log.i("MyMinerState", "state=$state msg=$message")
        }
    }

    minerExecutor.submit {
        val exitCode = XmrigNative.start(
            arrayOf("--config", configFile.absolutePath, "--no-title"),
            listener
        )
        Log.i("MyMiner", "XMRig exited with code=$exitCode")
    }
}

fun pauseMining() = XmrigNative.pause()
fun resumeMining() = XmrigNative.resume()
fun dumpHashrate() = XmrigNative.execCommand('h'.code.toByte())
fun stopMining() = XmrigNative.stop()
```

#### 示例 B：运行 RandomX 离线跑分（跑完自动停止）

在配置文件中写入 `"benchmark"` 字段（支持 `"250K"`、`"500K"`、`"1M"` ~ `"10M"`，自带哈希校验），`xmrig_jni.cpp` 会在跑分完成后自动退出事件循环：

```json
{
  "autosave": false,
  "background": false,
  "colors": true,
  "title": false,
  "watch": false,
  "donate-level": 0,
  "randomx": {
    "init": -1,
    "mode": "fast",
    "1gb-pages": false,
    "rdmsr": false,
    "wrmsr": false,
    "numa": false
  },
  "cpu": {
    "enabled": true,
    "huge-pages": true,
    "huge-pages-jit": false,
    "priority": null,
    "yield": false,
    "asm": true,
    "rx": [0, 1, 2, 3, 4, 5, 6, 7]
  },
  "opencl": { "enabled": false },
  "cuda": { "enabled": false },
  "benchmark": {
    "size": "250K",
    "algo": "rx/0"
  }
}
```

> 跑分完成后，会在 `onLog` 回调中收到形如：
> `benchmark finished in 142.310 seconds (1756.7 h/s) hash sum = 7D6054757BB08A63`
> 若 `ansiLine` 中哈希值带绿色转义码 `\u001B[1;32m`，表示通过 XMRig 官方校验。

---

## 4. Android 实战避坑与性能建议 / Production Tips

1. **权限声明 (`AndroidManifest.xml`)**：
   - 连接矿池必须声明 `<uses-permission android:name="android.permission.INTERNET" />`。
   - 长期后台运行建议配合 `ForegroundService`（`FOREGROUND_SERVICE` + `WAKE_LOCK` + Android 13+ `POST_NOTIFICATIONS`）。
2. **避免使用独立后台进程导致 OEM 限制超大核**：
   - 在部分国产 ROM（如 OriginOS、HyperOS、ColorOS）上，把 Service 放在独立 `android:process=":miner"` 进程中会被系统归入 `cpuset:/l-foreground`（例如限制只能跑 0~5 核，彻底屏蔽 X4 超大核）。将挖矿 `ForegroundService` 留在主进程可保留完整的 `top-app` 全核调度。
3. **RandomX 内存模式与 OOM 控制**：
   - `fast` 模式需要分配约 **2.1 GB** 连续虚拟内存（2080 MB Dataset + 256 MB Cache），仅建议在总内存 `>= 6 GB` 且可用内存 `>= 2.6 GB` 的设备上启用；低内存设备请设为 `"mode": "light"`（约 256 MB）。
4. **`config.json` 必关项**：
   - 始终设置 `"background": false`、`"watch": false`、`"autosave": false`，防止引擎尝试 `fork` 守护进程或监控文件变更。
   - 若需要重复启停引擎，**请勿**在同一次 `start()` 尚未返回前再次调用 `start()`；务必等待 `start()` 返回或收到 `STATE_IDLE` 回调后再启动下一轮。
5. **参考完整实现**：
   - 本仓库 `android/` 目录提供了完整的生产级参考实现，包括 [MinerForegroundService.kt](../android/app/src/main/java/io/xogin/xmrig/android/service/MinerForegroundService.kt)、[ConfigGenerator.kt](../android/app/src/main/java/io/xogin/xmrig/android/data/config/ConfigGenerator.kt)、[MinerStatsParser.kt](../android/app/src/main/java/io/xogin/xmrig/android/data/config/MinerStatsParser.kt) 与 [CpuTopologyDetector.kt](../android/app/src/main/java/io/xogin/xmrig/android/hardware/CpuTopologyDetector.kt)。
