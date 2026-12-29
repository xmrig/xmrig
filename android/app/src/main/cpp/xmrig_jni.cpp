/* XMRig Android JNI Bridge
 * Copyright (c) 2026 XMRig Android Contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#include <android/log.h>
#include <jni.h>
#include <pthread.h>
#include <uv.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "3rdparty/rapidjson/document.h"
#include "3rdparty/rapidjson/stringbuffer.h"
#include "3rdparty/rapidjson/writer.h"
#include "Summary.h"
#include "backend/common/benchmark/BenchState.h"
#include "backend/cpu/Cpu.h"
#include "base/api/Api.h"
#include "base/api/requests/ApiRequest.h"
#include "base/io/log/Log.h"
#include "base/kernel/Process.h"
#include "base/kernel/interfaces/ILogBackend.h"
#include "core/Controller.h"
#include "core/Miner.h"
#include "core/config/Config.h"
#include "crypto/common/Nonce.h"
#include "version.h"

namespace {

constexpr const char *kLogTag = "XmrigNative";

constexpr jint kStateIdle     = 0;
constexpr jint kStateStarting = 1;
constexpr jint kStateRunning  = 2;
constexpr jint kStatePaused   = 3;
constexpr jint kStateStopping = 4;
constexpr jint kStateError    = 5;

constexpr uint32_t kCmdPause  = 1u << 0;
constexpr uint32_t kCmdResume = 1u << 1;
constexpr uint32_t kCmdStop   = 1u << 2;
constexpr uint32_t kCmdChar   = 1u << 3;

JavaVM *g_jvm = nullptr;
pthread_key_t g_jniDetachKey;
bool g_jniKeyCreated = false;

void detachThreadOnExit(void *)
{
    if (g_jvm != nullptr) {
        g_jvm->DetachCurrentThread();
    }
}

JNIEnv *getJniEnv()
{
    if (g_jvm == nullptr) {
        return nullptr;
    }

    JNIEnv *env = nullptr;
    const jint status = g_jvm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6);
    if (status == JNI_OK) {
        return env;
    }

    if (status == JNI_EDETACHED) {
        if (g_jvm->AttachCurrentThread(&env, nullptr) == JNI_OK) {
            if (g_jniKeyCreated) {
                pthread_setspecific(g_jniDetachKey, reinterpret_cast<void *>(1));
            }
            return env;
        }
    }

    return nullptr;
}

// Safely constructs a Java String from arbitrary bytes via UTF-8 charset to avoid
// ART aborting on invalid Modified UTF-8 sequences in pool messages or logs.
jstring newSafeJString(JNIEnv *env, const char *data, size_t len)
{
    if (env == nullptr) {
        return nullptr;
    }
    if (data == nullptr || len == 0) {
        return env->NewStringUTF("");
    }

    jbyteArray bytes = env->NewByteArray(static_cast<jsize>(len));
    if (bytes == nullptr) {
        env->ExceptionClear();
        return env->NewStringUTF("");
    }
    env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(len), reinterpret_cast<const jbyte *>(data));

    jclass stringClass = env->FindClass("java/lang/String");
    jmethodID ctor = env->GetMethodID(stringClass, "<init>", "([BLjava/lang/String;)V");
    jstring charset = env->NewStringUTF("UTF-8");
    jstring result = static_cast<jstring>(env->NewObject(stringClass, ctor, bytes, charset));

    env->DeleteLocalRef(charset);
    env->DeleteLocalRef(stringClass);
    env->DeleteLocalRef(bytes);

    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return env->NewStringUTF("");
    }
    return result;
}

jstring newSafeJString(JNIEnv *env, const std::string &str)
{
    return newSafeJString(env, str.data(), str.size());
}

std::string trimLineEnd(const char *line, size_t size)
{
    if (line == nullptr || size == 0) {
        return {};
    }
    size_t n = size;
    while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r' || line[n - 1] == '\0')) {
        --n;
    }
    return std::string(line, n);
}

int mapAndroidLogPriority(int level)
{
    switch (level) {
    case xmrig::Log::EMERG:
    case xmrig::Log::ALERT:
    case xmrig::Log::CRIT:
    case xmrig::Log::ERR:
        return ANDROID_LOG_ERROR;
    case xmrig::Log::WARNING:
        return ANDROID_LOG_WARN;
    case xmrig::Log::NOTICE:
    case xmrig::Log::INFO:
        return ANDROID_LOG_INFO;
    default:
        return ANDROID_LOG_DEBUG;
    }
}

class LocalSummaryApiRequest final : public xmrig::ApiRequest
{
public:
    LocalSummaryApiRequest()
        : xmrig::ApiRequest(SOURCE_HTTP, false),
          m_url("/2/summary")
    {
        m_type = REQ_SUMMARY;
        m_version = 2;
        m_doc.SetObject();
        m_empty.SetNull();
    }

    bool hasParseError() const override { return false; }
    const rapidjson::Value &json() const override { return m_empty; }
    const xmrig::String &url() const override { return m_url; }
    Method method() const override { return METHOD_GET; }
    rapidjson::Document &doc() override { return m_doc; }
    rapidjson::Value &reply() override { return m_doc; }
    void setRpcError(int, const char *) override {}
    void setRpcResult(rapidjson::Value &) override {}

private:
    xmrig::String m_url;
    rapidjson::Document m_doc;
    rapidjson::Value m_empty;
};

struct CallbackBridge {
    jobject listenerGlobal = nullptr;
    jmethodID onLogMethod = nullptr;
    jmethodID onStatsJsonMethod = nullptr;
    jmethodID onStateChangedMethod = nullptr;
    std::mutex mutex;
    bool active = false;

    bool init(JNIEnv *env, jobject listener)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (listener == nullptr) {
            return false;
        }
        jclass cls = env->GetObjectClass(listener);
        if (cls == nullptr) {
            return false;
        }

        onLogMethod = env->GetMethodID(cls, "onLog", "(JILjava/lang/String;Ljava/lang/String;)V");
        onStatsJsonMethod = env->GetMethodID(cls, "onStatsJson", "(Ljava/lang/String;)V");
        onStateChangedMethod = env->GetMethodID(cls, "onEngineStateChanged", "(ILjava/lang/String;)V");
        env->DeleteLocalRef(cls);

        if (!onLogMethod || !onStatsJsonMethod || !onStateChangedMethod) {
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
            }
            return false;
        }

        listenerGlobal = env->NewGlobalRef(listener);
        active = (listenerGlobal != nullptr);
        return active;
    }

    void release(JNIEnv *env)
    {
        std::lock_guard<std::mutex> lock(mutex);
        active = false;
        if (listenerGlobal != nullptr && env != nullptr) {
            env->DeleteGlobalRef(listenerGlobal);
            listenerGlobal = nullptr;
        }
        onLogMethod = nullptr;
        onStatsJsonMethod = nullptr;
        onStateChangedMethod = nullptr;
    }

    void emitLog(uint64_t ts, int level, const std::string &ansi, const std::string &plain)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!active || listenerGlobal == nullptr || onLogMethod == nullptr) {
            return;
        }
        JNIEnv *env = getJniEnv();
        if (env == nullptr) {
            return;
        }
        jstring jAnsi = newSafeJString(env, ansi);
        jstring jPlain = newSafeJString(env, plain);
        env->CallVoidMethod(listenerGlobal, onLogMethod, static_cast<jlong>(ts), static_cast<jint>(level), jAnsi, jPlain);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        if (jAnsi) env->DeleteLocalRef(jAnsi);
        if (jPlain) env->DeleteLocalRef(jPlain);
    }

    void emitStatsJson(const std::string &json)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!active || listenerGlobal == nullptr || onStatsJsonMethod == nullptr) {
            return;
        }
        JNIEnv *env = getJniEnv();
        if (env == nullptr) {
            return;
        }
        jstring jJson = newSafeJString(env, json);
        env->CallVoidMethod(listenerGlobal, onStatsJsonMethod, jJson);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        if (jJson) env->DeleteLocalRef(jJson);
    }

    void emitState(jint state, const std::string &msg)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!active || listenerGlobal == nullptr || onStateChangedMethod == nullptr) {
            return;
        }
        JNIEnv *env = getJniEnv();
        if (env == nullptr) {
            return;
        }
        jstring jMsg = newSafeJString(env, msg);
        env->CallVoidMethod(listenerGlobal, onStateChangedMethod, state, jMsg);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        if (jMsg) env->DeleteLocalRef(jMsg);
    }
};

class AndroidLogBackend final : public xmrig::ILogBackend
{
public:
    explicit AndroidLogBackend(CallbackBridge *bridge) : m_bridge(bridge) {}
    ~AndroidLogBackend() override = default;

    void print(uint64_t timestamp, int level, const char *line, size_t, size_t size, bool colors) override
    {
        if (colors) {
            m_pendingAnsi = trimLineEnd(line, size);
            return;
        }

        const std::string plain = trimLineEnd(line, size);
        const std::string ansi = m_pendingAnsi.empty() ? plain : m_pendingAnsi;
        m_pendingAnsi.clear();

        if (!plain.empty()) {
            __android_log_print(mapAndroidLogPriority(level), kLogTag, "%s", plain.c_str());
        }

        if (m_bridge != nullptr) {
            m_bridge->emitLog(timestamp, level, ansi, plain);
        }
    }

private:
    CallbackBridge *m_bridge;
    std::string m_pendingAnsi;
};

struct EngineRuntime {
    std::mutex controlMutex;
    std::atomic<bool> running{false};
    std::atomic<uint32_t> pendingCommands{0};
    std::atomic<char> pendingChar{0};
    bool stopRequested = false;
    bool isBenchmark = false;

    std::shared_ptr<xmrig::Controller> controller;
    CallbackBridge callbacks;

    uv_async_t controlAsync{};
    uv_timer_t statsTimer{};
    bool asyncActive = false;
    bool timerActive = false;
};

EngineRuntime g_runtime;

void emitSummarySnapshot()
{
    auto controller = g_runtime.controller;
    if (!controller || !controller->api()) {
        return;
    }

    LocalSummaryApiRequest req;
    controller->api()->exec(req);

    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    req.doc().Accept(writer);

    g_runtime.callbacks.emitStatsJson(std::string(buffer.GetString(), buffer.GetSize()));
}

void beginGracefulShutdown()
{
    if (g_runtime.stopRequested) {
        return;
    }
    g_runtime.stopRequested = true;
    g_runtime.callbacks.emitState(kStateStopping, "Stopping XMRig engine");

    if (g_runtime.timerActive) {
        g_runtime.timerActive = false;
        uv_timer_stop(&g_runtime.statsTimer);
        uv_close(reinterpret_cast<uv_handle_t *>(&g_runtime.statsTimer), nullptr);
    }

    if (g_runtime.asyncActive) {
        g_runtime.asyncActive = false;
        uv_close(reinterpret_cast<uv_handle_t *>(&g_runtime.controlAsync), nullptr);
    }

    if (g_runtime.controller) {
        g_runtime.controller->stop();
    }
}

void onControlAsync(uv_async_t *)
{
    const uint32_t cmds = g_runtime.pendingCommands.exchange(0);
    auto controller = g_runtime.controller;
    if (!controller) {
        return;
    }

    if (cmds & kCmdStop) {
        beginGracefulShutdown();
        return;
    }

    if (cmds & kCmdPause) {
        if (controller->miner()) {
            controller->miner()->setEnabled(false);
        }
        g_runtime.callbacks.emitState(kStatePaused, "Mining paused");
        emitSummarySnapshot();
    }

    if (cmds & kCmdResume) {
        if (controller->miner()) {
            controller->miner()->setEnabled(true);
        }
        g_runtime.callbacks.emitState(kStateRunning, "Mining resumed");
        emitSummarySnapshot();
    }

    if (cmds & kCmdChar) {
        const char ch = g_runtime.pendingChar.exchange(0);
        if (ch != 0) {
            controller->execCommand(ch);
        }
    }
}

void onStatsTimer(uv_timer_t *)
{
    if (g_runtime.stopRequested) {
        return;
    }

    emitSummarySnapshot();

#ifdef XMRIG_FEATURE_BENCHMARK
    if (g_runtime.isBenchmark && xmrig::BenchState::size() == 0) {
        beginGracefulShutdown();
    }
#endif
}

} // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *)
{
    g_jvm = vm;
    if (pthread_key_create(&g_jniDetachKey, detachThreadOnExit) == 0) {
        g_jniKeyCreated = true;
    }
    return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT jstring JNICALL
Java_io_xogin_xmrig_android_nativeengine_XmrigNative_getVersion(JNIEnv *env, jobject)
{
    return newSafeJString(env, std::string(APP_VERSION));
}

extern "C" JNIEXPORT jstring JNICALL
Java_io_xogin_xmrig_android_nativeengine_XmrigNative_getCpuInfoJson(JNIEnv *env, jobject)
{
    rapidjson::Document doc;
    doc.SetObject();
    rapidjson::Value cpuVal = xmrig::Cpu::toJSON(doc);
    doc.Swap(cpuVal);

    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    doc.Accept(writer);
    return newSafeJString(env, buffer.GetString(), buffer.GetSize());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_io_xogin_xmrig_android_nativeengine_XmrigNative_isRunning(JNIEnv *, jobject)
{
    return g_runtime.running.load() ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jint JNICALL
Java_io_xogin_xmrig_android_nativeengine_XmrigNative_start(
    JNIEnv *env,
    jobject,
    jobjectArray jArgs,
    jobject listener
)
{
    bool expected = false;
    if (!g_runtime.running.compare_exchange_strong(expected, true)) {
        return -1;
    }

    if (!g_runtime.callbacks.init(env, listener)) {
        g_runtime.running.store(false);
        return -2;
    }

    g_runtime.callbacks.emitState(kStateStarting, "Initializing XMRig " APP_VERSION);

    std::vector<std::string> argStorage;
    argStorage.emplace_back("xmrig");

    if (jArgs != nullptr) {
        const jsize count = env->GetArrayLength(jArgs);
        argStorage.reserve(static_cast<size_t>(count) + 1);
        for (jsize i = 0; i < count; ++i) {
            auto jStr = static_cast<jstring>(env->GetObjectArrayElement(jArgs, i));
            if (jStr != nullptr) {
                const char *utf = env->GetStringUTFChars(jStr, nullptr);
                if (utf != nullptr) {
                    argStorage.emplace_back(utf);
                    env->ReleaseStringUTFChars(jStr, utf);
                }
                env->DeleteLocalRef(jStr);
            }
        }
    }

    std::vector<char *> argv;
    argv.reserve(argStorage.size());
    for (auto &s : argStorage) {
        argv.push_back(const_cast<char *>(s.c_str()));
    }

    int rc = 0;
    try {
        g_runtime.stopRequested = false;
        g_runtime.pendingCommands.store(0);
        g_runtime.pendingChar.store(0);

        // Reset static Nonce state so repeated in-process start/stop/benchmark runs work cleanly.
        xmrig::Nonce::touch();
        xmrig::Nonce::pause(true);

        xmrig::Process process(static_cast<int>(argv.size()), argv.data());
        auto controller = std::make_shared<xmrig::Controller>(&process);
        g_runtime.controller = controller;

        // Attach AndroidLogBackend immediately after Controller/BasePrivate initializes Log.
        xmrig::Log::setColors(true);
        xmrig::Log::add(new AndroidLogBackend(&g_runtime.callbacks));

        if (!controller->isReady()) {
            LOG_EMERG("No valid XMRig configuration found.");
            g_runtime.callbacks.emitState(kStateError, "Invalid XMRig configuration");
            rc = 2;
        } else {
            rc = controller->init();
            // Re-enable ANSI color flag in case ConsoleLog turned it off on non-TTY Android stdout.
            xmrig::Log::setColors(true);

            if (rc != 0) {
                g_runtime.callbacks.emitState(kStateError, "Controller initialization failed");
            } else {
                xmrig::Summary::print(controller.get());

                if (controller->config()->isDryRun()) {
                    rc = 0;
                } else {
#ifdef XMRIG_FEATURE_BENCHMARK
                    g_runtime.isBenchmark = (controller->config()->pools().benchSize() > 0);
#else
                    g_runtime.isBenchmark = false;
#endif
                    uv_loop_t *loop = uv_default_loop();
                    {
                        std::lock_guard<std::mutex> lock(g_runtime.controlMutex);
                        uv_async_init(loop, &g_runtime.controlAsync, onControlAsync);
                        g_runtime.asyncActive = true;

                        uv_timer_init(loop, &g_runtime.statsTimer);
                        uv_timer_start(&g_runtime.statsTimer, onStatsTimer, 1000, 1000);
                        g_runtime.timerActive = true;
                    }

                    controller->start();
                    g_runtime.callbacks.emitState(kStateRunning, "XMRig engine running");

                    // Apply any control command that arrived right before uv_run started.
                    if (g_runtime.pendingCommands.load() != 0) {
                        uv_async_send(&g_runtime.controlAsync);
                    }

                    rc = uv_run(loop, UV_RUN_DEFAULT);

                    // Ensure our handles are closed if loop exited without beginGracefulShutdown.
                    if (g_runtime.timerActive || g_runtime.asyncActive) {
                        beginGracefulShutdown();
                        uv_run(loop, UV_RUN_DEFAULT);
                    }

                    uv_loop_close(loop);
                }
            }
        }
    } catch (const std::exception &ex) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "Unhandled exception: %s", ex.what());
        g_runtime.callbacks.emitState(kStateError, ex.what());
        rc = -3;
    } catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "Unhandled unknown native exception");
        g_runtime.callbacks.emitState(kStateError, "Unknown native exception");
        rc = -4;
    }

    {
        std::lock_guard<std::mutex> lock(g_runtime.controlMutex);
        g_runtime.asyncActive = false;
        g_runtime.timerActive = false;
        g_runtime.controller.reset();
    }

    xmrig::Log::destroy();
    xmrig::Cpu::release();

    g_runtime.callbacks.emitState(kStateIdle, "Engine stopped");
    g_runtime.callbacks.release(env);
    g_runtime.running.store(false);
    return rc;
}

extern "C" JNIEXPORT void JNICALL
Java_io_xogin_xmrig_android_nativeengine_XmrigNative_pause(JNIEnv *, jobject)
{
    std::lock_guard<std::mutex> lock(g_runtime.controlMutex);
    g_runtime.pendingCommands.fetch_or(kCmdPause);
    if (g_runtime.asyncActive) {
        uv_async_send(&g_runtime.controlAsync);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_io_xogin_xmrig_android_nativeengine_XmrigNative_resume(JNIEnv *, jobject)
{
    std::lock_guard<std::mutex> lock(g_runtime.controlMutex);
    g_runtime.pendingCommands.fetch_or(kCmdResume);
    if (g_runtime.asyncActive) {
        uv_async_send(&g_runtime.controlAsync);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_io_xogin_xmrig_android_nativeengine_XmrigNative_stop(JNIEnv *, jobject)
{
    std::lock_guard<std::mutex> lock(g_runtime.controlMutex);
    g_runtime.pendingCommands.fetch_or(kCmdStop);
    if (g_runtime.asyncActive) {
        uv_async_send(&g_runtime.controlAsync);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_io_xogin_xmrig_android_nativeengine_XmrigNative_execCommand(JNIEnv *, jobject, jbyte cmd)
{
    std::lock_guard<std::mutex> lock(g_runtime.controlMutex);
    g_runtime.pendingChar.store(static_cast<char>(cmd));
    g_runtime.pendingCommands.fetch_or(kCmdChar);
    if (g_runtime.asyncActive) {
        uv_async_send(&g_runtime.controlAsync);
    }
}
