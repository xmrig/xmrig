cmake_minimum_required(VERSION 3.22.1)
project(xmrig_android_jni LANGUAGES C CXX ASM)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(XMRIG_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
get_filename_component(ANDROID_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

set(XMRIG_ANDROID_PREBUILT_DIR "${ANDROID_ROOT_DIR}/third_party/prebuilt/${ANDROID_ABI}")
if (NOT EXISTS "${XMRIG_ANDROID_PREBUILT_DIR}/lib/libuv.a")
    message(FATAL_ERROR
        "Missing prebuilt Android native dependencies in ${XMRIG_ANDROID_PREBUILT_DIR}.\n"
        "Run: python android/scripts/build_deps.py --abi ${ANDROID_ABI}"
    )
endif()

# Provide prebuilt static libuv & OpenSSL 3 directly to upstream XMRig CMake
set(XMRIG_DEPS "${XMRIG_ANDROID_PREBUILT_DIR}" CACHE PATH "" FORCE)
set(UV_INCLUDE_DIR "${XMRIG_ANDROID_PREBUILT_DIR}/include" CACHE PATH "" FORCE)
set(UV_LIBRARY "${XMRIG_ANDROID_PREBUILT_DIR}/lib/libuv.a" CACHE FILEPATH "" FORCE)
set(UV_LIBRARIES "${XMRIG_ANDROID_PREBUILT_DIR}/lib/libuv.a" CACHE FILEPATH "" FORCE)

set(OPENSSL_INCLUDE_DIR "${XMRIG_ANDROID_PREBUILT_DIR}/include" CACHE PATH "" FORCE)
set(OPENSSL_SSL_LIBRARY "${XMRIG_ANDROID_PREBUILT_DIR}/lib/libssl.a" CACHE FILEPATH "" FORCE)
set(OPENSSL_CRYPTO_LIBRARY "${XMRIG_ANDROID_PREBUILT_DIR}/lib/libcrypto.a" CACHE FILEPATH "" FORCE)
set(OPENSSL_LIBRARIES
    "${XMRIG_ANDROID_PREBUILT_DIR}/lib/libssl.a"
    "${XMRIG_ANDROID_PREBUILT_DIR}/lib/libcrypto.a"
    CACHE STRING "" FORCE
)

# Configure XMRig build options for Android CPU mining
set(XMRIG_BUILD_STATIC_LIB ON CACHE BOOL "" FORCE)
set(WITH_HWLOC OFF CACHE BOOL "" FORCE)
set(WITH_OPENCL OFF CACHE BOOL "" FORCE)
set(WITH_CUDA OFF CACHE BOOL "" FORCE)
set(WITH_NVML OFF CACHE BOOL "" FORCE)
set(WITH_ADL OFF CACHE BOOL "" FORCE)
set(WITH_MSR OFF CACHE BOOL "" FORCE)
set(WITH_DMI OFF CACHE BOOL "" FORCE)
# Keep RWX JIT enabled on Android (matches upstream Linux/Android XMRig) to avoid
# 16 kernel mprotect() mmap_lock + SMP TLB shootdown syscalls per RandomX hash.
set(WITH_SECURE_JIT OFF CACHE BOOL "" FORCE)
set(WITH_TLS ON CACHE BOOL "" FORCE)
set(WITH_HTTP ON CACHE BOOL "" FORCE)
set(WITH_BENCHMARK ON CACHE BOOL "" FORCE)
set(WITH_RANDOMX ON CACHE BOOL "" FORCE)
set(WITH_ARGON2 ON CACHE BOOL "" FORCE)
set(WITH_CN_LITE ON CACHE BOOL "" FORCE)
set(WITH_CN_HEAVY ON CACHE BOOL "" FORCE)
set(WITH_CN_PICO ON CACHE BOOL "" FORCE)
set(WITH_CN_FEMTO ON CACHE BOOL "" FORCE)
set(WITH_GHOSTRIDER ON CACHE BOOL "" FORCE)
set(WITH_KAWPOW OFF CACHE BOOL "" FORCE)
set(WITH_ENV_VARS ON CACHE BOOL "" FORCE)
set(WITH_EMBEDDED_CONFIG OFF CACHE BOOL "" FORCE)

if (ANDROID_ABI STREQUAL "arm64-v8a")
    set(ARM_V8 ON CACHE BOOL "" FORCE)
    set(ARM_V7 OFF CACHE BOOL "" FORCE)
elseif (ANDROID_ABI STREQUAL "armeabi-v7a")
    set(ARM_V8 OFF CACHE BOOL "" FORCE)
    set(ARM_V7 ON CACHE BOOL "" FORCE)
else()
    set(ARM_V8 OFF CACHE BOOL "" FORCE)
    set(ARM_V7 OFF CACHE BOOL "" FORCE)
endif()

add_subdirectory("${XMRIG_ROOT_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/xmrig_core_build")

# AGP uses RelWithDebInfo by default for Android release builds (-O2 + -fstack-protector-strong).
# Force full -O3 + loop unrolling + no stack-protector on hot crypto targets for Release/RelWithDebInfo.
if (NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    foreach(_perf_target IN ITEMS xmrig_core argon2 ghostrider)
        if (TARGET ${_perf_target})
            target_compile_options(${_perf_target} PRIVATE
                -O3
                -funroll-loops
                -fmerge-all-constants
                -fno-stack-protector
            )
        endif()
    endforeach()
endif()

add_library(xmrig SHARED
    xmrig_jni.cpp
)

target_include_directories(xmrig PRIVATE
    "${XMRIG_ROOT_DIR}/src"
    "${XMRIG_ROOT_DIR}/src/3rdparty"
    "${XMRIG_ANDROID_PREBUILT_DIR}/include"
)

target_compile_options(xmrig PRIVATE
    -fno-rtti
    -fvisibility=hidden
)

target_link_libraries(xmrig PRIVATE
    xmrig_core
    android
    log
    dl
)

# Android 15+ 16KB ELF page-size alignment, hide static archive symbols (avoid system libcrypto collisions)
target_link_options(xmrig PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,--gc-sections"
    "-Wl,-Bsymbolic"
    "-Wl,--exclude-libs,ALL"
)
