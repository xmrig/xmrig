#!/usr/bin/env python3
"""
Cross-platform builder for XMRig Android native static dependencies:
  - libuv 1.53.0 (CMake + Ninja + Android NDK)
  - LibreSSL 4.2.1 (CMake + Ninja + Android NDK, TLS 1.3 + OpenSSL-compatible API)

Outputs static libraries & headers into:
  android/third_party/prebuilt/<abi>/{include,lib/{libuv.a,libssl.a,libcrypto.a}}
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

LIBUV_VERSION = "1.53.0"
LIBUV_URLS = [
    f"https://dist.libuv.org/dist/v{LIBUV_VERSION}/libuv-v{LIBUV_VERSION}.tar.gz",
    f"https://github.com/libuv/libuv/archive/refs/tags/v{LIBUV_VERSION}.tar.gz",
]

LIBRESSL_VERSION = "4.2.1"
LIBRESSL_URLS = [
    f"https://cdn.openbsd.org/pub/OpenBSD/LibreSSL/libressl-{LIBRESSL_VERSION}.tar.gz",
    f"https://ftp.openbsd.org/pub/OpenBSD/LibreSSL/libressl-{LIBRESSL_VERSION}.tar.gz",
]

API_LEVEL = 26

SUPPORTED_ABIS = ("arm64-v8a", "x86_64", "armeabi-v7a")


def is_windows() -> bool:
    return platform.system() == "Windows"


def to_posix_path(p: Path) -> str:
    s = str(p.resolve())
    if not is_windows():
        return s
    drive, rest = os.path.splitdrive(s)
    rest = rest.replace("\\", "/")
    if drive:
        return f"/{drive[0].lower()}{rest}"
    return rest


def find_sdk(explicit_sdk: str | None) -> Path:
    candidates = []
    if explicit_sdk:
        candidates.append(Path(explicit_sdk))
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        val = os.environ.get(var)
        if val:
            candidates.append(Path(val))
    if is_windows():
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "Android" / "Sdk")
    else:
        candidates.append(Path.home() / "Android" / "Sdk")
        candidates.append(Path("/usr/local/lib/android/sdk"))

    for c in candidates:
        if c.exists():
            return c.resolve()
    raise RuntimeError("Android SDK not found. Pass --sdk or set ANDROID_HOME.")


def find_ndk(sdk: Path, explicit_ndk: str | None) -> Path:
    if explicit_ndk:
        p = Path(explicit_ndk)
        if p.exists():
            return p.resolve()
    for var in ("ANDROID_NDK_ROOT", "ANDROID_NDK_HOME"):
        val = os.environ.get(var)
        if val and Path(val).exists():
            return Path(val).resolve()
    ndk_root = sdk / "ndk"
    if ndk_root.exists():
        versions = sorted([d for d in ndk_root.iterdir() if d.is_dir()], reverse=True)
        if versions:
            return versions[0].resolve()
    raise RuntimeError(f"Android NDK not found under {ndk_root}.")


def find_cmake_and_ninja(sdk: Path) -> tuple[Path, Path]:
    cmake_root = sdk / "cmake"
    if cmake_root.exists():
        versions = sorted([d for d in cmake_root.iterdir() if d.is_dir()], reverse=True)
        for v in versions:
            exe = ".exe" if is_windows() else ""
            cmake_bin = v / "bin" / f"cmake{exe}"
            ninja_bin = v / "bin" / f"ninja{exe}"
            if cmake_bin.exists() and ninja_bin.exists():
                return cmake_bin, ninja_bin
    cmake_sys = shutil.which("cmake")
    ninja_sys = shutil.which("ninja")
    if cmake_sys and ninja_sys:
        return Path(cmake_sys), Path(ninja_sys)
    raise RuntimeError("CMake and Ninja not found in Android SDK or PATH.")


def find_bash() -> Path:
    if not is_windows():
        return Path("/bin/bash")
    candidates = [
        Path(r"C:\Program Files\Git\bin\bash.exe"),
        Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
    ]
    which_bash = shutil.which("bash")
    if which_bash:
        candidates.append(Path(which_bash))
    for c in candidates:
        if c.exists():
            return c
    raise RuntimeError("Git Bash not found on Windows (needed for OpenSSL Configure).")


def download_file(urls: list[str], dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[cache] {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for url in urls:
        print(f"[download] {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xmrig-android-builder/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.replace(dest)
            return
        except Exception as e:
            last_err = e
            print(f"[warn] download failed from {url}: {e}")
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Failed to download {dest.name}: {last_err}")


def extract_tarball(archive: Path, extract_dir: Path) -> Path:
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(extract_dir, filter="data")
        else:
            tf.extractall(extract_dir)
    subdirs = [d for d in extract_dir.iterdir() if d.is_dir()]
    if len(subdirs) != 1:
        raise RuntimeError(f"Unexpected archive layout in {archive}: {subdirs}")
    return subdirs[0]


def patch_libuv_for_android_api26(uv_src: Path) -> None:
    """
    libuv 1.53.0 disables posix_spawn at runtime on Android (posix_spawn_works = 0),
    but still compiles posix_spawn helper functions unconditionally. Android Bionic
    only declares posix_spawn* starting at API 28, so guard them for API < 28.
    """
    process_c = uv_src / "src" / "unix" / "process.c"
    text = process_c.read_text(encoding="utf-8")
    if "XMRIG_ANDROID_API26_PATCH" in text:
        return

    text = text.replace(
        "#include <spawn.h>",
        "/* XMRIG_ANDROID_API26_PATCH */\n#if !defined(__ANDROID__) || __ANDROID_API__ >= 28\n#include <spawn.h>\n#endif",
        1,
    )

    old_struct = """static struct uv__posix_spawn_fncs_s {
  struct {
    int (*addchdir)(posix_spawn_file_actions_t *, const char *);
  } file_actions;
} posix_spawn_fncs;"""
    new_struct = """#if !defined(__ANDROID__) || __ANDROID_API__ >= 28
static struct uv__posix_spawn_fncs_s {
  struct {
    int (*addchdir)(posix_spawn_file_actions_t *, const char *);
  } file_actions;
} posix_spawn_fncs;
#endif"""
    if old_struct not in text:
        raise RuntimeError("Could not locate posix_spawn_fncs in libuv process.c")
    text = text.replace(old_struct, new_struct, 1)

    old_init_block = """  /* Try to locate all new functions at runtime.
   * Expected on macOS, glibc, and musl. */
  posix_spawn_fncs.file_actions.addchdir =
    dlsym(RTLD_DEFAULT, "posix_spawn_file_actions_addchdir");
  if (posix_spawn_fncs.file_actions.addchdir == NULL)
    posix_spawn_fncs.file_actions.addchdir =
      dlsym(RTLD_DEFAULT, "posix_spawn_file_actions_addchdir_np");"""
    new_init_block = "#if !defined(__ANDROID__) || __ANDROID_API__ >= 28\n" + old_init_block + "\n#endif"
    if old_init_block not in text:
        raise RuntimeError("Could not locate posix_spawn_fncs init in libuv process.c")
    text = text.replace(old_init_block, new_init_block, 1)

    start_marker = "static int uv__spawn_set_posix_spawn_attrs("
    end_marker = "static int uv__spawn_and_init_child_fork("
    s_idx = text.find(start_marker)
    e_idx = text.find(end_marker)
    if s_idx == -1 or e_idx == -1 or e_idx <= s_idx:
        raise RuntimeError("Could not locate posix_spawn functions in libuv process.c")

    stub = """#if defined(__ANDROID__) && __ANDROID_API__ < 28
static int uv__spawn_and_init_child_posix_spawn(
    uv_loop_t* loop,
    const uv_process_options_t* options,
    int stdio_count,
    int (*pipes)[2],
    pid_t* pid) {
  (void) loop;
  (void) options;
  (void) stdio_count;
  (void) pipes;
  (void) pid;
  return UV_ENOSYS;
}
#else
"""
    text = text[:s_idx] + stub + text[s_idx:e_idx] + "#endif\n\n\n" + text[e_idx:]
    process_c.write_text(text, encoding="utf-8")
    print("[patch] Guarded libuv posix_spawn helpers for Android API < 28")


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    print(f"[exec] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def build_libuv(src_dir: Path, build_dir: Path, prebuilt_dir: Path, abi: str, ndk: Path, cmake: Path, ninja: Path) -> None:
    lib_out = prebuilt_dir / "lib" / "libuv.a"
    inc_out = prebuilt_dir / "include" / "uv.h"
    if lib_out.exists() and inc_out.exists():
        print(f"[skip] libuv already built for {abi}")
        return

    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    toolchain = ndk / "build" / "cmake" / "android.toolchain.cmake"
    install_stage = build_dir / "install"

    run_cmd([
        str(cmake),
        "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja}",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
        f"-DANDROID_ABI={abi}",
        f"-DANDROID_PLATFORM=android-{API_LEVEL}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        "-DLIBUV_BUILD_SHARED=OFF",
        "-DLIBUV_BUILD_TESTS=OFF",
        "-DLIBUV_BUILD_BENCH=OFF",
        f"-DCMAKE_INSTALL_PREFIX={install_stage}",
        "-S", str(src_dir),
        "-B", str(build_dir / "obj"),
    ])

    run_cmd([str(cmake), "--build", str(build_dir / "obj"), "--target", "uv_a", "--parallel"])
    run_cmd([str(cmake), "--install", str(build_dir / "obj")])

    (prebuilt_dir / "lib").mkdir(parents=True, exist_ok=True)
    (prebuilt_dir / "include").mkdir(parents=True, exist_ok=True)

    built_lib = install_stage / "lib" / "libuv.a"
    if not built_lib.exists():
        built_lib = build_dir / "obj" / "libuv.a"
    shutil.copy2(built_lib, lib_out)

    for item in (install_stage / "include").iterdir():
        dst = prebuilt_dir / "include" / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    print(f"[ok] libuv {LIBUV_VERSION} -> {lib_out}")


def build_libressl(src_dir: Path, build_dir: Path, prebuilt_dir: Path, abi: str, ndk: Path, cmake: Path, ninja: Path) -> None:
    ssl_out = prebuilt_dir / "lib" / "libssl.a"
    crypto_out = prebuilt_dir / "lib" / "libcrypto.a"
    hdr_out = prebuilt_dir / "include" / "openssl" / "ssl.h"
    if ssl_out.exists() and crypto_out.exists() and hdr_out.exists():
        print(f"[skip] LibreSSL already built for {abi}")
        return

    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    toolchain = ndk / "build" / "cmake" / "android.toolchain.cmake"
    install_stage = build_dir / "install"

    run_cmd([
        str(cmake),
        "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja}",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
        f"-DANDROID_ABI={abi}",
        f"-DANDROID_PLATFORM=android-{API_LEVEL}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DLIBRESSL_APPS=OFF",
        "-DLIBRESSL_TESTS=OFF",
        "-DENABLE_ASM=ON",
        "-DCMAKE_C_FLAGS=-ffunction-sections -fdata-sections",
        f"-DCMAKE_INSTALL_PREFIX={install_stage}",
        "-S", str(src_dir),
        "-B", str(build_dir / "obj"),
    ])

    run_cmd([str(cmake), "--build", str(build_dir / "obj"), "--target", "ssl", "crypto", "tls", "--parallel"])
    run_cmd([str(cmake), "--install", str(build_dir / "obj")])

    (prebuilt_dir / "lib").mkdir(parents=True, exist_ok=True)
    (prebuilt_dir / "include").mkdir(parents=True, exist_ok=True)

    built_ssl = install_stage / "lib" / "libssl.a"
    if not built_ssl.exists():
        built_ssl = build_dir / "obj" / "ssl" / "libssl.a"
    built_crypto = install_stage / "lib" / "libcrypto.a"
    if not built_crypto.exists():
        built_crypto = build_dir / "obj" / "crypto" / "libcrypto.a"

    shutil.copy2(built_ssl, ssl_out)
    shutil.copy2(built_crypto, crypto_out)

    dst_openssl_inc = prebuilt_dir / "include" / "openssl"
    if dst_openssl_inc.exists():
        shutil.rmtree(dst_openssl_inc)
    shutil.copytree(install_stage / "include" / "openssl", dst_openssl_inc)
    print(f"[ok] LibreSSL {LIBRESSL_VERSION} -> {ssl_out}, {crypto_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build libuv & LibreSSL static libs for XMRig Android")
    parser.add_argument("--abi", nargs="+", default=["arm64-v8a"], choices=list(SUPPORTED_ABIS))
    parser.add_argument("--sdk", default=None, help="Path to Android SDK")
    parser.add_argument("--ndk", default=None, help="Path to Android NDK")
    parser.add_argument("--clean", action="store_true", help="Rebuild prebuilt outputs from scratch")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    android_root = script_dir.parent
    third_party = android_root / "third_party"
    downloads = third_party / "downloads"
    work = third_party / "work"

    sdk = find_sdk(args.sdk)
    ndk = find_ndk(sdk, args.ndk)
    cmake, ninja = find_cmake_and_ninja(sdk)

    print(f"Android SDK : {sdk}")
    print(f"Android NDK : {ndk}")
    print(f"CMake       : {cmake}")
    print(f"ABIs        : {', '.join(args.abi)}")

    uv_archive = downloads / f"libuv-v{LIBUV_VERSION}.tar.gz"
    ssl_archive = downloads / f"libressl-{LIBRESSL_VERSION}.tar.gz"
    download_file(LIBUV_URLS, uv_archive)
    download_file(LIBRESSL_URLS, ssl_archive)

    uv_src = extract_tarball(uv_archive, work / "libuv-src")
    patch_libuv_for_android_api26(uv_src)
    ssl_src = extract_tarball(ssl_archive, work / "libressl-src")

    for abi in args.abi:
        prebuilt_dir = third_party / "prebuilt" / abi
        if args.clean and prebuilt_dir.exists():
            shutil.rmtree(prebuilt_dir)

        print(f"\n=== Building dependencies for {abi} ===")
        build_libuv(uv_src, work / f"libuv-build-{abi}", prebuilt_dir, abi, ndk, cmake, ninja)
        build_libressl(ssl_src, work / f"libressl-build-{abi}", prebuilt_dir, abi, ndk, cmake, ninja)

    print("\nAll Android native dependencies built successfully!")


if __name__ == "__main__":
    main()
