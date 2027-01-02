#!/bin/sh
set -eu
OPENSSL_VERSION=4.1.1
OPENSSL_SHA256=cb6a1080edd2f71fd0cf785d57df479fe67998aa166151f407cb50e50db8fc62
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root_dir=$(pwd)
mkdir -p deps/include deps/lib build
work=$(mktemp -d "$root_dir/build/openssl.XXXXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM
curl --fail --location --proto '=https' --tlsv1.2 "https://www.openssl.org/source/openssl-${OPENSSL_VERSION}.tar.gz" -o "$work/source.tar.gz"
printf '%s  %s\n' "$OPENSSL_SHA256" "$work/source.tar.gz" | sha256sum -c -
tar -xzf "$work/source.tar.gz" -C "$work"
cd "$work/openssl-${OPENSSL_VERSION}"
patch -p1 < "$script_dir/patches/openssl/installvars-default-comment.patch"
patch -p1 < "$script_dir/patches/openssl/CVE-2026-121481.patch"
patch -p1 < "$script_dir/patches/openssl/CVE-2026-72896.patch"
patch -p1 < "$script_dir/patches/openssl/CVE-2026-107495.patch"
patch -p1 < "$script_dir/patches/openssl/CVE-2026-133887.patch"
patch -p1 < "$script_dir/patches/openssl/CVE-2026-120664.patch"
./config no-shared no-asm no-zlib no-comp no-dtls no-rfc3779 no-gost no-filenames no-cms
make -j"$(getconf _NPROCESSORS_ONLN)" build_libs
cp -R include/. "$root_dir/deps/include/"
cp libcrypto.a libssl.a "$root_dir/deps/lib/"
