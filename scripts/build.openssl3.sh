#!/bin/sh
set -eu
exec "$(dirname -- "$0")/build.openssl.sh" "$@"
