#!/usr/bin/env bash
set -euo pipefail

# Build libchonk_blood.a + chonk_blood.h from blood/host_accel/ using Blood v0.0.24.
# Usage: build.sh [out_lib] [out_header] [blood_bin]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_LIB="${1:-${SCRIPT_DIR}/libchonk_blood.a}"
OUT_HDR="${2:-${SCRIPT_DIR}/include/chonk_blood.h}"
BLOOD_BIN="${3:-${CHONKENGINE_BLOOD_BIN:-}}"

if [[ -z "${BLOOD_BIN}" ]]; then
    if command -v blood >/dev/null 2>&1; then
        BLOOD_BIN="$(command -v blood)"
    elif [[ -x "${HOME}/.blood/bin/blood" ]]; then
        BLOOD_BIN="${HOME}/.blood/bin/blood"
    else
        echo "error: blood compiler not found (set CHONKENGINE_BLOOD_BIN or install ~/.blood/bin/blood)" >&2
        exit 1
    fi
fi

mkdir -p "$(dirname "${OUT_LIB}")" "$(dirname "${OUT_HDR}")"

if [[ -z "${BLOOD_CC:-}" ]] && command -v clang-19 >/dev/null 2>&1; then
    export BLOOD_CC="clang-19"
fi
export BLOOD_CPU="${BLOOD_CPU:-native}"

cd "${SCRIPT_DIR}"
exec "${BLOOD_BIN}" build chonk_blood \
    --opt 3 \
    --lto thin \
    --emit staticlib \
    --emit-header "${OUT_HDR}" \
    --rt-prefix chonk_host \
    -o "${OUT_LIB}"
