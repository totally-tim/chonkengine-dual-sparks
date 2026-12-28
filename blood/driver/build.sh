#!/usr/bin/env bash
set -euo pipefail

# Build standalone Pure-Blood native CUDA Driver runner `chonk-blood-driver` (zero C++).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_BIN="${1:-${SCRIPT_DIR}/chonk-blood-driver}"
BLOOD_BIN="${2:-${CHONKENGINE_BLOOD_BIN:-}}"

if [[ -z "${BLOOD_BIN}" ]]; then
    if command -v blood >/dev/null 2>&1; then
        BLOOD_BIN="$(command -v blood)"
    elif [[ -x "${HOME}/.blood/bin/blood" ]]; then
        BLOOD_BIN="${HOME}/.blood/bin/blood"
    else
        echo "error: blood compiler not found" >&2
        exit 1
    fi
fi

if [[ -z "${BLOOD_CC:-}" ]] && command -v clang-19 >/dev/null 2>&1; then
    export BLOOD_CC="clang-19"
fi
export BLOOD_CPU="${BLOOD_CPU:-native}"

cd "${SCRIPT_DIR}"
exec "${BLOOD_BIN}" build --opt 3 --lto thin -o "${OUT_BIN}"
