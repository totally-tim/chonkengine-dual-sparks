#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

export PATH="$HOME/.blood/bin:$PATH"
export BLOOD_CC="${BLOOD_CC:-clang-19}"
export BLOOD_CPU="${BLOOD_CPU:-native}"

mkdir -p include
blood test
blood check
blood lint
blood build blood_rdma_proxy \
    --opt 3 \
    --lto thin \
    --emit staticlib \
    --rt-prefix chonk_rdma \
    --emit-header include/blood_rdma_proxy.h \
    -o libblood_rdma_proxy.a
