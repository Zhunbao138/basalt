#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
cuda=${CUDA_HOME:-/usr/local/cuda}
g++ -std=c++20 -Wall -Wextra -Werror -O2 -Iinclude -I"$cuda/include" \
    experiments/tiered_kv/prefill.cpp -o build/tiered-kv-parity \
    -Wl,--start-group build/lib*.a build/tools/vision/libvision_{cuda,core}.a -Wl,--end-group \
    -L"$cuda/lib64" -lcudart_static -lcudadevrt -lrt -ldl -lpthread
build/tiered-kv-parity "$@"
