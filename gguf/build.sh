#!/bin/bash
# Build llama.cpp b12864 (CUDA, sm_120a for RTX PRO 6000 Blackwell) + the ML-QuantBench scorer into ./llama.cpp of this
# repository (where qb_gguf.py looks for it; LLAMA_DIR overrides). About 10 minutes, idempotent.
# Override ARCH for other GPUs (90 = H100, 100a/103a = B200/B300) and CUDA_HOME for another toolkit.
set -e
ARCH=${ARCH:-120a-real}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH=$CUDA_HOME/bin:$PATH
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
LLAMA_DIR=${LLAMA_DIR:-$ROOT/llama.cpp}
[ -d "$LLAMA_DIR" ] || git clone -q --depth 1 --branch b12864 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
cd "$LLAMA_DIR"
git log -1 --format="llama.cpp %h %cd"
[ -x build/bin/llama-server ] || { cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON > build_cmake.log 2>&1 \
  && cmake --build build -j "$(nproc)" --target llama-server llama > build.log 2>&1 || { tail -30 build.log; exit 1; }; }
g++ -O3 -march=native -fopenmp -std=c++17 "$ROOT/gguf/score.cpp" -Iinclude -Iggml/include -Lbuild/bin \
  -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/build/bin" -o score
sync
echo BUILD_OK
