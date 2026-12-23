#!/usr/bin/env bash
# Offline, independent builds. The caller supplies a local llama.cpp clone.
set -euo pipefail
pin=7b923e60af99239b876f33c192b736623ab573cf
repo=${1:?local llama.cpp checkout}
out=${2:?new output directory}
[[ -d "$repo" ]] || exit 2
git -C "$repo" cat-file -e "$pin^{commit}"
mkdir "$out"
export CC=cc CXX=c++ LC_ALL=C
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
for name in a b; do
    src="$out/$name"
    git clone --local --no-checkout "$repo" "$src"
    git -C "$src" checkout --detach "$pin"
    test -z "$(git -C "$src" status --porcelain)"
    cmake -S "$src" -B "$src/build" -G 'Unix Makefiles' \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_METAL=OFF \
        -DGGML_CUDA=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
    cmake --build "$src/build" --target llama --parallel "${JOBS:-2}"
    git -C "$src" diff --exit-code HEAD
done
