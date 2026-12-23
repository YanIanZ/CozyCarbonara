#!/usr/bin/env bash
# Rebuild only ggml-cpu from a pristine q1_build_pair checkout. Never mutate A.
set -euo pipefail
pin=7b923e60af99239b876f33c192b736623ab573cf
src=$(cd "${1:?clean pair/a checkout}" && pwd)
mode=${2:?no-fp16 or kernel}
out=${3:?new output directory}
test "$(git -C "$src" rev-parse HEAD)" = "$pin"
test -z "$(git -C "$src" status --porcelain)"
test -f "$src/build/bin/libllama.dylib"
mkdir "$out"
out=$(cd "$out" && pwd)
git clone --no-checkout "$src" "$out/src"
git -C "$out/src" checkout --detach "$pin"
case "$mode" in
    no-fp16)
        test "$(uname -m)" = arm64
        flags=-U__ARM_FEATURE_FP16_VECTOR_ARITHMETIC ;;
    kernel)
        git -C "$out/src" apply "$(cd "$(dirname "$0")" && pwd)/../native/q2-cpu-mmid.patch"
        flags=-DCOZY_Q2_KERNEL ;;
    *) exit 2 ;;
esac
export CC=cc CXX=c++ LC_ALL=C
unset CPPFLAGS LDFLAGS
export CFLAGS="$flags" CXXFLAGS="$flags"
cmake -S "$out/src" -B "$out/build" -G 'Unix Makefiles' \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_METAL=OFF \
    -DGGML_CUDA=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$out/build" --target ggml-cpu --parallel "${JOBS:-2}"
mkdir "$out/lib"
for path in "$src/build/bin"/lib*; do
    case "$(basename "$path")" in
        libggml-cpu.*) ln -s "$out/build/bin/$(basename "$path")" "$out/lib/" ;;
        *) ln -s "$path" "$out/lib/" ;;
    esac
done
