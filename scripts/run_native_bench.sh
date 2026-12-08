#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0
#
# Builds and runs the unified roundtrip benchmark suite on this host:
#   1. Rust `bench_export` (rtfft, realfft, rustfft, zldsp-fft, microfft)
#   2. PFFFT (marton78/pffft, C)    -> crates/rtfft-bench/native/pffft_bench.c
#   3. KFR   (kfrlib/kfr, C++20)    -> crates/rtfft-bench/native/kfr_bench.cpp
# and concatenates all rows into one CSV (single header).
#
# License isolation: PFFFT and KFR (GPLv2+) are fetched at pinned commits into $TMPDIR and
# built there; no third-party source enters the repository and KFR is never linked into the
# MPL-2.0 Rust crates. Only CSV output is kept.
#
# Usage: scripts/run_native_bench.sh --out CSV --cpu LABEL [--evidence STATUS] [--rounds R]
#        [--pin "taskset 80"] [--spectrum CSV] [--no-kfr] [--no-rust] [--cargo-features F]
# Compilers: CC/CXX (default clang/clang++), flags -O3 -march=native for both.
set -euo pipefail

PFFFT_REPO=https://github.com/marton78/pffft
PFFFT_REV=649cf9e4819647460636174ed28539480bd368b5
KFR_REPO=https://github.com/kfrlib/kfr
KFR_REV=3f261d734a8854a92365218a1751f404d23d4b39 # KFR 7.3.0

OUT="" CPU="" EVIDENCE=HOST_TESTED ROUNDS=21 PIN="" SPECTRUM="" KFR=1 RUST=1 FEATURES=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2 ;;
    --cpu) CPU=$2 ;;
    --evidence) EVIDENCE=$2 ;;
    --rounds) ROUNDS=$2 ;;
    --pin) PIN=$2 ;;
    --spectrum) SPECTRUM=$2 ;;
    --cargo-features) FEATURES=$2 ;;
    --no-kfr) KFR=0; shift; continue ;;
    --no-rust) RUST=0; shift; continue ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift 2
done
[ -n "$OUT" ] && [ -n "$CPU" ] || { echo "--out and --cpu are required" >&2; exit 2; }

ROOT=$(cd "$(dirname "$0")/.." && pwd)
NATIVE=$ROOT/crates/rtfft-bench/native
WORK=${TMPDIR:-/tmp}/rtfft-native
CC=${CC:-clang}
CXX=${CXX:-clang++}
FLAGS="-O3 -march=native"
LIBM=-lm
CXXRT=""
# MSVC CRT: no libm; the CMake-built KFR uses the DLL runtime (/MD), so match it.
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) LIBM="" CXXRT="-fms-runtime-lib=dll" ;; esac
GEN=()
command -v ninja >/dev/null && GEN=(-G Ninja)
mkdir -p "$WORK" "$(dirname "$OUT")"

# fetch DIR REPO REV: shallow checkout of one pinned commit.
fetch() {
  if [ "$(git -C "$1" rev-parse HEAD 2>/dev/null)" != "$3" ]; then
    rm -rf "$1" && git init -q "$1"
    git -C "$1" fetch -q --depth 1 "$2" "$3"
    git -C "$1" checkout -q FETCH_HEAD
  fi
}

# run LOG CMD...: pinned run; stdout is CSV, stderr is a progress log.
run() {
  local log=$1; shift
  # shellcheck disable=SC2086 # PIN is an intentional word-split command prefix
  $PIN "$@" 2> >(tee "$WORK/$log" >&2)
}

TMP_CSV=$WORK/rows.csv
: > "$TMP_CSV"
status=0

if [ "$RUST" = 1 ]; then
  args=(--rounds "$ROUNDS" --cpu "$CPU" --evidence "$EVIDENCE" --bench-csv "$WORK/rust.csv")
  [ -n "$SPECTRUM" ] && args+=(--spectrum-csv "$SPECTRUM")
  cargo build --release -p rtfft-bench --bin bench_export ${FEATURES:+--features "$FEATURES"} \
    --manifest-path "$ROOT/Cargo.toml"
  run rust.log "$ROOT/target/release/bench_export" "${args[@]}" || status=$?
  cat "$WORK/rust.csv" >> "$TMP_CSV"
  # Residual columns vs an mpmath 50-digit reference (bench_export only exports exact raw data).
  [ -n "$SPECTRUM" ] && { python3 "$ROOT/scripts/gen_f64_golden.py" --spectrum "$SPECTRUM" || status=$?; }
fi

fetch "$WORK/pffft" "$PFFFT_REPO" "$PFFFT_REV"
cmake -S "$WORK/pffft" -B "$WORK/pffft/build" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_C_FLAGS_RELEASE="$FLAGS" -DCMAKE_CXX_FLAGS_RELEASE="$FLAGS" \
  -DPFFFT_BUILD_TESTS=OFF -DPFFFT_BUILD_BENCHMARKS=OFF -DPFFFT_BUILD_EXAMPLES=OFF \
  -DPFFFT_USE_FFTPACK=OFF -DINSTALL_PFFFT=OFF > "$WORK/pffft_cmake.log"
cmake --build "$WORK/pffft/build" --config Release --target PFFFT > "$WORK/pffft_build.log"
# PFFFT_STATIC_DEFINE: static archive, no __declspec(dllimport) on Windows.
$CC $FLAGS -std=c11 -DPFFFT_STATIC_DEFINE -I "$WORK/pffft/include" "$NATIVE/pffft_bench.c" \
  "$(find "$WORK/pffft/build" \( -name 'libpffft.a' -o -name 'pffft.lib' \) -not -path '*/Debug/*' | head -1)" \
  $LIBM -o "$WORK/pffft_bench"
header=1; [ -s "$TMP_CSV" ] && header=0
run pffft.log "$WORK/pffft_bench" --rounds "$ROUNDS" --cpu "$CPU" --evidence "$EVIDENCE" \
  --header "$header" >> "$TMP_CSV" || status=$?

if [ "$KFR" = 1 ]; then
  fetch "$WORK/kfr" "$KFR_REPO" "$KFR_REV"
  cmake -S "$WORK/kfr" -B "$WORK/kfr/build" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CXX_FLAGS_RELEASE="$FLAGS" \
    -DKFR_ARCH=host -DKFR_ENABLE_MULTIARCH=OFF -DKFR_ENABLE_AUDIO=OFF -DKFR_ENABLE_IO=OFF \
    -DKFR_ENABLE_DSP=OFF -DENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$WORK/kfr/install" \
    > "$WORK/kfr_cmake.log"
  cmake --build "$WORK/kfr/build" --config Release > "$WORK/kfr_build.log"
  cmake --install "$WORK/kfr/build" --config Release > /dev/null
  $CXX $FLAGS $CXXRT -std=c++20 -I "$WORK/kfr/install/include" -I "$NATIVE" "$NATIVE/kfr_bench.cpp" \
    -L "$WORK/kfr/install/lib" -lkfr_dft -o "$WORK/kfr_bench"
  run kfr.log "$WORK/kfr_bench" --rounds "$ROUNDS" --cpu "$CPU" --evidence "$EVIDENCE" \
    --header 0 >> "$TMP_CSV" || status=$?
fi

mv "$TMP_CSV" "$OUT"
echo "wrote $OUT ($(($(wc -l < "$OUT") - 1)) rows, exit status $status)" >&2
exit "$status"
