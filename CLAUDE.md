<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# CLAUDE.md — `SM-Acoustics/rtfft-rs`

## Skill & Reference Docs
- **Primary skill:** `rust-simd-fft-engineering` (installed at `~/.claude/skills/rust-simd-fft-engineering/SKILL.md`). Always run its 5 Mandatory Engineering Gates before editing kernels.
- **Research & Roadmap:** `docs/RESEARCH_SIMD_FFT_RUST.md`.
- **Benchmarks baseline:** `docs/BENCHMARKS.md` and `docs/benchmarks/`.

## Non-Negotiable Invariants
- `#![no_std]`, `#![forbid(unsafe_code)]`, Rust edition `2024`, MSRV `1.89`, **zero heap allocations** (including setup).
- `fearless_simd = "1.3.0"` safe API only (no `core::arch`, no `unsafe`, no `kernel!`).
- Real FFT `N = 64..=16384` (`M = N / 2`), forward unnormalized, inverse normalized by `1 / N`, split-complex output (`spec_re`, `spec_im` length `M + 1`, `spec_im[0] == spec_im[M] == 0.0`), caller scratch `scratch_len_f32(size) == N`.
- Both monolithic (`rfft_forward`/`rfft_inverse`) and zero-extra-RAM staged (`rfft_forward_step`/`rfft_inverse_step`) APIs must pass `SNR > 120 dB` vs `f64` DFT oracle and Parseval relative error `< 1e-5`.
- `--features compact-fft-rom` must stay `16,388 B` (`4097 f32` quarter-wave ROM).
- Every added/edited file needs SPDX `MPL-2.0` headers (REUSE compliant). Never push directly to `main`.

## Current Workspace State (Termux ARM64 — Moto Edge 40 Neo, Cortex-A78 @ 2.5 GHz)
- `perf/neon-stockham-and-cache-opt` (`390bc4ef`): **PR #1 open & CI green** (SoA Stockham + native `fmls`, L1d tiling `s = 16/32/64`, bounds-check elision). Also pinned by `SM-Acoustics/rtconv-simd#65` (16/16 CI green).
- `exp/aosoa4-scratch` (current local branch, uncommitted): **AoSoA-4 v2 prototype** (`src/simd_fft_aosoa.rs` + `TW_R4_PKT` in `build.rs`/`src/simd_fft_tables.rs`, ROM `163,616 B`).
  - Measured on Cortex-A78 (`taskset 80`): beats `NativeFft` (`pffft` C NEON) at `N = 64` (`189.9` vs `229 ns`), `256` (`728.4` vs `784 ns`), `4096` (`14654` vs `14951 ns`), `16384` (`73076.5` vs `79897 ns`), and is within `+5.9%` at `N = 1024` (`3240.2` vs `3061 ns`) and `+0.5%..+1.0%` of raw `pffft Ordered` at `N = 64` and `16384`.
  - Assembly verified: `48–51` instructions per packed R4 loop (`3 fmla`, `3 fmls`, `0 fneg`, `7 ldp q`, `4 stp q`, `0 stack spills`, `0 panic edges`).

## Verified `fearless_simd 1.3.0` Idioms
- Use `(-x).mul_add(y, acc)` instead of `mul_sub` (on NEON, `mul_sub` expands to `mul_add(a, b, -c)` emitting `fneg`; `(-x).mul_add` lowers to native `fmls` on NEON and `vfnmadd231ps` on AVX2).
- `fearless_simd 1.3.0` provides native `v.slide::<SHIFT>(other)` (`ext` on NEON, `vpalignr` on AVX2) and `v.reverse()` (`swizzle_dyn`/`tbl`). Always check `llvm-objdump` before replacing array-literal shuffles.
- Stable Rust 1.89 does not allow `[f32; 2 * W]` in generic const expressions — use `[[f32; W]; 2]` or explicit concrete chunk sizes.

## Prioritized Implementation Tasks
1. **H3 (quick win on `exp/aosoa4-scratch`):** Benchmark `v.slide::<1>(nxt)` / `prev.slide::<3>(cur)` vs manual `ext1_f32x4`/`ext3_f32x4` and `v.reverse()` vs `reverse_f32x4` on Cortex-A78 (`taskset 80` + `llvm-objdump`); keep only what wins.
2. **H1 (x86-64 portability — `AoSoA-8` + `KB = 1`):** Generalize/add `AoSoA-8` (`W = 8`, 64 B packets, `TW_R4_PKT_8` or shared packed table) for `S::f32s::LEN == 8` (AVX2+FMA) and ensure `KB = 1` on 16-register x86-64 targets (removing `KB = 4` spill risk in `simd_fft_stockham.rs` on SSE4.2/AVX2).
3. **H2 (optional — close `+5.9%` at `N = 1024` on A78):** Prototype safe 4-way vertical real FFT (`radf4`/`radb4`) under identical contract (SoA + `1/N`, `scratch == N`) and accept only if `>= 5%` faster in `N = 512..2048` with no `> 3%` regression elsewhere.
4. **H4 (ROM & downstream sync):** Decide ROM profile (`default` with `TW_R4_PKT` vs opt-in feature), keep `compact-fft-rom == 16,388 B`, and sync `~/rtconv-simd` (`tests/public_api.rs` + `native_bench` vs `pffft`).

## Mandatory Verification Commands (Termux ARM64)
```sh
cargo fmt --check
cargo clippy --no-default-features -- -D warnings
cargo clippy --no-default-features --features compact-fft-rom -- -D warnings
cargo clippy --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo test --release --all-features
cargo test --release --features compact-fft-rom

# Pinned Cortex-A78 (cpu7) benchmark
BIN=$(cargo bench --features "std,microfft-fallback" --no-run --message-format=json 2>/dev/null | \
  python3 -c "import sys,json
for l in sys.stdin:
    d=json.loads(l)
    if d.get('target',{}).get('name')=='fft_bench' and d.get('executable'):
        print(d['executable'])")
taskset 80 "$BIN"
```
