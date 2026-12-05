<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# CLAUDE.md — `SM-Acoustics/rtfft-rs`

## Skill & Reference Docs
- **Primary skill:** `rust-simd-fft-engineering` (`~/.claude/skills/rust-simd-fft-engineering/SKILL.md`). Always run its 5 Mandatory Engineering Gates before editing kernels.
- **Research & Roadmap:** `docs/RESEARCH_SIMD_FFT_RUST.md`.
- **Benchmarks baseline:** `docs/BENCHMARKS.md` and `docs/benchmarks/`.

## Non-Negotiable Invariants
- `#![no_std]`, `#![forbid(unsafe_code)]`, Rust edition `2024`, MSRV `1.89`, **zero heap allocations** (including setup).
- `fearless_simd = "1.3.0"` safe API only (no `core::arch`, no `unsafe`, no `kernel!`).
- Real FFT `N = 64..=16384` (`M = N / 2`), forward unnormalized, inverse normalized by `1 / N`, split-complex output (`spec_re`, `spec_im` length `M + 1`, `spec_im[0] == spec_im[M] == 0.0`), caller scratch `scratch_len_f32(size) == N`.
- Both monolithic (`rfft_forward`/`rfft_inverse`) and zero-extra-RAM staged (`rfft_forward_step`/`rfft_inverse_step`) APIs must pass `SNR > 120 dB` vs `f64` DFT oracle and Parseval relative error `< 1e-5`.
- ROM profiles pinned by compile-time `const assert!`: default = `163,616 B` (`65,504 B` W1 + `98,112 B` `TW_R4_PKT`), `--features compact-fft-rom` = `16,388 B`.
- Every added/edited file needs SPDX `MPL-2.0` headers (REUSE compliant). Never push directly to `main`.

## Current Workspace State (2026-12-05)
- `perf/neon-stockham-and-cache-opt` (`390bc4ef`): **PR #1 open & CI green** (SoA Stockham + native `fmls`, L1d tiling `s = 16/32/64`, bounds-check elision). Pinned by `SM-Acoustics/rtconv-simd#65` (16/16 CI green).
- `exp/aosoa4-scratch` (`0103c70`, pushed to `origin/exp/aosoa4-scratch`; AVX2 regression fixed, all gates PASS on both devices):
  - **Dispatch:** NEON, SSE4.2, **AVX2+FMA** and WASM128 all run AoSoA-4 (`f32x4`). AoSoA-8 (`f32x8`) stays oracle-tested but `#[cfg(test)]`: on Zen 1 it lost at every `N`, even with the `s = 4` stage on 4-lane halves and contiguous 8-lane twiddles (`+12..21%` at `N = 512..2048`). Re-measure on full-width AVX2 (Zen 2+, Haswell+) before dispatching it.
  - **Root cause of the old `+57..+91%` (even `log2(M)`):** `[f32x8; 8].map(|v| v.split())` in `stage_s4_half_aosoa8`. On `x86_64-pc-windows-msvc` (LLVM 23) std's `#[inline]` `core::array::try_map` was outlined *without* `avx2,fma`: 1 call + 8 out-of-line `split_f32x8` kernel calls + 256 B `memcpy` per butterfly (fixed in H5; rule: no `array::map`/`from_fn` on SIMD values).
  - **x86 128-bit `neg` never folds:** stdarch's `_mm_xor_ps` is an `i64x2` xor, so `f32x4::neg` stays a `vxorps` (no `vfnmadd`/`subps`). Use `mul_diff!` (`p.mul_sub(q, a * b)` on x86, `(-a).mul_add` elsewhere) (H7).
  - **Twiddle ROM is 64 B aligned** (`CacheAligned`): 4 B-aligned statics made Zen 1 timings swing `~10%` build to build (split 128-bit twiddle loads) (H8).
  - **SalatielPC (Zen 1, `run_zen1_ab.py --rounds 9`, `0103c70` vs `390bc4e`, min over rounds, 2 runs):**
    - AVX2: `-1.7%` (64), `-2.8%` (128), `+1.1%` (256), `+0.9..1.2%` (512), `+3.6%` (1024), `-2.3..-2.6%` (2048), `-3.0..-3.4%` (4096), **`-25.0..-30.2%`** (8192), **`-34.8..-35.1%`** (16384).
    - SSE4.2: `-4.5..-6.0%` (64), `-9.4..-13.4%` (128), `-3.8..-12.4%` (256), `-2.7%` (512), `0..-2.5%` (1024), `-1.7..-6.1%` (2048), `-6.6%` (4096), **`-33.1..-33.2%`** (8192), **`-36.1..-41.0%`** (16384).
  - **Cortex-A78 (`taskset 80`, 11 interleaved rounds, `0103c70` vs `161a88f`):** `-0.1..-3.2%` at every `N` (identical per-loop instruction profile; only data alignment / placement changed). The `161a88f` A78 results vs `NativeFft` (`pffft` NEON) therefore still hold: `-18.1%` (64), `-9.0%` (256), `-5.4%` (4096), `-13.8%` (16384), tie at 1024.

## Remote x86-64 Benchmark Harness (`SalatielPC` via Desktop Commander Remote MCP)
- **Device:** `SalatielPC` (`deviceId: "afa1bfec-8de1-4a7d-9af2-b4687547f196"`, Windows 11 PowerShell, AMD Ryzen 3 PRO 2300U Zen 1).
- **Repo checkout:** `C:\Users\SALATIEL-NHPR3\Projetos\rtfft-rs` (on `exp/aosoa4-scratch`).
- **Prebuilt baseline (`390bc4e`) & reusable A/B runner:**
  `C:\Users\SALATIEL-NHPR3\AppData\Local\Temp\rtfft-ab-bins\run_zen1_ab.py`
  - After pushing to `origin/exp/aosoa4-scratch`, run on `SalatielPC`:
    ```powershell
    python C:\Users\SALATIEL-NHPR3\AppData\Local\Temp\rtfft-ab-bins\run_zen1_ab.py --rounds 9
    ```
  - Automatically fetches `origin/exp/aosoa4-scratch`, builds `HEAD` without dirtying git, pins affinity to CPU 2 (`0x4`), runs interleaved AB/BA rounds against the prebuilt `bench_390bc4e.exe` for both **AVX2** and **SSE4.2**, prints median deltas + min/max range, and saves raw CSV.
  - **Noise is one-sided (throttling, background sync): whole rounds can run 2-8x slower, so median per-round deltas can swing +-10%.** Read the min over rounds: `python minstat.py zen1_ab_<sha>.csv` (same folder).
  - Multi-variant A/B without touching the checkout: `python ab_build2.py <label> <git-ref> [--patch f.patch] [--revert <sha>] [--sed "path:old=>new"] [--asm]` (git worktree; `--asm` saves `asm_<label>.s`), then `python ab_multi.py run --rounds 9 390bc4e <label> ...` and `python minstat.py ab_multi_<labels>.csv`. Per-loop asm audit: `python loops_s.py asm_<label>.s <symbol-substring> 30`.

## Next Steps
1. Open PR #2 (`exp/aosoa4-scratch` -> `main`) by hand after review; then bump the `rtfft` pin in `SM-Acoustics/rtconv-simd#65`.
2. Open item: AVX2 `N = 1024` is `+3.6%` vs `390bc4e` on Zen 1 (target `<= +2%`). The R8 pass 0 is store-bound there (16 data + 8 spill stores per iteration; Zen 1 retires 1 store/cycle).
3. If a Zen 2+ / Haswell+ host appears: A/B AoSoA-8 (`rfft_forward_aosoa8`, test-only) vs AoSoA-4 + FMA before changing the AVX2 dispatch.

## Mandatory Verification Commands
```sh
# Local Termux ARM64
cargo fmt --check
cargo clippy --no-default-features -- -D warnings
cargo clippy --no-default-features --features compact-fft-rom -- -D warnings
cargo clippy --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features std
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo test --release --all-features
cargo test --release --features "std,microfft-fallback"
cargo test --release --features "std,compact-fft-rom"

# Remote SalatielPC x86-64 (after git push origin exp/aosoa4-scratch)
# cargo test --release --features std --lib aosoa8 -- --nocapture
# python C:\Users\SALATIEL-NHPR3\AppData\Local\Temp\rtfft-ab-bins\run_zen1_ab.py --rounds 9
```
