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
- `main` = `4d9ad27` (merge of PR #6); `8da17b1` = merge of PR #5; `55b1fca` = merge of PR #2 `exp/aosoa4-scratch` (AoSoA-4 Stockham, `TW_R4_PKT`, H1..H8, debug `inline(always)` gate `48ee92e`). PR #1 (`perf/neon-stockham-and-cache-opt`, `390bc4ef`) closed as superseded. `SM-Acoustics/rtconv-simd#65` merged (`89532ad`, pins `rtfft` `rev = 55b1fca`). The crate stays at `version = "0.1.0"` (no tags, no releases).
- PR #5 `perf/x86-pass0-r8-spills` (merged `8da17b1`, closed issue #3): `pass0_r8_*_half` load the even DFT-4 inputs first and `st_8pkts` stores `r0..3 | i0..3` before transposing `r4..7 | i4..7` -> R8 pass-0 spills `8+8 -> 5+5` (fwd) and `6+6 -> 5+5` (inv) in the Windows `.s` (`149` insns/iter, was `155`). Zen 1 AVX2 `N = 1024`: `+3.6% -> +1.8%` vs `390bc4e` (`-1.7..-2.3%` vs `55b1fca`, 3 runs); A78 unchanged.
- PR #6 `perf/scalar-fpu-dit-fma` (merged `4d9ad27`, embedded part of issue #4): `stockham_r4_stage_scalar` runs `j` outside tiles of `kt = min(256 / s, m / 4s) >= 2` blocks (one twiddle triple per `kt` butterflies), outputs bitwise identical to `main`. Scalar A78 `-1.5..-7.6%` (`N >= 128`), Zen 1 `-1.0..-8.5%` (`N = 256..8192`); `riscv32imafc` / `thumbv7em-none-eabihf`: hardware FP, `0` soft-float, `0` FMA (see below). CI `nostd` also checks `riscv32imafc` + `compact-fft-rom`.
- PR #7 `perf/avx2-fullwidth-aosoa8-eval` (closes issue #4): `#[ignore]` test `aosoa8_vs_aosoa4_avx2` (forced `Level::Avx2`, plus the `detect()` path) + `.github/workflows/avx2-aosoa8-ab.yml` (`workflow_dispatch`, 3 `ubuntu-latest` jobs). AoSoA-8 wins `8..26%` (`N >= 256`) on EPYC 7763 (Zen 3, AVX2-only) and on the AVX-512 runners at the AVX2 level, but loses `9..28%` on Zen 1: no safe discriminator, AVX2 keeps AoSoA-4 + FMA.
- **Kernel facts (see memory / `src/engines/aosoa/mod.rs` docs; modular layout: `src/arch_policy.rs`, `src/tables/`, `src/engines/{scalar,aosoa,soa_wide,staged}/`):**
  - **Dispatch:** NEON, SSE4.2, **AVX2+FMA** and WASM128 all run AoSoA-4 (`f32x4`). AoSoA-8 (`f32x8`) stays oracle-tested but `#[cfg(test)]`: it wins `8..26%` on full-width AVX2 (EPYC 7763 / Zen 4 / Zen 5 / Xeon) but loses `9..28%` on Zen 1, and `Level::Avx2` cannot tell them apart without CPUID (`core::arch`, forbidden). On AVX-512 hosts it is within `-13..+7%` of the SoA kernel. Hosted runners (`gh workflow run avx2-aosoa8-ab.yml`) are mostly AVX-512 machines; the A/B test needs `--features std`. AVX-512 (`LEN == 16`) runs the SoA Stockham kernel.
  - **No `array::map` / `from_fn` on SIMD values:** on `x86_64-pc-windows-msvc` (LLVM 23) `core::array::try_map` was outlined *without* `avx2,fma` (old `+57..+91%`).
  - **x86 128-bit `neg` never folds:** use `mul_diff!` (`p.mul_sub(q, a * b)` on x86, `(-a).mul_add` elsewhere).
  - **Twiddle ROM is 64 B aligned** (`CacheAligned`): 4 B-aligned statics made Zen 1 timings swing `~10%` build to build.
  - **R8 pass 0 floor on x86:** 16 vectors are live when the last input arrives, so 16 xmm cannot avoid every spill; LLVM's pre-RA scheduler sinks the `1/sqrt(2)` multiplies to their uses whatever the source order (odd-first and FMA-output variants also gave 5 spills).
  - **Scalar path** (`SimdBackend::scalar()` and every `Level::Fallback` target, e.g. `riscv32imafc`, `thumbv7em`): SoA Stockham `*_scalar` kernels in `src/engines/scalar/`. `f32::mul_add` does not exist in stable `no_std` (`core` lacks it; `libm::fmaf` is software outside aarch64/x86/wasm32), so no `fmadd.s`/`vfma.f32` can be emitted there from safe stable Rust (H5 blocked). The R4 stage tiles `kt >= 2` blocks per twiddle (`kt >= 8` lost `1..3 pp` on the A78). Rewriting pass 0 with `as_chunks` iterators (no bounds checks) let LLVM auto-vectorize it on the A78: `-19%` at `N = 64` but `+5..9%` elsewhere, so pass 0 stays indexed.

## Remote x86-64 Benchmark Harness (`SalatielPC` via Desktop Commander Remote MCP)
- **Device:** `SalatielPC` (`deviceId: "afa1bfec-8de1-4a7d-9af2-b4687547f196"`, Windows 11 PowerShell, AMD Ryzen 3 PRO 2300U Zen 1).
- **Repo checkout:** `C:\Users\SALATIEL-NHPR3\Projetos\rtfft-rs`. Tools and prebuilt benches live in `C:\Users\SALATIEL-NHPR3\AppData\Local\Temp\rtfft-ab-bins` (`bench_390bc4e.exe`, `bench_m55.exe` = `main` `55b1fca`, ...).
- **A/B any pushed ref (checkout untouched):** `python ab_build2.py <label> <git-ref> [--patch f.patch] [--revert <sha>] [--sed "path:old=>new"] [--asm]` (git worktree; `--asm` saves `asm_<label>.s`), then `python ab_multi.py run --rounds 9 390bc4e m55 <label> ...` (first label = baseline; pinned to CPU 2, rotated interleaved order, AVX2 + SSE4.2) and `python minstat.py ab_multi_<labels>.csv`. Per-loop asm audit: `python loops_s.py asm_<label>.s <symbol-substring> 30`. (`run_zen1_ab.py --rounds 9` still works but only fetches the deleted `origin/exp/aosoa4-scratch`.)
- **Noise is one-sided (throttling, background sync): whole rounds can run 2-8x slower, so median per-round deltas can swing +-10%, and a whole run can be off by ~15% at one `N`.** Read the min over rounds and repeat the run before trusting an outlier.
- **Function placement swings small `N` on Zen 1:** byte-identical AVX2 kernels gave `N = 64` forward `81` or `103..109 ns` depending on where the linker put them (`+-25%`, sign flips between builds). Build both sides with `$env:RUSTFLAGS='-C llvm-args=-align-all-functions=6'` before trusting `N <= 256` deltas, and diff the kernel with `python fn_diff.py asm_a.s asm_b.s <symbol>`. Scalar row: `python ab_scalar.py build|run|stat` (same bench + `SimdBackend::scalar()`), `python ab_scalar_sed.py <label> <ref> "path:old=>new"`; embedded asm audit: `python emb_asm.py <label> <ref>`.

## Next Steps
1. PR #7 (`perf/avx2-fullwidth-aosoa8-eval`): merge after CI is green, then confirm with `gh workflow run avx2-aosoa8-ab.yml` on `main`. Open questions: a safe AVX2 width discriminator (none in `fearless_simd 1.3.0`), and AoSoA-8 vs the SoA kernel on AVX-512 at `N >= 8192` (AoSoA-8 at the AVX2 level was `-6..-34%` vs the dispatched SoA kernel on Zen 4 / Zen 5 / Xeon 8573C; needs a direct-kernel A/B under the `Avx512` token).
2. After each merge to `main`: `SM-Acoustics/rtconv-simd` only needs a new `rtfft` `rev` if it wants the speed-up; `rom_table_bytes()` is unchanged (`163,616 B` / `16,388 B`).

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

# Remote SalatielPC x86-64 (after git push origin <branch>)
# cargo test --release --features std --lib aosoa8 -- --nocapture
# python ab_build2.py <label> origin/<branch>; python ab_multi.py run --rounds 9 390bc4e m55 <label>
```
