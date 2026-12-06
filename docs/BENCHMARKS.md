<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Benchmarks: `rtfft` (`SimdFft`) vs `NativeFft (pffft)` vs `zldsp-fft-rs` vs `MicroFft`

> Empirical host and device timings on non-real-time OSes (Linux x86_64 and rooted Android aarch64), not formal WCET proofs.

## Test Setup

- **Backends compared**:
  - `SimdFft` (`rtfft` / `rtconv-simd` `8fa41c8`): pure safe `#![no_std]` Rust (`fearless_simd 1.3.0`), Stockham auto-sort radix-4/8 over `N/2` split-complex SoA, `1/N`-normalized inverse, zero `alloc`, staged FFT supported.
  - `NativeFft` (`rtconv-kernels-native`, vendored `pffft v1.3.2` C): SSE1 (`4 lanes`, `-mno-fma -ffp-contract=off`) on x86_64; NEON (`4 lanes`) on aarch64. Measured both through `FftBackend` (SoA conversion + `1/N` normalization) and raw `Setup::transform` (`Ordered` / `Unordered`, unnormalized).
  - `zldsp-fft-rs` (`SalatielBM22/zldsp-fft-rs`): safe `#![no_std]` + `alloc` Rust port of `zldsp_fft` (`fearless_simd 1.3.0`), `f32x4` vector width even under `Avx2`, `Rfft<f32>` (`N/2` scaling). Measured both through `FftBackend` (`2/N` normalization) and direct `Rfft::forward_soa`/`backward_soa` (unscaled).
  - `MicroFft` (`microfft 0.6.0`): `#![no_std]` scalar radix-2 baseline.
- **Correctness gate**: every run verified differential equivalence before timing (`UniformConvolver max_diff`: `SimdFft vs NativeFft = 2.15e-6`, `SimdFft vs zldsp-fft = 1.67e-6`).
- **Machines**:
  1. **x86_64**: AMD Ryzen 3 PRO 2300U (`fearless_simd::Avx2+FMA`). Raw log: [ryzen-x86_64.txt](benchmarks/ryzen-x86_64.txt).
  2. **ARM64**: Moto G53 5G (`SM4350`, Kryo 460 Gold `cpu7` @ 2.21 GHz via `taskset 80` under `su`, `fearless_simd::Neon`). Raw log: [moto-g53-aarch64.txt](benchmarks/moto-g53-aarch64.txt).

---

## 1. x86_64 — AMD Ryzen 3 PRO 2300U

### Standalone Real FFT (`ns/call`, median)

| N | `MicroFft` | `SimdFft` (SSE4.2) | `SimdFft` (AVX2) | `NativeFft` (pffft) | `pffft` (Ordered) | `pffft` (Unordered) | `zldsp-fft` (Backend) | `zldsp-fft` (Direct) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 413.8 | 196.0 | 170.7 | 271.0 | 195.4 | 166.7 | 180.2 | **152.3** |
| 128 | 940.1 | 438.9 | 359.3 | 467.3 | 399.1 | **301.2** | 506.2 | 492.1 |
| 256 | 1955.7 | 665.5 | 643.8 | 791.8 | 600.9 | **523.8** | 975.3 | 935.2 |
| 512 | 4104.4 | 1387.5 | 1206.5 | 1519.0 | 1102.2 | **941.0** | 1913.8 | 1888.1 |
| 1024 | 9134.1 | 2691.2 | 2383.0 | 2752.2 | 2225.2 | **1910.8** | 3931.5 | 3850.9 |
| 2048 | 19288.6 | 5908.5 | 5243.1 | 6250.9 | 4690.5 | **4536.6** | 8819.1 | 8422.1 |
| 4096 | 39054.0 | 12951.5 | 11148.0 | 13914.0 | 10811.0 | **9877.5** | 17872.5 | 19451.5 |
| 8192 | 83895.0 | 39356.5 | 31835.5 | 28390.5 | 25223.5 | **22980.0** | 41199.5 | 40862.5 |
| 16384 | 175164.5 | 89032.0 | 74101.0 | 60651.0 | 59473.5 | **47710.0** | 93063.0 | 81251.0 |

### Convolver Integration (`rtconv-simd`, 48 kHz, `µs/block`)

| Engine | IR | `B` / Mode | `MicroFft` (`med`/`p99`) | `SimdFft` (`med`/`p99`) | `NativeFft` (`med`/`p99`) | `zldsp-fft` (`med`/`p99`) |
|---|---:|---|---:|---:|---:|---:|
| `UniformConvolver` | 2048 | 64 | 1.71 / 4.34 | **1.10** / **1.34** | 1.22 / 1.48 | 1.62 / 2.11 |
| `UniformConvolver` | 16384 | 64 | 6.02 / 10.37 | **5.41** / **8.46** | 5.90 / 13.36 | 5.83 / 9.84 |
| `UniformConvolver` | 16384 | 256 | 9.35 / 25.79 | **6.58** / 19.08 | 6.68 / **11.78** | 7.34 / 18.60 |
| `UniformConvolver` | 48000 | 256 | 20.69 / 69.90 | 18.20 / 61.02 | **18.12** / **47.74** | 18.66 / 61.80 |
| `UniformConvolver` | 48000 | 1024 | 39.42 / 122.44 | **26.14** / **77.16** | 30.45 / 97.21 | 33.83 / 98.82 |
| `UniformConvolver` | 48000 | 4096 | 110.60 / 294.73 | 60.02 / 173.22 | **52.38** / **130.69** | 66.33 / 142.64 |
| `HybridConvolver` | 16384 | `BURST` | 1.18 / 11.22 | 1.17 / **8.30** | **0.99** / 10.03 | 1.08 / 10.70 |
| `HybridConvolver` | 16384 | `SPREAD` | 3.23 / 8.51 | **2.66** / **4.81** | 2.68 / 4.90 | 2.71 / 5.26 |
| `NonUniformConvolver` | 16384 | `D32..2048` | 3.09 / 66.50 | 2.85 / **29.29** (staged) | 3.28 / 32.81 | **2.77** / 39.02 |


### `exp/aosoa4-scratch` A/B on Zen 1 (`0103c70` vs `390bc4e`, fwd + inv `ns/call`)

AoSoA-4 Stockham (`f32x4`, AVX2 with FMA) vs the previous SoA Stockham (`390bc4e`, `f32x8` on AVX2).
Measured with `run_zen1_ab.py --rounds 9`: interleaved AB/BA processes, pinned to CPU 2,
`x86_64-pc-windows-msvc`, `rustc 1.100.1` / LLVM `23.1.5`. Each process reports the median of
200..500 timed batches. The table gives the **minimum over the 9 rounds**, because noise on this
laptop is one-sided (throttling). `Δ` covers 2 independent runs. Correctness: `Avx2` SNR
`> 137 dB`, Parseval `< 1e-7`.

| N | AVX2 `390bc4e` | AVX2 `0103c70` | AVX2 `Δ` | SSE4.2 `390bc4e` | SSE4.2 `0103c70` | SSE4.2 `Δ` |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 181.2 | 178.1 | -1.7% | 206.2 | 196.9 | -4.5..-6.0% |
| 128 | 340.6 | 331.2 | -2.8% | 400.0 | 362.5 | -9.4..-13.4% |
| 256 | 553.1 | 559.4 | +1.1% | 662.5 | 637.5 | -3.8..-12.4% |
| 512 | 1031.2 | 1043.8 | +0.9..+1.2% | 1262.5 | 1228.1 | -2.7% |
| 1024 | 2100.0 | 2175.0 | +3.6% | 2462.5 | 2462.5 | 0.0..-2.5% |
| 2048 | 4262.5 | 4162.5 | -2.3..-2.6% | 5062.5 | 4975.0 | -1.7..-6.1% |
| 4096 | 10100.0 | 9800.0 | -3.0..-3.4% | 11300.0 | 10550.0 | -6.6% |
| 8192 | 27350.0 | 20500.0 | **-25.0..-30.2%** | 34700.0 | 23200.0 | **-33.1..-33.2%** |
| 16384 | 69900.0 | 45550.0 | **-34.8..-35.1%** | 82750.0 | 48850.0 | **-36.1..-41.0%** |

Notes:
- AVX2 dispatches the 128-bit AoSoA-4 kernel. With 256-bit AoSoA-8, Zen 1's split 128-bit datapaths gave +8..+21% at `N = 256..4096`, even with contiguous 8-lane twiddles.
- The ARM64 `cpu7` (`taskset 80`) A/B of `0103c70` vs `161a88f` (11 interleaved rounds) shows no regression: -0.1..-3.2% at every `N`.

### PR #5 (`perf/x86-pass0-r8-spills`, issue #3): R8 pass-0 spills on Zen 1 (fwd + inv `ns/call`)

`pass0_r8_*_half` now finish the even DFT-4 before loading the odd inputs, and `st_8pkts` stores
`r0..3 | i0..3` before transposing `r4..7 | i4..7`. Windows `.s` of the AVX2 R8 pass-0 loop:
`155 -> 149` instructions, spills `8+8 -> 5+5` (forward) and `6+6 -> 5+5` (inverse). Zero spills is
not reachable with 16 `xmm`: 16 vectors are live when the last input arrives.
`ab_multi.py run --rounds 9 390bc4e m55 v3` (`v3` = this PR), 2 runs; cells are the **minimum over all 18 rounds**
(`m55` = `main` `55b1fca`). A third run (`m55` vs `v3`, 15 rounds) gave AVX2 `N = 1024` `-2.3%` and
SSE4.2 `N = 4096` `-3.3%` (one 9-round run had shown a one-sided `+15%` outlier there).

| N | AVX2 `390bc4e` | AVX2 `55b1fca` | AVX2 PR #5 | vs `390bc4e` | vs `55b1fca` | SSE4.2 `390bc4e` | SSE4.2 `55b1fca` | SSE4.2 PR #5 | vs `390bc4e` | vs `55b1fca` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 181.2 | 178.1 | 175.0 | -3.4% | -1.7% | 206.2 | 196.9 | 200.0 | -3.0% | +1.6% |
| 128 | 340.6 | 328.1 | 306.2 | -10.1% | -6.7% | 400.0 | 362.5 | 359.4 | -10.2% | -0.9% |
| 256 | 553.1 | 559.4 | 562.5 | +1.7% | +0.6% | 662.5 | 637.5 | 621.9 | -6.1% | -2.4% |
| 512 | 1031.2 | 1043.8 | 1006.2 | -2.4% | -3.6% | 1262.5 | 1225.0 | 1200.0 | -5.0% | -2.0% |
| 1024 | 2100.0 | 2175.0 | 2137.5 | **+1.8%** | -1.7% | 2462.5 | 2462.5 | 2387.5 | -3.0% | -3.0% |
| 2048 | 4250.0 | 4162.5 | 4150.0 | -2.4% | -0.3% | 5037.5 | 4962.5 | 4937.5 | -2.0% | -0.5% |
| 4096 | 10100.0 | 9750.0 | 9550.0 | -5.4% | -2.1% | 11300.0 | 10550.0 | 10300.0 | -8.8% | -2.4% |
| 8192 | 28200.0 | 20300.0 | 20350.0 | -27.8% | +0.2% | 34550.0 | 23200.0 | 23150.0 | -33.0% | -0.2% |
| 16384 | 69050.0 | 45300.0 | 44500.0 | -35.6% | -1.8% | 76500.0 | 49350.0 | 47700.0 | -37.6% | -3.3% |

`+1.6%` (SSE4.2 64) and `+0.6%` (AVX2 256) are one timer quantum (`3.1 ns`). Cortex-A78
(`taskset 80`, 11 interleaved rounds, `55b1fca` vs PR #5): min-vs-min `-0.2..+0.1%` at every `N`.

### PR #6 (`perf/scalar-fpu-dit-fma`, issue #4 embedded part): scalar path (`SimdBackend::scalar()`)

`stockham_r4_stage_scalar` runs the `j` loop outside tiles of `kt = min(256 / s, m / 4s) >= 2` blocks,
so each `(W^j, W^2j, W^3j)` triple (two ROM lookups, a complex product, the `s == 4` / `j < h` selects)
serves `kt` butterflies. The butterfly arithmetic is unchanged: outputs are **bitwise identical** to
`main` (default and `compact-fft-rom`, `N = 64..=16384`, forward + inverse).

**FMA (H5) is not reachable:** `f32::mul_add` does not exist in `core` (`no_std`: `E0599` on rustc
`1.100.1`, MSRV `1.89`), `libm::fmaf` is software outside aarch64/x86/wasm32, and Rust never contracts
`a*b + c`. `cargo rustc --release --no-default-features [--features compact-fft-rom] --lib --target <t> -- --emit asm`
(rustc `1.100.1`, `emb_asm.py`) counts over the whole library:

| Target | ROM | `main` FMA / HW `fmul,fadd,fsub` / soft-float calls | PR #6 |
|---|---|---:|---:|
| `riscv32imafc-unknown-none-elf` | default | `0 / 738 / 0` | `0 / 898 / 0` |
| `riscv32imafc-unknown-none-elf` | compact | `0 / 738 / 0` | `0 / 910 / 0` |
| `thumbv7em-none-eabihf` | default | `0 / 593 / 0` | `0 / 689 / 0` |
| `thumbv7em-none-eabihf` | compact | `0 / 593 / 0` | `0 / 689 / 0` |

The extra FP instructions are the second (tiled) butterfly body. Scalar `fwd + inv` ns, **minimum** over rounds:

| N | A78 `main` | A78 PR #6 | A78 delta | Zen 1 `main` | Zen 1 PR #6 | Zen 1 delta |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 473.5 | 476.0 | +0.5% | 415.6 | 425.0 | +2.3% |
| 128 | 1117.8 | 1100.9 | -1.5% | 778.1 | 800.0 | +2.8% |
| 256 | 2298.1 | 2238.0 | -2.6% | 1740.6 | 1721.9 | -1.1% |
| 512 | 5600.9 | 5242.8 | -6.4% | 3893.8 | 3800.0 | -2.4% |
| 1024 | 11509.7 | 10855.7 | -5.7% | 7875.0 | 7525.0 | -4.4% |
| 2048 | 28230.8 | 26086.4 | -7.6% | 18800.0 | 17200.0 | -8.5% |
| 4096 | 56462.0 | 52769.0 | -6.5% | 37700.0 | 36450.0 | -3.3% |
| 8192 | 131846.0 | 123385.0 | -6.4% | 102400.0 | 101350.0 | -1.0% |
| 16384 | 269038.5 | 257807.5 | -4.2% | 210700.0 | 212000.0 | +0.6% |

A78: `taskset 80`, 9 interleaved rounds; the `SimdFft (best)` NEON row moved `-0.3..+1.3%` (code untouched).
Zen 1: `ab_scalar.py`, CPU 2, 18 rounds (2 runs agree within `0.4 pp`), both builds with `-C llvm-args=-align-all-functions=6`.
At `N <= 128` Zen 1 deltas are placement, not the change: `N = 64` runs the same algorithm as `main`
(`kt = 1`), the `kt >= 8` variant (same algorithm as `main` at `N = 128`) gave `+10.4%` there, and the
byte-identical AVX2 kernel gave `N = 64` forward `+27%` without and `-26%` with 64 B function alignment.
AVX2 / SSE4.2 rows (aligned builds, code untouched): `-1.3..+1.5%` for `N >= 128`.

### PR #7 (`perf/avx2-fullwidth-aosoa8-eval`, issue #4): AoSoA-8 vs AoSoA-4 + FMA at the AVX2 level

`cargo test --release --features std --lib aosoa8_vs_aosoa4_avx2 -- --ignored --nocapture` forces
`Level::Avx2` (even on AVX-512 hosts), rotates the variant order every round and reports the
**minimum over 21 rounds** of `fwd + inv` (median of 31 batches per cell). GitHub-hosted runs:
`.github/workflows/avx2-aosoa8-ab.yml` (3 `ubuntu-latest` jobs per run, CPU printed by the test);
Zen 1: `aosoa8_ab.py` on `AMD Ryzen 3 PRO 2300U (Zen 1, Windows 11)` (CPU 2). Cells: AoSoA-8 vs AoSoA-4 + FMA (negative = AoSoA-8 faster).
`N = 64` runs the AoSoA-4 kernel in both columns (AoSoA-8 shortcut), so it shows the noise floor.

| N | Zen 1 2300U (`Avx2`) | EPYC 7763 Zen 3 (`Avx2`) | EPYC 9V74 Zen 4 | EPYC 9V45 Zen 5 | Xeon 6975P-C | Xeon 8573C |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | -1.1% | -10.0% | +0.5% | -1.4% | +1.4% | +0.2% |
| 128 | +16.5% | +0.5% | +11.6% | +0.9% | +14.0% | +3.4% |
| 256 | +9.7% | -7.9% | -10.7% | -14.0% | -9.5% | -8.1% |
| 512 | +25.3% | -14.9% | -15.8% | -20.5% | -17.1% | -16.3% |
| 1024 | +8.9% | -18.9% | -17.7% | -22.2% | -17.1% | -15.1% |
| 2048 | +24.8% | -14.4% | -18.5% | -25.6% | -16.5% | -19.3% |
| 4096 | +14.4% | -21.5% | -19.5% | -24.2% | -12.2% | -15.6% |
| 8192 | +14.4% | -14.7% | -20.0% | -23.4% | +7.2% | +4.7% |
| 16384 | +8.8% | -18.8% | -19.6% | -22.9% | +1.2% | +3.1% |

Zen 1: 3 runs, `+9..+28%` at every `N >= 128` (column = last run). EPYC 9V74: 2 jobs within `1.5 pp`.
All hosts except Zen 1 and the EPYC 7763 report AVX-512, so `SimdBackend::detect()` runs the SoA
AVX-512 kernel there; AoSoA-8 (forced AVX2) vs that dispatched path (`detect()` timings include the
public API's validation): Xeon 8573C `-12.4 / -2.0 / -5.1 / -0.5 / +5.1 / +7.2 / +0.6 / -8.9 / -6.4%`,
EPYC 9V45 `-11.4 / +0.8 / -4.6 / +1.6 / -0.5 / +5.7 / -6.3 / -2.1 / -13.4%`, EPYC 9V74 (2 jobs)
`-15.9 / -0.8 / -6.3 / -0.8 / +1.9 / -1.8 / -0.7 / -25.0 / -34.4%` (`N = 64..16384`).

**Decision:** AVX2 keeps AoSoA-4 + FMA. AoSoA-8 wins clearly on full-width AVX2 (EPYC 7763: the
only AVX2-only full-width runner) but regresses Zen 1 by up to `+28%`. Both are `Level::Avx2`, and
separating them needs CPUID / feature heuristics through `core::arch` / `std::arch`, which the crate
forbids. On AVX-512 hosts AoSoA-8 is not a clear win over the SoA kernel at `N <= 4096`; at `N = 8192..16384`
it was faster on all three models (`-6..-34%`), a follow-up that needs its own A/B (AoSoA-8 under the
`Avx512` token vs the SoA kernel called directly). AoSoA-8 stays
`#[cfg(test)]` (oracle-tested, `0 B` extra ROM); re-run the workflow (`gh workflow run
avx2-aosoa8-ab.yml`) if a safe discriminator appears in `fearless_simd`.

---

## 2. ARM64 — Moto G53 5G (`SM4350`, `cpu7` @ 2.21 GHz, NEON)

### Standalone Real FFT (`ns/call`, median)

| N | `MicroFft` | `SimdFft` (NEON) | `NativeFft` (pffft) | `pffft` (Ordered) | `pffft` (Unordered) | `zldsp-fft` (Backend) | `zldsp-fft` (Direct) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 712.9 | 275.1 | 296.2 | 232.8 | **200.2** | 278.3 | 265.3 |
| 128 | 1477.8 | 563.2 | 566.4 | 432.9 | **382.4** | 706.4 | 693.3 |
| 256 | 3126.6 | 1030.3 | 1041.7 | 804.0 | **699.9** | 1432.3 | 1393.2 |
| 512 | 6743.2 | 2306.3 | 2050.8 | 1691.1 | **1503.9** | 3170.6 | 3116.9 |
| 1024 | 14485.6 | 4570.4 | 4160.1 | 3457.0 | **3092.4** | 6699.1 | 6555.9 |
| 2048 | 31100.4 | 10397.2 | 9492.1 | 7597.5 | **6875.0** | 14791.6 | 14564.0 |
| 4096 | 67682.0 | 21589.0 | 20286.5 | 16015.5 | **14583.5** | 32161.5 | 31536.0 |
| 8192 | 144088.5 | 50234.5 | 45807.5 | 37604.5 | **34193.0** | 70312.5 | 68776.0 |
| 16384 | 309401.0 | 108645.5 | 108906.5 | 92499.5 | **85130.5** | 156224.5 | 154999.5 |

### Convolver Integration (`rtconv-simd`, 48 kHz, `µs/block`)

| Engine | IR | `B` / Mode | `MicroFft` (`med`/`p99`) | `SimdFft` (`med`/`p99`) | `NativeFft` (`med`/`p99`) | `zldsp-fft` (`med`/`p99`) |
|---|---:|---|---:|---:|---:|---:|
| `UniformConvolver` | 2048 | 64 | 2.55 / 2.66 | **1.61** / **1.67** | **1.61** / **1.67** | 1.77 / 1.82 |
| `UniformConvolver` | 16384 | 64 | 15.68 / 16.93 | **14.64** / **15.89** | 14.69 / 16.30 | 14.84 / 16.25 |
| `UniformConvolver` | 16384 | 256 | 21.88 / 24.79 | 17.19 / 21.46 | **16.93** / **18.33** | 18.49 / 20.26 |
| `UniformConvolver` | 48000 | 256 | 65.21 / 83.91 | 60.94 / 76.41 | **59.69** / **74.01** | 61.67 / 75.36 |
| `UniformConvolver` | 48000 | 1024 | 76.30 / 96.20 | 55.00 / 69.06 | **53.75** / **68.54** | 58.85 / 74.01 |
| `UniformConvolver` | 48000 | 4096 | 224.06 / 271.20 | 132.13 / 167.03 | **125.31** / **152.92** | 151.15 / 192.03 |
| `HybridConvolver` | 16384 | `BURST` | 1.25 / 18.80 | 1.25 / **16.46** | **1.20** / 16.56 | 1.25 / 17.29 |
| `HybridConvolver` | 16384 | `SPREAD` | 5.62 / 6.36 | **5.62** / **6.09** | 5.62 / 6.20 | 5.73 / 6.25 |
| `HybridConvolver` | 65536 | `SPREAD` | 7.76 / 20.62 | **7.71** / 10.68 | 7.76 / **9.84** | **7.71** / 12.34 |
| `NonUniformConvolver` | 16384 | `D32..2048` | 3.07 / 112.86 | **2.60** / 54.01 (staged) | **2.60** / **52.24** | **2.60** / 66.98 |
