<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Benchmarks: `rtfft` vs PFFFT (C) vs KFR (C++20) vs Rust FFT crates, x86-64 / ARM64 / RISC-V

> Empirical timings on non-real-time OSes (Windows 11, Android, GitHub `ubuntu-latest`) and on bare-metal ESP32-C6. They are not WCET proofs. Raw values (`min/median/p95` in ns, GFLOP/s, SNR in dB) live unrounded in [`docs/benchmarks/csv/`](benchmarks/csv). Figures, tables and the text below round with ABNT NBR 5891:2014 (round-half-even). The full per-platform tables (every engine, suite, domain and N) are generated into [`docs/benchmarks/TABLES.md`](benchmarks/TABLES.md) by `scripts/bench_tables.py`.

## Evidence levels and contract

- **Unified roundtrip contract**: every row times `forward + normalized 1/N inverse` producing `y ~= x`. Roundtrip SNR is verified before timing: `> 100 dB` for f32, `> 260 dB` for f64, `> 140 dB` for Q1.31 and `>= 72 dB` for Q1.15. A case that fails is left out of the CSV and makes the run exit non-zero; every published run had 0 failures. Measurement: 21 rounds whose order rotates between cases, each round a ~2 ms batch (~20 ms on ESP32-C6) after warm-up, reporting min, median and p95. In-place cases include the input copy inside the timed call. GFLOP/s is `5 N log2 N / min_ns` for RFFT and `10 N log2 N / min_ns` for CFFT, mixed-radix, Bluestein and 2D.
- **CSV schema** (shared by `bench_export`, `native/pffft_bench.c`, `native/kfr_bench.cpp` and the ESP32-C6 firmware): `engine,lang,domain,kind,layout,arch,cpu,evidence_status,n,min_ns,median_ns,p95_ns,gflops,snr_db`.
- **C/C++ baselines** are built by [`scripts/run_native_bench.sh`](../scripts/run_native_bench.sh) with `clang -O3 -march=native`:
  - PFFFT is `marton78/pffft@649cf9e`. Its f32 path is SSE1 (4 lanes) on x86, by PFFFT's own design, and NEON on ARM64; its f64 path is AVX or NEON.
  - KFR is 7.3.0 (`kfrlib/kfr@3f261d7`), C++20, built with `KFR_ARCH=host`.
  - PFFFT is reported twice. `PFFFT (Ordered+1/N)` is the canonical-order spectrum. `PFFFT (Unordered raw)` keeps PFFFT's internal z-domain order. Both apply `1/N`, so `y ~= x` holds for both.
  - PFFFT rejects `N = 1000` (no radix-5² support in `new_setup`), so that cell is `n/a`.
- **License isolation**: PFFFT and KFR (GPLv2+) are fetched at pinned commits into `$TMPDIR` (locally) or `$RUNNER_TEMP` (in CI) and built standalone. No third-party source is committed, KFR is never linked into an MPL-2.0 crate, and only CSV rows are kept.

| Platform (label in CSV) | Evidence | How it was run |
|---|---|---|
| `ARM Cortex-A78 (cpu7)` | `HOST_TESTED` | Termux, `taskset 80`, Rust + PFFFT + KFR (clang `-march=native`) |
| `Snapdragon SM4350 Kryo 460 Gold` (Moto G53 5G) | `DEVICE_VERIFIED` | rooted, `su` + `taskset 80` (`cpu7`, part `0x804`, 2,208 GHz max, `schedutil`). Rust as a static `aarch64-unknown-linux-musl` binary; PFFFT cross-built with `clang -O3 -mcpu=cortex-a76` (Kryo 460 Gold is A76-derived) because the phone has no compiler. No KFR. |
| `AMD Ryzen 3 PRO 2300U (Zen 1)` | `HOST_TESTED` | Windows 11, clang-cl ABI + Ninja, process affinity CPU 2 (mask `0x4`), High priority |
| `ESP32-C6 RV32IMAC 160 MHz` | `DEVICE_VERIFIED` | bare metal ([`hardware/esp32c6-bench`](../hardware/esp32c6-bench)), cycle CSR `mpccr` with interrupts masked |
| `AMD EPYC 9V45` (Zen 5), `AMD EPYC 9V74` (Zen 4), `INTEL XEON PLATINUM 8573C` | `CI_VERIFIED` | [`bench-artifacts.yml`](../.github/workflows/bench-artifacts.yml), `ubuntu-latest`, `taskset -c 1`, all AVX-512 |

The CI rows carry `<lscpu model name> (CI)` as their label rather than one generic `AMD EPYC / Intel Xeon (CI)` label. GitHub assigns a different CPU per job, and those CPUs cannot be compared with each other. Two of the four matrix jobs landed on the same Xeon 8573C model. Between them the median `|Δ|` of all 377 medians was 2,2 %, with p90 at 5,6 %; only the first of the two runs is published.

## Figures

PNG at 300 DPI plus SVG, rendered by `scripts/plot_bench.py`. The bands show min to p95 and the dotted line marks the L1d capacity at 12 B/point.

1. [`01_f32_rfft_pow2`](benchmarks/plots/01_f32_rfft_pow2.png): f32 RFFT, `N = 64..16384`, latency and GFLOP/s per platform.
2. [`02_f64_and_fourstep`](benchmarks/plots/02_f64_and_fourstep.png): f64 RFFT, and f64 CFFT up to `N = 65536` (the four-step region starts at `N >= 32768`).
3. [`03_arbitrary_n_and_2d`](benchmarks/plots/03_arbitrary_n_and_2d.png): mixed radix (480, 960, 1000, 1920, 3072), Bluestein primes (127, 499, 1009, 2003) and 2D C2C (32² to 256²).
4. [`04_spectral_noise_floor`](benchmarks/plots/04_spectral_noise_floor.png): two-tone residual spectra for f64, Q1.31, f32 and Q1.15.
5. [`05_esp32c6_embedded`](benchmarks/plots/05_esp32c6_embedded.png): ESP32-C6 fixed-point latency against a 48 kHz / 64-sample budget.

![f32 RFFT](benchmarks/plots/01_f32_rfft_pow2.png)

## 1. Results (median latency ratio `rtfft / other`; below 1 means `rtfft` is faster)

### 1.1 f32 RFFT, power of two (`RtFftPlan (auto_tuned)`)

| Platform | vs `PFFFT (Ordered+1/N)` at 256 / 1024 / 4096 / 16384 | vs `KFR` | vs `realfft` |
|---|---:|---:|---:|
| Ryzen 2300U (Zen 1) | 0,77 / 0,61 / 0,75 / 0,50 | 0,72 / 0,73 / 0,91 / 0,96 | 0,72 / 0,63 / 0,61 / 0,61 |
| Cortex-A78 | 1,15 / 1,12 / 1,13 / 1,00 | 0,56 / 0,58 / 0,80 / 0,92 | 0,54 / 0,52 / 0,51 / 0,54 |
| Kryo 460 Gold | 1,13 / 1,11 / 1,13 / 1,02 | n/a | 0,59 / 0,57 / 0,56 / 0,60 |
| EPYC 9V45 (Zen 5) | 0,75 / 0,81 / 0,79 / 0,84 | 0,80 / 1,14 / 1,43 / 1,79 | 0,64 / 0,61 / 0,57 / 0,72 |
| EPYC 9V74 (Zen 4) | 0,92 / 0,86 / 0,85 / 1,23 | 0,69 / 0,83 / 1,04 / 1,82 | 0,70 / 0,65 / 0,68 / 1,12 |
| Xeon 8573C | 0,94 / 0,87 / 0,85 / 1,11 | 0,81 / 1,14 / 1,20 / 2,15 | 0,74 / 0,66 / 0,62 / 1,12 |

- **x86**: `rtfft` is the fastest f32 RFFT on Zen 1 from `N = 128` up. It beats PFFFT on every x86 host for `N = 256..4096` and on Zen 1 at every N, partly because PFFFT's f32 path is SSE-only there. On AVX-512 hosts PFFFT is 2 % to 16 % faster at `N = 64..128`. KFR overtakes it on AVX-512 hosts from `N >= 1024` (Zen 5, Xeon) or `N >= 4096` (Zen 4). At `N = 16384` it is 1,8x to 2,2x faster than `rtfft`.
- **ARM64**: PFFFT (NEON) is 11 % to 24 % faster than `rtfft` for `N = 128..8192` on both A78 and Kryo, and within 4 % at 64 and 16384. `PFFFT (Unordered raw)` is faster still. `rtfft` beats KFR on the A78 at every N.
- **Zen 1 AoSoA choice confirmed**: `auto_tuned` picks AoSoA-4 (`avx2_wide = false`) and runs 2 % to 9 % faster than the forced AoSoA-8 `avx2_wide` plan for `N = 256..16384`. That matches the CI A/B in section H2. On AVX-512 hosts `auto_tuned` equals the `avx512` kernel within ±7 %; the one exception is `N = 4096`, where the auto-tuned run is 10 % to 17 % faster. Forcing AoSoA-8 there loses 24 % to 46 % at `N = 16384`.

### 1.2 f64 and large CFFT

- **f64 RFFT is `rtfft`'s weakest power-of-two path.**
  - Against KFR: 2,0x to 4,1x slower on x86 and 1,0x to 1,2x slower on the A78 up to `N = 4096`. At `N = 16384` the gap reaches 5,3x on Zen 5.
  - Against realfft: 1,1x to 3,4x slower.
  - At `N = 16384` on ARM64 the f64 RFFT leaves the L1d (16384 × 12 B per point, above 64 KiB): 2,5x slower than KFR on the A78, and 3,2x slower than PFFFT on the Kryo.
- **f32 CFFT (`CfftF32Plan`) and large Four-Step (`N >= 32768`, updated in PR #23 on A78, Zen 1, and EPYC 9V74; Kryo 460 Gold and EPYC 9V45/Xeon 8573C remain at earlier baseline)**: unifying `CfftF32Plan` (`N <= 16384`) onto `AoSoA` Stockham (with `0 B` extra ROM for `N = 16384` via `TW_W1`), splitting `direct` vs `four_step` `#[simd]` entry points, and replacing 3-transpose Six-Step with single-transpose Bailey Four-Step yields:
  - **Cortex-A78 (`cpu7`)**: **1,76x to 2,81x** faster (`0,55` to `0,80` vs `rustfft`, beating `rustfft` across all `N = 64..65536`; at `N = 32768 / 65536`: `1163,8 -> 445,9 µs` and `2361,8 -> 959,7 µs`, `CfftF64Plan`: **1,55x to 1,82x** faster to `0,95`–`1,06` vs `rustfft`).
  - **Ryzen 2300U (`Zen 1`)**: **1,79x to 3,34x** faster (`0,66` to `0,86` vs `rustfft` and faster than `KFR` for `N = 256..16384`; at `N = 32768 / 65536`: `1095,6 -> 354,9 µs` (`1,31` vs `rustfft`) and `2519,3 -> 753,2 µs` (`1,18` vs `rustfft`); `CfftF64Plan`: **1,46x to 1,54x** faster).
  - **EPYC 9V74 (`CI AVX-512`)**: **2,21x to 3,77x** faster (`0,86` to `1,00` vs `rustfft` for `N = 256..2048, 16384`; at `N = 32768 / 65536`: `665,6 -> 211,3 µs` (`1,64` vs `rustfft`) and `1384,0 -> 457,2 µs` (`1,56` vs `rustfft`); `CfftF64Plan`: **1,38x to 1,49x** faster). Remaining AVX-512 `AoSoA-16` / `f64` `two_table` gaps are targeted in PR #24.

### 1.3 Arbitrary N and 2D

- **Mixed radix (updated in PR #22 on A78, Zen 1 and Xeon 8573C; Kryo 460 Gold and EPYC 9V45/9V74 remain at PR #21 baseline)**: reordering Cooley-Tukey to execute `3` and `5` stages first (`odd_len * pow2_len`), dispatching the power-of-two tail to AoSoA Stockham, vectorizing small-width transposes and R3/R5 stages, and using a 16-step re-anchored twiddle recurrence (with optional caller-owned `with_twiddle_buf`) yields:
  - **Cortex-A78 (`cpu7`)**: `MixedCfftF32Plan` speeds up **5,2x to 6,3x** (`0,62` to `1,26` vs `rustfft`, faster than `rustfft` at `N = 960, 1000, 1920, 3072`; `0,47` to `0,84` vs `KFR`). `MixedCfftF64Plan` speeds up **2,6x to 4,1x** (`0,58` to `1,33` vs `rustfft`; `0,86` to `0,94` vs `KFR`).
  - **Ryzen 2300U (`Zen 1`)**: `MixedCfftF32Plan` speeds up **6,1x to 8,2x** (`1,36` to `2,22` vs `rustfft`; faster than `KFR` across all five sizes at `0,43` to `0,98`). `MixedCfftF64Plan` speeds up **3,4x to 5,0x** (`1,28` to `2,04` vs `rustfft`; `0,88` to `1,15` vs `KFR`).
  - **Xeon Platinum 8573C (CI AVX-512)**: `MixedCfftF32Plan` speeds up **6,2x to 7,7x** (`1,84` to `2,81` vs `rustfft`; faster than `KFR` at `0,60` to `0,94`). `MixedCfftF64Plan` speeds up **3,7x to 4,4x** (`1,70` to `2,83` vs `rustfft`; `0,76` to `1,31` vs `KFR`).
  - Roundtrip SNR stays **129,4 to 134,9 dB** (`f32`) and **295,0 to 307,8 dB** (`f64`). On x86 at `N = 480..1920`, `pow2_len = 8..128` still hits per-row CFFT / small-N AVX-512 fallback overhead (addressed in PR #23/#24).
- **Bluestein (vectorized pre-chirp, spectral mul, and fused-`INV` post-chirp in one `dispatch!`, updated in PR #23)**:
  - **Cortex-A78 (`cpu7`)**: `BluesteinF32Plan` speeds up **1,74x to 1,90x** (`0,43` to `0,59` vs `rustfft`; `0,54` to `0,77` vs `KFR`, faster than both across all four primes `127..2003`; Kryo 460 Gold baseline: `0,53` to `1,02` vs `rustfft`).
  - **Ryzen 2300U (`Zen 1`)**: `BluesteinF32Plan` speeds up **1,82x to 2,86x** (`0,71` to `1,07` vs `rustfft`; `0,70` to `0,73` vs `KFR`, faster than `KFR` across all four primes).
  - **EPYC 9V74 (`CI AVX-512`)**: `BluesteinF32Plan` speeds up **2,70x to 3,31x** (`0,69` to `1,35` vs `rustfft`, faster than `rustfft` at `127, 499, 2003`; `0,86` to `1,19` vs `KFR`).
- **2D C2C (`Fft2dF32Plan`, updated in PR #23)**:
  - **Cortex-A78 (`cpu7`)**: **1,64x to 2,59x** faster (`0,45` to `0,59` vs `KFR` `Normal`; `0,39` to `0,53` `Transposed` at `32²..256²`).
  - **Ryzen 2300U (`Zen 1`)**: **1,61x to 2,69x** faster (`0,79` to `1,05` vs `KFR` `Normal`; `0,65` to `0,87` `Transposed`).
  - **EPYC 9V74 (`CI AVX-512`)**: **2,15x to 2,91x** faster (`1,27` to `2,04` vs `KFR` `Normal`; `0,94` to `1,66` `Transposed`, beating `KFR` at `256²`).

### 1.4 Fixed point on application cores

- On application cores, `Q31FftPlan` (BFP-32, integer only) costs about 9x the f32 SIMD path at `N = 64` on the Kryo and up to 21x on the Kryo, 25x on the A78 and 23x to 53x on x86 at `N = 2048`. It is built for FPU-less MCUs, where section 2 applies.
- On the Kryo, `Q15FftPlan` is 1,1x to 1,8x slower than Q31.
- Q31 slows down sharply from `N = 512` to `N = 1024`, where the work grows about 2,2x. The time grows 3,9x on the A78, 3,0x on the Kryo (27,4 µs to 82,5 µs), 2,8x on Zen 1 and Xeon, and 2,3x on Zen 4 and Zen 5.

## 2. ESP32-C6 (RV32IMAC, 160 MHz, bare metal, `DEVICE_VERIFIED`)

![ESP32-C6](benchmarks/plots/05_esp32c6_embedded.png)

- **Timer**:
  - Espressif's `mpccr` performance counter (CSR `0x7E2`, enabled through `mpcer`/`mpcmr`), read inside `critical_section::with`.
  - Calibration against the systimer gives 159,976 cycles/µs.
  - The standard `mcycle` CSR traps on chip revision v0.2 (`Illegal instruction`, `mtval = 0xb0002573`), so `mpccr` is the only usable counter.
- **Contract**: 0 failures. Q1.31 roundtrip SNR is 150,8 to 162,6 dB and Q1.15 is 73,3 to 79,1 dB.
- **Stack**: the painted peak is **664 B**, worst case in `Q31Fft2dPlan`. It is measured around one full harness roundtrip, so it includes the harness closure and copy and is an upper bound. `Q15FftPlan` peaks at 260 B and `Q31FftPlan` at 520 B.
- **Soft-float**: 0 calls in `rtfft` code. `llvm-objdump` of the release ELF finds 170 call sites to ROM soft-float helpers (`__muldf3`, `__adddf3`, …). Every one is in the harness's f64 SNR, statistics and formatting, or in `libm::log10/log2`; none is in a `rtfft::` symbol.

| Case | median | cycles/point | within 1 333,3 µs (48 kHz / 64)? |
|---|---:|---:|---|
| `Q31FftPlan` N = 64 / 128 / 256 | 210,3 / 437,0 / 1 017,0 µs | 526 / 546 / 636 | yes / yes / yes |
| `Q31FftPlan` N = 512 / 1024 / 2048 | 2 130,3 / 4 837,9 / 10 058,8 µs | 666 / 756 / 786 | no |
| `Q15FftPlan` N = 64 / 128 / 256 | 402,6 / 875,2 / 2 035,0 µs | 1 006 / 1 094 / 1 272 | yes / yes / no |
| `Q31MixedCfftPlan` N = 480 | 27 541,6 µs | 9 181 | no |
| `Q31BluesteinPlan` N = 127 / 499 / 1009 | 4 923,6 / 23 012,4 / 50 483,8 µs | 6 203 / 7 379 / 8 005 | no |
| `Q31Fft2dPlan` 32x32 / 64x64 | 13 085,7 / 54 211,2 µs | 2 045 / 2 118 | no |

- The roundtrip fits a 64-sample hop at 48 kHz up to `N = 256` with Q1.31 and up to `N = 128` with Q1.15.
- On RV32IMAC, Q1.15 is about 2x slower than Q1.31. The core has no packed 16-bit SIMD, so the Q15 path pays for the widening to the `i32` scratch and the extra saturation work without any lane gain.
- Mixed radix and Bluestein cost 9 to 14x more cycles per point than the radix-4 RFFT.

## 3. Spectral noise floor (`N = 2048`, coherent two tones)

![Noise floor](benchmarks/plots/04_spectral_noise_floor.png)

The test signal is a `-1 dBFS` tone at bin 137 plus a `-60 dBFS` tone at bin 409, with a rectangular window (coherent sampling, so no leakage). Each format is compared against a direct f64 DFT of its *own* quantized input. The DFT uses Neumaier sums and exact `(i k) mod N` phase indices, so the residual is pure transform error.

| Format | RMS residual (A78) | peak residual | RMS residual (EPYC 9V45, CI) |
|---|---:|---:|---:|
| f64 (`RtFftF64Plan`) | -340,4 dBFS | -314,9 dBFS | -340,4 dBFS |
| Q1.31 (`Q31FftPlan`) | -195,1 dBFS | -167,6 dBFS | -195,1 dBFS |
| f32 (`RtFftPlan`) | -170,3 dBFS | -149,7 dBFS | -169,9 dBFS |
| Q1.15 (`Q15FftPlan`) | -117,6 dBFS | -88,6 dBFS | -117,6 dBFS |

- Q1.31 sits about 25 dB below f32, consistent with the 31-bit mantissa against 24 bits.
- The integer paths are bit-identical across ISAs. The float residuals differ by up to 0,4 dB because of FMA contraction and SIMD width.
- With 16-bit input quantization, the `-60 dBFS` tone reads `-59,68 dBFS` in Q1.15.

## 4. Reproduce

```sh
# Rust + PFFFT + KFR on this host (fetches pinned PFFFT/KFR into $TMPDIR, writes one CSV)
scripts/run_native_bench.sh --out docs/benchmarks/csv/<platform>.csv --cpu "<label>" \
  --evidence HOST_TESTED --pin "taskset 80" --spectrum docs/benchmarks/csv/spectrum_noise_floor.csv
# ESP32-C6 (separate workspace; flash + monitor via espflash, parse CSV,/META, lines)
cd hardware/esp32c6-bench && cargo run --release
# Figures and tables
python3 scripts/plot_bench.py --out-dir docs/benchmarks/plots
python3 scripts/bench_tables.py
```

---

# Historical evidence (earlier harnesses, kept for traceability)

## H1. Q1.31 BFP-32 Fixed-Point Suite (`rtfft-bench --q31 --rounds 21`)

Pure integer Block-Floating-Point Q1.31 (`rtfft::q31::Q31FftPlan`, `N = 64..=2048`, `2,052 B` ROM, zero `f32`/`f64`/soft-float). Radix-4 BFP-32 keeps the exact `2,052 B` quarter-wave ROM while cutting complex multiplications by `26.2%–32.4%` (`cfft`) and total latency by `15.8%–35.7%` across all three platforms, achieving `160.7–164.2 dB` forward SNR (`f64` oracle), `157.0–162.9 dB` roundtrip SNR at `0 dBFS`, and `< 1e-8` Parseval error.

Format: `min / median` (`ns/call` for `forward + inverse` BFP-32 roundtrip).

| N | `cmul` (R2 → R4) | Fwd / RT SNR (`0 dBFS`) | Zen 1 R2 → R4 (`HOST_TESTED`) | Cortex-A78 R2 → R4 (`HOST_TESTED`) | Moto G53 R2 → R4 (`DEVICE_VERIFIED`) |
|---:|---:|---:|---:|---:|---:|
| 64 | 34 → 23 (`-32.4%`) | 161.8 / 162.9 dB | 2547.1 → **2027.1** (`1.26×`) | 1744.6 → **1468.8** (`1.19×`) | 2784.8 → **2071.7** (`1.34×`) |
| 128 | 98 → 71 (`-27.6%`) | 160.7 / 159.9 dB | 5355.9 → **3785.5** (`1.41×`) | 3880.1 → **2824.5** (`1.37×`) | 6102.5 → **4043.0** (`1.51×`) |
| 256 | 258 → 183 (`-29.1%`) | 161.1 / 158.0 dB | 11721.9 → **8358.6** (`1.40×`) | 8498.2 → **6216.4** (`1.37×`) | 13368.3 → **9251.3** (`1.45×`) |
| 512 | 642 → 471 (`-26.6%`) | 161.8 / 159.8 dB | 26039.1 → **16790.6** (`1.55×`) | 19775.2 → **12751.2** (`1.55×`) | 29834.0 → **19187.0** (`1.55×`) |
| 1024 | 1538 → 1111 (`-27.8%`) | 161.7 / 157.6 dB | 61618.8 → **42534.4** (`1.45×`) | 61747.6 → **41201.9** (`1.50×`) | 71722.0 → **54474.3** (`1.32×`) |
| 2048 | 3586 → 2647 (`-26.2%`) | 160.7 / 157.0 dB | 158612.5 → **107768.8** (`1.47×`) | 208264.4 → **135495.2** (`1.54×`) | 192988.2 → **148186.9** (`1.30×`) |

Embedded `riscv32imac-unknown-none-elf` (`--no-default-features --features q31`): `0` soft-float symbols, `0` `f32` symbols, `mul = 52`, `mulh = 20`, `TWIDDLE_COS_Q31_2048 = 2,052 B`, object code `17,623 B` (`cfft_stage_r4 = 5,882 B`). `thumbv6m-none-eabi`: `0` soft-float symbols.

---

## H2. Full-Width AVX2 & AVX-512 Dispatch Evaluation (`CI_VERIFIED` + `HOST_TESTED`)

`cargo run --release -p rtfft-bench --bin aosoa8_ab` forces `Level::Avx2` (even on AVX-512 hosts), rotates variant order each round, and reports the **minimum over 21 rounds** of `fwd + inv`. GitHub-hosted runs: `.github/workflows/avx2-aosoa8-ab.yml` (3 `ubuntu-latest` jobs per dispatch). Zen 1 local verification ran on `AMD Ryzen 3 PRO 2300U (Zen 1, Windows 11)` (CPU 2). Negative percentages mean `AoSoA-8` is faster than `AoSoA-4 + FMA`.

| N | Zen 1 2300U (`HOST_TESTED`) | EPYC 7763 Zen 3 (`CI_VERIFIED`) | EPYC 9V74 Zen 4 (`CI_VERIFIED`) | EPYC 9V45 Zen 5 (`CI_VERIFIED`) | Xeon 6975P-C (`CI_VERIFIED`) | Xeon 8573C (`CI_VERIFIED`) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | -0.8% | -10.0% | +0.5% | -1.4% | +1.4% | +0.2% |
| 128 | +25.8% | +0.5% | +11.6% | +0.9% | +14.0% | +3.4% |
| 256 | +17.9% | -7.9% | -10.7% | -14.0% | -9.5% | -8.1% |
| 512 | +27.9% | -14.9% | -15.8% | -20.5% | -17.1% | -16.3% |
| 1024 | +7.9% | -18.9% | -17.7% | -22.2% | -17.1% | -15.1% |
| 2048 | +25.6% | -14.4% | -18.5% | -25.6% | -16.5% | -19.3% |
| 4096 | +13.8% | -21.5% | -19.5% | -24.2% | -12.2% | -15.6% |
| 8192 | +14.6% | -14.7% | -20.0% | -23.4% | +7.2% | +4.7% |
| 16384 | +8.3% | -18.8% | -19.6% | -22.9% | +1.2% | +3.1% |

**Decision:** `Level::Avx2` dispatches `AoSoA-4 + FMA` (`use_aosoa4_for_lanes(8) == true`). While `AoSoA-8` wins on full-width 256-bit AVX2 cores (`EPYC 7763`), it regresses split-128-bit Zen 1 datapaths by `+8..+28%`, and both share `Level::Avx2` in `fearless_simd` without CPUID (`core::arch`, forbidden under `#![forbid(unsafe_code)]`). On AVX-512 hosts, `Backend::auto()` dispatches the 16-lane SoA kernel directly.

---

## H3. Embedded `no_std` Scalar / FPU & Historical `pffft` / `rtconv-simd` Baselines

### H3.1 Embedded Scalar Codegen (`Backend::scalar()`, `riscv32imafc` & `thumbv7em`)

`CARGO_PROFILE_RELEASE_LTO=false cargo rustc --release --no-default-features --features f32[,compact-fft-rom] --lib --target <t> -- --emit asm`:

| Target | ROM profile | HW FMA | HW `fmul`/`fadd`/`fsub` | Soft-float calls | Max stack frame |
|---|---|---:|---:|---:|---:|
| `riscv32imafc-unknown-none-elf` | default (`163,616 B`) | 0 | 1,406 | 0 | 256 B |
| `riscv32imafc-unknown-none-elf` | compact (`16,388 B`) | 0 | 1,560 | 0 | 336 B |
| `thumbv7em-none-eabihf` | default (`163,616 B`) | 208 | 1,374 | 0 | 168 B |
| `thumbv7em-none-eabihf` | compact (`16,388 B`) | 184 | 1,508 | 0 | 224 B |

### H3.2 Convolver & `pffft` Historical Baseline Reference (`rtconv-simd` `8fa41c8` / pre-AoSoA-4)

Before the AoSoA-4 engine landed (so **prior** to the Zen 1 `-25%..-41%` speedup at `N = 8192..16384` measured in the earlier Zen 1 harness), `rtconv-simd` captured differential convolver benchmarks against `NativeFft` (vendored `pffft v1.3.2` C, SSE1 on x86-64 and NEON on ARM64). Raw capture logs remain archived in [ryzen-x86_64.txt](benchmarks/ryzen-x86_64.txt) and [moto-g53-aarch64.txt](benchmarks/moto-g53-aarch64.txt):

- **Zen 1 Convolver (48 kHz, `µs/block`, `med`/`p99`)**: `UniformConvolver` (`IR=2048, B=64`): `1.10 / 1.34` (`RtFft` predecessor) vs `1.22 / 1.48` (`pffft`) vs `1.62 / 2.11` (`zldsp-fft`) vs `1.71 / 4.34` (`MicroFft`). `NonUniformConvolver` (`IR=16384, D32..2048`): `2.85 / 29.29` (staged) vs `3.28 / 32.81` (`pffft`).
- **Moto G53 5G Convolver (48 kHz, `µs/block`, `med`/`p99`)**: `UniformConvolver` (`IR=16384, B=64`): `14.64 / 15.89` vs `14.69 / 16.30` (`pffft`) vs `14.84 / 16.25` (`zldsp-fft`); `NonUniformConvolver`: `2.60 / 54.01` vs `2.60 / 52.24` (`pffft`).
- **Contract note on raw `pffft Ordered`**: `pffft` operates unnormalized in an internal SIMD-interleaved `Ordered` layout without `1/N` scaling or split-complex `SoA` conversion; when adapted to split-complex `SoA + 1/N` (`NativeFft`), `RtFft` already outperformed it on Zen 1 (`170.7 vs 271.0 ns` at `N=64`, `11,148 vs 13,914 ns` at `N=4096`) prior to AoSoA-4 improvements.
