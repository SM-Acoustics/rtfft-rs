<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Benchmarks: `rtfft` (`RtFftPlan` / `RtFft`) Across x86-64 & ARM64

> Empirical host, device, and CI runner timings on non-real-time OSes (`Windows 11 x86_64`, `Android aarch64`, and `GitHub ubuntu-latest`), not formal WCET proofs. Values are formatted to 1 decimal place following IEEE 754 / ABNT NBR 5891:2014 rounding as emitted by [`crates/rtfft-bench`](../crates/rtfft-bench).

## Evidence Levels & Contract

- **Evidence labels**:
  - `HOST_TESTED`: measured directly on developer workstations/devices (`AMD Ryzen 3 PRO 2300U` pinned CPU 2; `ARM64 Cortex-A78` pinned `cpu7`).
  - `DEVICE_VERIFIED`: measured directly on physical target hardware via ADB (`Moto G53 5G`, Snapdragon SM4350 Kryo 460 Gold `cpu7`).
  - `CI_VERIFIED`: measured on GitHub Actions `ubuntu-latest` x86-64 runners via `.github/workflows/avx2-aosoa8-ab.yml`.
- **Workspace harness** (`crates/rtfft-bench`): compares libraries under one strict, equivalent roundtrip contract (**forward RFFT + normalized `1/N` inverse C2R producing `y ≈ x`**, pre-verified to SNR `> 100 dB`, minimum and median of 21 interleaved rounds):
  - `RtFftPlan` (`rtfft 0.1.0`): pure safe `#![no_std]`, `#![forbid(unsafe_code)]`, zero `alloc`, Stockham auto-sort radix-4/8 over `N/2` split-complex (`SoA`) with built-in `1/N` inverse scaling (`163,616 B` default 64 B-aligned ROM).
  - `zldsp-fft` (`zldsp-fft-rs`): `#![no_std]` + `alloc` (`fearless_simd 1.3.0`), `forward_soa` + `backward_soa` + explicit `2/N` scaling loop.
  - `realfft` (`realfft 3.5.1` + `rustfft 6.4.1`): `alloc`, AoS interleaved complex spectrum (`Complex<f32>`), `process_with_scratch` (with input copy into scratch-mutable slice) + explicit `1/N` scaling loop.
  - `MicroFft` (`microfft 0.6.0` via `rtfft::MicroFft`): `#![no_std]` scalar radix-2, `SoA` + `1/N`.

---

## 1. Current Multiplatform Suite (`crates/rtfft-bench`, `--rounds 21`)

### 1.1 x86-64 Zen 1 — AMD Ryzen 3 PRO 2300U (`HOST_TESTED`, Windows 11, CPU 2 affinity)

Format: `min / median` (`ns/call` for `forward + normalized inverse`). `RtFftPlan (auto)` selects `fearless_simd::Avx2+FMA` (dispatching AoSoA-4 + FMA).

| N | `RtFftPlan (AVX2+FMA)` | `RtFftPlan (SSE4.2)` | `zldsp-fft (SoA+1/N)` | `realfft (AoS+1/N)` | `RtFftPlan (scalar)` | `microfft (SoA+1/N)` |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 185.9 / 186.3 | **183.0** / **183.3** | 192.8 / 196.4 | 191.1 / 192.6 | 399.3 / 400.3 | 435.1 / 435.2 |
| 128 | **328.9** / **329.5** | 353.7 / 354.3 | 511.9 / 513.3 | 365.2 / 366.2 | 789.6 / 790.8 | 940.6 / 941.2 |
| 256 | **547.3** / **548.0** | 616.8 / 618.8 | 953.5 / 956.2 | 771.1 / 773.4 | 1703.5 / 1705.9 | 1898.4 / 1904.7 |
| 512 | **1034.4** / **1038.3** | 1197.7 / 1200.0 | 1930.5 / 1933.6 | 1643.0 / 1646.1 | 3772.7 / 3774.2 | 4020.3 / 4032.8 |
| 1024 | **2128.1** / **2134.4** | 2395.3 / 2401.6 | 3803.1 / 3807.8 | 3459.4 / 3475.0 | 7509.4 / 7520.3 | 8757.8 / 8785.9 |
| 2048 | **4140.6** / **4146.9** | 4906.2 / 4909.4 | 8525.0 / 8531.2 | 7631.2 / 7634.4 | 17165.6 / 17178.1 | 21571.9 / 21593.8 |
| 4096 | **9006.2** / **9012.5** | 10712.5 / 10781.2 | 17631.2 / 17656.2 | 16118.8 / 16118.8 | 36568.8 / 36593.8 | 39231.2 / 39243.8 |
| 8192 | **20312.5** / **20337.5** | 22875.0 / 23037.5 | 39437.5 / 39475.0 | 34837.5 / 34850.0 | 102487.5 / 102550.0 | 82437.5 / 82525.0 |
| 16384 | **44525.0** / **44675.0** | 48475.0 / 48875.0 | 81950.0 / 82425.0 | 76350.0 / 76375.0 | 231550.0 / 231625.0 | 171600.0 / 171675.0 |

### 1.2 ARM64 Cortex-A78 (`HOST_TESTED`, `cpu7` via `taskset 80`, NEON 128-bit)

| N | `RtFftPlan (NEON)` | `zldsp-fft (SoA+1/N)` | `realfft (AoS+1/N)` | `RtFftPlan (scalar)` | `microfft (SoA+1/N)` |
|---:|---:|---:|---:|---:|---:|
| 64 | **180.4** / **182.4** | 196.1 / 196.5 | 247.9 / 248.7 | 481.2 / 481.7 | 540.0 / 542.4 |
| 128 | **349.0** / **350.4** | 473.4 / 480.8 | 610.7 / 611.6 | 1099.6 / 1101.1 | 1090.6 / 1094.1 |
| 256 | **686.0** / **687.2** | 960.0 / 963.3 | 1321.5 / 1322.1 | 2253.9 / 2255.1 | 2347.4 / 2350.7 |
| 512 | **1482.0** / **1483.8** | 2009.6 / 2014.4 | 2761.4 / 2764.4 | 5264.4 / 5268.6 | 5137.6 / 5141.8 |
| 1024 | **3048.1** / **3052.9** | 4367.8 / 4370.2 | 5949.5 / 5951.9 | 10817.3 / 10820.9 | 10962.7 / 10972.3 |
| 2048 | **6617.8** / **6622.6** | 9403.8 / 9413.4 | 12644.2 / 12656.2 | 26081.8 / 26091.3 | 23490.4 / 23507.2 |
| 4096 | **13923.1** / **13932.7** | 20182.8 / 20235.6 | 27269.2 / 27288.5 | 52889.5 / 52903.9 | 50903.8 / 50975.9 |
| 8192 | **30317.4** / **30336.5** | 43577.0 / 43605.9 | 58336.6 / 58403.8 | 123153.9 / 123192.2 | 107846.2 / 107971.2 |
| 16384 | **67538.5** / **67557.8** | 96211.8 / 96326.8 | 125788.5 / 125922.8 | 258500.0 / 258596.0 | 228192.2 / 228461.5 |

### 1.3 ARM64 Moto G53 5G — Snapdragon SM4350 Kryo 460 Gold (`DEVICE_VERIFIED`, `cpu7` via `taskset 80`)

Executed via static `aarch64-unknown-linux-musl` binary on rooted hardware (`cpu7` `schedutil`, `2.21 GHz` max, `768 MHz` idle pre-boost).

| N | `RtFftPlan (NEON)` | `zldsp-fft (SoA+1/N)` | `realfft (AoS+1/N)` | `RtFftPlan (scalar)` | `microfft (SoA+1/N)` |
|---:|---:|---:|---:|---:|---:|
| 64 | **249.5** / **251.5** | 276.8 / 277.7 | 318.8 / 319.1 | 641.9 / 645.7 | 716.2 / 716.3 |
| 128 | **489.7** / **492.6** | 709.0 / 710.4 | 782.0 / 787.5 | 1399.8 / 1404.0 | 1480.0 / 1480.4 |
| 256 | **945.4** / **945.6** | 1426.0 / 1429.0 | 1647.1 / 1660.6 | 2919.1 / 2922.8 | 3038.3 / 3046.9 |
| 512 | **2030.4** / **2030.9** | 3210.5 / 3211.3 | 3485.9 / 3490.8 | 6702.9 / 6709.0 | 6710.2 / 6749.3 |
| 1024 | **4145.5** / **4148.8** | 6652.0 / 6666.7 | 7360.9 / 7362.5 | 13692.2 / 13702.8 | 14749.3 / 14767.2 |
| 2048 | **9132.5** / **9137.4** | 15058.6 / 15066.8 | 16072.6 / 16080.8 | 32088.2 / 32109.4 | 31251.6 / 31349.3 |
| 4096 | **19108.1** / **19124.4** | 31735.0 / 31783.9 | 33889.9 / 33893.2 | 66500.7 / 66595.1 | 66468.1 / 66552.8 |
| 8192 | **42174.4** / **42194.0** | 70683.6 / 71302.1 | 73593.8 / 73619.8 | 155416.6 / 155501.4 | 144648.5 / 144720.1 |
| 16384 | **96510.5** / **96693.0** | 152760.2 / 152929.8 | 158645.8 / 159231.5 | 338685.2 / 338906.5 | 307734.5 / 307930.0 |

---

## 2. Full-Width AVX2 & AVX-512 Dispatch Evaluation (`CI_VERIFIED` + `HOST_TESTED`)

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

## 3. Embedded `no_std` Scalar / FPU & Historical `pffft` / `rtconv-simd` Baselines

### 3.1 Embedded Scalar Codegen (`Backend::scalar()`, `riscv32imafc` & `thumbv7em`)

`cargo rustc --release --no-default-features [--features compact-fft-rom] --lib --target <t> -- --emit asm`:

| Target | ROM profile | HW FMA | HW `fmul`/`fadd`/`fsub` | Soft-float calls |
|---|---|---:|---:|---:|
| `riscv32imafc-unknown-none-elf` | default (`163,616 B`) | 0 | 898 | 0 |
| `riscv32imafc-unknown-none-elf` | compact (`16,388 B`) | 0 | 910 | 0 |
| `thumbv7em-none-eabihf` | default (`163,616 B`) | 0 | 689 | 0 |
| `thumbv7em-none-eabihf` | compact (`16,388 B`) | 0 | 689 | 0 |

### 3.2 Convolver & `pffft` Historical Baseline Reference (`rtconv-simd` `8fa41c8` / pre-AoSoA-4)

Before the AoSoA-4 engine landed (so **prior** to the Zen 1 `-25%..-41%` speedup at `N = 8192..16384` shown in Section 1.1), `rtconv-simd` captured differential convolver benchmarks against `NativeFft` (vendored `pffft v1.3.2` C, SSE1 on x86-64 and NEON on ARM64). Raw capture logs remain archived in [ryzen-x86_64.txt](benchmarks/ryzen-x86_64.txt) and [moto-g53-aarch64.txt](benchmarks/moto-g53-aarch64.txt):

- **Zen 1 Convolver (48 kHz, `µs/block`, `med`/`p99`)**: `UniformConvolver` (`IR=2048, B=64`): `1.10 / 1.34` (`RtFft` predecessor) vs `1.22 / 1.48` (`pffft`) vs `1.62 / 2.11` (`zldsp-fft`) vs `1.71 / 4.34` (`MicroFft`). `NonUniformConvolver` (`IR=16384, D32..2048`): `2.85 / 29.29` (staged) vs `3.28 / 32.81` (`pffft`).
- **Moto G53 5G Convolver (48 kHz, `µs/block`, `med`/`p99`)**: `UniformConvolver` (`IR=16384, B=64`): `14.64 / 15.89` vs `14.69 / 16.30` (`pffft`) vs `14.84 / 16.25` (`zldsp-fft`); `NonUniformConvolver`: `2.60 / 54.01` vs `2.60 / 52.24` (`pffft`).
- **Contract note on raw `pffft Ordered`**: `pffft` operates unnormalized in an internal SIMD-interleaved `Ordered` layout without `1/N` scaling or split-complex `SoA` conversion; when adapted to split-complex `SoA + 1/N` (`NativeFft`), `RtFft` already outperformed it on Zen 1 (`170.7 vs 271.0 ns` at `N=64`, `11,148 vs 13,914 ns` at `N=4096`) prior to AoSoA-4 improvements.
