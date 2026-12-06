<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Benchmarks: `rtfft` (`RtFftPlan` / `RtFft` / `Q31FftPlan`) Across x86-64 & ARM64

> Empirical host, device, and CI runner timings on non-real-time OSes (`Windows 11 x86_64`, `Android aarch64`, and `GitHub ubuntu-latest`), not formal WCET proofs. Values are formatted to 1 decimal place following IEEE 754 / ABNT NBR 5891:2014 rounding as emitted by [`crates/rtfft-bench`](../crates/rtfft-bench).

## Evidence Levels & Contract

- **Evidence labels**:
  - `HOST_TESTED`: measured directly on developer workstations/devices (`AMD Ryzen 3 PRO 2300U` pinned CPU 2; `ARM64 Cortex-A78` pinned `cpu7`).
  - `DEVICE_VERIFIED`: measured directly on physical target hardware via ADB (`Moto G53 5G`, Snapdragon SM4350 Kryo 460 Gold `cpu7`).
  - `CI_VERIFIED`: measured on GitHub Actions `ubuntu-latest` x86-64 runners via `.github/workflows/avx2-aosoa8-ab.yml`.
- **Workspace harness** (`crates/rtfft-bench`): compares libraries under one strict, equivalent roundtrip contract (**forward RFFT + normalized `1/N` inverse C2R producing `y ≈ x`**, pre-verified to SNR `> 100 dB`, minimum and median of 21 interleaved rounds):
  - `RtFftPlan` (`rtfft 0.1.0`): pure safe `#![no_std]`, `#![forbid(unsafe_code)]`, zero `alloc`, Stockham auto-sort radix-4/8 AoSoA SIMD + cache-blocked in-place DIT radix-4/8 scalar over `N/2` complex spectrum with built-in `1/N` inverse scaling (`163,616 B` default 64 B-aligned ROM; `16,388 B` under `compact-fft-rom`).
  - `Q31FftPlan` (`rtfft::q31`): pure integer FPU-free Radix-4 Block-Floating-Point Q1.31 (`N = 64..=2048`, `2,052 B` ROM, zero `f32`/`f64`/soft-float).
  - `zldsp-fft` (`zldsp-fft-rs`): `#![no_std]` + `alloc` (`fearless_simd 1.3.0`), `forward_soa` + `backward_soa` + explicit `2/N` scaling loop.
  - `realfft` (`realfft 3.5.1` + `rustfft 6.4.1`): `alloc`, AoS interleaved complex spectrum (`Complex<f32>`), `process_with_scratch` (with input copy into scratch-mutable slice) + explicit `1/N` scaling loop.
  - `microfft` (`microfft 0.6.0` wrapped in `crates/rtfft-bench`): `#![no_std]` scalar radix-2, `SoA` + `1/N`.

---

## 1. Current Multiplatform `f32` Suite (`crates/rtfft-bench`, `--rounds 21`)

### 1.1 x86-64 Zen 1 — AMD Ryzen 3 PRO 2300U (`HOST_TESTED`, Windows 11, CPU 2 affinity)

Format: `min / median` (`ns/call` for `forward + normalized inverse`). `RtFftPlan (auto)` selects `fearless_simd::Avx2+FMA` (dispatching AoSoA-4 + FMA). `RtFftPlan (scalar)` beats `microfft (SoA+1/N)` on all 9 sizes (`N = 64..=16384`, `-11.4%` to `-31.4%`).

| N | `RtFftPlan (AVX2+FMA)` | `RtFftPlan (SSE4.2)` | `zldsp-fft (SoA+1/N)` | `realfft (AoS+1/N)` | `RtFftPlan (scalar)` | `microfft (SoA+1/N)` |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 185.7 / 186.9 | **183.5** / **183.5** | 168.3 / 170.4 | 198.4 / 199.3 | **397.7** / **400.0** | 449.1 / 453.3 |
| 128 | **304.5** / **305.3** | 338.3 / 339.3 | 486.3 / 487.3 | 381.1 / 382.8 | **756.4** / **758.4** | 1009.0 / 1016.8 |
| 256 | **517.2** / **519.1** | 594.1 / 594.5 | 907.0 / 908.6 | 781.2 / 782.8 | **1568.8** / **1573.8** | 2110.9 / 2114.8 |
| 512 | **1035.9** / **1041.4** | 1161.7 / 1186.7 | 1950.0 / 1959.4 | 1646.9 / 1650.0 | **3191.4** / **3212.5** | 4451.6 / 4458.6 |
| 1024 | **2109.4** / **2114.1** | 2362.5 / 2367.2 | 3826.6 / 3832.8 | 3465.6 / 3467.2 | **6731.2** / **6745.3** | 9584.4 / 9637.5 |
| 2048 | **4137.5** / **4140.6** | 4881.2 / 4906.2 | 8553.1 / 8559.4 | 7609.4 / 7618.8 | **13903.1** / **14112.5** | 20256.2 / 20403.1 |
| 4096 | **8975.0** / **8993.8** | 10750.0 / 10768.8 | 17625.0 / 17637.5 | 16150.0 / 16156.2 | **29600.0** / **29631.2** | 41912.5 / 42050.0 |
| 8192 | **19337.5** / **19350.0** | 23037.5 / 23075.0 | 39625.0 / 39662.5 | 34812.5 / 34850.0 | **61537.5** / **61712.5** | 88537.5 / 88587.5 |
| 16384 | **43000.0** / **43250.0** | 48525.0 / 48950.0 | 81975.0 / 82500.0 | 75925.0 / 76200.0 | **134075.0** / **134225.0** | 172500.0 / 172575.0 |

### 1.2 ARM64 Cortex-A78 (`HOST_TESTED`, `cpu7` via `taskset 80`, NEON 128-bit)

`RtFftPlan (scalar)` beats `microfft (SoA+1/N)` on all 9 sizes (`N = 64..=16384`, `-27.0%` to `-35.1%`).

| N | `RtFftPlan (NEON)` | `zldsp-fft (SoA+1/N)` | `realfft (AoS+1/N)` | `RtFftPlan (scalar)` | `microfft (SoA+1/N)` |
|---:|---:|---:|---:|---:|---:|
| 64 | **181.2** / **181.9** | 197.9 / 198.4 | 247.8 / 248.6 | **381.6** / **383.1** | 537.6 / 543.3 |
| 128 | **350.5** / **351.1** | 458.5 / 462.9 | 610.6 / 611.2 | **856.5** / **865.5** | 1249.1 / 1252.3 |
| 256 | **689.3** / **689.9** | 944.4 / 948.3 | 1319.7 / 1320.9 | **1752.4** / **1760.2** | 2701.0 / 2703.1 |
| 512 | **1473.6** / **1475.4** | 2007.2 / 2014.4 | 2757.2 / 2758.4 | **3908.1** / **3921.3** | 5802.3 / 5805.3 |
| 1024 | **3057.7** / **3057.7** | 4310.1 / 4316.1 | 5938.7 / 5941.1 | **8027.6** / **8107.0** | 12344.9 / 12352.2 |
| 2048 | **6617.8** / **6622.6** | 9370.2 / 9377.4 | 12656.2 / 12661.0 | **17826.9** / **17848.6** | 26115.4 / 26146.7 |
| 4096 | **13918.2** / **13923.1** | 20197.1 / 20216.2 | 27274.1 / 27288.5 | **36750.0** / **36865.4** | 55725.9 / 55788.5 |
| 8192 | **30278.9** / **30307.6** | 43413.4 / 43432.8 | 58423.1 / 58480.6 | **80807.6** / **80875.1** | 118865.4 / 119038.4 |
| 16384 | **67923.0** / **68038.5** | 97346.2 / 97442.5 | 126077.0 / 126211.8 | **166923.0** / **167057.5** | 228711.5 / 228904.0 |

### 1.3 ARM64 Moto G53 5G — Snapdragon SM4350 Kryo 460 Gold (`DEVICE_VERIFIED`, `cpu7` via `taskset 80`)

Executed via static `aarch64-unknown-linux-musl` binary on rooted hardware (`cpu7` `schedutil`, `2.21 GHz` max). `RtFftPlan (scalar)` beats `microfft (SoA+1/N)` on all 9 sizes (`N = 64..=16384`, `-23.2%` to `-34.8%`).

| N | `RtFftPlan (NEON)` | `zldsp-fft (SoA+1/N)` | `realfft (AoS+1/N)` | `RtFftPlan (scalar)` | `microfft (SoA+1/N)` |
|---:|---:|---:|---:|---:|---:|
| 64 | **256.4** / **256.4** | 274.8 / 275.2 | 320.4 / 320.5 | **547.8** / **551.4** | 713.5 / 717.5 |
| 128 | **497.2** / **497.4** | 709.4 / 710.4 | 790.4 / 790.9 | **1168.1** / **1168.2** | 1662.7 / 1686.8 |
| 256 | **952.8** / **952.8** | 1429.9 / 1433.1 | 1647.3 / 1647.9 | **2434.3** / **2448.5** | 3568.1 / 3586.4 |
| 512 | **2022.7** / **2022.7** | 3202.3 / 3202.7 | 3492.0 / 3503.4 | **5205.5** / **5205.9** | 7651.4 / 7659.9 |
| 1024 | **4126.8** / **4126.8** | 6673.2 / 6678.1 | 7384.4 / 7387.7 | **10948.1** / **11005.9** | 16467.3 / 16468.9 |
| 2048 | **8994.1** / **8997.4** | 15074.9 / 15084.6 | 16118.2 / 16139.3 | **23440.8** / **23445.7** | 34864.9 / 34987.0 |
| 4096 | **19091.8** / **19098.3** | 31826.2 / 31842.4 | 33968.1 / 33987.6 | **49267.6** / **49300.1** | 75127.0 / 75218.1 |
| 8192 | **42122.4** / **42376.2** | 70410.1 / 71907.6 | 73587.2 / 73645.9 | **105162.9** / **105221.2** | 161243.5 / 161849.0 |
| 16384 | **95937.5** / **112330.8** | 155924.2 / 156132.5 | 157604.2 / 157799.2 | **225052.0** / **225911.5** | 310456.0 / 311015.8 |

---

## 2. Q1.31 BFP-32 Fixed-Point Suite (`rtfft-bench --q31 --rounds 21`)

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

## 3. Full-Width AVX2 & AVX-512 Dispatch Evaluation (`CI_VERIFIED` + `HOST_TESTED`)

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

## 4. Embedded `no_std` Scalar / FPU & Historical `pffft` / `rtconv-simd` Baselines

### 4.1 Embedded Scalar Codegen (`Backend::scalar()`, `riscv32imafc` & `thumbv7em`)

`CARGO_PROFILE_RELEASE_LTO=false cargo rustc --release --no-default-features --features f32[,compact-fft-rom] --lib --target <t> -- --emit asm`:

| Target | ROM profile | HW FMA | HW `fmul`/`fadd`/`fsub` | Soft-float calls | Max stack frame |
|---|---|---:|---:|---:|---:|
| `riscv32imafc-unknown-none-elf` | default (`163,616 B`) | 0 | 1,406 | 0 | 256 B |
| `riscv32imafc-unknown-none-elf` | compact (`16,388 B`) | 0 | 1,560 | 0 | 336 B |
| `thumbv7em-none-eabihf` | default (`163,616 B`) | 208 | 1,374 | 0 | 168 B |
| `thumbv7em-none-eabihf` | compact (`16,388 B`) | 184 | 1,508 | 0 | 224 B |

### 4.2 Convolver & `pffft` Historical Baseline Reference (`rtconv-simd` `8fa41c8` / pre-AoSoA-4)

Before the AoSoA-4 engine landed (so **prior** to the Zen 1 `-25%..-41%` speedup at `N = 8192..16384` shown in Section 1.1), `rtconv-simd` captured differential convolver benchmarks against `NativeFft` (vendored `pffft v1.3.2` C, SSE1 on x86-64 and NEON on ARM64). Raw capture logs remain archived in [ryzen-x86_64.txt](benchmarks/ryzen-x86_64.txt) and [moto-g53-aarch64.txt](benchmarks/moto-g53-aarch64.txt):

- **Zen 1 Convolver (48 kHz, `µs/block`, `med`/`p99`)**: `UniformConvolver` (`IR=2048, B=64`): `1.10 / 1.34` (`RtFft` predecessor) vs `1.22 / 1.48` (`pffft`) vs `1.62 / 2.11` (`zldsp-fft`) vs `1.71 / 4.34` (`MicroFft`). `NonUniformConvolver` (`IR=16384, D32..2048`): `2.85 / 29.29` (staged) vs `3.28 / 32.81` (`pffft`).
- **Moto G53 5G Convolver (48 kHz, `µs/block`, `med`/`p99`)**: `UniformConvolver` (`IR=16384, B=64`): `14.64 / 15.89` vs `14.69 / 16.30` (`pffft`) vs `14.84 / 16.25` (`zldsp-fft`); `NonUniformConvolver`: `2.60 / 54.01` vs `2.60 / 52.24` (`pffft`).
- **Contract note on raw `pffft Ordered`**: `pffft` operates unnormalized in an internal SIMD-interleaved `Ordered` layout without `1/N` scaling or split-complex `SoA` conversion; when adapted to split-complex `SoA + 1/N` (`NativeFft`), `RtFft` already outperformed it on Zen 1 (`170.7 vs 271.0 ns` at `N=64`, `11,148 vs 13,914 ns` at `N=4096`) prior to AoSoA-4 improvements.
