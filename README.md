<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# `rtfft` (`rtfft-rs`)

**Allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` real FFT engine in pure Rust**: `f32` SIMD Stockham (`N = 64 ..= 16384`, powered by [`fearless_simd`](https://crates.io/crates/fearless_simd)) and FPU-free fixed-point Block-Floating-Point Q1.31 / Q1.15 (`N = 64 ..= 2048`).

Extracted from [`SM-Acoustics/rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) so real-time audio plugins, embedded DSP firmware, FPU-less microcontrollers (ESP32-C6 / Cortex-M0), and partitioned convolvers share a single verified FFT crate without heap allocation or convolution engine bloat.

## Highlights

- **Pure Safe `#![no_std]` Rust**: `#![forbid(unsafe_code)]`, zero heap allocations (`alloc` is never linked — not even during setup), `const`-constructible static plans (`RtFftPlan::baseline`, `Q31FftPlan::new`, `Q15FftPlan::new`), and caller-owned scratch.
- **Auto-Sort Stockham Radix-4 / Radix-8 AoSoA `f32` Engine (`f32`, default)**: `N/2`-point split-complex (`SoA`) kernel with `f64`-derived IEEE-754 RNE twiddle ROM (`163,616 B` default 64-byte-aligned ROM = `65,504 B` per-stage `W^1` + `98,112 B` packed Radix-4 `TW_R4_PKT`; or `16,388 B` single quarter-wave table via `--features compact-fft-rom`).
- **FPU-Free Q1.31 BFP-32 (`q31`) & Q1.15 BFP-16 (`q15`) Engines**: With `--no-default-features --features q31` (or `q15`), `rtfft` has **zero external dependencies**, compiles **zero `fearless_simd` / `libm` / `f32` / soft-float symbols**, and uses only a `2,052 B` (Q1.31) or `1,026 B` (Q1.15) quarter-wave twiddle ROM (`N = 64 ..= 2048`). `q31` uses a Radix-4 BFP-32 kernel (`1.19×–1.55×` faster than Radix-2 with `0 B` extra ROM), delivering `160.7–164.2 dB` forward SNR at `0 dBFS`, `157.0–162.9 dB` roundtrip SNR, `< 1e-8` Parseval error, and full precision at `-60 dBFS`.
- **Measured `f32` Speedups Over Safe & FFTW-Derived Rust Libraries** (`crates/rtfft-bench`, `forward + normalized 1/N inverse`, `N = 64 ..= 16384`, roundtrip SNR `> 120 dB`):
  - **x86-64 Zen 1 (`AMD Ryzen 3 PRO 2300U`, AVX2+FMA, `HOST_TESTED`)**: beats **`realfft` (`AoS+1/N`)** by **1.25×–1.84×** (`N = 128 ..= 16384`), **`zldsp-fft` (`SoA+1/N`)** by **1.60×–2.07×** (`N = 128 ..= 16384`), and **`RtFftPlan (scalar)`** beats **`microfft` (`SoA+1/N`)** across all 9 sizes (`N = 64 ..= 16384`) by **1.13×–1.46×**.
  - **ARM64 (`Cortex-A78 cpu7`, NEON, `HOST_TESTED`)**: beats **`zldsp-fft`** by **1.31×–1.45×** (`N = 128 ..= 16384`), **`realfft`** by **1.37×–1.96×**, and **`RtFftPlan (scalar)`** beats **`microfft`** across all 9 sizes by **1.37×–1.54×**.
  - **ARM64 (`Moto G53 5G` / Snapdragon SM4350 Kryo 460 Gold `cpu7`, NEON, `DEVICE_VERIFIED`)**: beats **`zldsp-fft`** by **1.43×–1.68×** (`N = 128 ..= 16384`), **`realfft`** by **1.59×–1.79×**, and **`RtFftPlan (scalar)`** beats **`microfft`** across all 9 sizes by **1.30×–1.53×**.
- **Zero-Extra-RAM / Bit-Identical Staged Execution**: `forward_step(...)` and `inverse_step(...)` distribute FFT stages across real-time audio callbacks (`RtFftPlan`, `Q31FftPlan`, `Q15FftPlan`).

---

## Quick Start (`f32`)

```rust
use rtfft::{FftSize, RtFftPlan};

// Call once at setup (`Backend::auto()` uses runtime CPU detection under `std`
// and compile-time `Backend::baseline()` on pure `#![no_std]` targets).
let plan = RtFftPlan::new(FftSize::N256);

let input = [0.5f32; 256];
let mut spec_re = [0.0f32; FftSize::N256.bins()];        // N / 2 + 1 = 129
let mut spec_im = [0.0f32; FftSize::N256.bins()];
let mut output = [0.0f32; 256];
let mut scratch = [0.0f32; FftSize::N256.scratch_len()]; // N = 256

plan.forward(&input, &mut spec_re, &mut spec_im, &mut scratch)?;
plan.inverse(&spec_re, &spec_im, &mut output, &mut scratch)?;
# Ok::<(), rtfft::FftError>(())
```

### Multi-Size Engine (`RtFft`) & Progressive Staged Execution

For non-uniform convolvers or dynamic graphs managing multiple block sizes, share one `RtFft` engine or execute in bounded steps with **zero scratch RAM**:

```rust
use rtfft::{FftSize, RtFft};

let engine = RtFft::new();
let plan = engine.plan(FftSize::N512);

let input = [0.25f32; 512];
let mut spec_re = [0.0f32; FftSize::N512.bins()];
let mut spec_im = [0.0f32; FftSize::N512.bins()];
let mut output = [0.0f32; 512];

for step in 0..plan.forward_steps() {
    let time_slice = if step == 0 { &input[..] } else { &[] };
    plan.forward_step(step, time_slice, &mut spec_re, &mut spec_im)?;
}

let inv_steps = plan.inverse_steps();
for step in 0..inv_steps {
    let out_slice = if step + 1 == inv_steps { &mut output[..] } else { &mut [] };
    plan.inverse_step(step, &mut spec_re, &mut spec_im, out_slice)?;
}
# Ok::<(), rtfft::FftError>(())
```

### FPU-Less Microcontrollers (`q31::Q31FftPlan`)

On targets without hardware FPU (e.g. `riscv32imac-unknown-none-elf` / ESP32-C6, `thumbv6m-none-eabi` / Cortex-M0), depend on `rtfft` with `default-features = false, features = ["q31"]`:

```rust
use rtfft::FftSize;
use rtfft::q31::Q31FftPlan;

const PLAN: Q31FftPlan = match Q31FftPlan::new(FftSize::N256) {
    Ok(p) => p,
    Err(_) => panic!("N256 is supported"),
};

let input = [1i32 << 28; 256];
let mut spec_re = [0i32; FftSize::N256.bins()];
let mut spec_im = [0i32; FftSize::N256.bins()];
let mut output = [0i32; 256];
let mut scratch = [0i32; PLAN.inverse_scratch_len()]; // 2 * N + 2 = 514 i32s

// `X[k] = ((spec_re[k] + j * spec_im[k]) / 2^31) * 2^exp`
let exp = PLAN.forward(&input, &mut spec_re, &mut spec_im, &mut scratch)?;
let sats = PLAN.inverse(&spec_re, &spec_im, exp, &mut output, &mut scratch)?;
assert_eq!(sats, 0);
# Ok::<(), rtfft::FftError>(())
```

---

## Multiplatform Benchmarks (`crates/rtfft-bench`)

All libraries below are benchmarked in a unified workspace binary (`cargo run --release -p rtfft-bench --bin rtfft-bench -- --rounds 21`) under the exact same contract: **forward RFFT + normalized `1/N` inverse C2R returning `y ≈ x`**, pre-verified to roundtrip SNR `> 100 dB` (`> 120 dB` for `RtFftPlan`), interleaved rounds, **minimum `fwd + inv` in `ns/call`**.

> Note on contract parity: **`pffft`** historical numbers (`Ordered` unnormalized / `FftBackend`-wrapped) are documented separately in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) because raw `pffft Ordered` omits split-complex `SoA` conversion and `1/N` normalization.

### x86-64 Zen 1 — AMD Ryzen 3 PRO 2300U (`HOST_TESTED`, Windows 11, CPU 2 affinity)

| N | `RtFftPlan` (AVX2+FMA) | `RtFftPlan` (SSE4.2) | `zldsp-fft` (`SoA+1/N`) | `realfft` (`AoS+1/N`) | `RtFftPlan` (Scalar) | `microfft` (`SoA+1/N`) | vs `realfft` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 185.7 | **183.5** | 168.3 | 198.4 | **397.7** | 449.1 | 1.08× |
| 128 | **304.5** | 338.3 | 486.3 | 381.1 | **756.4** | 1009.0 | 1.25× |
| 256 | **517.2** | 594.1 | 907.0 | 781.2 | **1568.8** | 2110.9 | 1.51× |
| 512 | **1035.9** | 1161.7 | 1950.0 | 1646.9 | **3191.4** | 4451.6 | 1.59× |
| 1024 | **2109.4** | 2362.5 | 3826.6 | 3465.6 | **6731.2** | 9584.4 | 1.64× |
| 2048 | **4137.5** | 4881.2 | 8553.1 | 7609.4 | **13903.1** | 20256.2 | **1.84×** |
| 4096 | **8975.0** | 10750.0 | 17625.0 | 16150.0 | **29600.0** | 41912.5 | 1.80× |
| 8192 | **19337.5** | 23037.5 | 39625.0 | 34812.5 | **61537.5** | 88537.5 | 1.80× |
| 16384 | **43000.0** | 48525.0 | 81975.0 | 75925.0 | **134075.0** | 172500.0 | 1.77× |

### ARM64 — Moto G53 5G (`DEVICE_VERIFIED`) & Cortex-A78 (`HOST_TESTED`, NEON 128-bit & Scalar)

- **Moto G53 5G**: Snapdragon SM4350 Kryo 460 Gold `cpu7` (max `2.21 GHz`, `schedutil`), static `aarch64-unknown-linux-musl` binary pinned via `taskset 80`.
- **Cortex-A78**: `cpu7` via `taskset 80` (`aarch64-linux-android`).

| N | A78 NEON | A78 `realfft` | A78 Scalar | A78 `microfft` | G53 NEON | G53 `realfft` | G53 Scalar | G53 `microfft` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | **181.2** | 247.8 | **381.6** | 537.6 | **256.4** | 320.4 | **547.8** | 713.5 |
| 128 | **350.5** | 610.6 | **856.5** | 1249.1 | **497.2** | 790.4 | **1168.1** | 1662.7 |
| 256 | **689.3** | 1319.7 | **1752.4** | 2701.0 | **952.8** | 1647.3 | **2434.3** | 3568.1 |
| 512 | **1473.6** | 2757.2 | **3908.1** | 5802.3 | **2022.7** | 3492.0 | **5205.5** | 7651.4 |
| 1024 | **3057.7** | 5938.7 | **8027.6** | 12344.9 | **4126.8** | 7384.4 | **10948.1** | 16467.3 |
| 2048 | **6617.8** | 12656.2 | **17826.9** | 26115.4 | **8994.1** | 16118.2 | **23440.8** | 34864.9 |
| 4096 | **13918.2** | 27274.1 | **36750.0** | 55725.9 | **19091.8** | 33968.1 | **49267.6** | 75127.0 |
| 8192 | **30278.9** | 58423.1 | **80807.6** | 118865.4 | **42122.4** | 73587.2 | **105162.9** | 161243.5 |
| 16384 | **67923.0** | 126077.0 | **166923.0** | 228711.5 | **95937.5** | 157604.2 | **225052.0** | 310456.0 |

Full min/median tables (including `zldsp-fft`, Q1.31 Radix-4 BFP-32 benchmarks, `EPYC` & `Xeon` CI-runner AVX2/AVX-512 evaluations, embedded FPU ISA reports, and convolver integration metrics) are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Cargo Features

| Feature | Default | Description |
|---|---:|---|
| `f32` | **Yes** | Enables the `f32` SIMD/scalar engines (`RtFft` / `RtFftPlan` `N = 64..=16384`, `CfftF32Plan` `N = 2..=1,048,576`) via `fearless_simd`. |
| `f64` | No | Enables IEEE 754 `f64` SIMD (`AoSoA<W>` over `f64x2`/`f64x4`/`f64x8`) and scalar engines (`CfftF64Plan`, `RtFftF64Plan`, `N = 2..=1,048,576`, `16,400 B` two-table ROM). |
| `avx2-wide` | No | Compile-time opt-in to AoSoA-8 (`f32x8`) on AVX2 hosts for `N >= 256` (faster on full-width 256-bit Zen 3+/Xeon; implies `f32`). |
| `std` | No | Enables runtime CPU feature detection in `Backend::auto()` and cached AoSoA-4/8 micro-probe in `Backend::auto_tuned()` via `fearless_simd?/std` (when `f32` is active; does not enable `f32` on fixed-point builds). |
| `compact-fft-rom` | No | Uses a `16,388 B` single quarter-wave `f32` twiddle table instead of the default `163,616 B` ROM (implies `f32`). |
| `q31` | No | Enables the FPU-free Q1.31 BFP-32 engine (`q31::Q31FftPlan`, `N = 64..=2048`, `2,052 B` ROM, zero float/SIMD deps). |
| `q15` | No | Enables the FPU-free Q1.15 BFP-16 engine (`q15::Q15FftPlan`, `N = 64..=2048`, `1,026 B` ROM, zero float/SIMD deps). |

## License

Licensed under the [Mozilla Public License, version 2.0](LICENSE) (`MPL-2.0`).
