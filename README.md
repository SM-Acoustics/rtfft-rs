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
- **FPU-Free Q1.31 BFP-32 (`q31`) & Q1.15 BFP-16 (`q15`) Engines**: With `--no-default-features --features q31` (or `q15`), `rtfft` has **zero external dependencies**, compiles **zero `fearless_simd` / `libm` / `f32` / soft-float symbols**, and uses only a `2,052 B` (Q1.31) or `1,026 B` (Q1.15) quarter-wave twiddle ROM (`N = 64 ..= 2048`). `q31` delivers `> 155 dB` forward SNR at `0 dBFS`, `> 140 dB` roundtrip SNR, `< 1e-8` Parseval error, and full precision at `-60 dBFS`.
- **Measured `f32` Speedups Over Safe & FFTW-Derived Rust Libraries** (`crates/rtfft-bench`, `forward + normalized 1/N inverse`, `N = 64 ..= 16384`, roundtrip SNR `> 120 dB`):
  - **x86-64 Zen 1 (`AMD Ryzen 3 PRO 2300U`, AVX2+FMA, `HOST_TESTED`)**: beats **`realfft` (`AoS+1/N`)** by **1.41×–1.84×** (`N = 128 ..= 16384`), **`zldsp-fft` (`SoA+1/N`)** by **1.74×–2.06×** (`N = 256 ..= 16384`), and **`microfft` (`SoA+1/N`)** by up to **4.12×** (`N = 1024`).
  - **ARM64 (`Cortex-A78 cpu7`, NEON, `HOST_TESTED`)**: beats **`zldsp-fft`** by **1.36×–1.45×** (`N = 128 ..= 16384`), **`realfft`** by **1.37×–1.96×**, and **`microfft`** by up to **3.66×**.
  - **ARM64 (`Moto G53 5G` / Snapdragon SM4350 Kryo 460 Gold `cpu7`, NEON, `DEVICE_VERIFIED`)**: beats **`zldsp-fft`** by **1.45×–1.68×** (`N = 128 ..= 16384`), **`realfft`** by **1.60×–1.78×**, and **`microfft`** by up to **3.56×**.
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
| 64 | 185.9 | **183.0** | 192.8 | 191.1 | 399.3 | 435.1 | 1.04× |
| 128 | **328.9** | 353.7 | 511.9 | 365.2 | 789.6 | 940.6 | 1.11× |
| 256 | **547.3** | 616.8 | 953.5 | 771.1 | 1703.5 | 1898.4 | 1.41× |
| 512 | **1034.4** | 1197.7 | 1930.5 | 1643.0 | 3772.7 | 4020.3 | 1.59× |
| 1024 | **2128.1** | 2395.3 | 3803.1 | 3459.4 | 7509.4 | 8757.8 | 1.63× |
| 2048 | **4140.6** | 4906.2 | 8525.0 | 7631.2 | 17165.6 | 21571.9 | **1.84×** |
| 4096 | **9006.2** | 10712.5 | 17631.2 | 16118.8 | 36568.8 | 39231.2 | 1.79× |
| 8192 | **20312.5** | 22875.0 | 39437.5 | 34837.5 | 102487.5 | 82437.5 | 1.72× |
| 16384 | **44525.0** | 48475.0 | 81950.0 | 76350.0 | 231550.0 | 171600.0 | 1.71× |

### ARM64 — Moto G53 5G (`DEVICE_VERIFIED`) & Cortex-A78 (`HOST_TESTED`, NEON 128-bit)

- **Moto G53 5G**: Snapdragon SM4350 Kryo 460 Gold `cpu7` (max `2.21 GHz`, `schedutil`), static `aarch64-unknown-linux-musl` binary pinned via `taskset 80`.
- **Cortex-A78**: `cpu7` via `taskset 80` (`aarch64-linux-android`).

| N | A78 `RtFftPlan` | A78 `zldsp-fft` | A78 `realfft` | A78 `microfft` | G53 `RtFftPlan` | G53 `zldsp-fft` | G53 `realfft` | G53 `microfft` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | **180.4** | 196.1 | 247.9 | 540.0 | **249.5** | 276.8 | 318.8 | 716.2 |
| 128 | **349.0** | 473.4 | 610.7 | 1090.6 | **489.7** | 709.0 | 782.0 | 1480.0 |
| 256 | **686.0** | 960.0 | 1321.5 | 2347.4 | **945.4** | 1426.0 | 1647.1 | 3038.3 |
| 512 | **1482.0** | 2009.6 | 2761.4 | 5137.6 | **2030.4** | 3210.5 | 3485.9 | 6710.2 |
| 1024 | **3048.1** | 4367.8 | 5949.5 | 10962.7 | **4145.5** | 6652.0 | 7360.9 | 14749.3 |
| 2048 | **6617.8** | 9403.8 | 12644.2 | 23490.4 | **9132.5** | 15058.6 | 16072.6 | 31251.6 |
| 4096 | **13923.1** | 20182.8 | 27269.2 | 50903.8 | **19108.1** | 31735.0 | 33889.9 | 66468.1 |
| 8192 | **30317.4** | 43577.0 | 58336.6 | 107846.2 | **42174.4** | 70683.6 | 73593.8 | 144648.5 |
| 16384 | **67538.5** | 96211.8 | 125788.5 | 228192.2 | **96510.5** | 152760.2 | 158645.8 | 307734.5 |

Full min/median tables, `EPYC` & `Xeon` CI-runner AVX2/AVX-512 evaluations, embedded FPU ISA reports, and convolver integration metrics are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Cargo Features

| Feature | Default | Description |
|---|---:|---|
| `f32` | **Yes** | Enables the `f32` SIMD/scalar engine (`RtFft` / `RtFftPlan`, `N = 64..=16384`) via `fearless_simd`. |
| `std` | No | Enables runtime CPU feature detection in `Backend::auto()` (`fearless_simd/std`; implies `f32`). |
| `compact-fft-rom` | No | Uses a `16,388 B` single quarter-wave `f32` twiddle table instead of the default `163,616 B` ROM (implies `f32`). |
| `q31` | No | Enables the FPU-free Q1.31 BFP-32 engine (`q31::Q31FftPlan`, `N = 64..=2048`, `2,052 B` ROM, zero float/SIMD deps). |
| `q15` | No | Enables the FPU-free Q1.15 BFP-16 engine (`q15::Q15FftPlan`, `N = 64..=2048`, `1,026 B` ROM, zero float/SIMD deps). |

## License

Licensed under the [Mozilla Public License, version 2.0](LICENSE) (`MPL-2.0`).
