<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# `rtfft` (`rtfft-rs`)

**`[UNDER DEVELOPMENT]`** **Allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` FFT engine in pure Rust**: `f32` & `f64` SIMD (`fearless_simd 1.3.0`) and FPU-free fixed-point Block-Floating-Point `Q1.31` / `Q1.15` across **1D RFFT & CFFT** (power-of-two up to `N = 2^20`, 5-smooth mixed-radix `2^a 3^b 5^c`, and Bluestein arbitrary/prime lengths) plus **separable 2D & 3D** transforms.

Originally extracted from [`SM-Acoustics/rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) but now is a separate product and entirely general purpose FFT library, so real-time audio plugins, embedded DSP firmware, FPU-less microcontrollers (ESP32-C6 / Cortex-M0), scientific computing, and partitioned convolvers share a single verified FFT crate with zero mandatory heap allocation.

## Highlights

- **Pure Safe `#![no_std]` Rust**: `#![forbid(unsafe_code)]`, zero mandatory heap allocation (`feature = "alloc"` is strictly opt-in and only adds ergonomic heap-owning Bluestein wrappers `OwnedBluestein*`), `const`-constructible static plans, and caller-owned scratch buffers.
- **Power-of-Two `f32` Real & Complex Engines (`f32`, default)**:
  - **`f32::RtFft` / `f32::RfftPlan` (`N = 64 ..= 16384`)**: Auto-sort Stockham Radix-4 / Radix-8 `AoSoA<W>` RFFT/IRFFT with `f64`-derived IEEE 754 RNE twiddle ROM (`163,616 B` default 64-byte-aligned ROM, or `16,388 B` quarter-wave ROM via `--features compact-fft-rom`), plus zero-scratch progressive staged execution (`forward_step` / `inverse_step`).
  - **`Backend::auto_tuned()` (`std` + `f32`)**: Single cached `OnceLock` `N = 1024` micro-probe on AVX2 hosts that automatically selects AoSoA-8 on full-width 256-bit cores (EPYC Zen 3/4/5, Xeon) while keeping AoSoA-4 + FMA on split-128-bit Zen 1 — without `unsafe` CPUID.
  - **`f32::CfftPlan` (`N = 2 ..= 1,048,576`)**: Split-complex `SoA` power-of-two CFFT scaling to `2^20` via Bailey Four-Step with L1d-tiled in-register `4×4`/`8×8` SIMD transposes and `8,200 B` two-table $\Theta(\sqrt{N})$ twiddle synthesis.
- **High-Precision `f64` SIMD Engine (`f64`)**:
  - **`f64::CfftPlan` & `f64::RfftPlan` (`N = 2 ..= 1,048,576`)**: `AoSoA<W>` (`f64x2`/`f64x4`/`f64x8`) with fused `pass0 -> AoSoA<W>` and zero-copy ping-pong parity, `16,400 B` two-table ROM plus `393,024 B` correctly rounded per-stage Radix-4 rows (`N <= 16384`, off under `compact-fft-rom`), verified to **`SNR > 290 dB`** (pow2/mixed-radix/2D/3D) and **`SNR > 275 dB`** (Bluestein) against 50-digit `mpmath` golden vectors (`Parseval < 1e-13`).
- **5-Smooth Mixed-Radix (`2^a 3^b 5^c`) & Bluestein Arbitrary/Prime-Length FFTs**:
  - **`MixedCfft*Plan` / `MixedRfft*Plan`**: Vertical SIMD (`I_W ⊗ DFT_r`, `0` vector `fneg` on NEON) and Winograd Radix-3/5 codelets across `f32`, `f64`, `Q1.31`, and `Q1.15` (supporting both even and odd real transform lengths).
  - **`Bluestein*Plan` & `OwnedBluestein*` (`alloc`)**: Exact `u128` `(k * k) % (2 * N)` chirp phase reduction, Gauss 3-mul spectral product in `i64` for fixed-point, and direct dispatch to the `2,052 B` Q1.31 Radix-4 ROM engine for `L <= 2048` (`4.35×–7.11×` speedup over CORDIC).
- **Separable 2D & 3D Transforms (`nd`)**:
  - `Fft2d*Plan`, `Rfft2d*Plan`, `Fft3d*Plan`, `Rfft3d*Plan` (`5-smooth` axes) with `OutputLayout::Normal` / `OutputLayout::Transposed` (omitting 50% of global transposes in 2D spectral convolutions), L1d-tiled `W×W` SIMD and `16×16` fixed-point transpositions, and per-pencil BFP exponents with orthogonal axis realignment (`> 140 dB` SNR on quiet pencils under `+60 dB` spatial outliers).
- **FPU-Free Q1.31 BFP-32 (`q31`) & Q1.15 BFP-16 (`q15`) Engines**:
  - With `--no-default-features --features q31` (or `q15`, with or without `std`), `rtfft` has **zero external dependencies** and compiles **zero `fearless_simd`, `libm`, `f32`, `f64`, or soft-float symbols**.
  - CI-enforced embedded assembly guard (`scripts/check-embedded-asm.py`) on `riscv32imac-unknown-none-elf` and `thumbv6m-none-eabi`: **real stack frames `<= 512 B`**, **`0` soft-float symbols**, and **`0` hot-loop panic/bounds-check edges**.
  - Verified floors: `q31` `160.7–164.2 dB` forward / `157.0–162.9 dB` roundtrip SNR (`0 dBFS`), full dynamic range at `-60 dBFS`; `q15` forward `>= 75 dB @ 0 dBFS` / `>= 72 dB @ -40 dBFS`, roundtrip `>= 72 dB` broadband / `>= 80 dB` sine, RMS `<= 2 LSB @ -40 dBFS`, symmetric saturation at `+6 dBFS`.
- **Measured `f32` Speedups Over Safe & FFTW-Derived Rust Libraries** (`crates/rtfft-bench`, `forward + normalized 1/N inverse`, `N = 64 ..= 16384`, roundtrip SNR `> 120 dB`):
  - **x86-64 Zen 1 (`AMD Ryzen 3 PRO 2300U`, AVX2+FMA, `HOST_TESTED`)**: beats **`realfft` (`AoS+1/N`)** by **1.25×–1.84×** (`N = 128 ..= 16384`), **`zldsp-fft` (`SoA+1/N`)** by **1.60×–2.07×**, and **`RtFftPlan (scalar)`** beats **`microfft` (`SoA+1/N`)** across all 9 sizes by **1.13×–1.46×**.
  - **ARM64 (`Cortex-A78 cpu7`, NEON, `HOST_TESTED`)**: beats **`zldsp-fft`** by **1.31×–1.45×**, **`realfft`** by **1.37×–1.96×**, and **`RtFftPlan (scalar)`** beats **`microfft`** by **1.37×–1.54×**.
  - **ARM64 (`Moto G53 5G` / Snapdragon SM4350 Kryo 460 Gold `cpu7`, NEON, `DEVICE_VERIFIED`)**: beats **`zldsp-fft`** by **1.43×–1.68×**, **`realfft`** by **1.59×–1.79×**, and **`RtFftPlan (scalar)`** beats **`microfft`** by **1.30×–1.53×**.

---

## Quick Start (`f32`)

```rust
use rtfft::{FftSize, f32::RfftPlan};

// Call once at setup (`Backend::auto()` uses runtime CPU detection under `std`
// and compile-time `Backend::baseline()` on pure `#![no_std]` targets).
let plan = RfftPlan::new(FftSize::N256);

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

### FPU-Less Microcontrollers (`q31::RfftPlan`)

On targets without hardware FPU (e.g. `riscv32imac-unknown-none-elf` / ESP32-C6, `thumbv6m-none-eabi` / Cortex-M0), depend on `rtfft` with `default-features = false, features = ["q31"]`:

```rust
use rtfft::FftSize;
use rtfft::q31::RfftPlan;

const PLAN: RfftPlan = match RfftPlan::new(FftSize::N256) {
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

### Mixed-Radix, Bluestein Prime-Length & 2D Transforms (`f32`)

```rust
use rtfft::{OutputLayout, f32::{BluesteinPlan, Fft2dPlan, MixedRfftPlan}};

// 5-smooth real FFT (e.g., 10 ms frame at 48 kHz: N = 480 = 2^5 * 3 * 5)
let r480 = MixedRfftPlan::new(480)?;
let time_in = [0.5f32; 480];
let mut spec_re = [0.0f32; 241];
let mut spec_im = [0.0f32; 241];
let mut scr480 = [0.0f32; 480 * 4];
r480.forward(&time_in, &mut spec_re, &mut spec_im, &mut scr480[..r480.scratch_len()])?;

// Prime-length complex FFT (N = 127, zero heap via caller-owned plan_buf)
let p127 = BluesteinPlan::new(127)?;
let mut plan_buf = [0.0f32; 2 * (127 + 256)];
let mut scr127 = [0.0f32; 4 * 256];
p127.init_plan_buf(&mut plan_buf, &mut scr127)?;
let (mut re, mut im) = ([0.25f32; 127], [0.0f32; 127]);
p127.forward_in_place(&mut re, &mut im, &plan_buf, &mut scr127)?;

// Separable 2D FFT (5-smooth axes, Transposed layout skips final global transpose)
let fft2d = Fft2dPlan::with_options(16, 15, OutputLayout::Transposed, rtfft::Backend::auto())?;
let (mut img_re, mut img_im) = ([0.1f32; 16 * 15], [0.0f32; 16 * 15]);
let mut scr2d = [0.0f32; 2 * 16 * 15 + 64];
fft2d.forward_in_place(&mut img_re, &mut img_im, &mut scr2d[..fft2d.scratch_len()])?;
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

Full min/median tables (including `zldsp-fft`, Q1.31 Radix-4 BFP-32 benchmarks, `EPYC` & `Xeon` CI-runner AVX2/AVX-512 evaluations, embedded FPU ISA reports, and convolver integration metrics) are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md). The architectural literature review and empirical synthesis is in [docs/RESEARCH_SIMD_FFT_RUST.md](docs/RESEARCH_SIMD_FFT_RUST.md).

---

## API Layout

Each numeric domain is a module with the same plan names: `rtfft::f32`, `rtfft::f64`, `rtfft::q31` and `rtfft::q15` each provide `RfftPlan`, `CfftPlan`, `MixedRfftPlan`, `MixedCfftPlan`, `BluesteinPlan` and `Fft2dPlan`/`Fft3dPlan` (plus `Rfft2dPlan`/`Rfft3dPlan` and `MixedCfftWithTwiddles` in the float domains, `StepState` in the fixed-point ones, and `OwnedBluestein` under `alloc`). The default `f32` domain is also re-exported at the crate root. The `0.1.0` flat names (`CfftF32Plan`, `Q31FftPlan`, ...) still compile as deprecated aliases in `rtfft::compat`; [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) has the full legacy-to-canonical table and the layered source layout.

## Cargo Features

| Feature | Default | Description |
|---|---:|---|
| `f32` | **Yes** | Enables `f32` SIMD/scalar engines (`rtfft::f32`: `RtFft`, `RfftPlan`, `CfftPlan`, `Mixed*Plan`, `BluesteinPlan`, `Fft2d/3dPlan`, `Rfft2d/3dPlan`; also re-exported at the crate root) via `fearless_simd`. |
| `f64` | No | Enables IEEE 754 `f64` SIMD (`AoSoA<W>` over `f64x2`/`f64x4`/`f64x8`) and scalar engines (`rtfft::f64`: `CfftPlan`, `RfftPlan`, `Mixed*Plan`, `BluesteinPlan`, `Fft2d/3dPlan`, `Rfft2d/3dPlan`, `16,400 B` two-table ROM + `393,024 B` per-stage rows unless `compact-fft-rom`). |
| `avx2-wide` | No | Compile-time opt-in to AoSoA-8 (`f32x8`) on AVX2 hosts for `N >= 256` (faster by `8..26%` on full-width 256-bit Zen 3+/Xeon; implies `f32`). |
| `std` | No | Enables runtime CPU detection in `Backend::auto()` and cached `OnceLock` AoSoA-4/8 micro-probe in `Backend::auto_tuned()` via `fearless_simd?/std` (does not pull `f32` or `fearless_simd` into `q31`/`q15` builds). |
| `compact-fft-rom` | No | Uses a `16,388 B` single quarter-wave `f32` twiddle table instead of the default `163,616 B` ROM (implies `f32`). |
| `q31` | No | Enables FPU-free Q1.31 BFP-32 engines (`rtfft::q31`: `RfftPlan`, `CfftPlan`, `Mixed*Plan`, `BluesteinPlan`, `Fft2d/3dPlan`, `2,052 B` ROM, zero float/SIMD deps). |
| `q15` | No | Enables FPU-free Q1.15 BFP-16 engines (`rtfft::q15`: `RfftPlan`, `CfftPlan`, `Mixed*Plan`, `BluesteinPlan`, `Fft2d/3dPlan`, `1,026 B` ROM, zero float/SIMD deps). |
| `alloc` | No | Opt-in ergonomic heap-owning Bluestein wrappers (`OwnedBluestein` in each domain module). All core plans remain 100% `no_alloc`. |

## License

Licensed under the Mozilla Public License, version 2.0 ([`MPL-2.0`](./LICENSE)), a file-level copyleft: you may use `rtfft-rs` in any product, open or closed; if you distribute it you tell recipients where to get the source of its files, and if you modify one of its files you publish that modified file under the MPL. Files of your own that only use the crate stay yours.

**Trademark Notice:** This license applies exclusively to the source code and does not grant any rights to use the name, acronym, logo, or visual identity of **SM Acoustics**. Derivative projects (*forks*) must use their own names and visual identities, and may not imply an official connection or endorsement without prior written authorization.

Copyright© 2026 Salatiel Mangabeira Barbosa (SM Acoustics).
