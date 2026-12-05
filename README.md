<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# `rtfft` (`rtfft-rs`)

**Allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` real SIMD FFT (`N = 64 ..= 16384`) in pure Rust**, powered by [`fearless_simd`](https://crates.io/crates/fearless_simd).

Extracted from [`SM-Acoustics/rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) so real-time audio plugins, embedded DSP firmware, and partitioned convolvers can use `SimdFft` standalone without pulling in convolution engines.

## Highlights

- **Pure Safe Rust**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero heap allocations (`alloc` is never used — not even at setup time).
- **Competitive with C (`pffft`) and faster than `zldsp-fft-rs` & `microfft`**:
  - **x86_64 (AMD Ryzen 3 PRO 2300U, AVX2+FMA)**: `SimdFft` beats `NativeFft` (vendored `pffft v1.3.2` SSE1 via `FftBackend`) across **`N = 64 ..= 4096`** (up to **1.59×** faster at `N=64`, **1.25×** at `N=4096`), outperforms `zldsp-fft-rs` across **every** size (up to **1.68×** faster on `FftBackend` roundtrip / **1.95×** on single-direction RFFT), and reaches **3.83×** over `microfft`.
  - **x86_64 Zen 1, current AoSoA-4 + FMA engine vs the previous SoA engine (`390bc4e`)**: **-25..-35%** at `N = 8192..16384` (AVX2) and **-33..-41%** (SSE4.2), within -3.4..+3.6% at `N = 64..4096` (AVX2). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
  - **ARM64 (Moto G53 5G / Snapdragon SM4350 Kryo 460 Gold `cpu7`, NEON)**: `SimdFft` matches or beats `NativeFft` (`pffft` NEON) at `N = 64..256` & `16384` (and stays within ~5–11% at `N = 512..8192`), beats `zldsp-fft-rs` by **25%–49%** (**1.25×–1.49×**) across `N = 128..16384`, and reaches **3.17×** over `microfft`.
- **Auto-sort Stockham Radix-4 / Radix-8**: `N/2`-point complex split-complex (`SoA`) kernel with `f64`-derived IEEE-754 RNE twiddle ROM (`163,616 B` default = `65,504 B` per-stage tables + `98,112 B` packed Radix-4 `TW_R4_PKT` for the AoSoA-4 kernel, or `16,388 B` with `--features compact-fft-rom`).
- **Zero-extra-RAM Time-Distributed Staged FFT**: `supports_staged_fft() == true` (`rfft_forward_step` / `rfft_inverse_step`) spreads large transforms across audio callbacks without extra scratch RAM.
- **Opt-in Scalar Fallback**: `microfft` is **not** compiled by default; enable `--features microfft-fallback` only if you explicitly want `MicroFft`.

---

## Benchmarks (x86_64 & ARM64)

Full methodology, convolver results (`UniformConvolver`, `HybridConvolver`, `NonUniformConvolver`), and raw captures are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [ryzen-x86_64.txt](docs/benchmarks/ryzen-x86_64.txt), and [moto-g53-aarch64.txt](docs/benchmarks/moto-g53-aarch64.txt).

### Standalone Real FFT (`rfft_forward` + normalized `rfft_inverse`, median `ns/call`)

#### x86_64 — AMD Ryzen 3 PRO 2300U (`SimdFft` AVX2+FMA, `pffft` SSE1, `zldsp-fft` Avx2/`f32x4`)

| N | `MicroFft` (scalar) | `SimdFft` (`rtfft` AVX2) | `NativeFft` (`pffft` FftBackend) | `pffft` (raw Ordered) | `zldsp-fft-rs` (FftBackend) | `SimdFft` vs `MicroFft` |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 413.8 | **170.7** | 271.0 | 195.4 | 180.2 | 2.42× |
| 128 | 940.1 | **359.3** | 467.3 | 399.1 | 506.2 | 2.62× |
| 256 | 1955.7 | **643.8** | 791.8 | 600.9 | 975.3 | 3.04× |
| 512 | 4104.4 | **1206.5** | 1519.0 | 1102.2 | 1913.8 | 3.40× |
| 1024 | 9134.1 | **2383.0** | 2752.2 | 2225.2 | 3931.5 | 3.83× |
| 2048 | 19288.6 | **5243.1** | 6250.9 | 4690.5 | 8819.1 | 3.68× |
| 4096 | 39054.0 | **11148.0** | 13914.0 | 10811.0 | 17872.5 | 3.50× |
| 8192 | 83895.0 | 31835.5 | **28390.5** | 25223.5 | 41199.5 | 2.64× |
| 16384 | 175164.5 | 74101.0 | **60651.0** | 59473.5 | 93063.0 | 2.36× |

#### ARM64 — Moto G53 5G (`SM4350`, Kryo 460 Gold `cpu7` @ 2.21 GHz, NEON 128-bit)

| N | `MicroFft` (scalar) | `SimdFft` (`rtfft` NEON) | `NativeFft` (`pffft` FftBackend) | `pffft` (raw Ordered) | `zldsp-fft-rs` (FftBackend) | `SimdFft` vs `MicroFft` |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 712.9 | **275.1** | 296.2 | 232.8 | 278.3 | 2.59× |
| 128 | 1477.8 | **563.2** | 566.4 | 432.9 | 706.4 | 2.62× |
| 256 | 3126.6 | **1030.3** | 1041.7 | 804.0 | 1432.3 | 3.03× |
| 512 | 6743.2 | 2306.3 | **2050.8** | 1691.1 | 3170.6 | 2.92× |
| 1024 | 14485.6 | 4570.4 | **4160.1** | 3457.0 | 6699.1 | 3.17× |
| 2048 | 31100.4 | 10397.2 | **9492.1** | 7597.5 | 14791.6 | 2.99× |
| 4096 | 67682.0 | 21589.0 | **20286.5** | 16015.5 | 32161.5 | 3.14× |
| 8192 | 144088.5 | 50234.5 | **45807.5** | 37604.5 | 70312.5 | 2.87× |
| 16384 | 309401.0 | **108645.5** | 108906.5 | 92499.5 | 156224.5 | 2.85× |

---

## Usage

```rust
use rtfft::{FftBackend, FftSize, SimdBackend, SimdFft};

// Call once at setup (`detect_or_baseline()` uses runtime detection under `std`
// and falls back to `SimdBackend::baseline()` on `#![no_std]` targets).
let backend = SimdBackend::detect_or_baseline();
let fft = SimdFft::new(backend);

let size = FftSize::N256;
let input = [0.5f32; 256];
let mut spec_re = [0.0f32; 129]; // N / 2 + 1
let mut spec_im = [0.0f32; 129];
let mut output = [0.0f32; 256];
let mut scratch = [0.0f32; 256]; // fft.scratch_len_f32(size) == N

fft.rfft_forward(size, &input, &mut spec_re, &mut spec_im, &mut scratch)?;
fft.rfft_inverse(size, &spec_re, &spec_im, &mut output, &mut scratch)?;
# Ok::<(), rtfft::FftError>(())
```

### Cargo Features

| Feature | Default | Description |
|---|---:|---|
| `std` | No | Enables `SimdBackend::detect()` runtime CPU feature detection (`fearless_simd/std`). |
| `compact-fft-rom` | No | Uses a `16,388 B` single quarter-wave twiddle table instead of the default `163,616 B` ROM (per-stage tables + packed `TW_R4_PKT`). |
| `microfft-fallback` | No | Opt-in scalar `MicroFft` backend (`microfft 0.6.0`). |

## License

Licensed under the [Mozilla Public License, version 2.0](LICENSE) (`MPL-2.0`).
