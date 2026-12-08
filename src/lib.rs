// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtfft`: allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` FFT engine covering
//! `f32` / `f64` SIMD (`fearless_simd`) and FPU-free fixed-point block-floating-point `Q1.31`
//! (`q31`) / `Q1.15` (`q15`) across 1D RFFT/CFFT (power-of-two, 5-smooth mixed-radix, and
//! Bluestein arbitrary/prime lengths) plus separable 2D/3D transforms.
//!
//! Extracted from [`rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) so real-time
//! audio, embedded DSP, FPU-less microcontrollers, scientific computing, and spectral
//! applications share one verified FFT foundation without mandatory heap allocation.
//!
//! ## API
//! One module per numeric domain, with the same plan names in each:
//!
//! | Plan | `f32` | `f64` | `q31` | `q15` |
//! |---|:-:|:-:|:-:|:-:|
//! | `RfftPlan` (power-of-two real FFT) | yes | yes | yes | yes |
//! | `CfftPlan` (power-of-two split-complex FFT) | yes | yes | yes | yes |
//! | `MixedRfftPlan` / `MixedCfftPlan` (5-smooth `N`) | yes | yes | yes | yes |
//! | `MixedCfftWithTwiddles` (caller-owned twiddle table) | yes | yes | | |
//! | `BluesteinPlan` (any `N >= 2`, including primes) | yes | yes | yes | yes |
//! | `Fft2dPlan` / `Fft3dPlan` | yes | yes | yes | yes |
//! | `Rfft2dPlan` / `Rfft3dPlan` | yes | yes | | |
//! | `StepState` (time-distributed staged RFFT) | | | yes | yes |
//! | `OwnedBluestein` (`feature = "alloc"`) | yes | yes | yes | yes |
//!
//! The `f32` domain is the default and its plans, `RtFft` and `FftEngine` are also
//! re-exported at the crate root. Domain-independent items (`Backend`, `Level`,
//! [`FftError`], [`FftSize`], [`OutputLayout`], 5-smooth and Bluestein sizing helpers) live at
//! the root only. The `0.1.0` flat names (`CfftF32Plan`, `Q31FftPlan`, ...) remain as
//! deprecated aliases in [`compat`].
//!
//! ## Core Guarantees
//! - `#![no_std]` and `#![forbid(unsafe_code)]`; all core plans are 100% `no_alloc` with
//!   caller-supplied scratch buffers (`feature = "alloc"` is strictly opt-in and only adds
//!   the ergonomic heap-owning `OwnedBluestein` wrappers).
//! - `f32` (default): `RtFft` / `f32::RfftPlan` real FFT (`N = 64 ..= 16384`, monolithic &
//!   time-distributed staged `forward_step` / `inverse_step`), `f32::CfftPlan`
//!   (`N = 2 ..= 2^20` via Bailey Four-Step), mixed-radix, Bluestein and 2D/3D plans.
//! - `f64`: `f64::CfftPlan` / `f64::RfftPlan` (`N = 2 ..= 2^20`, `16,400 B` two-table ROM plus
//!   `393,024 B` per-stage Radix-4 rows without `compact-fft-rom`, `AoSoA<W>` SIMD), mixed-radix,
//!   Bluestein and 2D/3D plans.
//! - FPU-free `q31` (`2,052 B` ROM) and `q15` (`1,026 B` ROM): power-of-two RFFT/CFFT
//!   (`N = 64 ..= 2048` / `4 ..= 2048`), 5-smooth mixed-radix, Bluestein arbitrary-N, and
//!   per-pencil BFP 2D/3D transforms. With `--no-default-features --features q31` (or `q15`),
//!   zero `fearless_simd`, `libm`, `f32`, `f64`, or soft-float symbols are compiled.
//! - Under `std` + `f32`: `Backend::auto()` performs runtime CPU feature detection and
//!   `Backend::auto_tuned()` runs a single cached `OnceLock` `N = 1024` micro-probe on AVX2
//!   hosts to select AoSoA-4 vs AoSoA-8 automatically.
//! - Split-complex (`SoA`) spectra of length `N / 2 + 1` ([`FftSize::bins`]) for real transforms,
//!   with zero DC and Nyquist imaginary parts.
//!
//! ## Source layout
//! `error` <- `dsp` <- `plan` <- `engine`, each importing only the layers to its left; this
//! file and the domain modules are the only facade (see `docs/ARCHITECTURE.md`).

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

/// README code blocks compiled and run as doctests so documentation cannot drift.
#[cfg(all(doctest, feature = "f32", feature = "q31"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

mod dsp;
mod engine;
mod error;
mod plan;

pub mod compat;
#[cfg(feature = "f32")]
pub mod f32;
#[cfg(feature = "f64")]
pub mod f64;
#[cfg(feature = "q15")]
pub mod q15;
#[cfg(feature = "q31")]
pub mod q31;

#[cfg(any(feature = "f32", feature = "f64"))]
pub use dsp::backend::Backend;
pub use error::FftError;
#[cfg(feature = "f32")]
pub use f32::{
    BluesteinPlan, CfftPlan, Fft2dPlan, Fft3dPlan, FftEngine, MixedCfftPlan, MixedCfftWithTwiddles,
    MixedRfftPlan, Rfft2dPlan, Rfft3dPlan, RfftPlan, RtFft,
};
#[cfg(any(feature = "f32", feature = "f64"))]
pub use fearless_simd::Level;
pub use plan::factor::{MAX_MIXED_RADIX_SIZE, is_smooth_235};
pub use plan::fft::FftSize;
pub use plan::layout::OutputLayout;
pub use plan::sizing::{
    MAX_BLUESTEIN_SIZE, bluestein_conv_len, bluestein_fixed_plan_len, bluestein_float_plan_len,
};

// Deprecated `0.1.0` flat names (see `compat`).
#[cfg(all(feature = "alloc", feature = "f32"))]
#[doc(hidden)]
#[allow(deprecated)]
pub use compat::OwnedBluesteinF32;
#[cfg(all(feature = "alloc", feature = "f64"))]
#[doc(hidden)]
#[allow(deprecated)]
pub use compat::OwnedBluesteinF64;
#[cfg(all(feature = "alloc", feature = "q15"))]
#[doc(hidden)]
#[allow(deprecated)]
pub use compat::OwnedQ15Bluestein;
#[cfg(all(feature = "alloc", feature = "q31"))]
#[doc(hidden)]
#[allow(deprecated)]
pub use compat::OwnedQ31Bluestein;
#[cfg(feature = "f32")]
#[doc(hidden)]
#[allow(deprecated)]
pub use compat::{
    BluesteinF32Plan, CfftF32Plan, Fft2dF32Plan, Fft3dF32Plan, MixedCfftF32Plan,
    MixedCfftF32WithTwiddles, MixedRfftF32Plan, Rfft2dF32Plan, Rfft3dF32Plan, RtFftPlan,
};
#[cfg(feature = "f64")]
#[doc(hidden)]
#[allow(deprecated)]
pub use compat::{
    BluesteinF64Plan, CfftF64Plan, Fft2dF64Plan, Fft3dF64Plan, MixedCfftF64Plan,
    MixedCfftF64WithTwiddles, MixedRfftF64Plan, Rfft2dF64Plan, Rfft3dF64Plan, RtFftF64Plan,
};
#[cfg(feature = "q15")]
#[doc(hidden)]
#[allow(deprecated)]
pub use compat::{
    Q15BluesteinPlan, Q15CfftPlan, Q15Fft2dPlan, Q15Fft3dPlan, Q15FftPlan, Q15MixedCfftPlan,
    Q15MixedRfftPlan, Q15StepState,
};
#[cfg(feature = "q31")]
#[doc(hidden)]
#[allow(deprecated)]
pub use compat::{
    Q31BluesteinPlan, Q31CfftPlan, Q31Fft2dPlan, Q31Fft3dPlan, Q31FftPlan, Q31MixedCfftPlan,
    Q31MixedRfftPlan, Q31StepState,
};
#[doc(hidden)]
#[cfg(all(feature = "__internal_bench", feature = "f32"))]
pub use engine::rfft::f32::bench_hooks as __internal_bench;
