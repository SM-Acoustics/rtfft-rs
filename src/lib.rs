// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtfft`: allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` FFT engine covering
//! `f32` / `f64` SIMD (the vendor-neutral `rtcore_dsp::simd` port) and FPU-free fixed-point block-floating-point `Q1.31`
//! (`q31`) / `Q1.15` (`q15`) across 1D RFFT/CFFT (power-of-two, 5-smooth mixed-radix, and
//! Bluestein arbitrary/prime lengths) plus separable 2D/3D transforms.
//!
//! Extracted from [`rtconv-isa`](https://github.com/SM-Acoustics/rtconv-isa) so real-time
//! audio, embedded DSP, FPU-less microcontrollers, scientific computing, and spectral
//! applications share one verified FFT foundation without mandatory heap allocation.
//!
//! ## Core Guarantees
//! - `#![no_std]` and `#![forbid(unsafe_code)]`; all core plans are 100% `no_alloc` with
//!   caller-supplied scratch buffers (`feature = "alloc"` is strictly opt-in and only adds
//!   ergonomic heap-owning Bluestein wrappers such as `OwnedBluestein*`).
//! - `f32` (default): `RtFft` / `RtFftPlan` real FFT (`N = 64 ..= 16384`, monolithic &
//!   time-distributed staged `forward_step` / `inverse_step`), `CfftF32Plan` (`N = 2 ..= 2^20`
//!   via Bailey Four-Step), `MixedCfftF32Plan` / `MixedRfftF32Plan`, `BluesteinF32Plan`, and
//!   2D/3D (`Fft2dF32Plan`, `Rfft2dF32Plan`, `Fft3dF32Plan`, `Rfft3dF32Plan`).
//! - `f64`: `CfftF64Plan` / `RtFftF64Plan` (`N = 2 ..= 2^20`, `16,400 B` two-table ROM plus
//!   `393,024 B` per-stage Radix-4 rows without `compact-fft-rom`, `AoSoA<W>` SIMD),
//!   `MixedCfftF64Plan` / `MixedRfftF64Plan`, `BluesteinF64Plan`, and 2D/3D.
//! - FPU-free `q31` (`2,052 B` ROM) and `q15` (`1,026 B` ROM): power-of-two RFFT/CFFT
//!   (`N = 64 ..= 2048` / `4 ..= 2048`), 5-smooth mixed-radix, Bluestein arbitrary-N, and
//!   per-pencil BFP 2D/3D transforms. With `--no-default-features --features q31` (or `q15`),
//!   zero SIMD-backend, `libm`, `f32`, `f64`, or soft-float symbols are compiled.
//! - Under `std` + `f32`: `Backend::auto()` performs runtime CPU feature detection and
//!   `Backend::auto_tuned()` runs a single cached `OnceLock` `N = 1024` micro-probe on AVX2
//!   hosts to select AoSoA-4 vs AoSoA-8 automatically.
//! - Split-complex (`SoA`) spectra of length `N / 2 + 1` ([`FftSize::bins`]) for real transforms,
//!   with zero DC and Nyquist imaginary parts.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

/// README code blocks compiled and run as doctests so documentation cannot drift.
#[cfg(all(doctest, feature = "f32", feature = "q31"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(any(feature = "f32", feature = "f64"))]
mod arch_policy;
#[cfg(all(feature = "f32", feature = "std"))]
mod autotune;
#[cfg(any(feature = "f32", feature = "f64"))]
pub mod backend;
pub mod bluestein;
#[cfg(any(feature = "f32", feature = "f64"))]
pub mod cfft;
#[cfg(feature = "f32")]
mod engines;
pub mod error;
#[cfg(feature = "f64")]
pub mod f64_fft;
pub mod fft;
#[cfg(any(feature = "q31", feature = "q15"))]
mod fixed_round;
pub mod mixed_radix;
pub mod nd;
#[cfg(feature = "q15")]
pub mod q15;
#[cfg(feature = "q31")]
pub mod q31;
#[cfg(feature = "f32")]
pub mod rt_fft;
#[cfg(any(feature = "f32", feature = "f64"))]
mod simd;
#[cfg(any(feature = "f32", feature = "f64"))]
mod split;
#[cfg(feature = "f32")]
mod tables;
#[cfg(any(feature = "f32", feature = "f64"))]
mod transpose;
#[cfg(any(feature = "f32", feature = "f64"))]
mod two_table;

#[cfg(any(feature = "f32", feature = "f64"))]
pub use backend::Backend;
#[cfg(feature = "f32")]
pub use bluestein::BluesteinF32Plan;
#[cfg(feature = "f64")]
pub use bluestein::BluesteinF64Plan;
#[cfg(all(feature = "alloc", feature = "f32"))]
pub use bluestein::OwnedBluesteinF32;
#[cfg(all(feature = "alloc", feature = "f64"))]
pub use bluestein::OwnedBluesteinF64;
#[cfg(all(feature = "alloc", feature = "q15"))]
pub use bluestein::OwnedQ15Bluestein;
#[cfg(all(feature = "alloc", feature = "q31"))]
pub use bluestein::OwnedQ31Bluestein;
#[cfg(feature = "q15")]
pub use bluestein::Q15BluesteinPlan;
#[cfg(feature = "q31")]
pub use bluestein::Q31BluesteinPlan;
pub use bluestein::{
    MAX_BLUESTEIN_SIZE, bluestein_conv_len, bluestein_fixed_plan_len, bluestein_float_plan_len,
};
#[cfg(feature = "f32")]
pub use cfft::CfftF32Plan;
pub use error::FftError;
#[cfg(feature = "f64")]
pub use f64_fft::{CfftF64Plan, RtFftF64Plan};
#[cfg(feature = "f32")]
pub use fft::FftEngine;
pub use fft::FftSize;
pub use mixed_radix::{MAX_MIXED_RADIX_SIZE, is_smooth_235};
#[cfg(feature = "f32")]
pub use mixed_radix::{MixedCfftF32Plan, MixedCfftF32WithTwiddles, MixedRfftF32Plan};
#[cfg(feature = "f64")]
pub use mixed_radix::{MixedCfftF64Plan, MixedCfftF64WithTwiddles, MixedRfftF64Plan};
#[cfg(feature = "q15")]
pub use mixed_radix::{Q15MixedCfftPlan, Q15MixedRfftPlan};
#[cfg(feature = "q31")]
pub use mixed_radix::{Q31MixedCfftPlan, Q31MixedRfftPlan};
pub use nd::OutputLayout;
#[cfg(feature = "f32")]
pub use nd::{Fft2dF32Plan, Fft3dF32Plan, Rfft2dF32Plan, Rfft3dF32Plan};
#[cfg(feature = "f64")]
pub use nd::{Fft2dF64Plan, Fft3dF64Plan, Rfft2dF64Plan, Rfft3dF64Plan};
#[cfg(feature = "q15")]
pub use nd::{Q15Fft2dPlan, Q15Fft3dPlan};
#[cfg(feature = "q31")]
pub use nd::{Q31Fft2dPlan, Q31Fft3dPlan};
#[cfg(feature = "q15")]
pub use q15::{Q15CfftPlan, Q15FftPlan, Q15StepState};
#[cfg(feature = "q31")]
pub use q31::{Q31CfftPlan, Q31FftPlan, Q31StepState};
#[cfg(feature = "f32")]
pub use rt_fft::{RtFft, RtFftPlan};

/// Hidden benchmark hooks for `crates/rtfft-bench` (AoSoA-4 / AoSoA-8 / wide SoA A/B only).
#[doc(hidden)]
#[cfg(all(feature = "__internal_bench", feature = "f32"))]
pub mod __internal_bench {
    use crate::engines::aosoa::{
        rfft_forward_aosoa4, rfft_forward_aosoa8, rfft_inverse_aosoa4, rfft_inverse_aosoa8,
    };
    use crate::engines::soa_wide::{rfft_forward_soa_wide, rfft_inverse_soa_wide};
    pub use rtcore_dsp::Backend as CoreBackend;
    pub use rtcore_dsp::simd::{Isa, Kernel};

    /// Benchmarks the wide SoA forward kernel (AVX-512 `N < 4096`) under an active SIMD context.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn soa_wide_forward<I: Isa>(
        isa: I,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_forward_soa_wide(isa, time_in, spec_re, spec_im, scratch, m);
    }

    /// Benchmarks the wide SoA inverse kernel under an active SIMD context.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn soa_wide_inverse<I: Isa>(
        isa: I,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_inverse_soa_wide(isa, spec_re, spec_im, time_out, scratch, m);
    }

    /// Benchmarks internal AoSoA-4 forward kernel directly under an active SIMD context.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn aosoa4_forward<I: Isa>(
        isa: I,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_forward_aosoa4(isa, time_in, spec_re, spec_im, scratch, m);
    }

    /// Benchmarks internal AoSoA-4 inverse kernel directly under an active SIMD context.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn aosoa4_inverse<I: Isa>(
        isa: I,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_inverse_aosoa4(isa, spec_re, spec_im, time_out, scratch, m);
    }

    /// Benchmarks internal AoSoA-8 forward kernel directly under an active SIMD context.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn aosoa8_forward<I: Isa>(
        isa: I,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_forward_aosoa8(isa, time_in, spec_re, spec_im, scratch, m);
    }

    /// Benchmarks internal AoSoA-8 inverse kernel directly under an active SIMD context.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn aosoa8_inverse<I: Isa>(
        isa: I,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_inverse_aosoa8(isa, spec_re, spec_im, time_out, scratch, m);
    }
}
