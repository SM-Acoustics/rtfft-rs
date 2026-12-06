// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtfft`: allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` single real FFT engine crate
//! covering `f32` SIMD Stockham (`N = 64 ..= 16384`, feature `f32`, enabled by default) and
//! FPU-free fixed-point block-floating-point Q1.31 (`q31`) / Q1.15 (`q15`, `N = 64 ..= 2048`).
//!
//! Extracted from [`rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) so real-time
//! audio, embedded DSP, FPU-less microcontrollers, and spectral applications share one verified
//! FFT foundation without pulling in full convolution engines.
//!
//! ## Core Guarantees
//! - `#![no_std]` and `#![forbid(unsafe_code)]`; `alloc` is never used (`std` only enables
//!   runtime CPU feature detection inside `Backend::auto`).
//! - Split-complex (`SoA`) spectra of length `N / 2 + 1` ([`FftSize::bins`]) with zero DC and
//!   Nyquist imaginary parts.
//! - Caller-supplied scratch buffers (zero heap allocation, zero large stack frames).
//! - Monolithic (`forward` / `inverse`) and progressive staged execution (`forward_step` /
//!   `inverse_step`).
//! - Strict FPU isolation: `--no-default-features --features q31` (or `q15`) compiles zero
//!   `fearless_simd`, `libm`, or `f32` symbols.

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
#[cfg(any(feature = "f32", feature = "f64"))]
pub use fearless_simd::Level;
#[cfg(feature = "f32")]
pub use fft::FftEngine;
pub use fft::FftSize;
pub use mixed_radix::{MAX_MIXED_RADIX_SIZE, is_smooth_235};
#[cfg(feature = "f32")]
pub use mixed_radix::{MixedCfftF32Plan, MixedRfftF32Plan};
#[cfg(feature = "f64")]
pub use mixed_radix::{MixedCfftF64Plan, MixedRfftF64Plan};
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

/// Hidden benchmark hooks for `crates/rtfft-bench` (`AoSoA-8` vs `AoSoA-4` A/B only).
#[doc(hidden)]
#[cfg(all(feature = "__internal_bench", feature = "f32"))]
pub mod __internal_bench {
    use crate::engines::aosoa::{
        rfft_forward_aosoa4, rfft_forward_aosoa8, rfft_inverse_aosoa4, rfft_inverse_aosoa8,
    };
    use fearless_simd::Simd;

    /// Benchmarks internal AoSoA-4 forward kernel directly under an active SIMD context.
    #[inline(always)]
    pub fn aosoa4_forward<S: Simd>(
        simd: S,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_forward_aosoa4(simd, time_in, spec_re, spec_im, scratch, m);
    }

    /// Benchmarks internal AoSoA-4 inverse kernel directly under an active SIMD context.
    #[inline(always)]
    pub fn aosoa4_inverse<S: Simd>(
        simd: S,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_inverse_aosoa4(simd, spec_re, spec_im, time_out, scratch, m);
    }

    /// Benchmarks internal AoSoA-8 forward kernel directly under an active SIMD context.
    #[inline(always)]
    pub fn aosoa8_forward<S: Simd>(
        simd: S,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_forward_aosoa8(simd, time_in, spec_re, spec_im, scratch, m);
    }

    /// Benchmarks internal AoSoA-8 inverse kernel directly under an active SIMD context.
    #[inline(always)]
    pub fn aosoa8_inverse<S: Simd>(
        simd: S,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
        m: usize,
    ) {
        rfft_inverse_aosoa8(simd, spec_re, spec_im, time_out, scratch, m);
    }
}
