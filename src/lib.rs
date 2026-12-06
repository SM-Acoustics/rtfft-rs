// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtfft`: allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` real SIMD FFT
//! (`N = 64 ..= 16384`) built on [`fearless_simd`].
//!
//! Extracted from [`rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) so real-time
//! audio, embedded DSP, and spectral applications can use [`RtFftPlan`] and [`RtFft`] directly
//! without pulling in full convolution engines.
//!
//! ## Core Guarantees
//! - `#![no_std]` and `#![forbid(unsafe_code)]`; `alloc` is never used (`std` only enables
//!   runtime CPU feature detection inside [`Backend::auto`]).
//! - Split-complex (`SoA`) spectra of length `N / 2 + 1` ([`FftSize::bins`]) with
//!   `spec_im[0] == 0.0` and `spec_im[N / 2] == 0.0`.
//! - Caller-supplied scratch of `N` floats (zero heap allocation, zero large stack frames).
//! - Both monolithic (`forward` / `inverse`) and zero-extra-RAM time-distributed progressive
//!   execution (`forward_step` / `inverse_step`).
//! - Optional `microfft-fallback` feature enables `MicroFft` as an opt-in scalar engine.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// README code blocks compiled and run as doctests so documentation cannot drift.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

mod arch_policy;
pub mod backend;
mod engines;
pub mod error;
pub mod fft;
#[cfg(feature = "microfft-fallback")]
pub mod microfft_backend;
pub mod rt_fft;
mod tables;

pub use backend::Backend;
pub use error::FftError;
pub use fearless_simd::Level;
pub use fft::{FftEngine, FftSize};
#[cfg(feature = "microfft-fallback")]
pub use microfft_backend::MicroFft;
pub use rt_fft::{RtFft, RtFftPlan};

/// Hidden benchmark hooks for `crates/rtfft-bench` (`AoSoA-8` vs `AoSoA-4` A/B only).
#[doc(hidden)]
#[cfg(feature = "__internal_bench")]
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
