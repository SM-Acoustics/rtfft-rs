// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtfft`: allocation-free, `#![no_std]`, `#![forbid(unsafe_code)]` real SIMD FFT
//! (`N = 64 ..= 16384`) built on [`fearless_simd`].
//!
//! Extracted from [`rtconv-simd`](https://github.com/SM-Acoustics/rtconv-simd) so real-time
//! audio, embedded DSP, and spectral applications can use `SimdFft` directly without pulling in
//! the full convolution engines.
//!
//! ## Core Guarantees
//! - `#![no_std]` and `#![forbid(unsafe_code)]`; `alloc` is never used (the `std` feature only
//!   enables runtime CPU detection via `fearless_simd::Level::new()`).
//! - Split-complex (`SoA`) spectra of length `N / 2 + 1` with `spec_im[0] == 0.0` and
//!   `spec_im[N / 2] == 0.0`.
//! - Caller-supplied scratch of `N` floats (zero heap allocation, zero large stack frames).
//! - Both monolithic (`rfft_forward` / `rfft_inverse`) and zero-extra-RAM time-distributed staged
//!   execution (`rfft_forward_step` / `rfft_inverse_step`).
//! - Optional `microfft-fallback` feature enables `MicroFft` as an opt-in scalar backend.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// README code blocks compiled and run as doctests so documentation cannot drift.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

mod arch_policy;
pub mod backend;
pub mod error;
pub mod fft;
#[cfg(feature = "microfft-fallback")]
pub mod microfft_backend;
pub mod simd_fft;
mod simd_fft_aosoa;
mod simd_fft_stockham;
mod tables;

pub use backend::SimdBackend;
pub use error::FftError;
pub use fearless_simd::Level;
pub use fft::{FftBackend, FftSize};
#[cfg(feature = "microfft-fallback")]
pub use microfft_backend::MicroFft;
pub use simd_fft::SimdFft;
