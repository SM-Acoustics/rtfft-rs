// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Bluestein's chirp-Z arbitrary-length FFT (`N >= 2`, including primes) over power-of-two
//! convolution (`L = next_power_of_two(2 * N - 1)`).
//!
//! Grounded in:
//! - Bluestein (1970, *IEEE Trans. Audio Electroacoustics* 18(4):451–455): quadratic chirp
//!   decomposition with exact integer phase-index reduction `(n * n) % (2 * N)` in `u128`.
//! - Zlateski et al. (2018, arXiv:1809.07851): Gauss 3-mul complex spectral product in `q31`/`q15`
//!   (`25%` fewer 64-bit multiplies, bit-identical to 4-mul under 1-bit BFP headroom), while
//!   preserving 4-mul FMA in `f32`/`f64` SIMD.
//!
//! Core plans are 100% `#![no_std]` and allocation-free (caller-supplied `plan_buf` and `scratch`).
//! Optional heap-owning ergonomic wrappers are enabled behind `feature = "alloc"`.

#[cfg(any(feature = "q31", feature = "q15"))]
pub(crate) mod bfp;
#[cfg(feature = "f32")]
mod f32;
#[cfg(feature = "f64")]
mod f64;
#[cfg(feature = "alloc")]
mod owned;
#[cfg(feature = "q15")]
mod q15;
#[cfg(feature = "q31")]
mod q31;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod simd_ops;

#[cfg(feature = "f32")]
pub use crate::engine::bluestein::f32::BluesteinF32Plan;
#[cfg(feature = "f64")]
pub use crate::engine::bluestein::f64::BluesteinF64Plan;
#[cfg(all(feature = "alloc", feature = "f32"))]
pub use crate::engine::bluestein::owned::OwnedBluesteinF32;
#[cfg(all(feature = "alloc", feature = "f64"))]
pub use crate::engine::bluestein::owned::OwnedBluesteinF64;
#[cfg(all(feature = "alloc", feature = "q15"))]
pub use crate::engine::bluestein::owned::OwnedQ15Bluestein;
#[cfg(all(feature = "alloc", feature = "q31"))]
pub use crate::engine::bluestein::owned::OwnedQ31Bluestein;
#[cfg(feature = "q15")]
pub use crate::engine::bluestein::q15::Q15BluesteinPlan;
#[cfg(feature = "q31")]
pub use crate::engine::bluestein::q31::Q31BluesteinPlan;

/// Exact integer quadratic phase numerator `(k * k) % (2 * n)` in `u128`, eliminating all
/// floating-point precision loss for large `k^2` before multiplying by `pi / N`.
#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn chirp_phase_num(k: usize, n: usize) -> u64 {
    let k128 = k as u128;
    let two_n = (2 * n) as u128;
    ((k128 * k128) % two_n) as u64
}
