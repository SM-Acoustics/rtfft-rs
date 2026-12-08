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
mod bfp_core;
#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp_plan;
#[cfg(feature = "f32")]
mod f32_plan;
#[cfg(feature = "f64")]
mod f64_plan;
#[cfg(feature = "alloc")]
mod owned;
#[cfg(any(feature = "f32", feature = "f64"))]
mod simd_ops;

#[cfg(feature = "q15")]
pub use bfp_plan::Q15BluesteinPlan;
#[cfg(feature = "q31")]
pub use bfp_plan::Q31BluesteinPlan;
#[cfg(feature = "f32")]
pub use f32_plan::BluesteinF32Plan;
#[cfg(feature = "f64")]
pub use f64_plan::BluesteinF64Plan;
#[cfg(all(feature = "alloc", feature = "f32"))]
pub use owned::OwnedBluesteinF32;
#[cfg(all(feature = "alloc", feature = "f64"))]
pub use owned::OwnedBluesteinF64;
#[cfg(all(feature = "alloc", feature = "q15"))]
pub use owned::OwnedQ15Bluestein;
#[cfg(all(feature = "alloc", feature = "q31"))]
pub use owned::OwnedQ31Bluestein;

/// Maximum supported Bluestein FFT length (`2^19 = 524,288`, giving convolution `L <= 2^20`).
pub const MAX_BLUESTEIN_SIZE: usize = 1 << 19;

/// Returns the power-of-two circular convolution length `L >= 2 * n - 1` (`L >= 4`) for
/// `2 <= n <= MAX_BLUESTEIN_SIZE`, or `None` if unsupported.
#[must_use]
#[inline]
pub const fn bluestein_conv_len(n: usize) -> Option<usize> {
    if n < 2 || n > MAX_BLUESTEIN_SIZE {
        return None;
    }
    let min_l = 2 * n - 1;
    let l = min_l.next_power_of_two();
    if l < 4 { Some(4) } else { Some(l) }
}

/// Required `plan_buf` element count for float Bluestein plans (`2 * (N + L)` elements).
#[must_use]
#[inline]
pub const fn bluestein_float_plan_len(n: usize) -> Option<usize> {
    match bluestein_conv_len(n) {
        Some(l) => Some(2 * (n + l)),
        None => None,
    }
}

/// Required `plan_buf` `i32` count for fixed-point Bluestein plans (`2 * (N + L) + 1`, where
/// the trailing slot stores the precomputed filter spectrum block exponent `b_exp`).
#[must_use]
#[inline]
pub const fn bluestein_fixed_plan_len(n: usize) -> Option<usize> {
    match bluestein_conv_len(n) {
        Some(l) => Some(2 * (n + l) + 1),
        None => None,
    }
}

/// Exact integer quadratic phase numerator `(k * k) % (2 * n)` in `u128`, eliminating all
/// floating-point precision loss for large `k^2` before multiplying by `pi / N`.
#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn chirp_phase_num(k: usize, n: usize) -> u64 {
    let k128 = k as u128;
    let two_n = (2 * n) as u128;
    ((k128 * k128) % two_n) as u64
}
