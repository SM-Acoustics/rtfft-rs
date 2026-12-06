// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Mixed-radix (`N = 2^a * 3^b * 5^c`) complex and real FFT/IFFT engines (`#![no_std]`,
//! `#![forbid(unsafe_code)]`, zero heap allocation).
//!
//! Implements Stockham DIT autosort with vertical SIMD vectorization (`I_W ⊗ DFT_r`,
//! Franchetti & Püschel, ICASSP 2007), Winograd Radix-3/5 codelets (Winograd, 1978),
//! exact rational-angle twiddle synthesis, and BFP-32/BFP-16 per-radix headroom scaling
//! (Kalliojärvi & Astola, IEEE Trans. SP 44(4), 1996).

#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp_cfft;
#[cfg(any(feature = "q31", feature = "q15"))]
pub(crate) mod bfp_core;
#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp_radix5;
#[cfg(feature = "f32")]
mod f32_plan;
#[cfg(feature = "f32")]
mod f32_scalar;
#[cfg(feature = "f32")]
mod f32_simd;
#[cfg(feature = "f64")]
mod f64_plan;
#[cfg(feature = "f64")]
mod f64_scalar;
#[cfg(feature = "f64")]
mod f64_simd;
#[cfg(feature = "q15")]
mod q15_plan;
#[cfg(feature = "q31")]
mod q31_plan;
#[cfg(any(feature = "q31", feature = "q15"))]
pub(crate) mod trig_fixed;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod trig_float;

#[cfg(feature = "q15")]
pub use bfp_cfft::Q15MixedCfftPlan;
#[cfg(feature = "q31")]
pub use bfp_cfft::Q31MixedCfftPlan;
#[cfg(feature = "f32")]
pub use f32_plan::{MixedCfftF32Plan, MixedRfftF32Plan};
#[cfg(feature = "f64")]
pub use f64_plan::{MixedCfftF64Plan, MixedRfftF64Plan};
#[cfg(feature = "q15")]
pub use q15_plan::Q15MixedRfftPlan;
#[cfg(feature = "q31")]
pub use q31_plan::Q31MixedRfftPlan;

/// Maximum supported mixed-radix FFT length (`2^20 = 1,048,576`).
pub const MAX_MIXED_RADIX_SIZE: usize = 1 << 20;

/// Maximum number of Stockham stages for any 5-smooth `N <= 2^20`.
#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
const MAX_STAGES: usize = 24;

/// Returns `true` if `n >= 2`, `n <= MAX_MIXED_RADIX_SIZE`, and `n = 2^a * 3^b * 5^c`.
#[must_use]
#[inline]
pub const fn is_smooth_235(n: usize) -> bool {
    if n < 2 || n > MAX_MIXED_RADIX_SIZE {
        return false;
    }
    let mut rem = n;
    while rem.is_multiple_of(2) {
        rem /= 2;
    }
    while rem.is_multiple_of(3) {
        rem /= 3;
    }
    while rem.is_multiple_of(5) {
        rem /= 5;
    }
    rem == 1
}

/// Compact, stack-allocated Stockham radix schedule for `N = 2^a * 3^b * 5^c`.
///
/// Power-of-two stages (`4`, `2`) are scheduled first so the Stockham sub-DFT length `l`
/// reaches a multiple of SIMD width `W` before entering odd-radix (`3`, `5`) stages
/// (Franchetti & Püschel, ICASSP 2007).
#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FactorPlan {
    pub(crate) len: usize,
    pub(crate) radices: [u8; MAX_STAGES],
    pub(crate) num_stages: usize,
    #[cfg(any(feature = "q31", feature = "q15"))]
    pub(crate) pow2_exp: u32,
    #[cfg(any(feature = "q31", feature = "q15"))]
    pub(crate) odd_factor: usize,
}

#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
impl FactorPlan {
    /// Builds a `FactorPlan` for a 5-smooth length `n >= 2`, or returns `None`.
    #[must_use]
    pub(crate) const fn new(n: usize) -> Option<Self> {
        if !is_smooth_235(n) {
            return None;
        }
        let mut radices = [0u8; MAX_STAGES];
        let mut count = 0usize;
        let mut rem = n;
        #[cfg(any(feature = "q31", feature = "q15"))]
        let pow2_exp = rem.trailing_zeros();

        while rem.is_multiple_of(4) {
            radices[count] = 4;
            count += 1;
            rem /= 4;
        }
        if rem.is_multiple_of(2) {
            radices[count] = 2;
            count += 1;
            rem /= 2;
        }
        #[cfg(any(feature = "q31", feature = "q15"))]
        let odd_factor = rem;
        while rem.is_multiple_of(3) {
            radices[count] = 3;
            count += 1;
            rem /= 3;
        }
        while rem.is_multiple_of(5) {
            radices[count] = 5;
            count += 1;
            rem /= 5;
        }
        Some(Self {
            len: n,
            radices,
            num_stages: count,
            #[cfg(any(feature = "q31", feature = "q15"))]
            pow2_exp,
            #[cfg(any(feature = "q31", feature = "q15"))]
            odd_factor,
        })
    }

    #[inline]
    pub(crate) fn stages(&self) -> &[u8] {
        &self.radices[..self.num_stages]
    }
}
