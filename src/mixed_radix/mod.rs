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
mod f32_ct;
#[cfg(feature = "f32")]
mod f32_ct_odd;
#[cfg(feature = "f32")]
mod f32_ct_small;
#[cfg(feature = "f32")]
mod f32_kernels;
#[cfg(feature = "f32")]
mod f32_plan;
#[cfg(feature = "f32")]
mod f32_rfft;
#[cfg(feature = "f32")]
mod f32_scalar;
#[cfg(feature = "f32")]
mod f32_simd;
#[cfg(feature = "f64")]
mod f64_ct;
#[cfg(feature = "f64")]
mod f64_ct_odd;
#[cfg(feature = "f64")]
mod f64_ct_odd_stage;
#[cfg(feature = "f64")]
mod f64_ct_small;
#[cfg(feature = "f64")]
mod f64_kernels;
#[cfg(feature = "f64")]
mod f64_plan;
#[cfg(feature = "f64")]
mod f64_rfft;
#[cfg(feature = "f64")]
mod f64_scalar;
#[cfg(feature = "f64")]
mod f64_simd;
#[cfg(feature = "q15")]
mod q15_plan;
#[cfg(feature = "q31")]
mod q31_plan;
#[cfg(any(feature = "f32", feature = "f64"))]
mod simd_bands;
#[cfg(any(feature = "f32", feature = "f64"))]
mod stockham_io;
#[cfg(any(feature = "q31", feature = "q15"))]
pub(crate) mod trig_fixed;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod trig_float;

#[cfg(feature = "q15")]
pub use bfp_cfft::Q15MixedCfftPlan;
#[cfg(feature = "q31")]
pub use bfp_cfft::Q31MixedCfftPlan;
#[cfg(feature = "f32")]
pub use f32_plan::{MixedCfftF32Plan, MixedCfftF32WithTwiddles};
#[cfg(feature = "f32")]
pub use f32_rfft::MixedRfftF32Plan;
#[cfg(feature = "f64")]
pub use f64_plan::{MixedCfftF64Plan, MixedCfftF64WithTwiddles};
#[cfg(feature = "f64")]
pub use f64_rfft::MixedRfftF64Plan;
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

/// Float mixed-radix Cooley-Tukey factorization `N = odd_len * pow2_len` (`odd_len = 3^b * 5^c`,
/// `pow2_len = 2^a`), scheduling `3` then `5` stages first over contiguous `pow2_len` rows.
#[cfg(any(feature = "f32", feature = "f64"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FloatFactorPlan {
    pub(crate) len: usize,
    pub(crate) odd_len: usize,
    pub(crate) pow2_len: usize,
    pub(crate) odd_radices: [u8; MAX_STAGES],
    pub(crate) odd_stages: usize,
    pub(crate) factor_plan: FactorPlan,
}

#[cfg(any(feature = "f32", feature = "f64"))]
impl FloatFactorPlan {
    /// Builds a `FloatFactorPlan` for a 5-smooth length `n >= 2`, or returns `None`.
    #[must_use]
    pub(crate) const fn new(n: usize) -> Option<Self> {
        let Some(factor_plan) = FactorPlan::new(n) else {
            return None;
        };
        let pow2_shift = n.trailing_zeros();
        let pow2_len = 1usize << pow2_shift;
        let odd_len = n >> pow2_shift;
        let mut odd_radices = [0u8; MAX_STAGES];
        let mut odd_stages = 0usize;
        let mut rem = odd_len;
        while rem.is_multiple_of(3) {
            odd_radices[odd_stages] = 3;
            odd_stages += 1;
            rem /= 3;
        }
        while rem.is_multiple_of(5) {
            odd_radices[odd_stages] = 5;
            odd_stages += 1;
            rem /= 5;
        }
        Some(Self {
            len: n,
            odd_len,
            pow2_len,
            odd_radices,
            odd_stages,
            factor_plan,
        })
    }

    #[inline]
    pub(crate) fn odd_stages(&self) -> &[u8] {
        &self.odd_radices[..self.odd_stages]
    }

    /// Length in elements (`f32` or `f64`) required by [`MixedCfftF32Plan::with_twiddle_buf`] /
    /// [`MixedCfftF64Plan::with_twiddle_buf`].
    #[must_use]
    pub(crate) const fn twiddle_buf_len(&self) -> usize {
        if self.odd_len <= 1 {
            return 0;
        }
        let mut odd_tw = 0usize;
        let mut l = 1usize;
        let mut idx = 0usize;
        while idx < self.odd_stages {
            let r = self.odd_radices[idx] as usize;
            if l > 1 {
                odd_tw += 2 * (r - 1) * l;
            }
            l *= r;
            idx += 1;
        }
        let cross_tw = if self.pow2_len >= 2 {
            2 * (self.odd_len - 1) * self.pow2_len
        } else {
            0
        };
        odd_tw + cross_tw
    }
}
