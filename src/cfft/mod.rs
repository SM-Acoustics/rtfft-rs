// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Split-complex (SoA) power-of-two Complex FFT (`CFFT`) engines and Bailey Four-Step driver.

#[cfg(feature = "f32")]
pub(crate) mod f32_core;
#[cfg(feature = "f32")]
mod f32_plan;
#[cfg(feature = "f32")]
mod f32_simd;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod four_step;
#[cfg(any(feature = "f32", feature = "f64"))]
mod four_step_col;
#[cfg(any(feature = "f32", feature = "f64"))]
mod four_step_scalar;

#[cfg(feature = "f32")]
pub use f32_plan::CfftF32Plan;
#[cfg(feature = "f32")]
pub(crate) use f32_plan::{cfft_f32_ip_scalar, cfft_f32_ip_simd_body};

/// Direct Stockham threshold (`N <= 16384`); larger power-of-two lengths use Bailey Four-Step.
pub(crate) const DIRECT_POW2_MAX: usize = 16_384;

/// Maximum power-of-two CFFT length supported by `CfftF32Plan` and `CfftF64Plan` (`2^20`).
pub const MAX_POW2_CFFT_LEN: usize = crate::two_table::TWO_TABLE_MAX_N;

/// Computes the Bailey Four-Step factorization `(n1, n2)` (`n1 * n2 == n`, `n1 <= n2`) for `n > DIRECT_POW2_MAX`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn four_step_factors(n: usize) -> (usize, usize) {
    let k = n.trailing_zeros();
    let k1 = k / 2;
    let n1 = 1usize << k1;
    let n2 = n >> k1;
    (n1, n2)
}

/// Required scratch length (in scalar elements) for a power-of-two CFFT of length `n`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn pow2_cfft_scratch_len(n: usize) -> usize {
    if n <= DIRECT_POW2_MAX {
        2 * n
    } else {
        let (_n1, n2) = four_step_factors(n);
        2 * n + 2 * n2
    }
}
