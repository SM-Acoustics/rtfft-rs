// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Block-Floating-Point (BFP-32) packing traits and spectrum quantization helpers
//! re-exported from [`rtcore_dsp`].

use super::PAIR_LIMIT_BITS;

pub use crate::fixed_round::{round_shift_even_i32, round_shift_even_i64};
pub use rtcore_dsp::fixed::bfp::{
    bit_reverse, bitlen32 as bitlen, entry_shift_safe, headroom_shift, headroom_shift_safe,
    q31_spectrum_to_i32, q31_spectrum_to_q15, rne31, scale_rne_sat, scale_to_fit, shr_rne,
};
pub use rtcore_dsp::fixed::words::{
    Words32, Words64, load_i32_from_i16, load_i64_from_i16, store_i32_to_i16, store_i64_to_i16,
};

/// `num / den` for a power-of-two `den`, lowered as a shift.
///
/// Every span a validated Q31 plan feeds the stage kernels (`m`, `2 * m`, `4 * q`) is a power of
/// two, so the shift is exact; it also keeps those kernels free of the division-by-zero panic
/// edge that a runtime `/` would carry. A non-power-of-two `den` is a caller bug, caught in debug
/// builds.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) const fn div_pow2(num: usize, den: usize) -> usize {
    debug_assert!(den.is_power_of_two());
    num >> den.trailing_zeros()
}

/// Packs `2 * bins` `i64` accumulators in-place into Q1.31 BFP spectrum words bounded by
/// `PAIR_LIMIT_BITS`, delegating to [`rtcore_dsp::fixed::bfp::acc_i64_to_bfp_spectrum_in_place`].
#[inline]
pub fn acc_i64_to_q31_spectrum_in_place<B: Words64 + ?Sized>(
    ws: &mut B,
    bins: usize,
    acc_exp: i32,
) -> Option<i32> {
    rtcore_dsp::fixed::bfp::acc_i64_to_bfp_spectrum_in_place(ws, bins, acc_exp, PAIR_LIMIT_BITS)
}
