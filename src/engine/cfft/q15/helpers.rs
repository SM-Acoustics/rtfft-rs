// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Q1.15 fixed-point scaling, saturation, and BFP-16 stage helpers re-exported from [`rtcore_dsp`].

pub use ::rtcore_dsp::fixed::round::{round_shift_even_i32, round_shift_even_i64};
pub use rtcore_dsp::fixed::bfp::{bfp_downscale_i32_stage, excess_shift_i32};
pub use rtcore_dsp::fixed::q15::{
    Q15_HALF, Q15_SCALE_F32, Q15_SCALE_F64, Q15_SHIFT, f32_to_q15, f64_to_q15, mul_q15, q15_to_f32,
    q15_to_f64, round_even_sat_q15_from_i64, round_sat_q15_from_i64, sat_i16_from_i32,
};
