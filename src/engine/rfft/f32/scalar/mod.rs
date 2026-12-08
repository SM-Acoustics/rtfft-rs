// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Pure scalar cache-blocked DIT Radix-4 / Radix-8 real FFT engine
//! (`Backend::scalar()`, `Level::Fallback`, and FPU microcontrollers).

mod butterflies;
mod inplace;
mod real;
pub(crate) mod stage;

use crate::engine::rfft::f32::scalar::inplace::{
    rfft_forward_inplace_scalar, rfft_inverse_inplace_scalar,
};
pub(crate) use crate::engine::rfft::f32::scalar::stage::{
    stockham_r4_final_inv_interleave_scalar, stockham_r4_stage_scalar,
};
use crate::plan::fft::FftSize;

/// Complete scalar forward real FFT (`time_in[..N]` -> split-complex `spec_re`, `spec_im`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_forward_scalar(
    size: FftSize,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
) {
    rfft_forward_inplace_scalar(size, time_in, spec_re, spec_im, scratch);
}

/// Complete scalar normalized inverse real FFT (split-complex `spec_re`, `spec_im` ->
/// `time_out[..N]`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_inverse_scalar(
    size: FftSize,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    _scratch: &mut [f32],
) {
    rfft_inverse_inplace_scalar(size, spec_re, spec_im, time_out);
}
