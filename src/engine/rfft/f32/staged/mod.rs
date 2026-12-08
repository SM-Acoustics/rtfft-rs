// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Time-distributed zero-extra-RAM DIT in-place real FFT engine (`rfft_forward_step` /
//! `rfft_inverse_step`).

mod bitrev;
mod scalar;
mod simd;

use crate::engine::rfft::f32::staged::bitrev::{
    pack_time_bitrev, unpack_time_scalar, unpack_time_simd,
};
use crate::engine::rfft::f32::staged::scalar::{
    c2r_preprocess_in_place_bitrev_scalar, r2c_untangle_in_place_scalar, radix4_stage01_scalar,
    stage_scalar,
};
use crate::engine::rfft::f32::staged::simd::{
    c2r_preprocess_in_place_bitrev_simd, r2c_untangle_in_place_simd, radix4_stage01_simd,
    stage_half4_simd, stage_half8_simd, stage_native_simd,
};
use fearless_simd::{Level, Simd, dispatch};
use fearless_simd_macros::simd;

#[simd]
fn cfft_stage_simd_impl<S: Simd>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
    half: usize,
    inverse: bool,
) {
    match half {
        4 => stage_half4_simd(simd, re, im, m, inverse),
        8 => stage_half8_simd(simd, re, im, m, inverse),
        _ => stage_native_simd(simd, re, im, m, half, inverse),
    }
}

#[simd]
fn staged_fwd_step0_simd<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    pack_time_bitrev(time_in, &mut spec_re[..m], &mut spec_im[..m], m);
    radix4_stage01_simd(simd, &mut spec_re[..m], &mut spec_im[..m], m, false);
}

#[simd]
fn staged_fwd_untangle_simd<S: Simd>(simd: S, spec_re: &mut [f32], spec_im: &mut [f32], m: usize) {
    r2c_untangle_in_place_simd(simd, spec_re, spec_im, m);
}

#[simd]
fn staged_inv_step0_simd<S: Simd>(simd: S, spec_re: &mut [f32], spec_im: &mut [f32], m: usize) {
    c2r_preprocess_in_place_bitrev_simd(simd, spec_re, spec_im, m);
    radix4_stage01_simd(simd, &mut spec_re[..m], &mut spec_im[..m], m, true);
}

#[simd]
fn staged_inv_unpack_simd<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    unpack_time_simd(simd, spec_re, spec_im, time_out, m);
}

/// Executes one time-distributed forward staged step in-place in `(spec_re, spec_im)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn staged_fwd_step(
    level: Level,
    is_scalar: bool,
    step: usize,
    total_steps: usize,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    if step == 0 {
        if is_scalar {
            pack_time_bitrev(time_in, &mut spec_re[..m], &mut spec_im[..m], m);
            radix4_stage01_scalar(&mut spec_re[..m], &mut spec_im[..m], m, false);
        } else {
            dispatch!(
                level,
                simd => staged_fwd_step0_simd(simd, time_in, spec_re, spec_im, m)
            );
        }
    } else if step + 1 == total_steps {
        if is_scalar {
            r2c_untangle_in_place_scalar(spec_re, spec_im, m);
        } else {
            dispatch!(
                level,
                simd => staged_fwd_untangle_simd(simd, spec_re, spec_im, m)
            );
        }
    } else {
        let half = 2usize << step;
        if is_scalar {
            stage_scalar(&mut spec_re[..m], &mut spec_im[..m], m, half, false);
        } else {
            dispatch!(
                level,
                simd => cfft_stage_simd_impl(
                    simd,
                    &mut spec_re[..m],
                    &mut spec_im[..m],
                    m,
                    half,
                    false
                )
            );
        }
    }
}

/// Executes one time-distributed inverse staged step in-place in `(spec_re, spec_im)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn staged_inv_step(
    level: Level,
    is_scalar: bool,
    step: usize,
    total_steps: usize,
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    time_out: &mut [f32],
    m: usize,
) {
    if step == 0 {
        if is_scalar {
            c2r_preprocess_in_place_bitrev_scalar(spec_re, spec_im, m);
            radix4_stage01_scalar(&mut spec_re[..m], &mut spec_im[..m], m, true);
        } else {
            dispatch!(
                level,
                simd => staged_inv_step0_simd(simd, spec_re, spec_im, m)
            );
        }
    } else if step + 1 == total_steps {
        if is_scalar {
            unpack_time_scalar(spec_re, spec_im, time_out, m);
        } else {
            dispatch!(
                level,
                simd => staged_inv_unpack_simd(simd, spec_re, spec_im, time_out, m)
            );
        }
    } else {
        let half = 2usize << step;
        if is_scalar {
            stage_scalar(&mut spec_re[..m], &mut spec_im[..m], m, half, true);
        } else {
            dispatch!(
                level,
                simd => cfft_stage_simd_impl(
                    simd,
                    &mut spec_re[..m],
                    &mut spec_im[..m],
                    m,
                    half,
                    true
                )
            );
        }
    }
}
