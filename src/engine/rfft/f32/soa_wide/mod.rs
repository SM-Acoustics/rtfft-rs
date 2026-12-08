// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Wide SoA Stockham Radix-4 / Radix-8 SIMD real FFT engine (AVX-512 `LEN == 16` and generic
//! `Fallback` / wide SIMD paths).

mod pass0;
mod real;
mod stage;

use crate::engine::rfft::f32::soa_wide::pass0::{
    stockham_r4_pass0_split_inv_simd, stockham_r4_pass0_time_simd,
    stockham_r8_pass0_split_inv_simd, stockham_r8_pass0_time_simd,
};
use crate::engine::rfft::f32::soa_wide::real::{c2r_preprocess_natural_simd, r2c_untangle_simd};
use crate::engine::rfft::f32::soa_wide::stage::{
    stockham_r4_final_inv_interleave_simd, stockham_r4_stage_simd,
};
use fearless_simd::Simd;

/// Complete wide SoA forward real FFT (`time_in[..2*m]` -> split-complex `spec_re`, `spec_im`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_forward_soa_wide<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_re, sc_im) = scratch[..2 * m].split_at_mut(m);
    {
        let (mut cur_re, mut cur_im): (&mut [f32], &mut [f32]) = (sc_re, sc_im);
        let (mut nxt_re, mut nxt_im): (&mut [f32], &mut [f32]) =
            (&mut spec_re[..m], &mut spec_im[..m]);

        if (num_passes & 1) == 0 {
            core::mem::swap(&mut cur_re, &mut nxt_re);
            core::mem::swap(&mut cur_im, &mut nxt_im);
        }

        let mut s = if first_is_r8 {
            stockham_r8_pass0_time_simd(simd, time_in, cur_re, cur_im, m);
            8
        } else {
            stockham_r4_pass0_time_simd(simd, time_in, cur_re, cur_im, m);
            4
        };

        while s < m {
            stockham_r4_stage_simd::<S, false>(simd, cur_re, cur_im, nxt_re, nxt_im, m, s);
            core::mem::swap(&mut cur_re, &mut nxt_re);
            core::mem::swap(&mut cur_im, &mut nxt_im);
            s <<= 2;
        }
    }

    r2c_untangle_simd(simd, sc_re, sc_im, spec_re, spec_im, m);
}

/// Complete wide SoA normalized inverse real FFT (split-complex `spec_re`, `spec_im` ->
/// `time_out[..2*m]`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_inverse_soa_wide<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_re, sc_im) = scratch[..2 * m].split_at_mut(m);
    {
        let (to_re, to_im) = time_out[..2 * m].split_at_mut(m);
        let (mut cur_re, mut cur_im): (&mut [f32], &mut [f32]) = (sc_re, sc_im);
        let (mut nxt_re, mut nxt_im): (&mut [f32], &mut [f32]) = (to_re, to_im);

        if (num_passes & 1) == 0 {
            core::mem::swap(&mut cur_re, &mut nxt_re);
            core::mem::swap(&mut cur_im, &mut nxt_im);
        }

        c2r_preprocess_natural_simd(simd, spec_re, spec_im, cur_re, cur_im, m);

        let mut s = if first_is_r8 {
            stockham_r8_pass0_split_inv_simd(simd, cur_re, cur_im, nxt_re, nxt_im, m);
            8
        } else {
            stockham_r4_pass0_split_inv_simd(simd, cur_re, cur_im, nxt_re, nxt_im, m);
            4
        };
        core::mem::swap(&mut cur_re, &mut nxt_re);
        core::mem::swap(&mut cur_im, &mut nxt_im);

        while s * 4 < m {
            stockham_r4_stage_simd::<S, true>(simd, cur_re, cur_im, nxt_re, nxt_im, m, s);
            core::mem::swap(&mut cur_re, &mut nxt_re);
            core::mem::swap(&mut cur_im, &mut nxt_im);
            s <<= 2;
        }
    }

    stockham_r4_final_inv_interleave_simd(simd, sc_re, sc_im, time_out, m);
}
