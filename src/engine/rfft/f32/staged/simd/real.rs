// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD in-place R2C untangling and bit-reversed C2R preprocessing for staged execution.

use super::super::bitrev::bitrev_in_place;
use crate::dsp::tables::{load_w1_f32x4, twiddle_w1_scalar};
use crate::engine::rfft::f32::reverse_f32x4;
use fearless_simd::{Simd, f32x4, prelude::*};

/// Vectorized in-place R2C untangling for staged forward transforms.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn r2c_untangle_in_place_simd<S: Simd>(
    simd: S,
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    let z0_re = spec_re[0];
    let z0_im = spec_im[0];
    spec_re[0] = z0_re + z0_im;
    spec_im[0] = 0.0;
    spec_re[m] = z0_re - z0_im;
    spec_im[m] = 0.0;

    let half_m = m / 2;
    spec_im[half_m] = -spec_im[half_m];

    let mut k = 1usize;
    let half_v4 = f32x4::splat(simd, 0.5);
    while k + 4 <= half_m {
        let mk_lo = m - k - 3;
        let a = f32x4::from_slice(simd, &spec_re[k..k + 4]);
        let b = f32x4::from_slice(simd, &spec_im[k..k + 4]);
        let c = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_re[mk_lo..mk_lo + 4]));
        let d = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_im[mk_lo..mk_lo + 4]));

        let a_re = half_v4 * (a + c);
        let a_im = half_v4 * (b - d);
        let b_re = half_v4 * (b + d);
        let b_im = half_v4 * (c - a);

        let (wc, ws) = load_w1_f32x4(simd, half_m, k);
        let wb_re = wc.mul_add(b_re, ws * b_im);
        let wb_im = (-ws).mul_add(b_re, wc * b_im);

        (a_re + wb_re).store_slice(&mut spec_re[k..k + 4]);
        (a_im + wb_im).store_slice(&mut spec_im[k..k + 4]);
        reverse_f32x4(simd, a_re - wb_re).store_slice(&mut spec_re[mk_lo..mk_lo + 4]);
        reverse_f32x4(simd, wb_im - a_im).store_slice(&mut spec_im[mk_lo..mk_lo + 4]);
        k += 4;
    }

    while k < half_m {
        let mk = m - k;
        let (a, b, c, d) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;
        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = wb_im - a_im;
        k += 1;
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn c2r_preprocess_in_place_bitrev_simd<S: Simd>(
    simd: S,
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);

    let x0 = spec_re[0];
    let xm = spec_re[m];
    spec_re[0] = inv_n * (x0 + xm);
    spec_im[0] = inv_n * (x0 - xm);

    let half_m = m / 2;
    spec_re[half_m] *= inv_m;
    spec_im[half_m] *= -inv_m;

    let mut k = 1usize;
    let inv_n_v4 = f32x4::splat(simd, inv_n);
    while k + 4 <= half_m {
        let mk_lo = m - k - 3;
        let xr1 = f32x4::from_slice(simd, &spec_re[k..k + 4]);
        let xi1 = f32x4::from_slice(simd, &spec_im[k..k + 4]);
        let xr2 = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_re[mk_lo..mk_lo + 4]));
        let xi2 = reverse_f32x4(simd, f32x4::from_slice(simd, &spec_im[mk_lo..mk_lo + 4]));

        let e_re = inv_n_v4 * (xr1 + xr2);
        let e_im = inv_n_v4 * (xi1 - xi2);
        let d_re = inv_n_v4 * (xr1 - xr2);
        let d_im = inv_n_v4 * (xi1 + xi2);

        let (wc, ws) = load_w1_f32x4(simd, half_m, k);
        let o_re = (-ws).mul_add(d_im, wc * d_re);
        let o_im = wc.mul_add(d_im, ws * d_re);

        (e_re - o_im).store_slice(&mut spec_re[k..k + 4]);
        (e_im + o_re).store_slice(&mut spec_im[k..k + 4]);
        reverse_f32x4(simd, e_re + o_im).store_slice(&mut spec_re[mk_lo..mk_lo + 4]);
        reverse_f32x4(simd, o_re - e_im).store_slice(&mut spec_im[mk_lo..mk_lo + 4]);
        k += 4;
    }

    while k < half_m {
        let mk = m - k;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;
        spec_re[k] = e_re - o_im;
        spec_im[k] = e_im + o_re;
        spec_re[mk] = e_re + o_im;
        spec_im[mk] = o_re - e_im;
        k += 1;
    }

    bitrev_in_place(&mut spec_re[..m], &mut spec_im[..m], m);
}
