// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar R2C untangling and natural-order C2R preprocessing.

use crate::tables::twiddle_w1_scalar;

#[inline(always)]
pub(super) fn r2c_untangle_scalar(
    z_re: &[f32],
    z_im: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    spec_re[0] = z_re[0] + z_im[0];
    spec_im[0] = 0.0;
    spec_re[m] = z_re[0] - z_im[0];
    spec_im[m] = 0.0;

    let half_m = m / 2;
    spec_re[half_m] = z_re[half_m];
    spec_im[half_m] = -z_im[half_m];

    let mut k = 1;
    while k < half_m {
        let mk = m - k;
        let a = z_re[k];
        let b = z_im[k];
        let c = z_re[mk];
        let d = z_im[mk];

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
        spec_im[mk] = -a_im + wb_im;
        k += 1;
    }
}

/// Natural-order scalar C2R preprocess (no bit-reversal; feeds Stockham inverse FFT).
#[inline(always)]
pub(super) fn c2r_preprocess_natural_scalar(
    spec_re: &[f32],
    spec_im: &[f32],
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);

    re[0] = inv_n * (spec_re[0] + spec_re[m]);
    im[0] = inv_n * (spec_re[0] - spec_re[m]);

    let half_m = m / 2;
    re[half_m] = inv_m * spec_re[half_m];
    im[half_m] = -inv_m * spec_im[half_m];

    let mut k = 1;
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

        re[k] = e_re - o_im;
        im[k] = e_im + o_re;
        re[mk] = e_re + o_im;
        im[mk] = o_re - e_im;
        k += 1;
    }
}
