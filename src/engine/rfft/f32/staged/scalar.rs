// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar DIT in-place stages and in-place R2C/C2R helpers for staged execution.

use super::bitrev::bitrev_in_place;
use crate::dsp::tables::{FRAC_1_SQRT_2_F32, twiddle_w1_scalar};

/// Fused scalar radix-4 pass covering stages `half = 1` and `half = 2` (multiplication-free).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn radix4_stage01_scalar(re: &mut [f32], im: &mut [f32], m: usize, inverse: bool) {
    if !inverse {
        for (rc, ic) in re[..m]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<4>().0.iter_mut())
        {
            let (r0, i0) = (rc[0], ic[0]);
            let (r1, i1) = (rc[1], ic[1]);
            let (r2, i2) = (rc[2], ic[2]);
            let (r3, i3) = (rc[3], ic[3]);

            let (a0r, a0i) = (r0 + r1, i0 + i1);
            let (a1r, a1i) = (r0 - r1, i0 - i1);
            let (a2r, a2i) = (r2 + r3, i2 + i3);
            let (a3r, a3i) = (r2 - r3, i2 - i3);

            // Forward W_4^1 = -j: (-j) * (a3r + j*a3i) = a3i - j*a3r
            rc[0] = a0r + a2r;
            ic[0] = a0i + a2i;
            rc[2] = a0r - a2r;
            ic[2] = a0i - a2i;
            rc[1] = a1r + a3i;
            ic[1] = a1i - a3r;
            rc[3] = a1r - a3i;
            ic[3] = a1i + a3r;
        }
    } else {
        for (rc, ic) in re[..m]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<4>().0.iter_mut())
        {
            let (r0, i0) = (rc[0], ic[0]);
            let (r1, i1) = (rc[1], ic[1]);
            let (r2, i2) = (rc[2], ic[2]);
            let (r3, i3) = (rc[3], ic[3]);

            let (a0r, a0i) = (r0 + r1, i0 + i1);
            let (a1r, a1i) = (r0 - r1, i0 - i1);
            let (a2r, a2i) = (r2 + r3, i2 + i3);
            let (a3r, a3i) = (r2 - r3, i2 - i3);

            // Inverse W_4^{-1} = +j: (+j) * (a3r + j*a3i) = -a3i + j*a3r
            rc[0] = a0r + a2r;
            ic[0] = a0i + a2i;
            rc[2] = a0r - a2r;
            ic[2] = a0i - a2i;
            rc[1] = a1r - a3i;
            ic[1] = a1i + a3r;
            rc[3] = a1r + a3i;
            ic[3] = a1i - a3r;
        }
    }
}

/// Scalar butterfly stage for any `half >= 4`, keeping `base` as the outer loop for L1d locality.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stage_scalar(re: &mut [f32], im: &mut [f32], m: usize, half: usize, inverse: bool) {
    let step = half * 2;
    let q_half = half / 2;
    if half == 4 {
        let c1 = FRAC_1_SQRT_2_F32;
        let tw_c = [1.0f32, c1, 0.0, -c1];
        let tw_s = [0.0f32, c1, 1.0, c1];
        for (br, bi) in re[..m]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<8>().0.iter_mut())
        {
            let (ur, vr) = br.split_at_mut(4);
            let (ui, vi) = bi.split_at_mut(4);
            for j in 0..4 {
                let (wr, wi) = (tw_c[j], tw_s[j]);
                let (u_r, u_i, v_r, v_i) = (ur[j], ui[j], vr[j], vi[j]);
                let (tr, ti) = if !inverse {
                    (v_r * wr + v_i * wi, v_i * wr - v_r * wi)
                } else {
                    (v_r * wr - v_i * wi, v_r * wi + v_i * wr)
                };
                ur[j] = u_r + tr;
                ui[j] = u_i + ti;
                vr[j] = u_r - tr;
                vi[j] = u_i - ti;
            }
        }
        return;
    }

    if !inverse {
        for (br, bi) in re[..m]
            .chunks_exact_mut(step)
            .zip(im[..m].chunks_exact_mut(step))
        {
            let (ur, vr) = br.split_at_mut(half);
            let (ui, vi) = bi.split_at_mut(half);
            let (ur1, ur2) = ur.split_at_mut(q_half);
            let (vr1, vr2) = vr.split_at_mut(q_half);
            let (ui1, ui2) = ui.split_at_mut(q_half);
            let (vi1, vi2) = vi.split_at_mut(q_half);
            for j in 0..q_half {
                let (wr, wi) = twiddle_w1_scalar(q_half, j);
                let (u_r, u_i, v_r, v_i) = (ur1[j], ui1[j], vr1[j], vi1[j]);
                let tr = v_r * wr + v_i * wi;
                let ti = v_i * wr - v_r * wi;
                ur1[j] = u_r + tr;
                ui1[j] = u_i + ti;
                vr1[j] = u_r - tr;
                vi1[j] = u_i - ti;

                // Quadrant 2: W_{2*half}^{j + q_half} = (-sin, cos)
                let (u_r2, u_i2, v_r2, v_i2) = (ur2[j], ui2[j], vr2[j], vi2[j]);
                let wr2 = -wi;
                let wi2 = wr;
                let tr2 = v_r2 * wr2 + v_i2 * wi2;
                let ti2 = v_i2 * wr2 - v_r2 * wi2;
                ur2[j] = u_r2 + tr2;
                ui2[j] = u_i2 + ti2;
                vr2[j] = u_r2 - tr2;
                vi2[j] = u_i2 - ti2;
            }
        }
    } else {
        for (br, bi) in re[..m]
            .chunks_exact_mut(step)
            .zip(im[..m].chunks_exact_mut(step))
        {
            let (ur, vr) = br.split_at_mut(half);
            let (ui, vi) = bi.split_at_mut(half);
            let (ur1, ur2) = ur.split_at_mut(q_half);
            let (vr1, vr2) = vr.split_at_mut(q_half);
            let (ui1, ui2) = ui.split_at_mut(q_half);
            let (vi1, vi2) = vi.split_at_mut(q_half);
            for j in 0..q_half {
                let (wr, wi) = twiddle_w1_scalar(q_half, j);
                let (u_r, u_i, v_r, v_i) = (ur1[j], ui1[j], vr1[j], vi1[j]);
                let tr = v_r * wr - v_i * wi;
                let ti = v_r * wi + v_i * wr;
                ur1[j] = u_r + tr;
                ui1[j] = u_i + ti;
                vr1[j] = u_r - tr;
                vi1[j] = u_i - ti;

                let (u_r2, u_i2, v_r2, v_i2) = (ur2[j], ui2[j], vr2[j], vi2[j]);
                let wr2 = -wi;
                let wi2 = wr;
                let tr2 = v_r2 * wr2 - v_i2 * wi2;
                let ti2 = v_r2 * wi2 + v_i2 * wr2;
                ur2[j] = u_r2 + tr2;
                ui2[j] = u_i2 + ti2;
                vr2[j] = u_r2 - tr2;
                vi2[j] = u_i2 - ti2;
            }
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r2c_untangle_in_place_scalar(spec_re: &mut [f32], spec_im: &mut [f32], m: usize) {
    let z0_re = spec_re[0];
    let z0_im = spec_im[0];
    spec_re[0] = z0_re + z0_im;
    spec_im[0] = 0.0;
    spec_re[m] = z0_re - z0_im;
    spec_im[m] = 0.0;

    let half_m = m / 2;
    spec_im[half_m] = -spec_im[half_m];

    let mut k = 1;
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
        spec_im[mk] = -a_im + wb_im;
        k += 1;
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn c2r_preprocess_in_place_bitrev_scalar(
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

        spec_re[k] = e_re - o_im;
        spec_im[k] = e_im + o_re;
        spec_re[mk] = e_re + o_im;
        spec_im[mk] = -e_im + o_re;
        k += 1;
    }

    bitrev_in_place(&mut spec_re[..m], &mut spec_im[..m], m);
}
