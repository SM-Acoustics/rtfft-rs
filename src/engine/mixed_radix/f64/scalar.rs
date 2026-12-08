// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar Stockham DIT mixed-radix (`2, 3, 4, 5`) stages in `f64` (`feature = "f64"`).

use crate::dsp::two_table::{TWO_TABLE_MAX_N, twiddle_pow2_f64};
use crate::engine::mixed_radix::stockham_io::stockham_column;
use crate::engine::mixed_radix::trig::float::{
    K51_F64, S3_F64, S51_F64, S52_F64, twiddle_f64_rational,
};
use crate::plan::factor::FactorPlan;

#[cfg_attr(not(debug_assertions), inline(always))]
fn tw_f64(num: u64, den: u64, inv: bool) -> (f64, f64) {
    if den.is_power_of_two() && (den as usize) <= TWO_TABLE_MAX_N {
        let (c, s) = twiddle_pow2_f64(den as usize, num as usize);
        (c, if inv { s } else { -s })
    } else {
        let (c, s) = twiddle_f64_rational(num, den);
        (c, if inv { -s } else { s })
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn cmul_f64(xr: f64, xi: f64, wr: f64, wi: f64) -> (f64, f64) {
    (xr * wr - xi * wi, xr * wi + xi * wr)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::engine::mixed_radix) fn stage_r2_scalar_f64(
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    l: usize,
    m: usize,
    p_start: usize,
    inv: bool,
) {
    let den = (2 * l) as u64;
    for p in p_start..l {
        let (wr, wi) = tw_f64(p as u64, den, inv);
        let dst = (&mut *dst_re, &mut *dst_im);
        stockham_column::<f64, 2>((src_re, src_im), dst, l, m, p, |[x0, x1]| {
            let t1 = if p == 0 {
                x1
            } else {
                cmul_f64(x1.0, x1.1, wr, wi)
            };
            [(x0.0 + t1.0, x0.1 + t1.1), (x0.0 - t1.0, x0.1 - t1.1)]
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::engine::mixed_radix) fn stage_r3_scalar_f64(
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    l: usize,
    m: usize,
    p_start: usize,
    inv: bool,
) {
    let den = (3 * l) as u64;
    let s3 = if inv { -S3_F64 } else { S3_F64 };
    for p in p_start..l {
        let (w1r, w1i) = tw_f64(p as u64, den, inv);
        let (w2r, w2i) = tw_f64((2 * p) as u64, den, inv);
        let dst = (&mut *dst_re, &mut *dst_im);
        stockham_column::<f64, 3>((src_re, src_im), dst, l, m, p, |[x0, x1, x2]| {
            let (x1, x2) = if p == 0 {
                (x1, x2)
            } else {
                (
                    cmul_f64(x1.0, x1.1, w1r, w1i),
                    cmul_f64(x2.0, x2.1, w2r, w2i),
                )
            };
            let t1r = x1.0 + x2.0;
            let t1i = x1.1 + x2.1;
            let m1r = x0.0 - 0.5 * t1r;
            let m1i = x0.1 - 0.5 * t1i;
            let m2r = s3 * (x1.0 - x2.0);
            let m2i = s3 * (x1.1 - x2.1);
            [
                (x0.0 + t1r, x0.1 + t1i),
                (m1r + m2i, m1i - m2r),
                (m1r - m2i, m1i + m2r),
            ]
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::engine::mixed_radix) fn stage_r4_scalar_f64(
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    l: usize,
    m: usize,
    p_start: usize,
    inv: bool,
) {
    let den = (4 * l) as u64;
    for p in p_start..l {
        let (w1r, w1i) = tw_f64(p as u64, den, inv);
        let (w2r, w2i) = tw_f64((2 * p) as u64, den, inv);
        let (w3r, w3i) = tw_f64((3 * p) as u64, den, inv);
        let dst = (&mut *dst_re, &mut *dst_im);
        stockham_column::<f64, 4>((src_re, src_im), dst, l, m, p, |[x0, x1, x2, x3]| {
            let (x1, x2, x3) = if p == 0 {
                (x1, x2, x3)
            } else {
                (
                    cmul_f64(x1.0, x1.1, w1r, w1i),
                    cmul_f64(x2.0, x2.1, w2r, w2i),
                    cmul_f64(x3.0, x3.1, w3r, w3i),
                )
            };
            let (a0r, a0i) = (x0.0 + x2.0, x0.1 + x2.1);
            let (a1r, a1i) = (x0.0 - x2.0, x0.1 - x2.1);
            let (b0r, b0i) = (x1.0 + x3.0, x1.1 + x3.1);
            let (b1r, b1i) = (x1.0 - x3.0, x1.1 - x3.1);
            let (y1, y3) = if inv {
                ((a1r - b1i, a1i + b1r), (a1r + b1i, a1i - b1r))
            } else {
                ((a1r + b1i, a1i - b1r), (a1r - b1i, a1i + b1r))
            };
            [(a0r + b0r, a0i + b0i), y1, (a0r - b0r, a0i - b0i), y3]
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::engine::mixed_radix) fn stage_r5_scalar_f64(
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    l: usize,
    m: usize,
    p_start: usize,
    inv: bool,
) {
    let den = (5 * l) as u64;
    let s51 = if inv { -S51_F64 } else { S51_F64 };
    let s52 = if inv { -S52_F64 } else { S52_F64 };
    for p in p_start..l {
        let (w1r, w1i) = tw_f64(p as u64, den, inv);
        let (w2r, w2i) = tw_f64((2 * p) as u64, den, inv);
        let (w3r, w3i) = tw_f64((3 * p) as u64, den, inv);
        let (w4r, w4i) = tw_f64((4 * p) as u64, den, inv);
        let dst = (&mut *dst_re, &mut *dst_im);
        stockham_column::<f64, 5>((src_re, src_im), dst, l, m, p, |[x0, x1, x2, x3, x4]| {
            let (x1, x2, x3, x4) = if p == 0 {
                (x1, x2, x3, x4)
            } else {
                (
                    cmul_f64(x1.0, x1.1, w1r, w1i),
                    cmul_f64(x2.0, x2.1, w2r, w2i),
                    cmul_f64(x3.0, x3.1, w3r, w3i),
                    cmul_f64(x4.0, x4.1, w4r, w4i),
                )
            };
            let (t1r, t1i) = (x1.0 + x4.0, x1.1 + x4.1);
            let (t2r, t2i) = (x2.0 + x3.0, x2.1 + x3.1);
            let (t3r, t3i) = (x1.0 - x4.0, x1.1 - x4.1);
            let (t4r, t4i) = (x2.0 - x3.0, x2.1 - x3.1);
            let (t5r, t5i) = (t1r + t2r, t1i + t2i);
            let m0r = x0.0 - 0.25 * t5r;
            let m0i = x0.1 - 0.25 * t5i;
            let m1r = K51_F64 * (t1r - t2r);
            let m1i = K51_F64 * (t1i - t2i);
            let (r1r, r1i) = (m0r + m1r, m0i + m1i);
            let (r2r, r2i) = (m0r - m1r, m0i - m1i);
            let q1r = s51 * t3r + s52 * t4r;
            let q1i = s51 * t3i + s52 * t4i;
            let q2r = s52 * t3r - s51 * t4r;
            let q2i = s52 * t3i - s51 * t4i;
            [
                (x0.0 + t5r, x0.1 + t5i),
                (r1r + q1i, r1i - q1r),
                (r2r + q2i, r2i - q2r),
                (r2r - q2i, r2i + q2r),
                (r1r - q1i, r1i + q1r),
            ]
        });
    }
}

/// Scalar mixed-radix Stockham DIT in-place (`f64`).
pub(crate) fn mixed_cfft_f64_scalar_in_place(
    plan: &FactorPlan,
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    inv: bool,
) {
    let n = plan.len;
    let re = &mut re[..n];
    let im = &mut im[..n];
    let scr_re = &mut scr_re[..n];
    let scr_im = &mut scr_im[..n];
    let mut l = 1usize;
    let mut primary = true;
    for &radix in plan.stages() {
        let r = radix as usize;
        let m = n / (r * l);
        let (sr, si, dr, di): (&[f64], &[f64], &mut [f64], &mut [f64]) = if primary {
            (re, im, scr_re, scr_im)
        } else {
            (scr_re, scr_im, re, im)
        };
        match radix {
            2 => stage_r2_scalar_f64(sr, si, dr, di, l, m, 0, inv),
            3 => stage_r3_scalar_f64(sr, si, dr, di, l, m, 0, inv),
            4 => stage_r4_scalar_f64(sr, si, dr, di, l, m, 0, inv),
            _ => stage_r5_scalar_f64(sr, si, dr, di, l, m, 0, inv),
        }
        primary = !primary;
        l *= r;
    }
    if !primary {
        re.copy_from_slice(scr_re);
        im.copy_from_slice(scr_im);
    }
    if inv {
        let scale = 1.0f64 / (n as f64);
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= scale;
            *i *= scale;
        }
    }
}
