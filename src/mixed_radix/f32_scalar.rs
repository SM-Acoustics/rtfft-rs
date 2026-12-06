// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar Stockham DIT mixed-radix (`2, 3, 4, 5`) stages in `f32` (`feature = "f32"`).

use crate::mixed_radix::FactorPlan;
use crate::mixed_radix::trig_float::{K51_F32, S3_F32, S51_F32, S52_F32, twiddle_f32_rational};

#[inline(always)]
fn cmul_f32(xr: f32, xi: f32, wr: f32, wi: f32) -> (f32, f32) {
    (xr * wr - xi * wi, xr * wi + xi * wr)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_r2_scalar_f32(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    p_start: usize,
    inv: bool,
) {
    let den = (2 * l) as u64;
    let sign = if inv { -1.0f32 } else { 1.0f32 };
    for p in p_start..l {
        let (wr, wi_raw) = twiddle_f32_rational(p as u64, den);
        let wi = wi_raw * sign;
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = (m + j) * l + p;
            let (x0r, x0i) = (src_re[i0], src_im[i0]);
            let (t1r, t1i) = if p == 0 {
                (src_re[i1], src_im[i1])
            } else {
                cmul_f32(src_re[i1], src_im[i1], wr, wi)
            };
            let o0 = j * (2 * l) + p;
            dst_re[o0] = x0r + t1r;
            dst_im[o0] = x0i + t1i;
            dst_re[o0 + l] = x0r - t1r;
            dst_im[o0 + l] = x0i - t1i;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_r3_scalar_f32(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    p_start: usize,
    inv: bool,
) {
    let den = (3 * l) as u64;
    let sign = if inv { -1.0f32 } else { 1.0f32 };
    let s3 = S3_F32 * sign;
    for p in p_start..l {
        let (w1r, w1i_raw) = twiddle_f32_rational(p as u64, den);
        let (w2r, w2i_raw) = twiddle_f32_rational((2 * p) as u64, den);
        let (w1i, w2i) = (w1i_raw * sign, w2i_raw * sign);
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = (m + j) * l + p;
            let i2 = (2 * m + j) * l + p;
            let (x0r, x0i) = (src_re[i0], src_im[i0]);
            let (x1r, x1i, x2r, x2i) = if p == 0 {
                (src_re[i1], src_im[i1], src_re[i2], src_im[i2])
            } else {
                let (a, b) = cmul_f32(src_re[i1], src_im[i1], w1r, w1i);
                let (c, d) = cmul_f32(src_re[i2], src_im[i2], w2r, w2i);
                (a, b, c, d)
            };
            let t1r = x1r + x2r;
            let t1i = x1i + x2i;
            let m1r = x0r - 0.5 * t1r;
            let m1i = x0i - 0.5 * t1i;
            let m2r = s3 * (x1r - x2r);
            let m2i = s3 * (x1i - x2i);
            let o0 = j * (3 * l) + p;
            dst_re[o0] = x0r + t1r;
            dst_im[o0] = x0i + t1i;
            dst_re[o0 + l] = m1r + m2i;
            dst_im[o0 + l] = m1i - m2r;
            dst_re[o0 + 2 * l] = m1r - m2i;
            dst_im[o0 + 2 * l] = m1i + m2r;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_r4_scalar_f32(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    p_start: usize,
    inv: bool,
) {
    let den = (4 * l) as u64;
    let sign = if inv { -1.0f32 } else { 1.0f32 };
    for p in p_start..l {
        let (w1r, w1i_raw) = twiddle_f32_rational(p as u64, den);
        let (w2r, w2i_raw) = twiddle_f32_rational((2 * p) as u64, den);
        let (w3r, w3i_raw) = twiddle_f32_rational((3 * p) as u64, den);
        let (w1i, w2i, w3i) = (w1i_raw * sign, w2i_raw * sign, w3i_raw * sign);
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = (m + j) * l + p;
            let i2 = (2 * m + j) * l + p;
            let i3 = (3 * m + j) * l + p;
            let (x0r, x0i) = (src_re[i0], src_im[i0]);
            let (x1r, x1i, x2r, x2i, x3r, x3i) = if p == 0 {
                (
                    src_re[i1], src_im[i1], src_re[i2], src_im[i2], src_re[i3], src_im[i3],
                )
            } else {
                let (a, b) = cmul_f32(src_re[i1], src_im[i1], w1r, w1i);
                let (c, d) = cmul_f32(src_re[i2], src_im[i2], w2r, w2i);
                let (e, f) = cmul_f32(src_re[i3], src_im[i3], w3r, w3i);
                (a, b, c, d, e, f)
            };
            let (a0r, a0i) = (x0r + x2r, x0i + x2i);
            let (a1r, a1i) = (x0r - x2r, x0i - x2i);
            let (b0r, b0i) = (x1r + x3r, x1i + x3i);
            let (b1r, b1i) = (x1r - x3r, x1i - x3i);
            let o0 = j * (4 * l) + p;
            dst_re[o0] = a0r + b0r;
            dst_im[o0] = a0i + b0i;
            dst_re[o0 + 2 * l] = a0r - b0r;
            dst_im[o0 + 2 * l] = a0i - b0i;
            if inv {
                dst_re[o0 + l] = a1r - b1i;
                dst_im[o0 + l] = a1i + b1r;
                dst_re[o0 + 3 * l] = a1r + b1i;
                dst_im[o0 + 3 * l] = a1i - b1r;
            } else {
                dst_re[o0 + l] = a1r + b1i;
                dst_im[o0 + l] = a1i - b1r;
                dst_re[o0 + 3 * l] = a1r - b1i;
                dst_im[o0 + 3 * l] = a1i + b1r;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_r5_scalar_f32(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    p_start: usize,
    inv: bool,
) {
    let den = (5 * l) as u64;
    let sign = if inv { -1.0f32 } else { 1.0f32 };
    let s51 = S51_F32 * sign;
    let s52 = S52_F32 * sign;
    for p in p_start..l {
        let (w1r, w1i_raw) = twiddle_f32_rational(p as u64, den);
        let (w2r, w2i_raw) = twiddle_f32_rational((2 * p) as u64, den);
        let (w3r, w3i_raw) = twiddle_f32_rational((3 * p) as u64, den);
        let (w4r, w4i_raw) = twiddle_f32_rational((4 * p) as u64, den);
        let (w1i, w2i, w3i, w4i) = (
            w1i_raw * sign,
            w2i_raw * sign,
            w3i_raw * sign,
            w4i_raw * sign,
        );
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = (m + j) * l + p;
            let i2 = (2 * m + j) * l + p;
            let i3 = (3 * m + j) * l + p;
            let i4 = (4 * m + j) * l + p;
            let (x0r, x0i) = (src_re[i0], src_im[i0]);
            let (x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i) = if p == 0 {
                (
                    src_re[i1], src_im[i1], src_re[i2], src_im[i2], src_re[i3], src_im[i3],
                    src_re[i4], src_im[i4],
                )
            } else {
                let (a, b) = cmul_f32(src_re[i1], src_im[i1], w1r, w1i);
                let (c, d) = cmul_f32(src_re[i2], src_im[i2], w2r, w2i);
                let (e, f) = cmul_f32(src_re[i3], src_im[i3], w3r, w3i);
                let (g, h) = cmul_f32(src_re[i4], src_im[i4], w4r, w4i);
                (a, b, c, d, e, f, g, h)
            };
            let (t1r, t1i) = (x1r + x4r, x1i + x4i);
            let (t2r, t2i) = (x2r + x3r, x2i + x3i);
            let (t3r, t3i) = (x1r - x4r, x1i - x4i);
            let (t4r, t4i) = (x2r - x3r, x2i - x3i);
            let (t5r, t5i) = (t1r + t2r, t1i + t2i);
            let m0r = x0r - 0.25 * t5r;
            let m0i = x0i - 0.25 * t5i;
            let m1r = K51_F32 * (t1r - t2r);
            let m1i = K51_F32 * (t1i - t2i);
            let (r1r, r1i) = (m0r + m1r, m0i + m1i);
            let (r2r, r2i) = (m0r - m1r, m0i - m1i);
            let q1r = s51 * t3r + s52 * t4r;
            let q1i = s51 * t3i + s52 * t4i;
            let q2r = s52 * t3r - s51 * t4r;
            let q2i = s52 * t3i - s51 * t4i;
            let o0 = j * (5 * l) + p;
            dst_re[o0] = x0r + t5r;
            dst_im[o0] = x0i + t5i;
            dst_re[o0 + l] = r1r + q1i;
            dst_im[o0 + l] = r1i - q1r;
            dst_re[o0 + 4 * l] = r1r - q1i;
            dst_im[o0 + 4 * l] = r1i + q1r;
            dst_re[o0 + 2 * l] = r2r + q2i;
            dst_im[o0 + 2 * l] = r2i - q2r;
            dst_re[o0 + 3 * l] = r2r - q2i;
            dst_im[o0 + 3 * l] = r2i + q2r;
        }
    }
}

/// Scalar mixed-radix Stockham DIT in-place (`f32`).
pub(crate) fn mixed_cfft_f32_scalar_in_place(
    plan: &FactorPlan,
    re: &mut [f32],
    im: &mut [f32],
    scr_re: &mut [f32],
    scr_im: &mut [f32],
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
        let (sr, si, dr, di): (&[f32], &[f32], &mut [f32], &mut [f32]) = if primary {
            (re, im, scr_re, scr_im)
        } else {
            (scr_re, scr_im, re, im)
        };
        match radix {
            2 => stage_r2_scalar_f32(sr, si, dr, di, l, m, 0, inv),
            3 => stage_r3_scalar_f32(sr, si, dr, di, l, m, 0, inv),
            4 => stage_r4_scalar_f32(sr, si, dr, di, l, m, 0, inv),
            _ => stage_r5_scalar_f32(sr, si, dr, di, l, m, 0, inv),
        }
        primary = !primary;
        l *= r;
    }
    if !primary {
        re.copy_from_slice(scr_re);
        im.copy_from_slice(scr_im);
    }
    if inv {
        let scale = 1.0f32 / (n as f32);
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= scale;
            *i *= scale;
        }
    }
}
