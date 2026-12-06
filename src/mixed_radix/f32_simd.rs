// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Vertical SIMD (`I_W ⊗ DFT_r`, Franchetti & Püschel ICASSP 2007) Stockham DIT mixed-radix
//! (`2, 3, 4, 5`) stages in `f32` (`feature = "f32"`).

use super::f32_scalar::{
    stage_r2_scalar_f32, stage_r3_scalar_f32, stage_r4_scalar_f32, stage_r5_scalar_f32,
};
use crate::mixed_radix::FactorPlan;
use crate::mixed_radix::trig_float::{K51_F32, S3_F32, S51_F32, S52_F32, twiddle_f64_rational};
use fearless_simd::{Simd, prelude::*};

#[inline(always)]
fn cmul_vec_f32<S: Simd>(xr: S::f32s, xi: S::f32s, wr: S::f32s, wi: S::f32s) -> (S::f32s, S::f32s) {
    (xr.mul_sub(wr, xi * wi), xr.mul_add(wi, xi * wr))
}

#[inline(always)]
fn load_tw_vec_f32<S: Simd>(
    simd: S,
    p: usize,
    u: usize,
    den: u64,
    inv: bool,
) -> (S::f32s, S::f32s) {
    let w = S::f32s::LEN;
    let mut br = [0.0f32; 16];
    let mut bi = [0.0f32; 16];
    let sign = if inv { -1.0f32 } else { 1.0f32 };
    for lane in 0..w {
        let (tr, ti) = twiddle_f64_rational(((p + lane) * u) as u64, den);
        br[lane] = tr as f32;
        bi[lane] = (ti as f32) * sign;
    }
    (
        S::f32s::from_slice(simd, &br[..w]),
        S::f32s::from_slice(simd, &bi[..w]),
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r2_simd_f32<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    inv: bool,
) {
    let w = S::f32s::LEN;
    let l_vec = l - (l % w);
    let den = (2 * l) as u64;
    for p in (0..l_vec).step_by(w) {
        let (wr, wi) = load_tw_vec_f32(simd, p, 1, den, inv);
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = (m + j) * l + p;
            let x0r = S::f32s::from_slice(simd, &src_re[i0..i0 + w]);
            let x0i = S::f32s::from_slice(simd, &src_im[i0..i0 + w]);
            let (t1r, t1i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i1..i1 + w]),
                S::f32s::from_slice(simd, &src_im[i1..i1 + w]),
                wr,
                wi,
            );
            let o0 = j * (2 * l) + p;
            let o1 = o0 + l;
            (x0r + t1r).store_slice(&mut dst_re[o0..o0 + w]);
            (x0i + t1i).store_slice(&mut dst_im[o0..o0 + w]);
            (x0r - t1r).store_slice(&mut dst_re[o1..o1 + w]);
            (x0i - t1i).store_slice(&mut dst_im[o1..o1 + w]);
        }
    }
    if l_vec < l {
        stage_r2_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, l_vec, inv);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r3_simd_f32<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    inv: bool,
) {
    let w = S::f32s::LEN;
    let l_vec = l - (l % w);
    let den = (3 * l) as u64;
    let half = S::f32s::splat(simd, 0.5f32);
    let s3 = S::f32s::splat(simd, if inv { -S3_F32 } else { S3_F32 });
    for p in (0..l_vec).step_by(w) {
        let (w1r, w1i) = load_tw_vec_f32(simd, p, 1, den, inv);
        let (w2r, w2i) = load_tw_vec_f32(simd, p, 2, den, inv);
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = (m + j) * l + p;
            let i2 = (2 * m + j) * l + p;
            let x0r = S::f32s::from_slice(simd, &src_re[i0..i0 + w]);
            let x0i = S::f32s::from_slice(simd, &src_im[i0..i0 + w]);
            let (x1r, x1i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i1..i1 + w]),
                S::f32s::from_slice(simd, &src_im[i1..i1 + w]),
                w1r,
                w1i,
            );
            let (x2r, x2i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i2..i2 + w]),
                S::f32s::from_slice(simd, &src_im[i2..i2 + w]),
                w2r,
                w2i,
            );
            let t1r = x1r + x2r;
            let t1i = x1i + x2i;
            let m1r = x0r - half * t1r;
            let m1i = x0i - half * t1i;
            let m2r = s3 * (x1r - x2r);
            let m2i = s3 * (x1i - x2i);
            let o0 = j * (3 * l) + p;
            let o1 = o0 + l;
            let o2 = o1 + l;
            (x0r + t1r).store_slice(&mut dst_re[o0..o0 + w]);
            (x0i + t1i).store_slice(&mut dst_im[o0..o0 + w]);
            (m1r + m2i).store_slice(&mut dst_re[o1..o1 + w]);
            (m1i - m2r).store_slice(&mut dst_im[o1..o1 + w]);
            (m1r - m2i).store_slice(&mut dst_re[o2..o2 + w]);
            (m1i + m2r).store_slice(&mut dst_im[o2..o2 + w]);
        }
    }
    if l_vec < l {
        stage_r3_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, l_vec, inv);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r4_simd_f32<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    inv: bool,
) {
    let w = S::f32s::LEN;
    let l_vec = l - (l % w);
    let den = (4 * l) as u64;
    for p in (0..l_vec).step_by(w) {
        let (w1r, w1i) = load_tw_vec_f32(simd, p, 1, den, inv);
        let (w2r, w2i) = load_tw_vec_f32(simd, p, 2, den, inv);
        let (w3r, w3i) = load_tw_vec_f32(simd, p, 3, den, inv);
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = (m + j) * l + p;
            let i2 = (2 * m + j) * l + p;
            let i3 = (3 * m + j) * l + p;
            let x0r = S::f32s::from_slice(simd, &src_re[i0..i0 + w]);
            let x0i = S::f32s::from_slice(simd, &src_im[i0..i0 + w]);
            let (x1r, x1i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i1..i1 + w]),
                S::f32s::from_slice(simd, &src_im[i1..i1 + w]),
                w1r,
                w1i,
            );
            let (x2r, x2i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i2..i2 + w]),
                S::f32s::from_slice(simd, &src_im[i2..i2 + w]),
                w2r,
                w2i,
            );
            let (x3r, x3i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i3..i3 + w]),
                S::f32s::from_slice(simd, &src_im[i3..i3 + w]),
                w3r,
                w3i,
            );
            let (a0r, a0i) = (x0r + x2r, x0i + x2i);
            let (a1r, a1i) = (x0r - x2r, x0i - x2i);
            let (b0r, b0i) = (x1r + x3r, x1i + x3i);
            let (b1r, b1i) = (x1r - x3r, x1i - x3i);
            let o0 = j * (4 * l) + p;
            let o1 = o0 + l;
            let o2 = o1 + l;
            let o3 = o2 + l;
            (a0r + b0r).store_slice(&mut dst_re[o0..o0 + w]);
            (a0i + b0i).store_slice(&mut dst_im[o0..o0 + w]);
            (a0r - b0r).store_slice(&mut dst_re[o2..o2 + w]);
            (a0i - b0i).store_slice(&mut dst_im[o2..o2 + w]);
            if inv {
                (a1r - b1i).store_slice(&mut dst_re[o1..o1 + w]);
                (a1i + b1r).store_slice(&mut dst_im[o1..o1 + w]);
                (a1r + b1i).store_slice(&mut dst_re[o3..o3 + w]);
                (a1i - b1r).store_slice(&mut dst_im[o3..o3 + w]);
            } else {
                (a1r + b1i).store_slice(&mut dst_re[o1..o1 + w]);
                (a1i - b1r).store_slice(&mut dst_im[o1..o1 + w]);
                (a1r - b1i).store_slice(&mut dst_re[o3..o3 + w]);
                (a1i + b1r).store_slice(&mut dst_im[o3..o3 + w]);
            }
        }
    }
    if l_vec < l {
        stage_r4_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, l_vec, inv);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r5_simd_f32<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    inv: bool,
) {
    let w = S::f32s::LEN;
    let l_vec = l - (l % w);
    let den = (5 * l) as u64;
    let qtr = S::f32s::splat(simd, 0.25f32);
    let k51 = S::f32s::splat(simd, K51_F32);
    let s51 = S::f32s::splat(simd, if inv { -S51_F32 } else { S51_F32 });
    let s52 = S::f32s::splat(simd, if inv { -S52_F32 } else { S52_F32 });
    for p in (0..l_vec).step_by(w) {
        let (w1r, w1i) = load_tw_vec_f32(simd, p, 1, den, inv);
        let (w2r, w2i) = load_tw_vec_f32(simd, p, 2, den, inv);
        let (w3r, w3i) = load_tw_vec_f32(simd, p, 3, den, inv);
        let (w4r, w4i) = load_tw_vec_f32(simd, p, 4, den, inv);
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = (m + j) * l + p;
            let i2 = (2 * m + j) * l + p;
            let i3 = (3 * m + j) * l + p;
            let i4 = (4 * m + j) * l + p;
            let (x1r, x1i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i1..i1 + w]),
                S::f32s::from_slice(simd, &src_im[i1..i1 + w]),
                w1r,
                w1i,
            );
            let (x4r, x4i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i4..i4 + w]),
                S::f32s::from_slice(simd, &src_im[i4..i4 + w]),
                w4r,
                w4i,
            );
            let (t1r, t1i) = (x1r + x4r, x1i + x4i);
            let (t3r, t3i) = (x1r - x4r, x1i - x4i);
            let (x2r, x2i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i2..i2 + w]),
                S::f32s::from_slice(simd, &src_im[i2..i2 + w]),
                w2r,
                w2i,
            );
            let (x3r, x3i) = cmul_vec_f32::<S>(
                S::f32s::from_slice(simd, &src_re[i3..i3 + w]),
                S::f32s::from_slice(simd, &src_im[i3..i3 + w]),
                w3r,
                w3i,
            );
            let (t2r, t2i) = (x2r + x3r, x2i + x3i);
            let (t4r, t4i) = (x2r - x3r, x2i - x3i);
            let x0r = S::f32s::from_slice(simd, &src_re[i0..i0 + w]);
            let x0i = S::f32s::from_slice(simd, &src_im[i0..i0 + w]);
            let (t5r, t5i) = (t1r + t2r, t1i + t2i);
            let m0r = x0r - qtr * t5r;
            let m0i = x0i - qtr * t5i;
            let m1r = k51 * (t1r - t2r);
            let m1i = k51 * (t1i - t2i);
            let (r1r, r1i) = (m0r + m1r, m0i + m1i);
            let (r2r, r2i) = (m0r - m1r, m0i - m1i);
            let q1r = s51.mul_add(t3r, s52 * t4r);
            let q1i = s51.mul_add(t3i, s52 * t4i);
            let q2r = s52.mul_sub(t3r, s51 * t4r);
            let q2i = s52.mul_sub(t3i, s51 * t4i);
            let o0 = j * (5 * l) + p;
            (x0r + t5r).store_slice(&mut dst_re[o0..o0 + w]);
            (x0i + t5i).store_slice(&mut dst_im[o0..o0 + w]);
            (r1r + q1i).store_slice(&mut dst_re[o0 + l..o0 + l + w]);
            (r1i - q1r).store_slice(&mut dst_im[o0 + l..o0 + l + w]);
            (r2r + q2i).store_slice(&mut dst_re[o0 + 2 * l..o0 + 2 * l + w]);
            (r2i - q2r).store_slice(&mut dst_im[o0 + 2 * l..o0 + 2 * l + w]);
            (r2r - q2i).store_slice(&mut dst_re[o0 + 3 * l..o0 + 3 * l + w]);
            (r2i + q2r).store_slice(&mut dst_im[o0 + 3 * l..o0 + 3 * l + w]);
            (r1r - q1i).store_slice(&mut dst_re[o0 + 4 * l..o0 + 4 * l + w]);
            (r1i + q1r).store_slice(&mut dst_im[o0 + 4 * l..o0 + 4 * l + w]);
        }
    }
    if l_vec < l {
        stage_r5_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, l_vec, inv);
    }
}

/// SIMD-accelerated mixed-radix Stockham DIT in-place (`f32`).
#[fearless_simd_macros::simd]
pub(crate) fn mixed_cfft_f32_simd_in_place<S: Simd>(
    simd: S,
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
    let w = S::f32s::LEN;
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
        if l >= w {
            match radix {
                2 => stage_r2_simd_f32(simd, sr, si, dr, di, l, m, inv),
                3 => stage_r3_simd_f32(simd, sr, si, dr, di, l, m, inv),
                4 => stage_r4_simd_f32(simd, sr, si, dr, di, l, m, inv),
                _ => stage_r5_simd_f32(simd, sr, si, dr, di, l, m, inv),
            }
        } else {
            match radix {
                2 => stage_r2_scalar_f32(sr, si, dr, di, l, m, 0, inv),
                3 => stage_r3_scalar_f32(sr, si, dr, di, l, m, 0, inv),
                4 => stage_r4_scalar_f32(sr, si, dr, di, l, m, 0, inv),
                _ => stage_r5_scalar_f32(sr, si, dr, di, l, m, 0, inv),
            }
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
