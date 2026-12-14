// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Fused Step C+D (`odd_len` FFTs of size `pow2_len in {2, 4, 8}` + transpose `odd_len x pow2_len
//! -> pow2_len x odd_len`) in `f64` using `2`-row `f64x2` micro-transposes and vertical R2/R4/R8.

use crate::simd::prelude::*;
use crate::transpose::transpose_2x2_f64;
use core::f64::consts::FRAC_1_SQRT_2;

#[cfg_attr(not(debug_assertions), inline(always))]
fn scale_f64x2<I: Isa, const INV: bool>(v: I::F64x2, sv: I::F64x2) -> I::F64x2 {
    if INV { v * sv } else { v }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn r4_cols<I: Isa, const INV: bool>(
    x: [I::F64x2; 4],
    y: [I::F64x2; 4],
) -> ([I::F64x2; 4], [I::F64x2; 4]) {
    let (a0r, a0i) = (x[0] + x[2], y[0] + y[2]);
    let (a1r, a1i) = (x[0] - x[2], y[0] - y[2]);
    let (a2r, a2i) = (x[1] + x[3], y[1] + y[3]);
    let (a3r, a3i) = (x[1] - x[3], y[1] - y[3]);
    if !INV {
        (
            [a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i],
            [a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r],
        )
    } else {
        (
            [a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i],
            [a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r],
        )
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn small_r2_fuse<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    odd_len: usize,
    scale: f64,
) {
    let r2 = odd_len & !1;
    let sv = I::F64x2::splat(isa, scale);
    let mut r = 0usize;
    while r < r2 {
        let base = r * 2;
        let a0r = scale_f64x2::<I, INV>(I::F64x2::from_slice(isa, &src_re[base..base + 2]), sv);
        let a1r = scale_f64x2::<I, INV>(I::F64x2::from_slice(isa, &src_re[base + 2..base + 4]), sv);
        let a0i = scale_f64x2::<I, INV>(I::F64x2::from_slice(isa, &src_im[base..base + 2]), sv);
        let a1i = scale_f64x2::<I, INV>(I::F64x2::from_slice(isa, &src_im[base + 2..base + 4]), sv);
        let [x0r, x1r] = transpose_2x2_f64::<I>([a0r, a1r]);
        let [x0i, x1i] = transpose_2x2_f64::<I>([a0i, a1i]);
        (x0r + x1r).store_slice(&mut dst_re[r..r + 2]);
        (x0r - x1r).store_slice(&mut dst_re[odd_len + r..odd_len + r + 2]);
        (x0i + x1i).store_slice(&mut dst_im[r..r + 2]);
        (x0i - x1i).store_slice(&mut dst_im[odd_len + r..odd_len + r + 2]);
        r += 2;
    }
    if r2 < odd_len {
        let sc = if INV { scale } else { 1.0 };
        let (a0r, a1r) = (src_re[r2 * 2] * sc, src_re[r2 * 2 + 1] * sc);
        let (a0i, a1i) = (src_im[r2 * 2] * sc, src_im[r2 * 2 + 1] * sc);
        dst_re[r2] = a0r + a1r;
        dst_im[r2] = a0i + a1i;
        dst_re[odd_len + r2] = a0r - a1r;
        dst_im[odd_len + r2] = a0i - a1i;
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn small_r4_fuse<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    odd_len: usize,
    scale: f64,
) {
    let r2 = odd_len & !1;
    let sv = I::F64x2::splat(isa, scale);
    let mut r = 0usize;
    while r < r2 {
        let b = r * 4;
        let ld = |s: &[f64], o: usize| {
            scale_f64x2::<I, INV>(I::F64x2::from_slice(isa, &s[b + o..b + o + 2]), sv)
        };
        let [x0r, x1r] = transpose_2x2_f64::<I>([ld(src_re, 0), ld(src_re, 4)]);
        let [x2r, x3r] = transpose_2x2_f64::<I>([ld(src_re, 2), ld(src_re, 6)]);
        let [x0i, x1i] = transpose_2x2_f64::<I>([ld(src_im, 0), ld(src_im, 4)]);
        let [x2i, x3i] = transpose_2x2_f64::<I>([ld(src_im, 2), ld(src_im, 6)]);
        let ([y0r, y1r, y2r, y3r], [y0i, y1i, y2i, y3i]) =
            r4_cols::<I, INV>([x0r, x1r, x2r, x3r], [x0i, x1i, x2i, x3i]);
        for (j, (yr, yi)) in [y0r, y1r, y2r, y3r]
            .into_iter()
            .zip([y0i, y1i, y2i, y3i])
            .enumerate()
        {
            let off = j * odd_len + r;
            yr.store_slice(&mut dst_re[off..off + 2]);
            yi.store_slice(&mut dst_im[off..off + 2]);
        }
        r += 2;
    }
    if r2 < odd_len {
        let sc = if INV { scale } else { 1.0 };
        let b = r2 * 4;
        let (x0r, x1r, x2r, x3r) = (
            src_re[b] * sc,
            src_re[b + 1] * sc,
            src_re[b + 2] * sc,
            src_re[b + 3] * sc,
        );
        let (x0i, x1i, x2i, x3i) = (
            src_im[b] * sc,
            src_im[b + 1] * sc,
            src_im[b + 2] * sc,
            src_im[b + 3] * sc,
        );
        let (a0r, a0i, a1r, a1i) = (x0r + x2r, x0i + x2i, x0r - x2r, x0i - x2i);
        let (a2r, a2i, a3r, a3i) = (x1r + x3r, x1i + x3i, x1r - x3r, x1i - x3i);
        dst_re[r2] = a0r + a2r;
        dst_im[r2] = a0i + a2i;
        dst_re[2 * odd_len + r2] = a0r - a2r;
        dst_im[2 * odd_len + r2] = a0i - a2i;
        if !INV {
            dst_re[odd_len + r2] = a1r + a3i;
            dst_im[odd_len + r2] = a1i - a3r;
            dst_re[3 * odd_len + r2] = a1r - a3i;
            dst_im[3 * odd_len + r2] = a1i + a3r;
        } else {
            dst_re[odd_len + r2] = a1r - a3i;
            dst_im[odd_len + r2] = a1i + a3r;
            dst_re[3 * odd_len + r2] = a1r + a3i;
            dst_im[3 * odd_len + r2] = a1i - a3r;
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn small_r8_fuse<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    odd_len: usize,
    scale: f64,
) {
    let r2 = odd_len & !1;
    let sv = I::F64x2::splat(isa, scale);
    let c = I::F64x2::splat(isa, FRAC_1_SQRT_2);
    let mut r = 0usize;
    while r < r2 {
        let b = r * 8;
        let ld = |s: &[f64], o: usize| {
            scale_f64x2::<I, INV>(I::F64x2::from_slice(isa, &s[b + o..b + o + 2]), sv)
        };
        let [x0r, x1r] = transpose_2x2_f64::<I>([ld(src_re, 0), ld(src_re, 8)]);
        let [x2r, x3r] = transpose_2x2_f64::<I>([ld(src_re, 2), ld(src_re, 10)]);
        let [x4r, x5r] = transpose_2x2_f64::<I>([ld(src_re, 4), ld(src_re, 12)]);
        let [x6r, x7r] = transpose_2x2_f64::<I>([ld(src_re, 6), ld(src_re, 14)]);
        let [x0i, x1i] = transpose_2x2_f64::<I>([ld(src_im, 0), ld(src_im, 8)]);
        let [x2i, x3i] = transpose_2x2_f64::<I>([ld(src_im, 2), ld(src_im, 10)]);
        let [x4i, x5i] = transpose_2x2_f64::<I>([ld(src_im, 4), ld(src_im, 12)]);
        let [x6i, x7i] = transpose_2x2_f64::<I>([ld(src_im, 6), ld(src_im, 14)]);

        let ([e0r, e1r, e2r, e3r], [e0i, e1i, e2i, e3i]) =
            r4_cols::<I, INV>([x0r, x2r, x4r, x6r], [x0i, x2i, x4i, x6i]);
        let ([o0r, o1r, o2r, o3r], [o0i, o1i, o2i, o3i]) =
            r4_cols::<I, INV>([x1r, x3r, x5r, x7r], [x1i, x3i, x5i, x7i]);

        let (yr, yi) = if !INV {
            let (t1r, t1i) = ((o1r + o1i) * c, (o1i - o1r) * c);
            let (t3r, t3i) = ((o3i - o3r) * c, (o3r + o3i) * c);
            (
                [
                    e0r + o0r,
                    e1r + t1r,
                    e2r + o2i,
                    e3r + t3r,
                    e0r - o0r,
                    e1r - t1r,
                    e2r - o2i,
                    e3r - t3r,
                ],
                [
                    e0i + o0i,
                    e1i + t1i,
                    e2i - o2r,
                    e3i - t3i,
                    e0i - o0i,
                    e1i - t1i,
                    e2i + o2r,
                    e3i + t3i,
                ],
            )
        } else {
            let (t1r, t1i) = ((o1r - o1i) * c, (o1r + o1i) * c);
            let (t3r, t3i) = ((o3r + o3i) * c, (o3r - o3i) * c);
            (
                [
                    e0r + o0r,
                    e1r + t1r,
                    e2r - o2i,
                    e3r - t3r,
                    e0r - o0r,
                    e1r - t1r,
                    e2r + o2i,
                    e3r + t3r,
                ],
                [
                    e0i + o0i,
                    e1i + t1i,
                    e2i + o2r,
                    e3i + t3i,
                    e0i - o0i,
                    e1i - t1i,
                    e2i - o2r,
                    e3i - t3i,
                ],
            )
        };
        for (j, (vr, vi)) in yr.into_iter().zip(yi).enumerate() {
            let off = j * odd_len + r;
            vr.store_slice(&mut dst_re[off..off + 2]);
            vi.store_slice(&mut dst_im[off..off + 2]);
        }
        r += 2;
    }
    if r2 < odd_len {
        let sc = if INV { scale } else { 1.0 };
        let b = r2 * 8;
        let ld = |s: &[f64], k: usize| s[b + k] * sc;
        let [x0r, x1r, x2r, x3r, x4r, x5r, x6r, x7r] = [
            ld(src_re, 0),
            ld(src_re, 1),
            ld(src_re, 2),
            ld(src_re, 3),
            ld(src_re, 4),
            ld(src_re, 5),
            ld(src_re, 6),
            ld(src_re, 7),
        ];
        let [x0i, x1i, x2i, x3i, x4i, x5i, x6i, x7i] = [
            ld(src_im, 0),
            ld(src_im, 1),
            ld(src_im, 2),
            ld(src_im, 3),
            ld(src_im, 4),
            ld(src_im, 5),
            ld(src_im, 6),
            ld(src_im, 7),
        ];
        let (a0r, a0i, a1r, a1i) = (x0r + x4r, x0i + x4i, x0r - x4r, x0i - x4i);
        let (a2r, a2i, a3r, a3i) = (x2r + x6r, x2i + x6i, x2r - x6r, x2i - x6i);
        let (e0r, e0i, e2r, e2i) = (a0r + a2r, a0i + a2i, a0r - a2r, a0i - a2i);
        let (e1r, e1i, e3r, e3i) = if !INV {
            (a1r + a3i, a1i - a3r, a1r - a3i, a1i + a3r)
        } else {
            (a1r - a3i, a1i + a3r, a1r + a3i, a1i - a3r)
        };
        let (b0r, b0i, b1r, b1i) = (x1r + x5r, x1i + x5i, x1r - x5r, x1i - x5i);
        let (b2r, b2i, b3r, b3i) = (x3r + x7r, x3i + x7i, x3r - x7r, x3i - x7i);
        let (o0r, o0i, o2r, o2i) = (b0r + b2r, b0i + b2i, b0r - b2r, b0i - b2i);
        let (o1r, o1i, o3r, o3i) = if !INV {
            (b1r + b3i, b1i - b3r, b1r - b3i, b1i + b3r)
        } else {
            (b1r - b3i, b1i + b3r, b1r + b3i, b1i - b3r)
        };
        let cf = FRAC_1_SQRT_2;
        let (t1r, t1i, t3r, t3i, y2r, y2i, y6r, y6i) = if !INV {
            (
                (o1r + o1i) * cf,
                (o1i - o1r) * cf,
                (o3i - o3r) * cf,
                -(o3r + o3i) * cf,
                e2r + o2i,
                e2i - o2r,
                e2r - o2i,
                e2i + o2r,
            )
        } else {
            (
                (o1r - o1i) * cf,
                (o1r + o1i) * cf,
                -(o3r + o3i) * cf,
                (o3r - o3i) * cf,
                e2r - o2i,
                e2i + o2r,
                e2r + o2i,
                e2i - o2r,
            )
        };
        let out_r = [
            e0r + o0r,
            e1r + t1r,
            y2r,
            e3r + t3r,
            e0r - o0r,
            e1r - t1r,
            y6r,
            e3r - t3r,
        ];
        let out_i = [
            e0i + o0i,
            e1i + t1i,
            y2i,
            e3i + t3i,
            e0i - o0i,
            e1i - t1i,
            y6i,
            e3i - t3i,
        ];
        for j in 0..8 {
            dst_re[j * odd_len + r2] = out_r[j];
            dst_im[j * odd_len + r2] = out_i[j];
        }
    }
}

/// Fuses Step C (`odd_len` FFTs of size `pow2_len in {2, 4, 8}`) and Step D transpose into one pass.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn small_pow2_fuse_f64<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    odd_len: usize,
    pow2_len: usize,
    scale: f64,
) {
    match pow2_len {
        2 => small_r2_fuse::<I, INV>(isa, src_re, src_im, dst_re, dst_im, odd_len, scale),
        4 => small_r4_fuse::<I, INV>(isa, src_re, src_im, dst_re, dst_im, odd_len, scale),
        _ => small_r8_fuse::<I, INV>(isa, src_re, src_im, dst_re, dst_im, odd_len, scale),
    }
}
