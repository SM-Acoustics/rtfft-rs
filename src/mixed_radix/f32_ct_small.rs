// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Fused Step C+D (`odd_len` FFTs of size `pow2_len in {2, 4, 8}` + transpose `odd_len x pow2_len
//! -> pow2_len x odd_len`) in `f32` using `4`-row `f32x4` micro-transposes and vertical R2/R4/R8.

use crate::simd::prelude::*;
use crate::tables::FRAC_1_SQRT_2_F32;

#[cfg_attr(not(debug_assertions), inline(always))]
fn transpose_4x4<I: Isa>(v: [I::F32x4; 4]) -> [I::F32x4; 4] {
    let a0 = v[0].zip_low(v[2]);
    let a1 = v[0].zip_high(v[2]);
    let b0 = v[1].zip_low(v[3]);
    let b1 = v[1].zip_high(v[3]);
    [
        a0.zip_low(b0),
        a0.zip_high(b0),
        a1.zip_low(b1),
        a1.zip_high(b1),
    ]
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn scale_f32x4<I: Isa, const INV: bool>(v: I::F32x4, sv: I::F32x4) -> I::F32x4 {
    if INV { v * sv } else { v }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn r4_cols<I: Isa, const INV: bool>(
    x: [I::F32x4; 4],
    y: [I::F32x4; 4],
) -> ([I::F32x4; 4], [I::F32x4; 4]) {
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
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    odd_len: usize,
    scale: f32,
) {
    let r4 = odd_len & !3;
    let sv = I::F32x4::splat(isa, scale);
    let mut r = 0usize;
    while r < r4 {
        let base = r * 2;
        let p01r = scale_f32x4::<I, INV>(I::F32x4::from_slice(isa, &src_re[base..base + 4]), sv);
        let p23r =
            scale_f32x4::<I, INV>(I::F32x4::from_slice(isa, &src_re[base + 4..base + 8]), sv);
        let p01i = scale_f32x4::<I, INV>(I::F32x4::from_slice(isa, &src_im[base..base + 4]), sv);
        let p23i =
            scale_f32x4::<I, INV>(I::F32x4::from_slice(isa, &src_im[base + 4..base + 8]), sv);
        let (x0r, x1r) = p01r.deinterleave(p23r);
        let (x0i, x1i) = p01i.deinterleave(p23i);
        (x0r + x1r).store_slice(&mut dst_re[r..r + 4]);
        (x0r - x1r).store_slice(&mut dst_re[odd_len + r..odd_len + r + 4]);
        (x0i + x1i).store_slice(&mut dst_im[r..r + 4]);
        (x0i - x1i).store_slice(&mut dst_im[odd_len + r..odd_len + r + 4]);
        r += 4;
    }
    let sc = if INV { scale } else { 1.0 };
    for rr in r4..odd_len {
        let (a0r, a1r) = (src_re[rr * 2] * sc, src_re[rr * 2 + 1] * sc);
        let (a0i, a1i) = (src_im[rr * 2] * sc, src_im[rr * 2 + 1] * sc);
        dst_re[rr] = a0r + a1r;
        dst_im[rr] = a0i + a1i;
        dst_re[odd_len + rr] = a0r - a1r;
        dst_im[odd_len + rr] = a0i - a1i;
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn small_r4_fuse<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    odd_len: usize,
    scale: f32,
) {
    let r4 = odd_len & !3;
    let sv = I::F32x4::splat(isa, scale);
    let mut r = 0usize;
    while r < r4 {
        let ld = |s: &[f32], k: usize| {
            let off = (r + k) * 4;
            scale_f32x4::<I, INV>(I::F32x4::from_slice(isa, &s[off..off + 4]), sv)
        };
        let xr = transpose_4x4::<I>([ld(src_re, 0), ld(src_re, 1), ld(src_re, 2), ld(src_re, 3)]);
        let xi = transpose_4x4::<I>([ld(src_im, 0), ld(src_im, 1), ld(src_im, 2), ld(src_im, 3)]);
        let ([y0r, y1r, y2r, y3r], [y0i, y1i, y2i, y3i]) = r4_cols::<I, INV>(xr, xi);
        for (j, (yr, yi)) in [y0r, y1r, y2r, y3r]
            .into_iter()
            .zip([y0i, y1i, y2i, y3i])
            .enumerate()
        {
            let off = j * odd_len + r;
            yr.store_slice(&mut dst_re[off..off + 4]);
            yi.store_slice(&mut dst_im[off..off + 4]);
        }
        r += 4;
    }
    let sc = if INV { scale } else { 1.0 };
    for rr in r4..odd_len {
        let b = rr * 4;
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
        dst_re[rr] = a0r + a2r;
        dst_im[rr] = a0i + a2i;
        dst_re[2 * odd_len + rr] = a0r - a2r;
        dst_im[2 * odd_len + rr] = a0i - a2i;
        if !INV {
            dst_re[odd_len + rr] = a1r + a3i;
            dst_im[odd_len + rr] = a1i - a3r;
            dst_re[3 * odd_len + rr] = a1r - a3i;
            dst_im[3 * odd_len + rr] = a1i + a3r;
        } else {
            dst_re[odd_len + rr] = a1r - a3i;
            dst_im[odd_len + rr] = a1i + a3r;
            dst_re[3 * odd_len + rr] = a1r + a3i;
            dst_im[3 * odd_len + rr] = a1i - a3r;
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn small_r8_fuse<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    odd_len: usize,
    scale: f32,
) {
    let r4 = odd_len & !3;
    let sv = I::F32x4::splat(isa, scale);
    let c = I::F32x4::splat(isa, FRAC_1_SQRT_2_F32);
    let mut r = 0usize;
    while r < r4 {
        let ld = |s: &[f32], k: usize, half: usize| {
            let off = (r + k) * 8 + half;
            scale_f32x4::<I, INV>(I::F32x4::from_slice(isa, &s[off..off + 4]), sv)
        };
        let [x0r, x1r, x2r, x3r] = transpose_4x4::<I>([
            ld(src_re, 0, 0),
            ld(src_re, 1, 0),
            ld(src_re, 2, 0),
            ld(src_re, 3, 0),
        ]);
        let [x4r, x5r, x6r, x7r] = transpose_4x4::<I>([
            ld(src_re, 0, 4),
            ld(src_re, 1, 4),
            ld(src_re, 2, 4),
            ld(src_re, 3, 4),
        ]);
        let [x0i, x1i, x2i, x3i] = transpose_4x4::<I>([
            ld(src_im, 0, 0),
            ld(src_im, 1, 0),
            ld(src_im, 2, 0),
            ld(src_im, 3, 0),
        ]);
        let [x4i, x5i, x6i, x7i] = transpose_4x4::<I>([
            ld(src_im, 0, 4),
            ld(src_im, 1, 4),
            ld(src_im, 2, 4),
            ld(src_im, 3, 4),
        ]);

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
            vr.store_slice(&mut dst_re[off..off + 4]);
            vi.store_slice(&mut dst_im[off..off + 4]);
        }
        r += 4;
    }
    let sc = if INV { scale } else { 1.0 };
    for rr in r4..odd_len {
        let b = rr * 8;
        let ld = |s: &[f32], k: usize| s[b + k] * sc;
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
        let cf = FRAC_1_SQRT_2_F32;
        let (t1r, t1i, t3r, t3i, y2r, y2i, y6r, y6i) = if !INV {
            (
                (o1r + o1i) * cf,
                (o1i - o1r) * cf,
                (o3i - o3r) * cf,
                (o3r + o3i) * cf,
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
            e3i + (if !INV { -t3i } else { t3i }),
            e0i - o0i,
            e1i - t1i,
            y6i,
            e3i - (if !INV { -t3i } else { t3i }),
        ];
        for j in 0..8 {
            dst_re[j * odd_len + rr] = out_r[j];
            dst_im[j * odd_len + rr] = out_i[j];
        }
    }
}

/// Fuses Step C (`odd_len` FFTs of size `pow2_len in {2, 4, 8}`) and Step D transpose into one pass.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn small_pow2_fuse_f32<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    odd_len: usize,
    pow2_len: usize,
    scale: f32,
) {
    match pow2_len {
        2 => small_r2_fuse::<I, INV>(isa, src_re, src_im, dst_re, dst_im, odd_len, scale),
        4 => small_r4_fuse::<I, INV>(isa, src_re, src_im, dst_re, dst_im, odd_len, scale),
        _ => small_r8_fuse::<I, INV>(isa, src_re, src_im, dst_re, dst_im, odd_len, scale),
    }
}
