// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` split-complex Pass-0 Radix-4 and Radix-8 kernels (`16 <= n <= 8192`).

use super::{st_4pkts, st_8pkts};
use crate::engines::aosoa::lane4::transpose_4x4;
use crate::engines::aosoa::vec::rows_mut;
use crate::simd::prelude::*;
use crate::tables::FRAC_1_SQRT_2_F32;

#[cfg_attr(not(debug_assertions), inline(always))]
fn scale_v<I: Isa, const HAS_SCALE: bool>(v: I::F32x4, sv: I::F32x4) -> I::F32x4 {
    if HAS_SCALE { v * sv } else { v }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn ch4(x: &[f32]) -> &[[f32; 4]] {
    x.as_chunks::<4>().0
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn r4_bfly_4lane<I: Isa, const INV: bool>(
    r: [I::F32x4; 4],
    i: [I::F32x4; 4],
) -> ([I::F32x4; 4], [I::F32x4; 4]) {
    let [r0, r1, r2, r3] = r;
    let [i0, i1, i2, i3] = i;
    let (a0r, a0i) = (r0 + r2, i0 + i2);
    let (a1r, a1i) = (r0 - r2, i0 - i2);
    let (a2r, a2i) = (r1 + r3, i1 + i3);
    let (a3r, a3i) = (r1 - r3, i1 - i3);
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

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r4_split_half<I: Isa, const W: usize, const INV: bool, const HAS_SCALE: bool>(
    isa: I,
    in_re: &[f32],
    in_im: &[f32],
    q: usize,
    off: usize,
    len: usize,
    dst: &mut [f32],
    scale: f32,
) {
    let sv = I::F32x4::splat(isa, scale);
    let r_it = ch4(&in_re[off..off + len])
        .iter()
        .zip(ch4(&in_re[q + off..q + off + len]))
        .zip(
            ch4(&in_re[2 * q + off..2 * q + off + len])
                .iter()
                .zip(ch4(&in_re[3 * q + off..3 * q + off + len])),
        );
    let i_it = ch4(&in_im[off..off + len])
        .iter()
        .zip(ch4(&in_im[q + off..q + off + len]))
        .zip(
            ch4(&in_im[2 * q + off..2 * q + off + len])
                .iter()
                .zip(ch4(&in_im[3 * q + off..3 * q + off + len])),
        );

    for ((((pr0, pr1), (pr2, pr3)), ((pi0, pi1), (pi2, pi3))), out) in
        r_it.zip(i_it).zip(rows_mut::<4, 8>(dst))
    {
        let r = [
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, pr0), sv),
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, pr1), sv),
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, pr2), sv),
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, pr3), sv),
        ];
        let i = [
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, pi0), sv),
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, pi1), sv),
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, pi2), sv),
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, pi3), sv),
        ];
        let (yr, yi) = r4_bfly_4lane::<I, INV>(r, i);
        st_4pkts::<I, W>(yr, yi, out);
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_pass0_split_aosoa<
    I: Isa,
    const W: usize,
    const INV: bool,
    const HAS_SCALE: bool,
>(
    isa: I,
    in_re: &[f32],
    in_im: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    n: usize,
    scale: f32,
) {
    let q = n >> 2;
    if n == 16 {
        let sv = I::F32x4::splat(isa, scale);
        let ld = |s: &[f32], k: usize| {
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, &s[4 * k..4 * k + 4]), sv)
        };
        let (yr, yi) = r4_bfly_4lane::<I, INV>(
            [ld(in_re, 0), ld(in_re, 1), ld(in_re, 2), ld(in_re, 3)],
            [ld(in_im, 0), ld(in_im, 1), ld(in_im, 2), ld(in_im, 3)],
        );
        let [t0, t1, t2, t3] = transpose_4x4::<I>(yr);
        let [u0, u1, u2, u3] = transpose_4x4::<I>(yi);
        t0.store_slice(&mut dst_lo[0..4]);
        u0.store_slice(&mut dst_lo[4..8]);
        t1.store_slice(&mut dst_lo[8..12]);
        u1.store_slice(&mut dst_lo[12..16]);
        t2.store_slice(&mut dst_hi[0..4]);
        u2.store_slice(&mut dst_hi[4..8]);
        t3.store_slice(&mut dst_hi[8..12]);
        u3.store_slice(&mut dst_hi[12..16]);
        return;
    }

    let hq = q >> 1;
    pass0_r4_split_half::<I, W, INV, HAS_SCALE>(
        isa,
        in_re,
        in_im,
        q,
        0,
        hq,
        &mut dst_lo[..n],
        scale,
    );
    pass0_r4_split_half::<I, W, INV, HAS_SCALE>(
        isa,
        in_re,
        in_im,
        q,
        hq,
        hq,
        &mut dst_hi[..n],
        scale,
    );
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn r8_bfly_4lane<I: Isa, const INV: bool>(
    c: I::F32x4,
    r: [I::F32x4; 8],
    i: [I::F32x4; 8],
) -> ([I::F32x4; 8], [I::F32x4; 8]) {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
    let [i0, i1, i2, i3, i4, i5, i6, i7] = i;
    let ([e0r, e1r, e2r, e3r], [e0i, e1i, e2i, e3i]) =
        r4_bfly_4lane::<I, INV>([r0, r2, r4, r6], [i0, i2, i4, i6]);
    let ([o0r, o1r, o2r, o3r], [o0i, o1i, o2i, o3i]) =
        r4_bfly_4lane::<I, INV>([r1, r3, r5, r7], [i1, i3, i5, i7]);

    if !INV {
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
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn sl4(
    src: &[f32],
    q: usize,
    off: usize,
    len: usize,
    idx: usize,
) -> core::slice::Iter<'_, [f32; 4]> {
    ch4(&src[idx * q + off..idx * q + off + len]).iter()
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r8_split_half<I: Isa, const W: usize, const INV: bool, const HAS_SCALE: bool>(
    isa: I,
    in_re: &[f32],
    in_im: &[f32],
    q: usize,
    off: usize,
    len: usize,
    dst: &mut [f32],
    scale: f32,
) {
    let c = I::F32x4::splat(isa, FRAC_1_SQRT_2_F32);
    let sv = I::F32x4::splat(isa, scale);
    let r_it = sl4(in_re, q, off, len, 0)
        .zip(sl4(in_re, q, off, len, 1))
        .zip(sl4(in_re, q, off, len, 2).zip(sl4(in_re, q, off, len, 3)))
        .zip(
            sl4(in_re, q, off, len, 4)
                .zip(sl4(in_re, q, off, len, 5))
                .zip(sl4(in_re, q, off, len, 6).zip(sl4(in_re, q, off, len, 7))),
        );
    let i_it = sl4(in_im, q, off, len, 0)
        .zip(sl4(in_im, q, off, len, 1))
        .zip(sl4(in_im, q, off, len, 2).zip(sl4(in_im, q, off, len, 3)))
        .zip(
            sl4(in_im, q, off, len, 4)
                .zip(sl4(in_im, q, off, len, 5))
                .zip(sl4(in_im, q, off, len, 6).zip(sl4(in_im, q, off, len, 7))),
        );

    for (
        (
            (((r0, r1), (r2, r3)), ((r4, r5), (r6, r7))),
            (((i0, i1), (i2, i3)), ((i4, i5), (i6, i7))),
        ),
        out,
    ) in r_it.zip(i_it).zip(rows_mut::<4, 16>(dst))
    {
        let lv = |p: &[f32; 4]| scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, p), sv);
        let (yr, yi) = r8_bfly_4lane::<I, INV>(
            c,
            [
                lv(r0),
                lv(r1),
                lv(r2),
                lv(r3),
                lv(r4),
                lv(r5),
                lv(r6),
                lv(r7),
            ],
            [
                lv(i0),
                lv(i1),
                lv(i2),
                lv(i3),
                lv(i4),
                lv(i5),
                lv(i6),
                lv(i7),
            ],
        );
        st_8pkts::<I, W>(yr, yi, out);
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r8_pass0_split_aosoa<
    I: Isa,
    const W: usize,
    const INV: bool,
    const HAS_SCALE: bool,
>(
    isa: I,
    in_re: &[f32],
    in_im: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    n: usize,
    scale: f32,
) {
    let q = n >> 3;
    if n == 32 {
        let c = I::F32x4::splat(isa, FRAC_1_SQRT_2_F32);
        let sv = I::F32x4::splat(isa, scale);
        let ld = |src: &[f32], k: usize| {
            scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, &src[4 * k..4 * k + 4]), sv)
        };
        let (yr, yi) = r8_bfly_4lane::<I, INV>(
            c,
            [
                ld(in_re, 0),
                ld(in_re, 1),
                ld(in_re, 2),
                ld(in_re, 3),
                ld(in_re, 4),
                ld(in_re, 5),
                ld(in_re, 6),
                ld(in_re, 7),
            ],
            [
                ld(in_im, 0),
                ld(in_im, 1),
                ld(in_im, 2),
                ld(in_im, 3),
                ld(in_im, 4),
                ld(in_im, 5),
                ld(in_im, 6),
                ld(in_im, 7),
            ],
        );
        let [y0r, y1r, y2r, y3r, y4r, y5r, y6r, y7r] = yr;
        let [y0i, y1i, y2i, y3i, y4i, y5i, y6i, y7i] = yi;
        let [a0, a1, a2, a3] = transpose_4x4::<I>([y0r, y1r, y2r, y3r]);
        let [b0, b1, b2, b3] = transpose_4x4::<I>([y0i, y1i, y2i, y3i]);
        let [c0, c1, c2, c3] = transpose_4x4::<I>([y4r, y5r, y6r, y7r]);
        let [d0, d1, d2, d3] = transpose_4x4::<I>([y4i, y5i, y6i, y7i]);
        for (dst, vs) in [
            (dst_lo, [a0, b0, c0, d0, a1, b1, c1, d1]),
            (dst_hi, [a2, b2, c2, d2, a3, b3, c3, d3]),
        ] {
            for (idx, v) in vs.into_iter().enumerate() {
                v.store_slice(&mut dst[4 * idx..4 * idx + 4]);
            }
        }
        return;
    }

    let hq = q >> 1;
    pass0_r8_split_half::<I, W, INV, HAS_SCALE>(
        isa,
        in_re,
        in_im,
        q,
        0,
        hq,
        &mut dst_lo[..n],
        scale,
    );
    pass0_r8_split_half::<I, W, INV, HAS_SCALE>(
        isa,
        in_re,
        in_im,
        q,
        hq,
        hq,
        &mut dst_hi[..n],
        scale,
    );
}
