// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` split-complex Pass-0 Radix-4 and Radix-8 kernels (`16 <= n <= 8192`).

use super::{st_4pkts, st_8pkts};
use crate::engines::aosoa::lane4::transpose_4x4;
use crate::engines::aosoa::vec::rows_mut;
use crate::simd::prelude::*;
use crate::split::{halved_parts, lockstep4, lockstep8};
use crate::tables::FRAC_1_SQRT_2_F32;

#[cfg_attr(not(debug_assertions), inline(always))]
fn scale_v<I: Isa, const HAS_SCALE: bool>(v: I::F32x4, sv: I::F32x4) -> I::F32x4 {
    if HAS_SCALE { v * sv } else { v }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn ch4(x: &[f32]) -> &[[f32; 4]] {
    x.as_chunks::<4>().0
}

/// The leading `K` four-lane vectors of `x`, or `None` when `x` is shorter than `4 * K`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn vecs<const K: usize>(x: &[f32]) -> Option<&[[f32; 4]; K]> {
    ch4(x).first_chunk::<K>()
}

/// Mutable [`vecs`].
#[cfg_attr(not(debug_assertions), inline(always))]
fn vecs_mut<const K: usize>(x: &mut [f32]) -> Option<&mut [[f32; 4]; K]> {
    x.as_chunks_mut::<4>().0.first_chunk_mut::<K>()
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

/// One half of the Radix-4 pass 0: the four quarter streams `re` / `im` (`hq` floats each) into
/// AoSoA-`W` packets of `dst`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r4_split_half<I: Isa, const W: usize, const INV: bool, const HAS_SCALE: bool>(
    isa: I,
    re: [&[f32]; 4],
    im: [&[f32]; 4],
    dst: &mut [f32],
    scale: f32,
) {
    let sv = I::F32x4::splat(isa, scale);
    let lv = |p: &[f32; 4]| scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, p), sv);
    let r_it = lockstep4(re.map(|x| ch4(x).iter()));
    let i_it = lockstep4(im.map(|x| ch4(x).iter()));

    for (([pr0, pr1, pr2, pr3], [pi0, pi1, pi2, pi3]), out) in
        r_it.zip(i_it).zip(rows_mut::<4, 8>(dst))
    {
        let r = [lv(pr0), lv(pr1), lv(pr2), lv(pr3)];
        let i = [lv(pi0), lv(pi1), lv(pi2), lv(pi3)];
        let (yr, yi) = r4_bfly_4lane::<I, INV>(r, i);
        st_4pkts::<I, W>(yr, yi, out);
    }
}

/// Radix-4 pass 0 of a split-complex input (`n = 16` in registers, larger `n` in two halves).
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
    if n == 16 {
        let (Some([r0, r1, r2, r3]), Some([i0, i1, i2, i3]), Some(lo), Some(hi)) = (
            vecs::<4>(in_re),
            vecs::<4>(in_im),
            vecs_mut::<4>(dst_lo),
            vecs_mut::<4>(dst_hi),
        ) else {
            return;
        };
        let sv = I::F32x4::splat(isa, scale);
        let lv = |p: &[f32; 4]| scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, p), sv);
        let (yr, yi) = r4_bfly_4lane::<I, INV>(
            [lv(r0), lv(r1), lv(r2), lv(r3)],
            [lv(i0), lv(i1), lv(i2), lv(i3)],
        );
        let [t0, t1, t2, t3] = transpose_4x4::<I>(yr);
        let [u0, u1, u2, u3] = transpose_4x4::<I>(yi);
        let [l0, l1, l2, l3] = lo;
        let [h0, h1, h2, h3] = hi;
        t0.store_slice(l0);
        u0.store_slice(l1);
        t1.store_slice(l2);
        u1.store_slice(l3);
        t2.store_slice(h0);
        u2.store_slice(h1);
        t3.store_slice(h2);
        u3.store_slice(h3);
        return;
    }

    let q = n >> 2;
    let (Some((re_a, re_b)), Some((im_a, im_b)), Some(lo), Some(hi)) = (
        halved_parts::<_, 4>(in_re, q),
        halved_parts::<_, 4>(in_im, q),
        dst_lo.get_mut(..n),
        dst_hi.get_mut(..n),
    ) else {
        return;
    };
    pass0_r4_split_half::<I, W, INV, HAS_SCALE>(isa, re_a, im_a, lo, scale);
    pass0_r4_split_half::<I, W, INV, HAS_SCALE>(isa, re_b, im_b, hi, scale);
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

/// One half of the Radix-8 pass 0: the eight stride-`q` streams `re` / `im` into AoSoA-`W`
/// packets of `dst`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r8_split_half<I: Isa, const W: usize, const INV: bool, const HAS_SCALE: bool>(
    isa: I,
    re: [&[f32]; 8],
    im: [&[f32]; 8],
    dst: &mut [f32],
    scale: f32,
) {
    let c = I::F32x4::splat(isa, FRAC_1_SQRT_2_F32);
    let sv = I::F32x4::splat(isa, scale);
    let lv = |p: &[f32; 4]| scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, p), sv);
    let r_it = lockstep8(re.map(|x| ch4(x).iter()));
    let i_it = lockstep8(im.map(|x| ch4(x).iter()));

    for (([r0, r1, r2, r3, r4, r5, r6, r7], [i0, i1, i2, i3, i4, i5, i6, i7]), out) in
        r_it.zip(i_it).zip(rows_mut::<4, 16>(dst))
    {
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

/// Radix-8 pass 0 of a split-complex input (`n = 32` in registers, larger `n` in two halves).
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
    if n == 32 {
        let (Some(xr), Some(xi), Some(lo), Some(hi)) = (
            vecs::<8>(in_re),
            vecs::<8>(in_im),
            vecs_mut::<8>(dst_lo),
            vecs_mut::<8>(dst_hi),
        ) else {
            return;
        };
        let c = I::F32x4::splat(isa, FRAC_1_SQRT_2_F32);
        let sv = I::F32x4::splat(isa, scale);
        let lv = |p: &[f32; 4]| scale_v::<I, HAS_SCALE>(I::F32x4::from_slice(isa, p), sv);
        let [r0, r1, r2, r3, r4, r5, r6, r7] = xr;
        let [i0, i1, i2, i3, i4, i5, i6, i7] = xi;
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
        let [y0r, y1r, y2r, y3r, y4r, y5r, y6r, y7r] = yr;
        let [y0i, y1i, y2i, y3i, y4i, y5i, y6i, y7i] = yi;
        let [a0, a1, a2, a3] = transpose_4x4::<I>([y0r, y1r, y2r, y3r]);
        let [b0, b1, b2, b3] = transpose_4x4::<I>([y0i, y1i, y2i, y3i]);
        let [c0, c1, c2, c3] = transpose_4x4::<I>([y4r, y5r, y6r, y7r]);
        let [d0, d1, d2, d3] = transpose_4x4::<I>([y4i, y5i, y6i, y7i]);
        for (dst, vs) in [
            (lo, [a0, b0, c0, d0, a1, b1, c1, d1]),
            (hi, [a2, b2, c2, d2, a3, b3, c3, d3]),
        ] {
            for (cell, v) in dst.iter_mut().zip(vs) {
                v.store_slice(cell);
            }
        }
        return;
    }

    let q = n >> 3;
    let (Some((re_a, re_b)), Some((im_a, im_b)), Some(lo), Some(hi)) = (
        halved_parts::<_, 8>(in_re, q),
        halved_parts::<_, 8>(in_im, q),
        dst_lo.get_mut(..n),
        dst_hi.get_mut(..n),
    ) else {
        return;
    };
    pass0_r8_split_half::<I, W, INV, HAS_SCALE>(isa, re_a, im_a, lo, scale);
    pass0_r8_split_half::<I, W, INV, HAS_SCALE>(isa, re_b, im_b, hi, scale);
}
