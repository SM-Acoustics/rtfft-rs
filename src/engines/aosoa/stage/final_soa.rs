// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Final AoSoA-`W` Stockham Radix-4 stage with fused split-complex `(out_re, out_im)` output.

use super::super::lane4::{tw_s4, tw_s8};
use super::super::vec::{AosoaVec, Pkt, compute_w3, r4_bfly, rows};
use fearless_simd::{Simd, f32x4};

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn store_r4_soa<S: Simd, V: AosoaVec<S, W>, const W: usize, const INV: bool>(
    simd: S,
    p0: &Pkt<W>,
    p1: &Pkt<W>,
    p2: &Pkt<W>,
    p3: &Pkt<W>,
    or0: &mut [f32; W],
    or1: &mut [f32; W],
    or2: &mut [f32; W],
    or3: &mut [f32; W],
    oi0: &mut [f32; W],
    oi1: &mut [f32; W],
    oi2: &mut [f32; W],
    oi3: &mut [f32; W],
    tw: [V; 6],
) {
    let [c1, s1, c2, s2v, c3, s3] = tw;
    let (x0r, x0i) = V::ld_pkt(simd, p0);
    let (x1r, x1i) = V::ld_pkt(simd, p1);
    let (x2r, x2i) = V::ld_pkt(simd, p2);
    let (x3r, x3i) = V::ld_pkt(simd, p3);
    let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
        x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, c1, s1, c2, s2v, c3, s3, INV
    );
    y0r.store_slice(or0);
    y1r.store_slice(or1);
    y2r.store_slice(or2);
    y3r.store_slice(or3);
    y0i.store_slice(oi0);
    y1i.store_slice(oi1);
    y2i.store_slice(oi2);
    y3i.store_slice(oi3);
}

#[cfg(not(feature = "compact-fft-rom"))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_soa_packed<S: Simd, V: AosoaVec<S, W>, const W: usize, const INV: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    r0: &mut [f32],
    r1: &mut [f32],
    r2: &mut [f32],
    r3: &mut [f32],
    i0: &mut [f32],
    i1: &mut [f32],
    i2: &mut [f32],
    i3: &mut [f32],
    tw: &[V::Tw],
) {
    let in_it = rows::<W, 2>(q0)
        .iter()
        .zip(rows::<W, 2>(q1))
        .zip(rows::<W, 2>(q2).iter().zip(rows::<W, 2>(q3)));
    let r_it = r0
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .zip(r1.as_chunks_mut::<W>().0)
        .zip(
            r2.as_chunks_mut::<W>()
                .0
                .iter_mut()
                .zip(r3.as_chunks_mut::<W>().0),
        );
    let i_it = i0
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .zip(i1.as_chunks_mut::<W>().0)
        .zip(
            i2.as_chunks_mut::<W>()
                .0
                .iter_mut()
                .zip(i3.as_chunks_mut::<W>().0),
        );

    for (((((p0, p1), (p2, p3)), ((or0, or1), (or2, or3))), ((oi0, oi1), (oi2, oi3))), tw_p) in
        in_it.zip(r_it).zip(i_it).zip(tw.iter())
    {
        store_r4_soa::<S, V, W, INV>(
            simd,
            p0,
            p1,
            p2,
            p3,
            or0,
            or1,
            or2,
            or3,
            oi0,
            oi1,
            oi2,
            oi3,
            V::ld_tw(simd, tw_p),
        );
    }
}

#[cfg(feature = "compact-fft-rom")]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_soa_compact_half<
    S: Simd,
    V: AosoaVec<S, W>,
    const W: usize,
    const SECOND_HALF: bool,
    const INV: bool,
>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    r0: &mut [f32],
    r1: &mut [f32],
    r2: &mut [f32],
    r3: &mut [f32],
    i0: &mut [f32],
    i1: &mut [f32],
    i2: &mut [f32],
    i3: &mut [f32],
    s: usize,
    h: usize,
) {
    let h2 = 2 * h;
    let in_it = rows::<W, 2>(&q0[..h2])
        .iter()
        .zip(rows::<W, 2>(&q1[..h2]))
        .zip(rows::<W, 2>(&q2[..h2]).iter().zip(rows::<W, 2>(&q3[..h2])));
    let r_it = r0
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .zip(r1.as_chunks_mut::<W>().0)
        .zip(
            r2.as_chunks_mut::<W>()
                .0
                .iter_mut()
                .zip(r3.as_chunks_mut::<W>().0),
        );
    let i_it = i0
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .zip(i1.as_chunks_mut::<W>().0)
        .zip(
            i2.as_chunks_mut::<W>()
                .0
                .iter_mut()
                .zip(i3.as_chunks_mut::<W>().0),
        );

    for (idx, ((((p0, p1), (p2, p3)), ((or0, or1), (or2, or3))), ((oi0, oi1), (oi2, oi3)))) in
        in_it.zip(r_it).zip(i_it).enumerate()
    {
        let off = idx * W;
        let (c1, s1) = V::ld_w1(simd, s, if !SECOND_HALF { off } else { h + off });
        let (c2b, s2b) = V::ld_w1(simd, h, off);
        let (c2, s2) = if !SECOND_HALF {
            (c2b, s2b)
        } else {
            (-s2b, c2b)
        };
        let (c3, s3) = compute_w3!(c1, s1, c2, s2);
        store_r4_soa::<S, V, W, INV>(
            simd,
            p0,
            p1,
            p2,
            p3,
            or0,
            or1,
            or2,
            or3,
            oi0,
            oi1,
            oi2,
            oi3,
            [c1, s1, c2, s2, c3, s3],
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_soa_small<S: Simd, const INV: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    r0: &mut [f32],
    r1: &mut [f32],
    r2: &mut [f32],
    r3: &mut [f32],
    i0: &mut [f32],
    i1: &mut [f32],
    i2: &mut [f32],
    i3: &mut [f32],
    s: usize,
) {
    if s == 4 {
        store_r4_soa::<S, f32x4<S>, 4, INV>(
            simd,
            &rows::<4, 2>(q0)[0],
            &rows::<4, 2>(q1)[0],
            &rows::<4, 2>(q2)[0],
            &rows::<4, 2>(q3)[0],
            &mut r0.as_chunks_mut::<4>().0[0],
            &mut r1.as_chunks_mut::<4>().0[0],
            &mut r2.as_chunks_mut::<4>().0[0],
            &mut r3.as_chunks_mut::<4>().0[0],
            &mut i0.as_chunks_mut::<4>().0[0],
            &mut i1.as_chunks_mut::<4>().0[0],
            &mut i2.as_chunks_mut::<4>().0[0],
            &mut i3.as_chunks_mut::<4>().0[0],
            tw_s4(simd),
        );
        return;
    }

    for (idx, tw) in tw_s8(simd).into_iter().enumerate() {
        store_r4_soa::<S, f32x4<S>, 4, INV>(
            simd,
            &rows::<4, 2>(q0)[idx],
            &rows::<4, 2>(q1)[idx],
            &rows::<4, 2>(q2)[idx],
            &rows::<4, 2>(q3)[idx],
            &mut r0.as_chunks_mut::<4>().0[idx],
            &mut r1.as_chunks_mut::<4>().0[idx],
            &mut r2.as_chunks_mut::<4>().0[idx],
            &mut r3.as_chunks_mut::<4>().0[idx],
            &mut i0.as_chunks_mut::<4>().0[idx],
            &mut i1.as_chunks_mut::<4>().0[idx],
            &mut i2.as_chunks_mut::<4>().0[idx],
            &mut i3.as_chunks_mut::<4>().0[idx],
            tw,
        );
    }
}

#[cfg(not(feature = "compact-fft-rom"))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_soa_w1_half<
    S: Simd,
    V: AosoaVec<S, W>,
    const W: usize,
    const SECOND_HALF: bool,
    const INV: bool,
>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    r0: &mut [f32],
    r1: &mut [f32],
    r2: &mut [f32],
    r3: &mut [f32],
    i0: &mut [f32],
    i1: &mut [f32],
    i2: &mut [f32],
    i3: &mut [f32],
    cos1: &[f32],
    sin1: &[f32],
    cos2: &[f32],
    sin2: &[f32],
    h: usize,
) {
    let h2 = 2 * h;
    let in_it = rows::<W, 2>(&q0[..h2])
        .iter()
        .zip(rows::<W, 2>(&q1[..h2]))
        .zip(rows::<W, 2>(&q2[..h2]).iter().zip(rows::<W, 2>(&q3[..h2])));
    let r_it = r0
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .zip(r1.as_chunks_mut::<W>().0)
        .zip(
            r2.as_chunks_mut::<W>()
                .0
                .iter_mut()
                .zip(r3.as_chunks_mut::<W>().0),
        );
    let i_it = i0
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .zip(i1.as_chunks_mut::<W>().0)
        .zip(
            i2.as_chunks_mut::<W>()
                .0
                .iter_mut()
                .zip(i3.as_chunks_mut::<W>().0),
        );
    let tw1 = cos1[..h]
        .as_chunks::<W>()
        .0
        .iter()
        .zip(sin1[..h].as_chunks::<W>().0);
    let tw2 = cos2[..h]
        .as_chunks::<W>()
        .0
        .iter()
        .zip(sin2[..h].as_chunks::<W>().0);

    for (
        ((((p0, p1), (p2, p3)), ((or0, or1), (or2, or3))), ((oi0, oi1), (oi2, oi3))),
        ((c1s, s1s), (c2s, s2s)),
    ) in in_it.zip(r_it).zip(i_it).zip(tw1.zip(tw2))
    {
        let (c1, s1) = (V::from_slice(simd, c1s), V::from_slice(simd, s1s));
        let (c2b, s2b) = (V::from_slice(simd, c2s), V::from_slice(simd, s2s));
        let (c2, s2) = if !SECOND_HALF {
            (c2b, s2b)
        } else {
            (-s2b, c2b)
        };
        let (c3, s3) = compute_w3!(c1, s1, c2, s2);
        store_r4_soa::<S, V, W, INV>(
            simd,
            p0,
            p1,
            p2,
            p3,
            or0,
            or1,
            or2,
            or3,
            oi0,
            oi1,
            oi2,
            oi3,
            [c1, s1, c2, s2, c3, s3],
        );
    }
}

/// Final Stockham Radix-4 stage reading AoSoA-`W` `(src_lo, src_hi)` and writing split-complex
/// `(out_re, out_im)` (`4 * 4 <= n <= 16384`).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_final_soa_aosoa<
    S: Simd,
    V: AosoaVec<S, W>,
    const W: usize,
    const INV: bool,
>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    n: usize,
) {
    let s = n >> 2;
    let s2 = 2 * s;
    let (q0, q1) = src_lo[..n].split_at(s2);
    let (q2, q3) = src_hi[..n].split_at(s2);
    let (r0, rest) = out_re[..n].split_at_mut(s);
    let (r1, rest) = rest.split_at_mut(s);
    let (r2, r3) = rest.split_at_mut(s);
    let (i0, rest) = out_im[..n].split_at_mut(s);
    let (i1, rest) = rest.split_at_mut(s);
    let (i2, i3) = rest.split_at_mut(s);

    if s == 4 || (s == 8 && W == 4) {
        final_soa_small::<S, INV>(simd, q0, q1, q2, q3, r0, r1, r2, r3, i0, i1, i2, i3, s);
        return;
    }

    #[cfg(not(feature = "compact-fft-rom"))]
    if s <= 2048 {
        final_soa_packed::<S, V, W, INV>(
            simd,
            q0,
            q1,
            q2,
            q3,
            r0,
            r1,
            r2,
            r3,
            i0,
            i1,
            i2,
            i3,
            V::tw_pkts(s),
        );
    } else {
        let h = s >> 1;
        let (cos1, sin1) = crate::tables::tw_w1_slices(s);
        let (cos2, sin2) = crate::tables::tw_w1_slices(h);
        let (q0a, q0b) = q0.split_at(s);
        let (q1a, q1b) = q1.split_at(s);
        let (q2a, q2b) = q2.split_at(s);
        let (q3a, q3b) = q3.split_at(s);
        let (r0a, r0b) = r0.split_at_mut(h);
        let (r1a, r1b) = r1.split_at_mut(h);
        let (r2a, r2b) = r2.split_at_mut(h);
        let (r3a, r3b) = r3.split_at_mut(h);
        let (i0a, i0b) = i0.split_at_mut(h);
        let (i1a, i1b) = i1.split_at_mut(h);
        let (i2a, i2b) = i2.split_at_mut(h);
        let (i3a, i3b) = i3.split_at_mut(h);
        final_soa_w1_half::<S, V, W, false, INV>(
            simd, q0a, q1a, q2a, q3a, r0a, r1a, r2a, r3a, i0a, i1a, i2a, i3a, cos1, sin1, cos2,
            sin2, h,
        );
        final_soa_w1_half::<S, V, W, true, INV>(
            simd,
            q0b,
            q1b,
            q2b,
            q3b,
            r0b,
            r1b,
            r2b,
            r3b,
            i0b,
            i1b,
            i2b,
            i3b,
            &cos1[h..],
            &sin1[h..],
            cos2,
            sin2,
            h,
        );
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let h = s >> 1;
        let (q0a, q0b) = q0.split_at(s);
        let (q1a, q1b) = q1.split_at(s);
        let (q2a, q2b) = q2.split_at(s);
        let (q3a, q3b) = q3.split_at(s);
        let (r0a, r0b) = r0.split_at_mut(h);
        let (r1a, r1b) = r1.split_at_mut(h);
        let (r2a, r2b) = r2.split_at_mut(h);
        let (r3a, r3b) = r3.split_at_mut(h);
        let (i0a, i0b) = i0.split_at_mut(h);
        let (i1a, i1b) = i1.split_at_mut(h);
        let (i2a, i2b) = i2.split_at_mut(h);
        let (i3a, i3b) = i3.split_at_mut(h);
        final_soa_compact_half::<S, V, W, false, INV>(
            simd, q0a, q1a, q2a, q3a, r0a, r1a, r2a, r3a, i0a, i1a, i2a, i3a, s, h,
        );
        final_soa_compact_half::<S, V, W, true, INV>(
            simd, q0b, q1b, q2b, q3b, r0b, r1b, r2b, r3b, i0b, i1b, i2b, i3b, s, h,
        );
    }
}
