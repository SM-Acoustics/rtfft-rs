// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Final AoSoA-`W` inverse Stockham Radix-4 stage with fused interleaved output.

#[cfg(feature = "compact-fft-rom")]
use super::super::vec::compute_w3;
use super::super::vec::{AosoaVec, r4_bfly, rows, rows_mut};
use crate::simd::prelude::*;

/// Final inverse Stockham Radix-4 stage from AoSoA-`W` `(src_lo, src_hi)` -> interleaved
/// `time_out`.
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_final_inv_interleave_aosoa<I: Isa, V: AosoaVec<I, W>, const W: usize>(
    isa: I,
    src_lo: &[f32],
    src_hi: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let s2 = 2 * s;
    let tw = V::tw_pkts(s);

    let (q0, q1) = src_lo[..m].split_at(s2);
    let (q2, q3) = src_hi[..m].split_at(s2);
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2);
    let (o1, rest) = rest.split_at_mut(s2);
    let (o2, o3) = rest.split_at_mut(s2);

    let in_iter = rows::<W, 2>(q0)
        .iter()
        .zip(rows::<W, 2>(q1).iter())
        .zip(rows::<W, 2>(q2).iter().zip(rows::<W, 2>(q3).iter()));
    let out_iter = rows_mut::<W, 2>(o0)
        .iter_mut()
        .zip(rows_mut::<W, 2>(o1).iter_mut())
        .zip(
            rows_mut::<W, 2>(o2)
                .iter_mut()
                .zip(rows_mut::<W, 2>(o3).iter_mut()),
        );

    for ((((p0, p1), (p2, p3)), ((d0, d1), (d2, d3))), tw_p) in in_iter.zip(out_iter).zip(tw.iter())
    {
        let [c1, s1, c2, s2v, c3, s3] = V::ld_tw(isa, tw_p);
        let (r0, i0) = V::ld_pkt(isa, p0);
        let (r1, i1) = V::ld_pkt(isa, p1);
        let (r2, i2) = V::ld_pkt(isa, p2);
        let (r3, i3) = V::ld_pkt(isa, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2v, c3, s3, true
        );
        V::st_interleave(isa, y0r, y0i, d0);
        V::st_interleave(isa, y1r, y1i, d1);
        V::st_interleave(isa, y2r, y2i, d2);
        V::st_interleave(isa, y3r, y3i, d3);
    }
}

#[cfg(feature = "compact-fft-rom")]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_inv_half_compact_aosoa<
    I: Isa,
    V: AosoaVec<I, W>,
    const W: usize,
    const SECOND_HALF: bool,
>(
    isa: I,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    s: usize,
    h: usize,
) {
    let h2 = 2 * h;
    let in_iter = rows::<W, 2>(&q0[..h2])
        .iter()
        .zip(rows::<W, 2>(&q1[..h2]).iter())
        .zip(
            rows::<W, 2>(&q2[..h2])
                .iter()
                .zip(rows::<W, 2>(&q3[..h2]).iter()),
        );
    let out_iter = rows_mut::<W, 2>(&mut o0[..h2])
        .iter_mut()
        .zip(rows_mut::<W, 2>(&mut o1[..h2]).iter_mut())
        .zip(
            rows_mut::<W, 2>(&mut o2[..h2])
                .iter_mut()
                .zip(rows_mut::<W, 2>(&mut o3[..h2]).iter_mut()),
        );

    for (idx, (((p0, p1), (p2, p3)), ((d0, d1), (d2, d3)))) in in_iter.zip(out_iter).enumerate() {
        let off = idx * W;
        let (c1, s1) = V::ld_w1(isa, s, if !SECOND_HALF { off } else { h + off });
        let (c2_base, s2_base) = V::ld_w1(isa, h, off);
        let (c2, s2) = if !SECOND_HALF {
            (c2_base, s2_base)
        } else {
            (-s2_base, c2_base)
        };
        let (c3, s3) = compute_w3!(c1, s1, c2, s2);

        let (r0, i0) = V::ld_pkt(isa, p0);
        let (r1, i1) = V::ld_pkt(isa, p1);
        let (r2, i2) = V::ld_pkt(isa, p2);
        let (r3, i3) = V::ld_pkt(isa, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) =
            r4_bfly!(r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, true);
        V::st_interleave(isa, y0r, y0i, d0);
        V::st_interleave(isa, y1r, y1i, d1);
        V::st_interleave(isa, y2r, y2i, d2);
        V::st_interleave(isa, y3r, y3i, d3);
    }
}

#[cfg(feature = "compact-fft-rom")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_final_inv_interleave_aosoa<I: Isa, V: AosoaVec<I, W>, const W: usize>(
    isa: I,
    src_lo: &[f32],
    src_hi: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let h = s / 2;
    let s2 = 2 * s;
    let h2 = s;

    let (q0, q1) = src_lo[..m].split_at(s2);
    let (q2, q3) = src_hi[..m].split_at(s2);
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2);
    let (o1, rest) = rest.split_at_mut(s2);
    let (o2, o3) = rest.split_at_mut(s2);

    let (o0_a, o0_b) = o0.split_at_mut(h2);
    let (o1_a, o1_b) = o1.split_at_mut(h2);
    let (o2_a, o2_b) = o2.split_at_mut(h2);
    let (o3_a, o3_b) = o3.split_at_mut(h2);

    final_inv_half_compact_aosoa::<I, V, W, false>(
        isa,
        &q0[..h2],
        &q1[..h2],
        &q2[..h2],
        &q3[..h2],
        o0_a,
        o1_a,
        o2_a,
        o3_a,
        s,
        h,
    );
    final_inv_half_compact_aosoa::<I, V, W, true>(
        isa,
        &q0[h2..s2],
        &q1[h2..s2],
        &q2[h2..s2],
        &q3[h2..s2],
        o0_b,
        o1_b,
        o2_b,
        o3_b,
        s,
        h,
    );
}
