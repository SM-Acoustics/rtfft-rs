// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` Stockham Radix-4 stage kernels (`stage_hoist1`, `stage_full_packed`,
//! `stage_half_compact`, and `stockham_r4_stage_aosoa`).

mod final_inv;
mod final_soa;
mod store_soa;

pub(super) use final_inv::stockham_r4_final_inv_interleave_aosoa;
pub(super) use final_soa::stockham_r4_final_soa_aosoa;

use super::lane4::{stage_s8_half_aosoa4, tw_s4, tw_s8};
use super::lane8::stage_s4_half_aosoa8;
#[cfg(feature = "compact-fft-rom")]
use super::vec::compute_w3;
use super::vec::{AosoaVec, r4_bfly, rows, rows_mut};
use crate::simd::prelude::*;
use crate::split::{blocks, blocks_mut, lockstep4, parts, parts_mut};
#[cfg(feature = "compact-fft-rom")]
use crate::split::{split4, split4_mut};
use core::num::NonZero;

/// Register-hoisted Stockham Radix-4 stage with one packet per block (`s == W`: AoSoA-4 `s == 4`,
/// AoSoA-8 `s == 8`): 4 input streams + 1 contiguous 4-packet output stream.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_hoist1_half_aosoa<I: Isa, V: AosoaVec<I, W>, const W: usize, const INVERSE: bool>(
    isa: I,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    tw: [V; 6],
) {
    let [c1, s1, c2, s2, c3, s3] = tw;
    for (((p0, p1), (p2, p3)), out) in rows::<W, 2>(q0)
        .iter()
        .zip(rows::<W, 2>(q1).iter())
        .zip(rows::<W, 2>(q2).iter().zip(rows::<W, 2>(q3).iter()))
        .zip(rows_mut::<W, 8>(dst).iter_mut())
    {
        let (r0, i0) = V::ld_pkt(isa, p0);
        let (r1, i1) = V::ld_pkt(isa, p1);
        let (r2, i2) = V::ld_pkt(isa, p2);
        let (r3, i3) = V::ld_pkt(isa, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, INVERSE
        );
        y0r.store_slice(&mut out[0]);
        y0i.store_slice(&mut out[1]);
        y1r.store_slice(&mut out[2]);
        y1i.store_slice(&mut out[3]);
        y2r.store_slice(&mut out[4]);
        y2i.store_slice(&mut out[5]);
        y3r.store_slice(&mut out[6]);
        y3i.store_slice(&mut out[7]);
    }
}

/// Unified single-loop AoSoA-`W` Stockham Radix-4 block (`0..s`) using precomputed `TW_R4_PKT`.
///
/// Only **9 active memory streams** (4 in + 4 out + 1 packed twiddle), **0 `W^3` synthesis**,
/// **0 `fneg`**, **0 bounds checks**, and **0 stack spills** (`KB = 1`).
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_full_packed_aosoa<I: Isa, V: AosoaVec<I, W>, const W: usize, const INVERSE: bool>(
    isa: I,
    q: [&[f32]; 4],
    d: [&mut [f32]; 4],
    tw: &[V::Tw],
) {
    // One packet per twiddle: the `tw` stream bounds the walk.
    let in_iter = lockstep4(q.map(|q| rows::<W, 2>(q).iter()));
    let out_iter = lockstep4(d.map(|d| rows_mut::<W, 2>(d).iter_mut()));

    for (([p0, p1, p2, p3], [o0, o1, o2, o3]), tw_p) in in_iter.zip(out_iter).zip(tw) {
        let [c1, s1, c2, s2v, c3, s3] = V::ld_tw(isa, tw_p);
        let (r0, i0) = V::ld_pkt(isa, p0);
        let (r1, i1) = V::ld_pkt(isa, p1);
        let (r2, i2) = V::ld_pkt(isa, p2);
        let (r3, i3) = V::ld_pkt(isa, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2v, c3, s3, INVERSE
        );
        y0r.st_pkt(y0i, o0);
        y1r.st_pkt(y1i, o1);
        y2r.st_pkt(y2i, o2);
        y3r.st_pkt(y3i, o3);
    }
}

/// Compact-ROM fallback: processes one half (`0..h` or `h..s`) computing `W^3` on the fly.
#[cfg(feature = "compact-fft-rom")]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_half_compact_aosoa<
    I: Isa,
    V: AosoaVec<I, W>,
    const W: usize,
    const SECOND_HALF: bool,
    const INVERSE: bool,
>(
    isa: I,
    q: [&[f32]; 4],
    d: [&mut [f32]; 4],
    s: usize,
    h: usize,
) {
    // `h / W` packets (`2 * h` floats) per stream.
    let in_iter = lockstep4(q.map(|q| rows::<W, 2>(q).iter()));
    let out_iter = lockstep4(d.map(|d| rows_mut::<W, 2>(d).iter_mut()));

    for (idx, ([p0, p1, p2, p3], [o0, o1, o2, o3])) in in_iter.zip(out_iter).take(h / W).enumerate()
    {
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
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, INVERSE
        );
        y0r.st_pkt(y0i, o0);
        y1r.st_pkt(y1i, o1);
        y2r.st_pkt(y2i, o2);
        y3r.st_pkt(y3i, o3);
    }
}

/// One full block `k = 0..s` (`TW_R4_PKT`, or two compact-ROM halves).
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_block_aosoa<I: Isa, V: AosoaVec<I, W>, const W: usize, const INVERSE: bool>(
    isa: I,
    q: [&[f32]; 4],
    d: [&mut [f32]; 4],
    s: usize,
    tw: &[V::Tw],
) {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let _ = s;
        stage_full_packed_aosoa::<I, V, W, INVERSE>(isa, q, d, tw);
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        let _ = tw;
        let h = s / 2;
        // First half `[0, s)`, second half `[s, 2s)` of every stream; each half walks `h / W`
        // packets, so the second half needs no upper bound.
        let (Some((qa, qb)), Some((da, db))) = (split4(q, s), split4_mut(d, s)) else {
            return;
        };
        stage_half_compact_aosoa::<I, V, W, false, INVERSE>(isa, qa, da, s, h);
        stage_half_compact_aosoa::<I, V, W, true, INVERSE>(isa, qb, db, s, h);
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_blocks_half_aosoa<I: Isa, V: AosoaVec<I, W>, const W: usize, const INVERSE: bool>(
    isa: I,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    s: usize,
) {
    let (Some(s2), Some(s8)) = (NonZero::new(2 * s), NonZero::new(8 * s)) else {
        return;
    };
    let tw = V::tw_pkts(s);

    for ([r0_k, r1_k, r2_k, r3_k], d_k) in
        lockstep4([q0, q1, q2, q3].map(|q| blocks(q, s2))).zip(blocks_mut(dst, s8))
    {
        if let Some(d) = parts_mut::<_, 4>(d_k, s2.get()) {
            stage_block_aosoa::<I, V, W, INVERSE>(isa, [r0_k, r1_k, r2_k, r3_k], d, s, tw);
        }
    }
}

/// General AoSoA-`W` Stockham Radix-4 stage (`s >= 4`) on `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stockham_r4_stage_aosoa<
    I: Isa,
    V: AosoaVec<I, W>,
    const W: usize,
    const INVERSE: bool,
>(
    isa: I,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
    s: usize,
) {
    let q2 = m / 2;
    let (Some([q0, q1]), Some([q2s, q3])) = (parts::<_, 2>(src_lo, q2), parts::<_, 2>(src_hi, q2))
    else {
        return;
    };

    if m == 4 * s {
        // `2 * s == q2`: each destination plane splits into the two halves of the block.
        let (Some([d0, d1]), Some([d2, d3])) =
            (parts_mut::<_, 2>(dst_lo, q2), parts_mut::<_, 2>(dst_hi, q2))
        else {
            return;
        };
        stage_block_aosoa::<I, V, W, INVERSE>(
            isa,
            [q0, q1, q2s, q3],
            [d0, d1, d2, d3],
            s,
            V::tw_pkts(s),
        );
        return;
    }

    let hq2 = q2 / 2;
    let (
        Some([q0_a, q0_b]),
        Some([q1_a, q1_b]),
        Some([q2_a, q2_b]),
        Some([q3_a, q3_b]),
        Some(dst_lo),
        Some(dst_hi),
    ) = (
        parts::<_, 2>(q0, hq2),
        parts::<_, 2>(q1, hq2),
        parts::<_, 2>(q2s, hq2),
        parts::<_, 2>(q3, hq2),
        dst_lo.get_mut(..m),
        dst_hi.get_mut(..m),
    )
    else {
        return;
    };

    match (W, s) {
        (4, 4) => {
            let tw = tw_s4(isa);
            stage_hoist1_half_aosoa::<I, I::F32x4, 4, INVERSE>(
                isa, q0_a, q1_a, q2_a, q3_a, dst_lo, tw,
            );
            stage_hoist1_half_aosoa::<I, I::F32x4, 4, INVERSE>(
                isa, q0_b, q1_b, q2_b, q3_b, dst_hi, tw,
            );
        }
        (4, 8) => {
            let tw = tw_s8(isa);
            stage_s8_half_aosoa4::<I, INVERSE>(isa, q0_a, q1_a, q2_a, q3_a, dst_lo, tw);
            stage_s8_half_aosoa4::<I, INVERSE>(isa, q0_b, q1_b, q2_b, q3_b, dst_hi, tw);
        }
        (8, 4) => {
            let [c1, s1, c2, s2, c3, s3] = tw_s4(isa);
            let tw = [
                isa.combine_f32x4(c1, c1),
                isa.combine_f32x4(s1, s1),
                isa.combine_f32x4(c2, c2),
                isa.combine_f32x4(s2, s2),
                isa.combine_f32x4(c3, c3),
                isa.combine_f32x4(s3, s3),
            ];
            stage_s4_half_aosoa8::<I, INVERSE>(isa, q0_a, q1_a, q2_a, q3_a, dst_lo, tw);
            stage_s4_half_aosoa8::<I, INVERSE>(isa, q0_b, q1_b, q2_b, q3_b, dst_hi, tw);
        }
        (8, 8) => {
            let [[l0, l1, l2, l3, l4, l5], [h0, h1, h2, h3, h4, h5]] = tw_s8(isa);
            let tw = [
                isa.combine_f32x4(l0, h0),
                isa.combine_f32x4(l1, h1),
                isa.combine_f32x4(l2, h2),
                isa.combine_f32x4(l3, h3),
                isa.combine_f32x4(l4, h4),
                isa.combine_f32x4(l5, h5),
            ];
            stage_hoist1_half_aosoa::<I, I::F32x8, 8, INVERSE>(
                isa, q0_a, q1_a, q2_a, q3_a, dst_lo, tw,
            );
            stage_hoist1_half_aosoa::<I, I::F32x8, 8, INVERSE>(
                isa, q0_b, q1_b, q2_b, q3_b, dst_hi, tw,
            );
        }
        _ => {
            // Spill-free, unified `stage_blocks_half_aosoa` (`KB = 1`, 1 twiddle stream).
            stage_blocks_half_aosoa::<I, V, W, INVERSE>(isa, q0_a, q1_a, q2_a, q3_a, dst_lo, s);
            stage_blocks_half_aosoa::<I, V, W, INVERSE>(isa, q0_b, q1_b, q2_b, q3_b, dst_hi, s);
        }
    }
}
