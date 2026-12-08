// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` Stockham Radix-4 stage kernels (`stage_hoist1`, `stage_full_packed`,
//! `stage_half_compact`, and `stockham_r4_stage_aosoa`).

mod final_inv;
mod final_soa;
mod store_soa;

pub(super) use crate::engine::rfft::f32::aosoa::stage::final_inv::stockham_r4_final_inv_interleave_aosoa;
pub(super) use crate::engine::rfft::f32::aosoa::stage::final_soa::stockham_r4_final_soa_aosoa;

use super::lane4::{stage_s8_half_aosoa4, tw_s4, tw_s8};
use super::lane8::stage_s4_half_aosoa8;
#[cfg(feature = "compact-fft-rom")]
use super::vec::compute_w3;
use super::vec::{AosoaVec, r4_bfly, rows, rows_mut};
use fearless_simd::{Simd, f32x4, f32x8, prelude::*};

/// Register-hoisted Stockham Radix-4 stage with one packet per block (`s == W`: AoSoA-4 `s == 4`,
/// AoSoA-8 `s == 8`): 4 input streams + 1 contiguous 4-packet output stream.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_hoist1_half_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize, const INVERSE: bool>(
    simd: S,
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
        let (r0, i0) = V::ld_pkt(simd, p0);
        let (r1, i1) = V::ld_pkt(simd, p1);
        let (r2, i2) = V::ld_pkt(simd, p2);
        let (r3, i3) = V::ld_pkt(simd, p3);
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
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_full_packed_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    d0: &mut [f32],
    d1: &mut [f32],
    d2: &mut [f32],
    d3: &mut [f32],
    tw: &[V::Tw],
) {
    let s2 = tw.len() * 2 * W;
    let in_iter = rows::<W, 2>(&q0[..s2])
        .iter()
        .zip(rows::<W, 2>(&q1[..s2]).iter())
        .zip(
            rows::<W, 2>(&q2[..s2])
                .iter()
                .zip(rows::<W, 2>(&q3[..s2]).iter()),
        );
    let out_iter = rows_mut::<W, 2>(&mut d0[..s2])
        .iter_mut()
        .zip(rows_mut::<W, 2>(&mut d1[..s2]).iter_mut())
        .zip(
            rows_mut::<W, 2>(&mut d2[..s2])
                .iter_mut()
                .zip(rows_mut::<W, 2>(&mut d3[..s2]).iter_mut()),
        );

    for ((((p0, p1), (p2, p3)), ((o0, o1), (o2, o3))), tw_p) in in_iter.zip(out_iter).zip(tw.iter())
    {
        let [c1, s1, c2, s2v, c3, s3] = V::ld_tw(simd, tw_p);
        let (r0, i0) = V::ld_pkt(simd, p0);
        let (r1, i1) = V::ld_pkt(simd, p1);
        let (r2, i2) = V::ld_pkt(simd, p2);
        let (r3, i3) = V::ld_pkt(simd, p3);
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
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_half_compact_aosoa<
    S: Simd,
    V: AosoaVec<S, W>,
    const W: usize,
    const SECOND_HALF: bool,
    const INVERSE: bool,
>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    d0: &mut [f32],
    d1: &mut [f32],
    d2: &mut [f32],
    d3: &mut [f32],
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
    let out_iter = rows_mut::<W, 2>(&mut d0[..h2])
        .iter_mut()
        .zip(rows_mut::<W, 2>(&mut d1[..h2]).iter_mut())
        .zip(
            rows_mut::<W, 2>(&mut d2[..h2])
                .iter_mut()
                .zip(rows_mut::<W, 2>(&mut d3[..h2]).iter_mut()),
        );

    for (idx, (((p0, p1), (p2, p3)), ((o0, o1), (o2, o3)))) in in_iter.zip(out_iter).enumerate() {
        let off = idx * W;
        let (c1, s1) = V::ld_w1(simd, s, if !SECOND_HALF { off } else { h + off });
        let (c2_base, s2_base) = V::ld_w1(simd, h, off);
        let (c2, s2) = if !SECOND_HALF {
            (c2_base, s2_base)
        } else {
            (-s2_base, c2_base)
        };
        let (c3, s3) = compute_w3!(c1, s1, c2, s2);

        let (r0, i0) = V::ld_pkt(simd, p0);
        let (r1, i1) = V::ld_pkt(simd, p1);
        let (r2, i2) = V::ld_pkt(simd, p2);
        let (r3, i3) = V::ld_pkt(simd, p3);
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
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_block_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    d0: &mut [f32],
    d1: &mut [f32],
    d2: &mut [f32],
    d3: &mut [f32],
    s: usize,
    tw: &[V::Tw],
) {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let _ = s;
        stage_full_packed_aosoa::<S, V, W, INVERSE>(simd, q0, q1, q2, q3, d0, d1, d2, d3, tw);
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        let _ = tw;
        let h = s / 2;
        let (h2, s2) = (s, 2 * s);
        stage_half_compact_aosoa::<S, V, W, false, INVERSE>(
            simd,
            &q0[..h2],
            &q1[..h2],
            &q2[..h2],
            &q3[..h2],
            &mut d0[..h2],
            &mut d1[..h2],
            &mut d2[..h2],
            &mut d3[..h2],
            s,
            h,
        );
        stage_half_compact_aosoa::<S, V, W, true, INVERSE>(
            simd,
            &q0[h2..s2],
            &q1[h2..s2],
            &q2[h2..s2],
            &q3[h2..s2],
            &mut d0[h2..s2],
            &mut d1[h2..s2],
            &mut d2[h2..s2],
            &mut d3[h2..s2],
            s,
            h,
        );
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_blocks_half_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    s: usize,
) {
    let s2 = 2 * s;
    let tw = V::tw_pkts(s);

    for (((r0_k, r1_k), (r2_k, r3_k)), d_k) in q0
        .chunks_exact(s2)
        .zip(q1.chunks_exact(s2))
        .zip(q2.chunks_exact(s2).zip(q3.chunks_exact(s2)))
        .zip(dst.chunks_exact_mut(4 * s2))
    {
        let (d0, rest) = d_k.split_at_mut(s2);
        let (d1, rest) = rest.split_at_mut(s2);
        let (d2, d3) = rest.split_at_mut(s2);
        stage_block_aosoa::<S, V, W, INVERSE>(simd, r0_k, r1_k, r2_k, r3_k, d0, d1, d2, d3, s, tw);
    }
}

/// General AoSoA-`W` Stockham Radix-4 stage (`s >= 4`) on `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stockham_r4_stage_aosoa<
    S: Simd,
    V: AosoaVec<S, W>,
    const W: usize,
    const INVERSE: bool,
>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
    s: usize,
) {
    let q2 = m / 2;
    let (q0, q1) = src_lo[..m].split_at(q2);
    let (q2s, q3) = src_hi[..m].split_at(q2);

    if m == 4 * s {
        let s2 = 2 * s;
        let (d0, d1) = dst_lo[..m].split_at_mut(s2);
        let (d2, d3) = dst_hi[..m].split_at_mut(s2);
        stage_block_aosoa::<S, V, W, INVERSE>(
            simd,
            q0,
            q1,
            q2s,
            q3,
            d0,
            d1,
            d2,
            d3,
            s,
            V::tw_pkts(s),
        );
        return;
    }

    let hq2 = q2 / 2;
    let (q0_a, q0_b) = q0.split_at(hq2);
    let (q1_a, q1_b) = q1.split_at(hq2);
    let (q2_a, q2_b) = q2s.split_at(hq2);
    let (q3_a, q3_b) = q3.split_at(hq2);
    let (dst_lo, dst_hi) = (&mut dst_lo[..m], &mut dst_hi[..m]);

    match (W, s) {
        (4, 4) => {
            let tw = tw_s4(simd);
            stage_hoist1_half_aosoa::<S, f32x4<S>, 4, INVERSE>(
                simd, q0_a, q1_a, q2_a, q3_a, dst_lo, tw,
            );
            stage_hoist1_half_aosoa::<S, f32x4<S>, 4, INVERSE>(
                simd, q0_b, q1_b, q2_b, q3_b, dst_hi, tw,
            );
        }
        (4, 8) => {
            let tw = tw_s8(simd);
            stage_s8_half_aosoa4::<S, INVERSE>(simd, q0_a, q1_a, q2_a, q3_a, dst_lo, tw);
            stage_s8_half_aosoa4::<S, INVERSE>(simd, q0_b, q1_b, q2_b, q3_b, dst_hi, tw);
        }
        (8, 4) => {
            let [c1, s1, c2, s2, c3, s3] = tw_s4(simd);
            let tw = [
                c1.combine(c1),
                s1.combine(s1),
                c2.combine(c2),
                s2.combine(s2),
                c3.combine(c3),
                s3.combine(s3),
            ];
            stage_s4_half_aosoa8::<S, INVERSE>(simd, q0_a, q1_a, q2_a, q3_a, dst_lo, tw);
            stage_s4_half_aosoa8::<S, INVERSE>(simd, q0_b, q1_b, q2_b, q3_b, dst_hi, tw);
        }
        (8, 8) => {
            let [[l0, l1, l2, l3, l4, l5], [h0, h1, h2, h3, h4, h5]] = tw_s8(simd);
            let tw = [
                l0.combine(h0),
                l1.combine(h1),
                l2.combine(h2),
                l3.combine(h3),
                l4.combine(h4),
                l5.combine(h5),
            ];
            stage_hoist1_half_aosoa::<S, f32x8<S>, 8, INVERSE>(
                simd, q0_a, q1_a, q2_a, q3_a, dst_lo, tw,
            );
            stage_hoist1_half_aosoa::<S, f32x8<S>, 8, INVERSE>(
                simd, q0_b, q1_b, q2_b, q3_b, dst_hi, tw,
            );
        }
        _ => {
            // Spill-free, unified `stage_blocks_half_aosoa` (`KB = 1`, 1 twiddle stream).
            stage_blocks_half_aosoa::<S, V, W, INVERSE>(simd, q0_a, q1_a, q2_a, q3_a, dst_lo, s);
            stage_blocks_half_aosoa::<S, V, W, INVERSE>(simd, q0_b, q1_b, q2_b, q3_b, dst_hi, s);
        }
    }
}
