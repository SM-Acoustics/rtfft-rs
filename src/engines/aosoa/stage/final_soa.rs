// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Final AoSoA-`W` Stockham Radix-4 stage with fused split-complex `(out_re, out_im)` output.

use super::super::vec::{AosoaVec, compute_w3};
use super::store_soa::{cells, final_soa_small, store_r4_soa};
use crate::simd::prelude::*;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::split::lockstep4;
use crate::split::{parts, parts_mut};
use crate::split::{split4, split4_mut};

/// Packed-ROM final stage: one twiddle packet per cell.
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_soa_packed<I: Isa, V: AosoaVec<I, W>, const W: usize, const INV: bool>(
    isa: I,
    q: [&[f32]; 4],
    r: [&mut [f32]; 4],
    i: [&mut [f32]; 4],
    tw: &[V::Tw],
) {
    for (cell, tw_p) in cells::<W>(q, r, i).zip(tw) {
        store_r4_soa::<I, V, W, INV>(isa, cell, V::ld_tw(isa, tw_p));
    }
}

/// Compact-ROM final half (`0..h` or `h..s`), `W^1`/`W^2` loaded and `W^3` synthesised per cell.
#[cfg(feature = "compact-fft-rom")]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_soa_compact_half<
    I: Isa,
    V: AosoaVec<I, W>,
    const W: usize,
    const SECOND_HALF: bool,
    const INV: bool,
>(
    isa: I,
    q: [&[f32]; 4],
    r: [&mut [f32]; 4],
    i: [&mut [f32]; 4],
    s: usize,
    h: usize,
) {
    for (idx, cell) in cells::<W>(q, r, i).take(h / W).enumerate() {
        let off = idx * W;
        let (c1, s1) = V::ld_w1(isa, s, if !SECOND_HALF { off } else { h + off });
        let (c2b, s2b) = V::ld_w1(isa, h, off);
        let (c2, s2) = if !SECOND_HALF {
            (c2b, s2b)
        } else {
            (-s2b, c2b)
        };
        let (c3, s3) = compute_w3!(c1, s1, c2, s2);
        store_r4_soa::<I, V, W, INV>(isa, cell, [c1, s1, c2, s2, c3, s3]);
    }
}

/// Large-stage final half: `tw = [cos1, sin1, cos2, sin2]` streams of `W^1` and `W^2`.
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_soa_w1_half<
    I: Isa,
    V: AosoaVec<I, W>,
    const W: usize,
    const SECOND_HALF: bool,
    const INV: bool,
>(
    isa: I,
    q: [&[f32]; 4],
    r: [&mut [f32]; 4],
    i: [&mut [f32]; 4],
    tw: [&[f32]; 4],
    h: usize,
) {
    let tw = lockstep4(tw.map(|t| t.as_chunks::<W>().0.iter()));
    for (cell, [c1s, s1s, c2s, s2s]) in cells::<W>(q, r, i).zip(tw).take(h / W) {
        let (c1, s1) = (V::from_slice(isa, c1s), V::from_slice(isa, s1s));
        let (c2b, s2b) = (V::from_slice(isa, c2s), V::from_slice(isa, s2s));
        let (c2, s2) = if !SECOND_HALF {
            (c2b, s2b)
        } else {
            (-s2b, c2b)
        };
        let (c3, s3) = compute_w3!(c1, s1, c2, s2);
        store_r4_soa::<I, V, W, INV>(isa, cell, [c1, s1, c2, s2, c3, s3]);
    }
}

/// Final Stockham Radix-4 stage reading AoSoA-`W` `(src_lo, src_hi)` and writing split-complex
/// `(out_re, out_im)` (`4 * 4 <= n <= 16384`). Buffers shorter than `n` leave the output
/// untouched (the plans reject them first).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_final_soa_aosoa<
    I: Isa,
    V: AosoaVec<I, W>,
    const W: usize,
    const INV: bool,
>(
    isa: I,
    src_lo: &[f32],
    src_hi: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    n: usize,
) {
    let s = n >> 2;
    let (Some([q0, q1]), Some([q2, q3]), Some(r), Some(i)) = (
        parts::<_, 2>(src_lo, 2 * s),
        parts::<_, 2>(src_hi, 2 * s),
        parts_mut::<_, 4>(out_re, s),
        parts_mut::<_, 4>(out_im, s),
    ) else {
        return;
    };
    let q = [q0, q1, q2, q3];

    if s == 4 || (s == 8 && W == 4) {
        final_soa_small::<I, INV>(isa, q, r, i, s);
        return;
    }

    let h = s >> 1;
    #[cfg(not(feature = "compact-fft-rom"))]
    if s <= 2048 {
        final_soa_packed::<I, V, W, INV>(isa, q, r, i, V::tw_pkts(s));
    } else {
        let (cos1, sin1) = crate::tables::tw_w1_slices(s);
        let (cos2, sin2) = crate::tables::tw_w1_slices(h);
        let (Some((qa, qb)), Some((ra, rb)), Some((ia, ib)), Some((c1a, c1b)), Some((s1a, s1b))) = (
            split4(q, s),
            split4_mut(r, h),
            split4_mut(i, h),
            cos1.split_at_checked(h),
            sin1.split_at_checked(h),
        ) else {
            return;
        };
        final_soa_w1_half::<I, V, W, false, INV>(isa, qa, ra, ia, [c1a, s1a, cos2, sin2], h);
        final_soa_w1_half::<I, V, W, true, INV>(isa, qb, rb, ib, [c1b, s1b, cos2, sin2], h);
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let (Some((qa, qb)), Some((ra, rb)), Some((ia, ib))) =
            (split4(q, s), split4_mut(r, h), split4_mut(i, h))
        else {
            return;
        };
        final_soa_compact_half::<I, V, W, false, INV>(isa, qa, ra, ia, s, h);
        final_soa_compact_half::<I, V, W, true, INV>(isa, qb, rb, ib, s, h);
    }
}
