// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Final wide SoA inverse Stockham Radix-4 stage with fused split-complex -> interleaved output.

use super::{compute_w3_vec, radix4_butterfly_vec};
#[cfg(feature = "compact-fft-rom")]
use crate::dsp::tables::load_w1_vec;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::dsp::tables::tw_w1_slices;
use crate::dsp::tables::{load_w1_f32x4, load_w1_f32x8};
use crate::engine::rfft::f32::scalar::stockham_r4_final_inv_interleave_scalar;
use fearless_simd::{Simd, f32x8, prelude::*};

/// Processes one half (`0..h` or `h..s`) of the final inverse Stockham Radix-4 stage with fused
/// split-complex -> interleaved real output using `chunks_exact` for bounds-check elision.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stockham_r4_final_inv_half_simd<S: Simd, const SECOND_HALF: bool>(
    simd: S,
    sr0: &[f32],
    sr1: &[f32],
    sr2: &[f32],
    sr3: &[f32],
    si0: &[f32],
    si1: &[f32],
    si2: &[f32],
    si3: &[f32],
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    s: usize,
    h: usize,
) {
    let lanes = S::f32s::LEN;
    let out_chunk = 2 * lanes;

    let r_iter = sr0[..h]
        .chunks_exact(lanes)
        .zip(sr1[..h].chunks_exact(lanes))
        .zip(
            sr2[..h]
                .chunks_exact(lanes)
                .zip(sr3[..h].chunks_exact(lanes)),
        );
    let i_iter = si0[..h]
        .chunks_exact(lanes)
        .zip(si1[..h].chunks_exact(lanes))
        .zip(
            si2[..h]
                .chunks_exact(lanes)
                .zip(si3[..h].chunks_exact(lanes)),
        );
    let o_iter = o0[..2 * h]
        .chunks_exact_mut(out_chunk)
        .zip(o1[..2 * h].chunks_exact_mut(out_chunk))
        .zip(
            o2[..2 * h]
                .chunks_exact_mut(out_chunk)
                .zip(o3[..2 * h].chunks_exact_mut(out_chunk)),
        );

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (w1c_all, w1s_all) = tw_w1_slices(s);
        let (w1c, w1s) = if !SECOND_HALF {
            (&w1c_all[..h], &w1s_all[..h])
        } else {
            (&w1c_all[h..s], &w1s_all[h..s])
        };
        let (w2c, w2s) = tw_w1_slices(h);
        let tw_iter = w1c
            .chunks_exact(lanes)
            .zip(w1s.chunks_exact(lanes))
            .zip(w2c.chunks_exact(lanes).zip(w2s.chunks_exact(lanes)));

        for (
            (
                (((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))),
                ((o0_s, o1_s), (o2_s, o3_s)),
            ),
            ((w1c_s, w1s_s), (w2c_s, w2s_s)),
        ) in r_iter.zip(i_iter).zip(o_iter).zip(tw_iter)
        {
            let c1 = S::f32s::from_slice(simd, w1c_s);
            let s1 = S::f32s::from_slice(simd, w1s_s);
            let c2_base = S::f32s::from_slice(simd, w2c_s);
            let s2_base = S::f32s::from_slice(simd, w2s_s);
            let (c2, s2) = if !SECOND_HALF {
                (c2_base, s2_base)
            } else {
                (-s2_base, c2_base)
            };
            let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                S::f32s::from_slice(simd, r0_s),
                S::f32s::from_slice(simd, i0_s),
                S::f32s::from_slice(simd, r1_s),
                S::f32s::from_slice(simd, i1_s),
                S::f32s::from_slice(simd, r2_s),
                S::f32s::from_slice(simd, i2_s),
                S::f32s::from_slice(simd, r3_s),
                S::f32s::from_slice(simd, i3_s),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                true
            );
            let (l0, h0) = y0r.interleave(y0i);
            let (l1, h1) = y1r.interleave(y1i);
            let (l2, h2) = y2r.interleave(y2i);
            let (l3, h3) = y3r.interleave(y3i);
            let (o0_lo, o0_hi) = o0_s.split_at_mut(lanes);
            let (o1_lo, o1_hi) = o1_s.split_at_mut(lanes);
            let (o2_lo, o2_hi) = o2_s.split_at_mut(lanes);
            let (o3_lo, o3_hi) = o3_s.split_at_mut(lanes);
            l0.store_slice(o0_lo);
            h0.store_slice(o0_hi);
            l1.store_slice(o1_lo);
            h1.store_slice(o1_hi);
            l2.store_slice(o2_lo);
            h2.store_slice(o2_hi);
            l3.store_slice(o3_lo);
            h3.store_slice(o3_hi);
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (
            idx,
            (
                (((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))),
                ((o0_s, o1_s), (o2_s, o3_s)),
            ),
        ) in r_iter.zip(i_iter).zip(o_iter).enumerate()
        {
            let off = idx * lanes;
            let (c1, s1) = load_w1_vec(simd, s, if !SECOND_HALF { off } else { h + off });
            let (c2_base, s2_base) = load_w1_vec(simd, h, off);
            let (c2, s2) = if !SECOND_HALF {
                (c2_base, s2_base)
            } else {
                (-s2_base, c2_base)
            };
            let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                S::f32s::from_slice(simd, r0_s),
                S::f32s::from_slice(simd, i0_s),
                S::f32s::from_slice(simd, r1_s),
                S::f32s::from_slice(simd, i1_s),
                S::f32s::from_slice(simd, r2_s),
                S::f32s::from_slice(simd, i2_s),
                S::f32s::from_slice(simd, r3_s),
                S::f32s::from_slice(simd, i3_s),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                true
            );
            let (l0, h0) = y0r.interleave(y0i);
            let (l1, h1) = y1r.interleave(y1i);
            let (l2, h2) = y2r.interleave(y2i);
            let (l3, h3) = y3r.interleave(y3i);
            let (o0_lo, o0_hi) = o0_s.split_at_mut(lanes);
            let (o1_lo, o1_hi) = o1_s.split_at_mut(lanes);
            let (o2_lo, o2_hi) = o2_s.split_at_mut(lanes);
            let (o3_lo, o3_hi) = o3_s.split_at_mut(lanes);
            l0.store_slice(o0_lo);
            h0.store_slice(o0_hi);
            l1.store_slice(o1_lo);
            h1.store_slice(o1_hi);
            l2.store_slice(o2_lo);
            h2.store_slice(o2_hi);
            l3.store_slice(o3_lo);
            h3.store_slice(o3_hi);
        }
    }
}

/// Final SIMD inverse Stockham Radix-4 stage (`q == 1`, `s == m / 4 >= 8`), fusing
/// split-complex -> interleaved real output directly into `time_out[..2*m]`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_final_inv_interleave_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let h = s / 2;
    let lanes = S::f32s::LEN;

    let (sr0, rest) = src_re[..m].split_at(s);
    let (sr1, rest) = rest.split_at(s);
    let (sr2, sr3) = rest.split_at(s);
    let (si0, rest) = src_im[..m].split_at(s);
    let (si1, rest) = rest.split_at(s);
    let (si2, si3) = rest.split_at(s);

    let s2_out = 2 * s;
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2_out);
    let (o1, rest) = rest.split_at_mut(s2_out);
    let (o2, o3) = rest.split_at_mut(s2_out);

    if s == 8 && lanes >= 8 {
        let (c1_lo, s1_lo) = load_w1_f32x4(simd, 8, 0);
        let (c1_hi, s1_hi) = load_w1_f32x4(simd, 8, 4);
        let (c2_lo, s2_lo) = load_w1_f32x4(simd, 4, 0);
        let c1 = c1_lo.combine(c1_hi);
        let s1 = s1_lo.combine(s1_hi);
        let c2 = c2_lo.combine(-s2_lo);
        let s2 = s2_lo.combine(c2_lo);
        let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, sr0),
            f32x8::from_slice(simd, si0),
            f32x8::from_slice(simd, sr1),
            f32x8::from_slice(simd, si1),
            f32x8::from_slice(simd, sr2),
            f32x8::from_slice(simd, si2),
            f32x8::from_slice(simd, sr3),
            f32x8::from_slice(simd, si3),
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[..8]);
        h0.store_slice(&mut o0[8..16]);
        l1.store_slice(&mut o1[..8]);
        h1.store_slice(&mut o1[8..16]);
        l2.store_slice(&mut o2[..8]);
        h2.store_slice(&mut o2[8..16]);
        l3.store_slice(&mut o3[..8]);
        h3.store_slice(&mut o3[8..16]);
        return;
    }

    if h == 8 && lanes > 8 {
        let (c1_lo, s1_lo) = load_w1_f32x8(simd, 16, 0);
        let (c1_hi, s1_hi) = load_w1_f32x8(simd, 16, 8);
        let (c2_lo, s2_lo) = load_w1_f32x8(simd, 8, 0);
        let (c2_hi, s2_hi) = (-s2_lo, c2_lo);
        let (c3_lo, s3_lo) = compute_w3_vec!(c1_lo, s1_lo, c2_lo, s2_lo);
        let (c3_hi, s3_hi) = compute_w3_vec!(c1_hi, s1_hi, c2_hi, s2_hi);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, &sr0[..8]),
            f32x8::from_slice(simd, &si0[..8]),
            f32x8::from_slice(simd, &sr1[..8]),
            f32x8::from_slice(simd, &si1[..8]),
            f32x8::from_slice(simd, &sr2[..8]),
            f32x8::from_slice(simd, &si2[..8]),
            f32x8::from_slice(simd, &sr3[..8]),
            f32x8::from_slice(simd, &si3[..8]),
            c1_lo,
            s1_lo,
            c2_lo,
            s2_lo,
            c3_lo,
            s3_lo,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[0..8]);
        h0.store_slice(&mut o0[8..16]);
        l1.store_slice(&mut o1[0..8]);
        h1.store_slice(&mut o1[8..16]);
        l2.store_slice(&mut o2[0..8]);
        h2.store_slice(&mut o2[8..16]);
        l3.store_slice(&mut o3[0..8]);
        h3.store_slice(&mut o3[8..16]);

        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, &sr0[8..16]),
            f32x8::from_slice(simd, &si0[8..16]),
            f32x8::from_slice(simd, &sr1[8..16]),
            f32x8::from_slice(simd, &si1[8..16]),
            f32x8::from_slice(simd, &sr2[8..16]),
            f32x8::from_slice(simd, &si2[8..16]),
            f32x8::from_slice(simd, &sr3[8..16]),
            f32x8::from_slice(simd, &si3[8..16]),
            c1_hi,
            s1_hi,
            c2_hi,
            s2_hi,
            c3_hi,
            s3_hi,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[16..24]);
        h0.store_slice(&mut o0[24..32]);
        l1.store_slice(&mut o1[16..24]);
        h1.store_slice(&mut o1[24..32]);
        l2.store_slice(&mut o2[16..24]);
        h2.store_slice(&mut o2[24..32]);
        l3.store_slice(&mut o3[16..24]);
        h3.store_slice(&mut o3[24..32]);
        return;
    }

    if h < lanes || !h.is_multiple_of(lanes) || lanes > 16 {
        stockham_r4_final_inv_interleave_scalar(src_re, src_im, time_out, m);
        return;
    }

    let (o0_a, o0_b) = o0.split_at_mut(2 * h);
    let (o1_a, o1_b) = o1.split_at_mut(2 * h);
    let (o2_a, o2_b) = o2.split_at_mut(2 * h);
    let (o3_a, o3_b) = o3.split_at_mut(2 * h);

    stockham_r4_final_inv_half_simd::<S, false>(
        simd,
        &sr0[..h],
        &sr1[..h],
        &sr2[..h],
        &sr3[..h],
        &si0[..h],
        &si1[..h],
        &si2[..h],
        &si3[..h],
        o0_a,
        o1_a,
        o2_a,
        o3_a,
        s,
        h,
    );
    stockham_r4_final_inv_half_simd::<S, true>(
        simd,
        &sr0[h..s],
        &sr1[h..s],
        &sr2[h..s],
        &sr3[h..s],
        &si0[h..s],
        &si1[h..s],
        &si2[h..s],
        &si3[h..s],
        o0_b,
        o1_b,
        o2_b,
        o3_b,
        s,
        h,
    );
}
