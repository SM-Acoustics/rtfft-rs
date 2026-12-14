// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Register-hoisted wide SoA Stockham Radix-4 stages for `s == 4` and `s == 8`.

use super::{compute_w3_vec, radix4_butterfly_vec};
use crate::simd::prelude::*;
use crate::tables::{FRAC_1_SQRT_2_F32, load_w1_f32x4};

/// Register-hoisted Stockham Radix-4 stage for `s == 4` (zero twiddle loads in loop).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stockham_r4_s4_simd<I: Isa, const INVERSE: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let qs = m / 4;
    let (c1, s1) = load_w1_f32x4(isa, 4, 0);
    let sq = FRAC_1_SQRT_2_F32;
    let c2 = I::F32x4::from_slice(isa, &[1.0f32, sq, 0.0, -sq]);
    let s2 = I::F32x4::from_slice(isa, &[0.0f32, sq, 1.0, sq]);
    let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sr1.as_chunks::<4>().0.iter())
        .zip(
            sr2.as_chunks::<4>()
                .0
                .iter()
                .zip(sr3.as_chunks::<4>().0.iter()),
        )
        .zip(
            si0.as_chunks::<4>()
                .0
                .iter()
                .zip(si1.as_chunks::<4>().0.iter())
                .zip(
                    si2.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(si3.as_chunks::<4>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut()),
        )
    {
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            I::F32x4::from_slice(isa, r0_k),
            I::F32x4::from_slice(isa, i0_k),
            I::F32x4::from_slice(isa, r1_k),
            I::F32x4::from_slice(isa, i1_k),
            I::F32x4::from_slice(isa, r2_k),
            I::F32x4::from_slice(isa, i2_k),
            I::F32x4::from_slice(isa, r3_k),
            I::F32x4::from_slice(isa, i3_k),
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
            INVERSE
        );
        y0r.store_slice(&mut dr_k[0..4]);
        y1r.store_slice(&mut dr_k[4..8]);
        y2r.store_slice(&mut dr_k[8..12]);
        y3r.store_slice(&mut dr_k[12..16]);
        y0i.store_slice(&mut di_k[0..4]);
        y1i.store_slice(&mut di_k[4..8]);
        y2i.store_slice(&mut di_k[8..12]);
        y3i.store_slice(&mut di_k[12..16]);
    }
}

/// Register-hoisted Stockham Radix-4 stage for `s == 8`.
///
/// On 8/16-lane targets (AVX2/AVX-512), uses a single `f32x8` butterfly per block.
/// On 4-lane targets (NEON/SSE/WASM), processes tiles of 4 blocks (`lo` half then `hi` half)
/// when `q >= 4` so only 6 twiddle vectors stay live at once, eliminating NEON register spills.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stockham_r4_s8_simd<I: Isa, const INVERSE: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let qs = m / 4;
    let (c1_lo, s1_lo) = load_w1_f32x4(isa, 8, 0);
    let (c1_hi, s1_hi) = load_w1_f32x4(isa, 8, 4);
    let (c2_lo, s2_lo) = load_w1_f32x4(isa, 4, 0);
    let c2_hi = -s2_lo;
    let s2_hi = c2_lo;

    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    if I::F32::LANES >= 8 {
        let c1 = isa.combine_f32x4(c1_lo, c1_hi);
        let s1 = isa.combine_f32x4(s1_lo, s1_hi);
        let c2 = isa.combine_f32x4(c2_lo, c2_hi);
        let s2 = isa.combine_f32x4(s2_lo, s2_hi);
        let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(sr1.as_chunks::<8>().0.iter())
            .zip(
                sr2.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<8>().0.iter()),
            )
            .zip(
                si0.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<8>().0.iter())
                    .zip(
                        si2.as_chunks::<8>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<8>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                I::F32x8::from_slice(isa, r0_k),
                I::F32x8::from_slice(isa, i0_k),
                I::F32x8::from_slice(isa, r1_k),
                I::F32x8::from_slice(isa, i1_k),
                I::F32x8::from_slice(isa, r2_k),
                I::F32x8::from_slice(isa, i2_k),
                I::F32x8::from_slice(isa, r3_k),
                I::F32x8::from_slice(isa, i3_k),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                INVERSE
            );
            y0r.store_slice(&mut dr_k[0..8]);
            y1r.store_slice(&mut dr_k[8..16]);
            y2r.store_slice(&mut dr_k[16..24]);
            y3r.store_slice(&mut dr_k[24..32]);
            y0i.store_slice(&mut di_k[0..8]);
            y1i.store_slice(&mut di_k[8..16]);
            y2i.store_slice(&mut di_k[16..24]);
            y3i.store_slice(&mut di_k[24..32]);
        }
        return;
    }

    // Pass 1 (lanes 0..4): only 6 twiddle vectors live -> zero NEON vector spills.
    {
        let (c3_lo, s3_lo) = compute_w3_vec!(c1_lo, s1_lo, c2_lo, s2_lo);
        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(sr1.as_chunks::<8>().0.iter())
            .zip(
                sr2.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<8>().0.iter()),
            )
            .zip(
                si0.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<8>().0.iter())
                    .zip(
                        si2.as_chunks::<8>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<8>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                I::F32x4::from_slice(isa, &r0_k[..4]),
                I::F32x4::from_slice(isa, &i0_k[..4]),
                I::F32x4::from_slice(isa, &r1_k[..4]),
                I::F32x4::from_slice(isa, &i1_k[..4]),
                I::F32x4::from_slice(isa, &r2_k[..4]),
                I::F32x4::from_slice(isa, &i2_k[..4]),
                I::F32x4::from_slice(isa, &r3_k[..4]),
                I::F32x4::from_slice(isa, &i3_k[..4]),
                c1_lo,
                s1_lo,
                c2_lo,
                s2_lo,
                c3_lo,
                s3_lo,
                INVERSE
            );
            y0r.store_slice(&mut dr_k[0..4]);
            y1r.store_slice(&mut dr_k[8..12]);
            y2r.store_slice(&mut dr_k[16..20]);
            y3r.store_slice(&mut dr_k[24..28]);
            y0i.store_slice(&mut di_k[0..4]);
            y1i.store_slice(&mut di_k[8..12]);
            y2i.store_slice(&mut di_k[16..20]);
            y3i.store_slice(&mut di_k[24..28]);
        }
    }

    // Pass 2 (lanes 4..8): separate loop so lo/hi twiddles never compete for NEON registers.
    {
        let (c3_hi, s3_hi) = compute_w3_vec!(c1_hi, s1_hi, c2_hi, s2_hi);
        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(sr1.as_chunks::<8>().0.iter())
            .zip(
                sr2.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<8>().0.iter()),
            )
            .zip(
                si0.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<8>().0.iter())
                    .zip(
                        si2.as_chunks::<8>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<8>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                I::F32x4::from_slice(isa, &r0_k[4..8]),
                I::F32x4::from_slice(isa, &i0_k[4..8]),
                I::F32x4::from_slice(isa, &r1_k[4..8]),
                I::F32x4::from_slice(isa, &i1_k[4..8]),
                I::F32x4::from_slice(isa, &r2_k[4..8]),
                I::F32x4::from_slice(isa, &i2_k[4..8]),
                I::F32x4::from_slice(isa, &r3_k[4..8]),
                I::F32x4::from_slice(isa, &i3_k[4..8]),
                c1_hi,
                s1_hi,
                c2_hi,
                s2_hi,
                c3_hi,
                s3_hi,
                INVERSE
            );
            y0r.store_slice(&mut dr_k[4..8]);
            y1r.store_slice(&mut dr_k[12..16]);
            y2r.store_slice(&mut dr_k[20..24]);
            y3r.store_slice(&mut dr_k[28..32]);
            y0i.store_slice(&mut di_k[4..8]);
            y1i.store_slice(&mut di_k[12..16]);
            y2i.store_slice(&mut di_k[20..24]);
            y3i.store_slice(&mut di_k[28..32]);
        }
    }
}
