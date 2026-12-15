// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-4 (`I::F32x4`, 32 B packets) implementation, 4x4 transpose, hoisted twiddles, and
//! `s == 8` specialization.

use super::vec::{AosoaVec, compute_w3, r4_bfly};
use crate::simd::prelude::*;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::tables::tw_r4_pkts;
use crate::tables::{FRAC_1_SQRT_2_F32, load_w1_f32x4};

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn transpose_4x4<I: Isa>(v: [I::F32x4; 4]) -> [I::F32x4; 4] {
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

impl<I: Isa> AosoaVec<I, 4> for I::F32x4 {
    #[cfg(not(feature = "compact-fft-rom"))]
    type Tw = [f32; 24];
    #[cfg(feature = "compact-fft-rom")]
    type Tw = ();

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn tw_pkts(stage_s: usize) -> &'static [Self::Tw] {
        #[cfg(not(feature = "compact-fft-rom"))]
        return tw_r4_pkts(stage_s);
        #[cfg(feature = "compact-fft-rom")]
        {
            let _ = stage_s;
            &[]
        }
    }

    #[cfg(not(feature = "compact-fft-rom"))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld_tw(isa: I, tw: &[f32; 24]) -> [Self; 6] {
        [
            I::F32x4::from_slice(isa, &tw[0..4]),
            I::F32x4::from_slice(isa, &tw[4..8]),
            I::F32x4::from_slice(isa, &tw[8..12]),
            I::F32x4::from_slice(isa, &tw[12..16]),
            I::F32x4::from_slice(isa, &tw[16..20]),
            I::F32x4::from_slice(isa, &tw[20..24]),
        ]
    }

    #[cfg(feature = "compact-fft-rom")]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld_w1(isa: I, stage_s: usize, k: usize) -> (Self, Self) {
        load_w1_f32x4(isa, stage_s, k)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn st_interleave(_isa: I, re: Self, im: Self, dst: &mut [[f32; 4]; 2]) {
        let (l, h) = re.interleave(im);
        l.st_pkt(h, dst);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn slide_next(self, b: Self) -> Self {
        self.slide::<1>(b)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn slide_prev(self, b: Self) -> Self {
        self.slide::<3>(b)
    }
}

/// Hoisted twiddles of the `s == 4` stage (`k = 0..4`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn tw_s4<I: Isa>(isa: I) -> [I::F32x4; 6] {
    let (c1, s1) = load_w1_f32x4(isa, 4, 0);
    let sq = FRAC_1_SQRT_2_F32;
    let c2 = I::F32x4::from_slice(isa, &[1.0f32, sq, 0.0, -sq]);
    let s2 = I::F32x4::from_slice(isa, &[0.0f32, sq, 1.0, sq]);
    let (c3, s3) = compute_w3!(c1, s1, c2, s2);
    [c1, s1, c2, s2, c3, s3]
}

/// Hoisted twiddles of the `s == 8` stage as 4-lane halves (`k = 0..4`, `k = 4..8`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn tw_s8<I: Isa>(isa: I) -> [[I::F32x4; 6]; 2] {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let tw = tw_r4_pkts(8);
        [
            <I::F32x4 as AosoaVec<I, 4>>::ld_tw(isa, &tw[0]),
            <I::F32x4 as AosoaVec<I, 4>>::ld_tw(isa, &tw[1]),
        ]
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let (c1_lo, s1_lo) = load_w1_f32x4(isa, 8, 0);
        let (c1_hi, s1_hi) = load_w1_f32x4(isa, 8, 4);
        let (c2_lo, s2_lo) = load_w1_f32x4(isa, 4, 0);
        let (c2_hi, s2_hi) = (-s2_lo, c2_lo);
        let (c3_lo, s3_lo) = compute_w3!(c1_lo, s1_lo, c2_lo, s2_lo);
        let (c3_hi, s3_hi) = compute_w3!(c1_hi, s1_hi, c2_hi, s2_hi);
        [
            [c1_lo, s1_lo, c2_lo, s2_lo, c3_lo, s3_lo],
            [c1_hi, s1_hi, c2_hi, s2_hi, c3_hi, s3_hi],
        ]
    }
}

/// Register-hoisted AoSoA-4 Stockham Radix-4 stage for `s == 8` (2 sequential passes: lo then hi).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stage_s8_half_aosoa4<I: Isa, const INVERSE: bool>(
    isa: I,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    tw: [[I::F32x4; 6]; 2],
) {
    let [
        [c1_lo, s1_lo, c2_lo, s2_lo, c3_lo, s3_lo],
        [c1_hi, s1_hi, c2_hi, s2_hi, c3_hi, s3_hi],
    ] = tw;
    for (((p0, p1), (p2, p3)), out) in q0
        .as_chunks::<16>()
        .0
        .iter()
        .zip(q1.as_chunks::<16>().0.iter())
        .zip(
            q2.as_chunks::<16>()
                .0
                .iter()
                .zip(q3.as_chunks::<16>().0.iter()),
        )
        .zip(dst.as_chunks_mut::<64>().0.iter_mut())
    {
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            I::F32x4::from_slice(isa, &p0[0..4]),
            I::F32x4::from_slice(isa, &p0[4..8]),
            I::F32x4::from_slice(isa, &p1[0..4]),
            I::F32x4::from_slice(isa, &p1[4..8]),
            I::F32x4::from_slice(isa, &p2[0..4]),
            I::F32x4::from_slice(isa, &p2[4..8]),
            I::F32x4::from_slice(isa, &p3[0..4]),
            I::F32x4::from_slice(isa, &p3[4..8]),
            c1_lo,
            s1_lo,
            c2_lo,
            s2_lo,
            c3_lo,
            s3_lo,
            INVERSE
        );
        y0r.store_slice(&mut out[0..4]);
        y0i.store_slice(&mut out[4..8]);
        y1r.store_slice(&mut out[16..20]);
        y1i.store_slice(&mut out[20..24]);
        y2r.store_slice(&mut out[32..36]);
        y2i.store_slice(&mut out[36..40]);
        y3r.store_slice(&mut out[48..52]);
        y3i.store_slice(&mut out[52..56]);
    }
    for (((p0, p1), (p2, p3)), out) in q0
        .as_chunks::<16>()
        .0
        .iter()
        .zip(q1.as_chunks::<16>().0.iter())
        .zip(
            q2.as_chunks::<16>()
                .0
                .iter()
                .zip(q3.as_chunks::<16>().0.iter()),
        )
        .zip(dst.as_chunks_mut::<64>().0.iter_mut())
    {
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            I::F32x4::from_slice(isa, &p0[8..12]),
            I::F32x4::from_slice(isa, &p0[12..16]),
            I::F32x4::from_slice(isa, &p1[8..12]),
            I::F32x4::from_slice(isa, &p1[12..16]),
            I::F32x4::from_slice(isa, &p2[8..12]),
            I::F32x4::from_slice(isa, &p2[12..16]),
            I::F32x4::from_slice(isa, &p3[8..12]),
            I::F32x4::from_slice(isa, &p3[12..16]),
            c1_hi,
            s1_hi,
            c2_hi,
            s2_hi,
            c3_hi,
            s3_hi,
            INVERSE
        );
        y0r.store_slice(&mut out[8..12]);
        y0i.store_slice(&mut out[12..16]);
        y1r.store_slice(&mut out[24..28]);
        y1i.store_slice(&mut out[28..32]);
        y2r.store_slice(&mut out[40..44]);
        y2i.store_slice(&mut out[44..48]);
        y3r.store_slice(&mut out[56..60]);
        y3i.store_slice(&mut out[60..64]);
    }
}
