// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-8 (`I::F32x8`, 64 B packets) implementation and `s == 4` specialization (isolated from
//! the production AoSoA-4 path).

use super::vec::{AosoaVec, r4_bfly, rows, rows_mut, st2};
use crate::simd::prelude::*;
#[cfg(feature = "compact-fft-rom")]
use crate::tables::load_w1_f32x8;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::tables::tw_r4_pkts;

impl<I: Isa> AosoaVec<I, 8> for I::F32x8 {
    #[cfg(not(feature = "compact-fft-rom"))]
    type Tw = [[f32; 24]; 2];
    #[cfg(feature = "compact-fft-rom")]
    type Tw = ();

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn tw_pkts(stage_s: usize) -> &'static [Self::Tw] {
        #[cfg(not(feature = "compact-fft-rom"))]
        return tw_r4_pkts(stage_s).as_chunks::<2>().0;
        #[cfg(feature = "compact-fft-rom")]
        {
            let _ = stage_s;
            &[]
        }
    }

    // shortcut: 2x 128-bit loads + `vinsertf128` per twiddle (0 B extra ROM); a dedicated 256-bit
    // `TW_R4_PKT_8` (+97,920 B) would allow `vfmadd231ps ymm, ymm, [mem]` folding if Zen
    // profiling shows the load ports saturated.
    #[cfg(not(feature = "compact-fft-rom"))]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld_tw(isa: I, tw: &[[f32; 24]; 2]) -> [Self; 6] {
        let [a, b] = tw;
        let v = |o: usize| {
            isa.combine_f32x4(
                I::F32x4::from_slice(isa, &a[o..o + 4]),
                I::F32x4::from_slice(isa, &b[o..o + 4]),
            )
        };
        [v(0), v(4), v(8), v(12), v(16), v(20)]
    }

    #[cfg(feature = "compact-fft-rom")]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld_w1(isa: I, stage_s: usize, k: usize) -> (Self, Self) {
        load_w1_f32x8(isa, stage_s, k)
    }

    /// 128-bit `interleave` on split halves (avoids `interleave_f32x8`'s 2x `vperm2f128`).
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn st_interleave(isa: I, re: Self, im: Self, dst: &mut [[f32; 8]; 2]) {
        let (rl, rh) = isa.split_f32x8(re);
        let (il, ih) = isa.split_f32x8(im);
        let (a, b) = rl.interleave(il);
        let (c, d) = rh.interleave(ih);
        st2::<I>(&mut dst[0], a, b);
        st2::<I>(&mut dst[1], c, d);
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn slide_next(self, b: Self) -> Self {
        self.slide::<1>(b)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn slide_prev(self, b: Self) -> Self {
        self.slide::<7>(b)
    }
}

/// AoSoA-8 Stockham Radix-4 stage for `s == 4` (half-packet blocks): lanes `0..4` are block `2p`
/// and lanes `4..8` block `2p + 1` (`k = 0..4` each), so one 256-bit butterfly covers 2 blocks
/// with duplicated twiddles; outputs are stored as 128-bit halves (0 `vperm2f128`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stage_s4_half_aosoa8<I: Isa, const INVERSE: bool>(
    isa: I,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    tw: [I::F32x8; 6],
) {
    let [c1, s1, c2, s2, c3, s3] = tw;
    for (((p0, p1), (p2, p3)), out) in rows::<8, 2>(q0)
        .iter()
        .zip(rows::<8, 2>(q1).iter())
        .zip(rows::<8, 2>(q2).iter().zip(rows::<8, 2>(q3).iter()))
        .zip(rows_mut::<8, 8>(dst).iter_mut())
    {
        let (r0, i0) = I::F32x8::ld_pkt(isa, p0);
        let (r1, i1) = I::F32x8::ld_pkt(isa, p1);
        let (r2, i2) = I::F32x8::ld_pkt(isa, p2);
        let (r3, i3) = I::F32x8::ld_pkt(isa, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, INVERSE
        );
        let (y0r, y0i, y1r, y1i) = (
            isa.split_f32x8(y0r),
            isa.split_f32x8(y0i),
            isa.split_f32x8(y1r),
            isa.split_f32x8(y1i),
        );
        let (y2r, y2i, y3r, y3i) = (
            isa.split_f32x8(y2r),
            isa.split_f32x8(y2i),
            isa.split_f32x8(y3r),
            isa.split_f32x8(y3i),
        );
        // Block `2p` (low halves) -> packets 0-1; block `2p + 1` (high halves) -> packets 2-3.
        st2::<I>(&mut out[0], y0r.0, y1r.0);
        st2::<I>(&mut out[1], y0i.0, y1i.0);
        st2::<I>(&mut out[2], y2r.0, y3r.0);
        st2::<I>(&mut out[3], y2i.0, y3i.0);
        st2::<I>(&mut out[4], y0r.1, y1r.1);
        st2::<I>(&mut out[5], y0i.1, y1i.1);
        st2::<I>(&mut out[6], y2r.1, y3r.1);
        st2::<I>(&mut out[7], y2i.1, y3i.1);
    }
}
