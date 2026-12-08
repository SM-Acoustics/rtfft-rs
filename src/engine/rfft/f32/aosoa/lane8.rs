// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-8 (`f32x8<S>`, 64 B packets) implementation and `s == 4` specialization (isolated from
//! the production AoSoA-4 path).

use super::vec::{AosoaVec, r4_bfly, rows, rows_mut, st2};
#[cfg(feature = "compact-fft-rom")]
use crate::dsp::tables::load_w1_f32x8;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::dsp::tables::tw_r4_pkts;
#[cfg(not(feature = "compact-fft-rom"))]
use fearless_simd::f32x4;
use fearless_simd::{Simd, f32x8, prelude::*};

impl<S: Simd> AosoaVec<S, 8> for f32x8<S> {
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
    fn ld_tw(simd: S, tw: &[[f32; 24]; 2]) -> [Self; 6] {
        let [a, b] = tw;
        let v = |o: usize| {
            f32x4::from_slice(simd, &a[o..o + 4]).combine(f32x4::from_slice(simd, &b[o..o + 4]))
        };
        [v(0), v(4), v(8), v(12), v(16), v(20)]
    }

    #[cfg(feature = "compact-fft-rom")]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld_w1(simd: S, stage_s: usize, k: usize) -> (Self, Self) {
        load_w1_f32x8(simd, stage_s, k)
    }

    /// 128-bit `interleave` on split halves (avoids `interleave_f32x8`'s 2x `vperm2f128`).
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn st_interleave(re: Self, im: Self, dst: &mut [[f32; 8]; 2]) {
        let (rl, rh) = re.split();
        let (il, ih) = im.split();
        let (a, b) = rl.interleave(il);
        let (c, d) = rh.interleave(ih);
        st2(&mut dst[0], a, b);
        st2(&mut dst[1], c, d);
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
pub(crate) fn stage_s4_half_aosoa8<S: Simd, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    tw: [f32x8<S>; 6],
) {
    let [c1, s1, c2, s2, c3, s3] = tw;
    for (((p0, p1), (p2, p3)), out) in rows::<8, 2>(q0)
        .iter()
        .zip(rows::<8, 2>(q1).iter())
        .zip(rows::<8, 2>(q2).iter().zip(rows::<8, 2>(q3).iter()))
        .zip(rows_mut::<8, 8>(dst).iter_mut())
    {
        let (r0, i0) = f32x8::ld_pkt(simd, p0);
        let (r1, i1) = f32x8::ld_pkt(simd, p1);
        let (r2, i2) = f32x8::ld_pkt(simd, p2);
        let (r3, i3) = f32x8::ld_pkt(simd, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, INVERSE
        );
        let (y0r, y0i, y1r, y1i) = (y0r.split(), y0i.split(), y1r.split(), y1i.split());
        let (y2r, y2i, y3r, y3i) = (y2r.split(), y2i.split(), y3r.split(), y3i.split());
        // Block `2p` (low halves) -> packets 0-1; block `2p + 1` (high halves) -> packets 2-3.
        st2(&mut out[0], y0r.0, y1r.0);
        st2(&mut out[1], y0i.0, y1i.0);
        st2(&mut out[2], y2r.0, y3r.0);
        st2(&mut out[3], y2i.0, y3i.0);
        st2(&mut out[4], y0r.1, y1r.1);
        st2(&mut out[5], y0i.1, y1i.1);
        st2(&mut out[6], y2r.1, y3r.1);
        st2(&mut out[7], y2i.1, y3i.1);
    }
}
