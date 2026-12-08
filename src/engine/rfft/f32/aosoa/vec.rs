// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` packet types, vector trait abstraction, row iterators, and butterfly macros.

use fearless_simd::{Simd, f32x4, prelude::*};

/// Computes `W^3 = W^1 * W^2` with `fmls`-friendly FMA (zero `fneg` on NEON).
macro_rules! compute_w3 {
    ($c1:expr, $s1:expr, $c2:expr, $s2:expr) => {{
        let c3 = crate::dsp::arch_policy::mul_diff!($c1, $c2, $s1, $s2);
        let s3 = $c1.mul_add($s2, $s1 * $c2);
        (c3, s3)
    }};
}

pub(crate) use compute_w3;

/// Radix-4 complex butterfly with `fmls`-friendly FMA (`mul_diff!`).
macro_rules! r4_bfly {
    ($a0r:expr, $a0i:expr, $x1r:expr, $x1i:expr, $x2r:expr, $x2i:expr, $x3r:expr, $x3i:expr,
     $c1:expr, $s1:expr, $c2:expr, $s2:expr, $c3:expr, $s3:expr, $inverse:expr) => {{
        let (a1r, a1i, a2r, a2i, a3r, a3i) = if !$inverse {
            (
                $x1r.mul_add($c1, $x1i * $s1),
                crate::dsp::arch_policy::mul_diff!($x1i, $c1, $x1r, $s1),
                $x2r.mul_add($c2, $x2i * $s2),
                crate::dsp::arch_policy::mul_diff!($x2i, $c2, $x2r, $s2),
                $x3r.mul_add($c3, $x3i * $s3),
                crate::dsp::arch_policy::mul_diff!($x3i, $c3, $x3r, $s3),
            )
        } else {
            (
                crate::dsp::arch_policy::mul_diff!($x1r, $c1, $x1i, $s1),
                $x1r.mul_add($s1, $x1i * $c1),
                crate::dsp::arch_policy::mul_diff!($x2r, $c2, $x2i, $s2),
                $x2r.mul_add($s2, $x2i * $c2),
                crate::dsp::arch_policy::mul_diff!($x3r, $c3, $x3i, $s3),
                $x3r.mul_add($s3, $x3i * $c3),
            )
        };
        let t0r = $a0r + a2r;
        let t0i = $a0i + a2i;
        let t1r = $a0r - a2r;
        let t1i = $a0i - a2i;
        let t2r = a1r + a3r;
        let t2i = a1i + a3i;
        let t3r = a1r - a3r;
        let t3i = a1i - a3i;
        if !$inverse {
            (
                t0r + t2r,
                t0i + t2i,
                t1r + t3i,
                t1i - t3r,
                t0r - t2r,
                t0i - t2i,
                t1r - t3i,
                t1i + t3r,
            )
        } else {
            (
                t0r + t2r,
                t0i + t2i,
                t1r - t3i,
                t1i + t3r,
                t0r - t2r,
                t0i - t2i,
                t1r + t3i,
                t1i - t3r,
            )
        }
    }};
}

pub(crate) use r4_bfly;

/// AoSoA-`W` packet `[re(W), im(W)]`.
pub(crate) type Pkt<const W: usize> = [[f32; W]; 2];

/// Views `x` as consecutive groups of `R` rows of `W` floats (bounds-check-free iteration).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rows<const W: usize, const R: usize>(x: &[f32]) -> &[[[f32; W]; R]] {
    x.as_chunks::<W>().0.as_chunks::<R>().0
}

/// Mutable [`rows`].
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rows_mut<const W: usize, const R: usize>(x: &mut [f32]) -> &mut [[[f32; W]; R]] {
    x.as_chunks_mut::<W>().0.as_chunks_mut::<R>().0
}

/// Width-specific primitives of the AoSoA-`W` kernel (`f32x4` for `W = 4`, `f32x8` for `W = 8`).
///
/// Kernel rule: never pass SIMD values through `[T; N]::map` / `core::array::from_fn`. They are
/// `#[inline]`, not `#[cfg_attr(not(debug_assertions), inline(always))]`, so LLVM may outline them *without* the caller's
/// `#[target_feature]` (seen on `x86_64-pc-windows-msvc`, LLVM 23: one `try_map` call + 8
/// `split_f32x8` kernel calls per `s == 4` butterfly, +57..+91% on Zen 1).
pub(crate) trait AosoaVec<S: Simd, const W: usize>: SimdFloat<S, Element = f32> {
    /// `TW_R4_PKT` entry (or pair of entries) covering `W` consecutive twiddle indices
    /// (`()` under `compact-fft-rom`, which has no packed table).
    type Tw: 'static;

    /// Packed twiddles of stage `stage_s` (`8..=2048`), `stage_s / W` entries (empty under
    /// `compact-fft-rom`).
    fn tw_pkts(stage_s: usize) -> &'static [Self::Tw];

    /// Loads `[c1, s1, c2, s2, c3, s3]` from one packed twiddle entry.
    #[cfg(not(feature = "compact-fft-rom"))]
    fn ld_tw(simd: S, tw: &Self::Tw) -> [Self; 6];

    /// Loads `W` first-quadrant `(cos, sin)` of `W_{4*stage_s}^k` starting at `k`.
    #[cfg(feature = "compact-fft-rom")]
    fn ld_w1(simd: S, stage_s: usize, k: usize) -> (Self, Self);

    /// Stores `(re, im)` as `W` interleaved complex samples.
    fn st_interleave(re: Self, im: Self, dst: &mut [[f32; W]; 2]);

    /// `[a[1], .., a[W-1], b[0]]` (NEON `ext #4`).
    fn slide_next(self, b: Self) -> Self;

    /// `[a[W-1], b[0], .., b[W-2]]` (NEON `ext #12`).
    fn slide_prev(self, b: Self) -> Self;

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld_pkt(simd: S, p: &Pkt<W>) -> (Self, Self) {
        (Self::from_slice(simd, &p[0]), Self::from_slice(simd, &p[1]))
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn st_pkt(self, im: Self, p: &mut Pkt<W>) {
        self.store_slice(&mut p[0]);
        im.store_slice(&mut p[1]);
    }
}

/// Stores two 128-bit halves into one 8-float row (`vmovups xmm` + `vextractf128 m128`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn st2<S: Simd>(row: &mut [f32; 8], a: f32x4<S>, b: f32x4<S>) {
    a.store_slice(&mut row[..4]);
    b.store_slice(&mut row[4..]);
}

/// Loads 4 interleaved complex samples as `(re, im)`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn ld_deinterleave<S: Simd>(simd: S, c: &[f32; 8]) -> (f32x4<S>, f32x4<S>) {
    f32x4::from_slice(simd, &c[..4]).deinterleave(f32x4::from_slice(simd, &c[4..]))
}

/// Loads lanes `4h..4h+4` of an AoSoA-`W` packet as `(re, im)`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn ld_pkt4<S: Simd, const W: usize>(
    simd: S,
    p: &Pkt<W>,
    h: usize,
) -> (f32x4<S>, f32x4<S>) {
    (
        f32x4::from_slice(simd, &p[0][4 * h..4 * h + 4]),
        f32x4::from_slice(simd, &p[1][4 * h..4 * h + 4]),
    )
}
