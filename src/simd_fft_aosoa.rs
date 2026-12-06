// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` (`[re(W), im(W)]` packets of `2 * W` floats) Stockham Radix-4 / Radix-8 real FFT
//! kernel, generic over the packet width:
//! - `W = 4` (`f32x4`, 32 B packets): AArch64 NEON, x86 SSE4.2, x86-64 AVX2+FMA, WASM128.
//! - `W = 8` (`f32x8`, 64 B packets): oracle-tested but **not dispatched**. At the AVX2 level
//!   (`aosoa8_vs_aosoa4_avx2`, `.github/workflows/avx2-aosoa8-ab.yml`) it beats AoSoA-4 + FMA by
//!   `8..26%` at `N >= 256` on full-width cores (EPYC 7763 / 9V74 / 9V45, Xeon 6975P / 8573C) but
//!   loses `9..28%` on Zen 1 (128-bit FP datapaths). Both are `Level::Avx2`, and telling them apart
//!   needs CPUID (`core::arch`), so AVX2 keeps AoSoA-4 + FMA. On AVX-512 hosts it lands within
//!   `-13..+7%` of the dispatched SoA kernel: no clear win there either.
//!
//! Forced inlining is `#[cfg_attr(not(debug_assertions), inline(always))]`: at `opt-level = 0`
//! `inline(always)` flattens every stage into one frame without stack-slot reuse, which
//! overflowed the 2 MiB test-thread stack. Release codegen is unchanged.
//!
//! ## Zero-Extra-RAM Two-Half Representation
//! Every `M`-point complex buffer (`2 * M` floats = `M / W` packets) is passed as `(lo, hi)` of
//! length `M` floats each (complex `0..M/2` and `M/2..M` for every `W`). Both `scratch[..2*M]`
//! and `(spec_re[..M], spec_im[..M])` share this representation (`scratch_len_f32 == N`).
//!
//! ## Packed Radix-4 Twiddle ROM (`TW_R4_PKT`)
//! Under the default ROM profile (`not(feature = "compact-fft-rom")`), `W^1`, `W^2` (including
//! Q2 rotation), and `W^3` are precomputed in `f64` (IEEE 754 RNE) and packed per 4-lane packet
//! `[c1(4), s1(4), c2(4), s2(4), c3(4), s3(4)]` (96 B = 3x `ldp q` from 1 single pointer),
//! reducing active memory streams to **9** (4 in + 4 out + 1 twiddle), eliminating `W^3`
//! synthesis and `fneg` in all Stockham stages `s >= 16` and the final inverse interleave stage.
//! `W = 8` reads the same table as pairs of 4-lane packets (2x 128-bit loads + `vinsertf128` per
//! twiddle vector), so AoSoA-8 adds **0 B** of ROM. Under `compact-fft-rom` both widths
//! synthesize `W^2` / `W^3` from the `16,388 B` quarter-wave table.

#[cfg(feature = "compact-fft-rom")]
use crate::simd_fft_tables::load_w1_f32x8;
use crate::simd_fft_tables::{FRAC_1_SQRT_2_F32, load_w1_f32x4, twiddle_w1_scalar};
#[cfg(not(feature = "compact-fft-rom"))]
use crate::simd_fft_tables::{tw_r4_pkts, tw_w1_slices};
use fearless_simd::{Simd, f32x4, f32x8, prelude::*};

/// `p * q - a * b` with one product fused: `fmul` + `fmls` on NEON (`(-a).mul_add`). On x86 a
/// 128-bit `neg` is an `xor` on `i64x2` that LLVM never folds into `vfnmadd`/`subps` (one extra
/// `vxorps` per use, also on SSE4.2), so it fuses `p * q` with `mul_sub` instead (`vfmsub`).
macro_rules! mul_diff {
    ($p:expr, $q:expr, $a:expr, $b:expr) => {
        if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            $p.mul_sub($q, $a * $b)
        } else {
            (-$a).mul_add($b, $p * $q)
        }
    };
}

/// Computes `W^3 = W^1 * W^2` with `fmls`-friendly FMA (zero `fneg` on NEON).
macro_rules! compute_w3 {
    ($c1:expr, $s1:expr, $c2:expr, $s2:expr) => {{
        let c3 = mul_diff!($c1, $c2, $s1, $s2);
        let s3 = $c1.mul_add($s2, $s1 * $c2);
        (c3, s3)
    }};
}

/// Radix-4 complex butterfly with `fmls`-friendly FMA (`mul_diff!`).
macro_rules! r4_bfly {
    ($a0r:expr, $a0i:expr, $x1r:expr, $x1i:expr, $x2r:expr, $x2i:expr, $x3r:expr, $x3i:expr,
     $c1:expr, $s1:expr, $c2:expr, $s2:expr, $c3:expr, $s3:expr, $inverse:expr) => {{
        let (a1r, a1i, a2r, a2i, a3r, a3i) = if !$inverse {
            (
                $x1r.mul_add($c1, $x1i * $s1),
                mul_diff!($x1i, $c1, $x1r, $s1),
                $x2r.mul_add($c2, $x2i * $s2),
                mul_diff!($x2i, $c2, $x2r, $s2),
                $x3r.mul_add($c3, $x3i * $s3),
                mul_diff!($x3i, $c3, $x3r, $s3),
            )
        } else {
            (
                mul_diff!($x1r, $c1, $x1i, $s1),
                $x1r.mul_add($s1, $x1i * $c1),
                mul_diff!($x2r, $c2, $x2i, $s2),
                $x2r.mul_add($s2, $x2i * $c2),
                mul_diff!($x3r, $c3, $x3i, $s3),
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

/// AoSoA-`W` packet `[re(W), im(W)]`.
type Pkt<const W: usize> = [[f32; W]; 2];

/// Views `x` as consecutive groups of `R` rows of `W` floats (bounds-check-free iteration).
#[cfg_attr(not(debug_assertions), inline(always))]
fn rows<const W: usize, const R: usize>(x: &[f32]) -> &[[[f32; W]; R]] {
    x.as_chunks::<W>().0.as_chunks::<R>().0
}

/// Mutable [`rows`].
#[cfg_attr(not(debug_assertions), inline(always))]
fn rows_mut<const W: usize, const R: usize>(x: &mut [f32]) -> &mut [[[f32; W]; R]] {
    x.as_chunks_mut::<W>().0.as_chunks_mut::<R>().0
}

/// Width-specific primitives of the AoSoA-`W` kernel (`f32x4` for `W = 4`, `f32x8` for `W = 8`).
///
/// Kernel rule: never pass SIMD values through `[T; N]::map` / `core::array::from_fn`. They are
/// `#[inline]`, not `#[cfg_attr(not(debug_assertions), inline(always))]`, so LLVM may outline them *without* the caller's
/// `#[target_feature]` (seen on `x86_64-pc-windows-msvc`, LLVM 23: one `try_map` call + 8
/// `split_f32x8` kernel calls per `s == 4` butterfly, +57..+91% on Zen 1).
trait AosoaVec<S: Simd, const W: usize>: SimdFloat<S, Element = f32> {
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

#[cfg_attr(not(debug_assertions), inline(always))]
fn transpose_4x4<S: Simd>(v: [f32x4<S>; 4]) -> [f32x4<S>; 4] {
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

/// Stores two 128-bit halves into one 8-float row (`vmovups xmm` + `vextractf128 m128`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn st2<S: Simd>(row: &mut [f32; 8], a: f32x4<S>, b: f32x4<S>) {
    a.store_slice(&mut row[..4]);
    b.store_slice(&mut row[4..]);
}

/// Loads 4 interleaved complex samples as `(re, im)`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ld_deinterleave<S: Simd>(simd: S, c: &[f32; 8]) -> (f32x4<S>, f32x4<S>) {
    f32x4::from_slice(simd, &c[..4]).deinterleave(f32x4::from_slice(simd, &c[4..]))
}

/// Loads lanes `4h..4h+4` of an AoSoA-`W` packet as `(re, im)`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ld_pkt4<S: Simd, const W: usize>(simd: S, p: &Pkt<W>, h: usize) -> (f32x4<S>, f32x4<S>) {
    (
        f32x4::from_slice(simd, &p[0][4 * h..4 * h + 4]),
        f32x4::from_slice(simd, &p[1][4 * h..4 * h + 4]),
    )
}

/// Stores the outputs of a 4-lane pass-0 butterfly (`j = j0..j0+4`, indices `4j + r`) as
/// AoSoA-`W` packets: `W = 4` -> 4x `[tr_j | ti_j]`; `W = 8` -> 2x `[tr_j, tr_j+1 | ti_j, ti_j+1]`.
/// Straight-line stores: an array `into_iter()` here is not unrolled on x86 (stack round-trip).
#[cfg_attr(not(debug_assertions), inline(always))]
fn st_4pkts<S: Simd, const W: usize>(r: [f32x4<S>; 4], i: [f32x4<S>; 4], dst: &mut [[f32; 4]; 8]) {
    let [t0, t1, t2, t3] = transpose_4x4(r);
    let [u0, u1, u2, u3] = transpose_4x4(i);
    let (x1, x2, x5, x6) = if W == 4 {
        (u0, t1, u2, t3)
    } else {
        (t1, u0, t3, u2)
    };
    let [d0, d1, d2, d3, d4, d5, d6, d7] = dst;
    t0.store_slice(d0);
    x1.store_slice(d1);
    x2.store_slice(d2);
    u1.store_slice(d3);
    t2.store_slice(d4);
    x5.store_slice(d5);
    x6.store_slice(d6);
    u3.store_slice(d7);
}

/// Stores the outputs of a 4-lane Radix-8 pass-0 butterfly (indices `8j + r`) as AoSoA-`W`
/// packets: `W = 4` -> per `j` `[r0..3 | i0..3]`, `[r4..7 | i4..7]`; `W = 8` -> `[r0..7 | i0..7]`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn st_8pkts<S: Simd, const W: usize>(r: [f32x4<S>; 8], i: [f32x4<S>; 8], dst: &mut [[f32; 4]; 16]) {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
    let [i0, i1, i2, i3, i4, i5, i6, i7] = i;
    let [
        o0,
        o1,
        o2,
        o3,
        o4,
        o5,
        o6,
        o7,
        o8,
        o9,
        o10,
        o11,
        o12,
        o13,
        o14,
        o15,
    ] = dst;
    // `r0..3 | i0..3` are transposed and stored before `r4..7 | i4..7` are touched, so only
    // 8 outputs (not 16) are in flight during the shuffles (16 vector registers on x86).
    let (lo, hi) = if W == 4 {
        // Per `j`: `[r0..3 | i0..3]`, `[r4..7 | i4..7]`.
        (
            [o0, o1, o4, o5, o8, o9, o12, o13],
            [o2, o3, o6, o7, o10, o11, o14, o15],
        )
    } else {
        // Per `j`: `[r0..7 | i0..7]`.
        (
            [o0, o2, o4, o6, o8, o10, o12, o14],
            [o1, o3, o5, o7, o9, o11, o13, o15],
        )
    };
    let [a0, a1, a2, a3] = transpose_4x4([r0, r1, r2, r3]);
    let [b0, b1, b2, b3] = transpose_4x4([i0, i1, i2, i3]);
    st_8pkts_half(a0, b0, a1, b1, a2, b2, a3, b3, lo);
    let [c0, c1, c2, c3] = transpose_4x4([r4, r5, r6, r7]);
    let [d0, d1, d2, d3] = transpose_4x4([i4, i5, i6, i7]);
    st_8pkts_half(c0, d0, c1, d1, c2, d2, c3, d3, hi);
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn st_8pkts_half<S: Simd>(
    v0: f32x4<S>,
    v1: f32x4<S>,
    v2: f32x4<S>,
    v3: f32x4<S>,
    v4: f32x4<S>,
    v5: f32x4<S>,
    v6: f32x4<S>,
    v7: f32x4<S>,
    dst: [&mut [f32; 4]; 8],
) {
    let [d0, d1, d2, d3, d4, d5, d6, d7] = dst;
    v0.store_slice(d0);
    v1.store_slice(d1);
    v2.store_slice(d2);
    v3.store_slice(d3);
    v4.store_slice(d4);
    v5.store_slice(d5);
    v6.store_slice(d6);
    v7.store_slice(d7);
}

impl<S: Simd> AosoaVec<S, 4> for f32x4<S> {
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
    fn ld_tw(simd: S, tw: &[f32; 24]) -> [Self; 6] {
        [
            f32x4::from_slice(simd, &tw[0..4]),
            f32x4::from_slice(simd, &tw[4..8]),
            f32x4::from_slice(simd, &tw[8..12]),
            f32x4::from_slice(simd, &tw[12..16]),
            f32x4::from_slice(simd, &tw[16..20]),
            f32x4::from_slice(simd, &tw[20..24]),
        ]
    }

    #[cfg(feature = "compact-fft-rom")]
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld_w1(simd: S, stage_s: usize, k: usize) -> (Self, Self) {
        load_w1_f32x4(simd, stage_s, k)
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn st_interleave(re: Self, im: Self, dst: &mut [[f32; 4]; 2]) {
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

/// Hoisted twiddles of the `s == 4` stage (`k = 0..4`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn tw_s4<S: Simd>(simd: S) -> [f32x4<S>; 6] {
    let (c1, s1) = load_w1_f32x4(simd, 4, 0);
    let sq = FRAC_1_SQRT_2_F32;
    let c2 = f32x4::from_slice(simd, &[1.0f32, sq, 0.0, -sq]);
    let s2 = f32x4::from_slice(simd, &[0.0f32, sq, 1.0, sq]);
    let (c3, s3) = compute_w3!(c1, s1, c2, s2);
    [c1, s1, c2, s2, c3, s3]
}

/// Hoisted twiddles of the `s == 8` stage as 4-lane halves (`k = 0..4`, `k = 4..8`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn tw_s8<S: Simd>(simd: S) -> [[f32x4<S>; 6]; 2] {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let tw = tw_r4_pkts(8);
        [
            <f32x4<S> as AosoaVec<S, 4>>::ld_tw(simd, &tw[0]),
            <f32x4<S> as AosoaVec<S, 4>>::ld_tw(simd, &tw[1]),
        ]
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let (c1_lo, s1_lo) = load_w1_f32x4(simd, 8, 0);
        let (c1_hi, s1_hi) = load_w1_f32x4(simd, 8, 4);
        let (c2_lo, s2_lo) = load_w1_f32x4(simd, 4, 0);
        let (c2_hi, s2_hi) = (-s2_lo, c2_lo);
        let (c3_lo, s3_lo) = compute_w3!(c1_lo, s1_lo, c2_lo, s2_lo);
        let (c3_hi, s3_hi) = compute_w3!(c1_hi, s1_hi, c2_hi, s2_hi);
        [
            [c1_lo, s1_lo, c2_lo, s2_lo, c3_lo, s3_lo],
            [c1_hi, s1_hi, c2_hi, s2_hi, c3_hi, s3_hi],
        ]
    }
}

/// Pass 0 forward Stockham Radix-4 from interleaved time samples into AoSoA-`W` packets.
///
/// Pass 0 always runs on 4-lane vectors: AVX2 `W = 8` would need `vinsertf128`/`vextractf128`
/// around every load/store and spills 16 YMM (Zen 1 splits 256-bit ops into 2x 128-bit anyway).
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r4_time_half<S: Simd, const W: usize>(
    simd: S,
    t0: &[f32],
    t1: &[f32],
    t2: &[f32],
    t3: &[f32],
    dst: &mut [f32],
) {
    for (((c0, c1), (c2, c3)), out) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0)
        .zip(t2.as_chunks::<8>().0.iter().zip(t3.as_chunks::<8>().0))
        .zip(rows_mut::<4, 8>(dst))
    {
        let (r0, i0) = ld_deinterleave(simd, c0);
        let (r1, i1) = ld_deinterleave(simd, c1);
        let (r2, i2) = ld_deinterleave(simd, c2);
        let (r3, i3) = ld_deinterleave(simd, c3);

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        st_4pkts::<S, W>(
            [a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i],
            [a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r],
            out,
        );
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stockham_r4_pass0_time_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    time_in: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 2;
    let hq2 = q2 / 2;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);
    let (t0_a, t0_b) = t0.split_at(hq2);
    let (t1_a, t1_b) = t1.split_at(hq2);
    let (t2_a, t2_b) = t2.split_at(hq2);
    let (t3_a, t3_b) = t3.split_at(hq2);

    pass0_r4_time_half::<S, W>(simd, t0_a, t1_a, t2_a, t3_a, &mut dst_lo[..m]);
    pass0_r4_time_half::<S, W>(simd, t0_b, t1_b, t2_b, t3_b, &mut dst_hi[..m]);
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn ch8(t: &[f32]) -> &[[f32; 8]] {
    t.as_chunks::<8>().0
}

/// Pass 0 forward Stockham Radix-8 from interleaved time samples into AoSoA-`W` packets
/// (4-lane, see [`pass0_r4_time_half`]).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r8_time_half<S: Simd, const W: usize>(
    simd: S,
    t0: &[f32],
    t1: &[f32],
    t2: &[f32],
    t3: &[f32],
    t4: &[f32],
    t5: &[f32],
    t6: &[f32],
    t7: &[f32],
    dst: &mut [f32],
) {
    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    for ((((c0, c1), (c2, c3)), ((c4, c5), (c6, c7))), out) in ch8(t0)
        .iter()
        .zip(ch8(t1))
        .zip(ch8(t2).iter().zip(ch8(t3)))
        .zip(ch8(t4).iter().zip(ch8(t5)).zip(ch8(t6).iter().zip(ch8(t7))))
        .zip(rows_mut::<4, 16>(dst))
    {
        // Even DFT-4 completes before the odd inputs are loaded: x86 has 16 vector registers.
        let (r0, i0) = ld_deinterleave(simd, c0);
        let (r4, i4) = ld_deinterleave(simd, c4);
        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
        let (r2, i2) = ld_deinterleave(simd, c2);
        let (r6, i6) = ld_deinterleave(simd, c6);
        let a2r = r2 + r6;
        let a2i = i2 + i6;
        let a3r = r2 - r6;
        let a3i = i2 - i6;
        let e0r = a0r + a2r;
        let e0i = a0i + a2i;
        let e2r = a0r - a2r;
        let e2i = a0i - a2i;
        let e1r = a1r + a3i;
        let e1i = a1i - a3r;
        let e3r = a1r - a3i;
        let e3i = a1i + a3r;

        let (r1, i1) = ld_deinterleave(simd, c1);
        let (r5, i5) = ld_deinterleave(simd, c5);
        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
        let (r3, i3) = ld_deinterleave(simd, c3);
        let (r7, i7) = ld_deinterleave(simd, c7);
        let b2r = r3 + r7;
        let b2i = i3 + i7;
        let b3r = r3 - r7;
        let b3i = i3 - i7;
        let o0r = b0r + b2r;
        let o0i = b0i + b2i;
        let o2r = b0r - b2r;
        let o2i = b0i - b2i;
        let o1r = b1r + b3i;
        let o1i = b1i - b3r;
        let o3r = b1r - b3i;
        let o3i = b1i + b3r;

        let t1r = (o1r + o1i) * c;
        let t1i = (o1i - o1r) * c;
        // `t2 = -j * o2` and `t3i = -(o3r + o3i) * c` folded into the output signs (exact).
        let t3r = (o3i - o3r) * c;
        let t3i = (o3r + o3i) * c;

        st_8pkts::<S, W>(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + o2i,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - o2i,
                e3r - t3r,
            ],
            [
                e0i + o0i,
                e1i + t1i,
                e2i - o2r,
                e3i - t3i,
                e0i - o0i,
                e1i - t1i,
                e2i + o2r,
                e3i + t3i,
            ],
            out,
        );
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stockham_r8_pass0_time_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    time_in: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 4;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, rest) = rest.split_at(q2);
    let (t3, rest) = rest.split_at(q2);
    let (t4, rest) = rest.split_at(q2);
    let (t5, rest) = rest.split_at(q2);
    let (t6, t7) = rest.split_at(q2);

    if m == 32 {
        let mut tmp = [0.0f32; 64];
        pass0_r8_time_half::<S, W>(simd, t0, t1, t2, t3, t4, t5, t6, t7, &mut tmp);
        dst_lo[..32].copy_from_slice(&tmp[..32]);
        dst_hi[..32].copy_from_slice(&tmp[32..64]);
        return;
    }

    let hq2 = q2 / 2;
    let (t0_a, t0_b) = t0.split_at(hq2);
    let (t1_a, t1_b) = t1.split_at(hq2);
    let (t2_a, t2_b) = t2.split_at(hq2);
    let (t3_a, t3_b) = t3.split_at(hq2);
    let (t4_a, t4_b) = t4.split_at(hq2);
    let (t5_a, t5_b) = t5.split_at(hq2);
    let (t6_a, t6_b) = t6.split_at(hq2);
    let (t7_a, t7_b) = t7.split_at(hq2);

    pass0_r8_time_half::<S, W>(
        simd,
        t0_a,
        t1_a,
        t2_a,
        t3_a,
        t4_a,
        t5_a,
        t6_a,
        t7_a,
        &mut dst_lo[..m],
    );
    pass0_r8_time_half::<S, W>(
        simd,
        t0_b,
        t1_b,
        t2_b,
        t3_b,
        t4_b,
        t5_b,
        t6_b,
        t7_b,
        &mut dst_hi[..m],
    );
}

/// Pass 0 inverse Stockham Radix-4 on AoSoA-`W` `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r4_aosoa_inv_half<S: Simd, const W: usize>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
) {
    for (((p0, p1), (p2, p3)), out) in rows::<W, 2>(q0)
        .iter()
        .zip(rows::<W, 2>(q1).iter())
        .zip(rows::<W, 2>(q2).iter().zip(rows::<W, 2>(q3).iter()))
        .zip(rows_mut::<W, 8>(dst).iter_mut())
    {
        for (h, out) in rows_mut::<4, 8>(out.as_flattened_mut())
            .iter_mut()
            .enumerate()
        {
            let (r0, i0) = ld_pkt4(simd, p0, h);
            let (r1, i1) = ld_pkt4(simd, p1, h);
            let (r2, i2) = ld_pkt4(simd, p2, h);
            let (r3, i3) = ld_pkt4(simd, p3, h);

            let a0r = r0 + r2;
            let a0i = i0 + i2;
            let a1r = r0 - r2;
            let a1i = i0 - i2;
            let a2r = r1 + r3;
            let a2i = i1 + i3;
            let a3r = r1 - r3;
            let a3i = i1 - i3;

            st_4pkts::<S, W>(
                [a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i],
                [a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r],
                out,
            );
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stockham_r4_pass0_aosoa_inv<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 2;
    let hq2 = q2 / 2;
    let (q0, q1) = src_lo[..m].split_at(q2);
    let (q2s, q3) = src_hi[..m].split_at(q2);
    let (q0_a, q0_b) = q0.split_at(hq2);
    let (q1_a, q1_b) = q1.split_at(hq2);
    let (q2_a, q2_b) = q2s.split_at(hq2);
    let (q3_a, q3_b) = q3.split_at(hq2);

    pass0_r4_aosoa_inv_half::<S, W>(simd, q0_a, q1_a, q2_a, q3_a, &mut dst_lo[..m]);
    pass0_r4_aosoa_inv_half::<S, W>(simd, q0_b, q1_b, q2_b, q3_b, &mut dst_hi[..m]);
}

/// Pass 0 inverse Stockham Radix-8 on AoSoA-`W` `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r8_aosoa_inv_half<S: Simd, const W: usize>(
    simd: S,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    s4: &[f32],
    s5: &[f32],
    s6: &[f32],
    s7: &[f32],
    dst: &mut [f32],
) {
    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    for ((((p0, p1), (p2, p3)), ((p4, p5), (p6, p7))), out) in rows::<W, 2>(s0)
        .iter()
        .zip(rows::<W, 2>(s1).iter())
        .zip(rows::<W, 2>(s2).iter().zip(rows::<W, 2>(s3).iter()))
        .zip(
            rows::<W, 2>(s4)
                .iter()
                .zip(rows::<W, 2>(s5).iter())
                .zip(rows::<W, 2>(s6).iter().zip(rows::<W, 2>(s7).iter())),
        )
        .zip(rows_mut::<W, 16>(dst).iter_mut())
    {
        for (h, out) in rows_mut::<4, 16>(out.as_flattened_mut())
            .iter_mut()
            .enumerate()
        {
            // Even DFT-4 completes before the odd inputs are loaded (see `pass0_r8_time_half`).
            let (r0, i0) = ld_pkt4(simd, p0, h);
            let (r4, i4) = ld_pkt4(simd, p4, h);
            let a0r = r0 + r4;
            let a0i = i0 + i4;
            let a1r = r0 - r4;
            let a1i = i0 - i4;
            let (r2, i2) = ld_pkt4(simd, p2, h);
            let (r6, i6) = ld_pkt4(simd, p6, h);
            let a2r = r2 + r6;
            let a2i = i2 + i6;
            let a3r = r2 - r6;
            let a3i = i2 - i6;
            let e0r = a0r + a2r;
            let e0i = a0i + a2i;
            let e2r = a0r - a2r;
            let e2i = a0i - a2i;
            let e1r = a1r - a3i;
            let e1i = a1i + a3r;
            let e3r = a1r + a3i;
            let e3i = a1i - a3r;

            let (r1, i1) = ld_pkt4(simd, p1, h);
            let (r5, i5) = ld_pkt4(simd, p5, h);
            let b0r = r1 + r5;
            let b0i = i1 + i5;
            let b1r = r1 - r5;
            let b1i = i1 - i5;
            let (r3, i3) = ld_pkt4(simd, p3, h);
            let (r7, i7) = ld_pkt4(simd, p7, h);
            let b2r = r3 + r7;
            let b2i = i3 + i7;
            let b3r = r3 - r7;
            let b3i = i3 - i7;
            let o0r = b0r + b2r;
            let o0i = b0i + b2i;
            let o2r = b0r - b2r;
            let o2i = b0i - b2i;
            let o1r = b1r - b3i;
            let o1i = b1i + b3r;
            let o3r = b1r + b3i;
            let o3i = b1i - b3r;

            let t1r = (o1r - o1i) * c;
            let t1i = (o1r + o1i) * c;
            // `t2 = j * o2` and `t3r = -(o3r + o3i) * c` folded into the output signs (exact).
            let t3r = (o3r + o3i) * c;
            let t3i = (o3r - o3i) * c;

            st_8pkts::<S, W>(
                [
                    e0r + o0r,
                    e1r + t1r,
                    e2r - o2i,
                    e3r - t3r,
                    e0r - o0r,
                    e1r - t1r,
                    e2r + o2i,
                    e3r + t3r,
                ],
                [
                    e0i + o0i,
                    e1i + t1i,
                    e2i + o2r,
                    e3i + t3i,
                    e0i - o0i,
                    e1i - t1i,
                    e2i - o2r,
                    e3i - t3i,
                ],
                out,
            );
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stockham_r8_pass0_aosoa_inv<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 4;
    let (s0, rest) = src_lo[..m].split_at(q2);
    let (s1, rest) = rest.split_at(q2);
    let (s2, s3) = rest.split_at(q2);
    let (s4, rest) = src_hi[..m].split_at(q2);
    let (s5, rest) = rest.split_at(q2);
    let (s6, s7) = rest.split_at(q2);

    if m == 32 {
        let mut tmp = [0.0f32; 64];
        pass0_r8_aosoa_inv_half::<S, W>(simd, s0, s1, s2, s3, s4, s5, s6, s7, &mut tmp);
        dst_lo[..32].copy_from_slice(&tmp[..32]);
        dst_hi[..32].copy_from_slice(&tmp[32..64]);
        return;
    }

    let hq2 = q2 / 2;
    let (s0_a, s0_b) = s0.split_at(hq2);
    let (s1_a, s1_b) = s1.split_at(hq2);
    let (s2_a, s2_b) = s2.split_at(hq2);
    let (s3_a, s3_b) = s3.split_at(hq2);
    let (s4_a, s4_b) = s4.split_at(hq2);
    let (s5_a, s5_b) = s5.split_at(hq2);
    let (s6_a, s6_b) = s6.split_at(hq2);
    let (s7_a, s7_b) = s7.split_at(hq2);

    pass0_r8_aosoa_inv_half::<S, W>(
        simd,
        s0_a,
        s1_a,
        s2_a,
        s3_a,
        s4_a,
        s5_a,
        s6_a,
        s7_a,
        &mut dst_lo[..m],
    );
    pass0_r8_aosoa_inv_half::<S, W>(
        simd,
        s0_b,
        s1_b,
        s2_b,
        s3_b,
        s4_b,
        s5_b,
        s6_b,
        s7_b,
        &mut dst_hi[..m],
    );
}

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

/// Register-hoisted AoSoA-4 Stockham Radix-4 stage for `s == 8` (2 sequential passes: lo then hi).
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_s8_half_aosoa4<S: Simd, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    tw: [[f32x4<S>; 6]; 2],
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
            f32x4::from_slice(simd, &p0[0..4]),
            f32x4::from_slice(simd, &p0[4..8]),
            f32x4::from_slice(simd, &p1[0..4]),
            f32x4::from_slice(simd, &p1[4..8]),
            f32x4::from_slice(simd, &p2[0..4]),
            f32x4::from_slice(simd, &p2[4..8]),
            f32x4::from_slice(simd, &p3[0..4]),
            f32x4::from_slice(simd, &p3[4..8]),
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
            f32x4::from_slice(simd, &p0[8..12]),
            f32x4::from_slice(simd, &p0[12..16]),
            f32x4::from_slice(simd, &p1[8..12]),
            f32x4::from_slice(simd, &p1[12..16]),
            f32x4::from_slice(simd, &p2[8..12]),
            f32x4::from_slice(simd, &p2[12..16]),
            f32x4::from_slice(simd, &p3[8..12]),
            f32x4::from_slice(simd, &p3[12..16]),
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

/// AoSoA-8 Stockham Radix-4 stage for `s == 4` (half-packet blocks): lanes `0..4` are block `2p`
/// and lanes `4..8` block `2p + 1` (`k = 0..4` each), so one 256-bit butterfly covers 2 blocks
/// with duplicated twiddles; outputs are stored as 128-bit halves (0 `vperm2f128`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_s4_half_aosoa8<S: Simd, const INVERSE: bool>(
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
fn stockham_r4_stage_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize, const INVERSE: bool>(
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

/// Final inverse Stockham Radix-4 stage from AoSoA-`W` `(src_lo, src_hi)` -> interleaved
/// `time_out`.
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stockham_r4_final_inv_interleave_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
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
        let [c1, s1, c2, s2v, c3, s3] = V::ld_tw(simd, tw_p);
        let (r0, i0) = V::ld_pkt(simd, p0);
        let (r1, i1) = V::ld_pkt(simd, p1);
        let (r2, i2) = V::ld_pkt(simd, p2);
        let (r3, i3) = V::ld_pkt(simd, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2v, c3, s3, true
        );
        V::st_interleave(y0r, y0i, d0);
        V::st_interleave(y1r, y1i, d1);
        V::st_interleave(y2r, y2i, d2);
        V::st_interleave(y3r, y3i, d3);
    }
}

#[cfg(feature = "compact-fft-rom")]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_inv_half_compact_aosoa<
    S: Simd,
    V: AosoaVec<S, W>,
    const W: usize,
    const SECOND_HALF: bool,
>(
    simd: S,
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
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) =
            r4_bfly!(r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, true);
        V::st_interleave(y0r, y0i, d0);
        V::st_interleave(y1r, y1i, d1);
        V::st_interleave(y2r, y2i, d2);
        V::st_interleave(y3r, y3i, d3);
    }
}

#[cfg(feature = "compact-fft-rom")]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stockham_r4_final_inv_interleave_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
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

    final_inv_half_compact_aosoa::<S, V, W, false>(
        simd,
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
    final_inv_half_compact_aosoa::<S, V, W, true>(
        simd,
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

/// R2C untangling directly from AoSoA-`W` `(z_lo, z_hi)` into split-complex `(spec_re, spec_im)`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn r2c_untangle_aosoa_simd<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    z_lo: &[f32],
    z_hi: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    let lo_pkts = rows::<W, 2>(&z_lo[..m]);
    let hi_pkts = rows::<W, 2>(&z_hi[..m]);
    let np = lo_pkts.len();
    let half_m = m / 2;

    spec_re[0] = lo_pkts[0][0][0] + lo_pkts[0][1][0];
    spec_im[0] = 0.0;
    spec_re[m] = lo_pkts[0][0][0] - lo_pkts[0][1][0];
    spec_im[m] = 0.0;

    spec_re[half_m] = hi_pkts[0][0][0];
    spec_im[half_m] = -hi_pkts[0][1][0];

    let half_v = V::splat(simd, 0.5);
    let (sp_re_lo, sp_re_hi) = spec_re[..m].split_at_mut(half_m);
    let (sp_im_lo, sp_im_hi) = spec_im[..m].split_at_mut(half_m);

    let (mut cur_re, mut cur_im) = V::ld_pkt(simd, &lo_pkts[0]);

    let pairs = lo_pkts[1..].iter().zip(hi_pkts[1..].iter().rev()).zip(
        sp_re_lo[1..]
            .as_chunks_mut::<W>()
            .0
            .iter_mut()
            .zip(sp_im_lo[1..].as_chunks_mut::<W>().0.iter_mut())
            .zip(
                sp_re_hi[W..]
                    .as_chunks_mut::<W>()
                    .0
                    .iter_mut()
                    .rev()
                    .zip(sp_im_hi[W..].as_chunks_mut::<W>().0.iter_mut().rev()),
            ),
    );

    #[cfg(not(feature = "compact-fft-rom"))]
    let tw_iter = {
        let (tw_c, tw_s) = tw_w1_slices(half_m);
        tw_c[1..]
            .as_chunks::<W>()
            .0
            .iter()
            .zip(tw_s[1..].as_chunks::<W>().0.iter())
    };
    #[cfg(feature = "compact-fft-rom")]
    let tw_iter = 0..;

    for (((nxt_p, hi_p), ((or_lo, oi_lo), (or_hi, oi_hi))), tw) in pairs.zip(tw_iter) {
        let (nxt_re, nxt_im) = V::ld_pkt(simd, nxt_p);
        let a = cur_re.slide_next(nxt_re);
        let b = cur_im.slide_next(nxt_im);
        cur_re = nxt_re;
        cur_im = nxt_im;

        let (c_raw, d_raw) = V::ld_pkt(simd, hi_p);
        let c = c_raw.reverse();
        let d = d_raw.reverse();

        let a_re = half_v * (a + c);
        let a_im = half_v * (b - d);
        let b_re = half_v * (b + d);
        let b_im = half_v * (c - a);

        #[cfg(not(feature = "compact-fft-rom"))]
        let (wc, ws) = (V::from_slice(simd, tw.0), V::from_slice(simd, tw.1));
        #[cfg(feature = "compact-fft-rom")]
        let (wc, ws) = V::ld_w1(simd, half_m, 1 + tw * W);
        let wb_re = wc.mul_add(b_re, ws * b_im);
        let wb_im = mul_diff!(wc, b_im, ws, b_re);

        (a_re + wb_re).store_slice(or_lo);
        (a_im + wb_im).store_slice(oi_lo);
        (a_re - wb_re).reverse().store_slice(or_hi);
        (wb_im - a_im).reverse().store_slice(oi_hi);
    }

    let last_lo = &lo_pkts[np - 1];
    let first_hi = &hi_pkts[0];
    let base_k = half_m - W;
    for lane in 1..W {
        let k = base_k + lane;
        let mk = m - k;
        let hi_lane = W - lane;
        let (a, b, c, d) = (
            last_lo[0][lane],
            last_lo[1][lane],
            first_hi[0][hi_lane],
            first_hi[1][hi_lane],
        );
        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;
        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = wb_im - a_im;
    }
}

/// C2R preprocess from split-complex `(spec_re, spec_im)` directly into AoSoA-`W`
/// `(dst_lo, dst_hi)`.
///
/// Vectorizes the 1-lane carry shift with native `slide` (`ext #12` on NEON) + `stp q`,
/// eliminating scalar lane extraction inside the inner loop.
#[cfg_attr(not(debug_assertions), inline(always))]
fn c2r_preprocess_aosoa_simd<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);
    let half_m = m / 2;

    let lo_pkts = rows_mut::<W, 2>(&mut dst_lo[..m]);
    let hi_pkts = rows_mut::<W, 2>(&mut dst_hi[..m]);
    let np = lo_pkts.len();

    let mut carry = [0.0f32; W];
    carry[W - 1] = inv_n * (spec_re[0] + spec_re[m]);
    let mut prev_re = V::from_slice(simd, &carry);
    carry[W - 1] = inv_n * (spec_re[0] - spec_re[m]);
    let mut prev_im = V::from_slice(simd, &carry);

    let inv_n_v = V::splat(simd, inv_n);
    let sr_lo = &spec_re[1..half_m];
    let si_lo = &spec_im[1..half_m];
    let sr_hi = &spec_re[half_m + 1..m];
    let si_hi = &spec_im[half_m + 1..m];

    let pairs = sr_lo
        .as_chunks::<W>()
        .0
        .iter()
        .zip(si_lo.as_chunks::<W>().0.iter())
        .zip(
            sr_hi
                .as_rchunks::<W>()
                .1
                .iter()
                .rev()
                .zip(si_hi.as_rchunks::<W>().1.iter().rev()),
        )
        .zip(
            lo_pkts[..np - 1]
                .iter_mut()
                .zip(hi_pkts[1..].iter_mut().rev()),
        );

    #[cfg(not(feature = "compact-fft-rom"))]
    let tw_iter = {
        let (tw_c, tw_s) = tw_w1_slices(half_m);
        tw_c[1..]
            .as_chunks::<W>()
            .0
            .iter()
            .zip(tw_s[1..].as_chunks::<W>().0.iter())
    };
    #[cfg(feature = "compact-fft-rom")]
    let tw_iter = 0..;

    for ((((xr1_s, xi1_s), (xr2_s, xi2_s)), (lo_p, hi_p)), tw) in pairs.zip(tw_iter) {
        let xr1 = V::from_slice(simd, xr1_s);
        let xi1 = V::from_slice(simd, xi1_s);
        let xr2 = V::from_slice(simd, xr2_s).reverse();
        let xi2 = V::from_slice(simd, xi2_s).reverse();

        let e_re = inv_n_v * (xr1 + xr2);
        let e_im = inv_n_v * (xi1 - xi2);
        let d_re = inv_n_v * (xr1 - xr2);
        let d_im = inv_n_v * (xi1 + xi2);

        #[cfg(not(feature = "compact-fft-rom"))]
        let (wc, ws) = (V::from_slice(simd, tw.0), V::from_slice(simd, tw.1));
        #[cfg(feature = "compact-fft-rom")]
        let (wc, ws) = V::ld_w1(simd, half_m, 1 + tw * W);
        let o_re = mul_diff!(wc, d_re, ws, d_im);
        let o_im = wc.mul_add(d_im, ws * d_re);

        let cur_re = e_re - o_im;
        let cur_im = e_im + o_re;
        prev_re
            .slide_prev(cur_re)
            .st_pkt(prev_im.slide_prev(cur_im), lo_p);
        prev_re = cur_re;
        prev_im = cur_im;

        (e_re + o_im)
            .reverse()
            .st_pkt((o_re - e_im).reverse(), hi_p);
    }

    let last_lo = &mut lo_pkts[np - 1];
    let first_hi = &mut hi_pkts[0];
    last_lo[0][0] = prev_re[W - 1];
    last_lo[1][0] = prev_im[W - 1];
    first_hi[0][0] = inv_m * spec_re[half_m];
    first_hi[1][0] = -inv_m * spec_im[half_m];

    let base_k = half_m - W;
    for lane in 1..W {
        let k = base_k + lane;
        let mk = m - k;
        let hi_lane = W - lane;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;
        last_lo[0][lane] = e_re - o_im;
        last_lo[1][lane] = e_im + o_re;
        first_hi[0][hi_lane] = e_re + o_im;
        first_hi[1][hi_lane] = o_re - e_im;
    }
}

/// Complete AoSoA-`W` forward real FFT (`time_in[..2*m]` -> split-complex `spec_re`, `spec_im`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn rfft_forward_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_lo, sc_hi) = scratch[..2 * m].split_at_mut(m);
    {
        let (mut cur_lo, mut cur_hi): (&mut [f32], &mut [f32]) = (sc_lo, sc_hi);
        let (mut nxt_lo, mut nxt_hi): (&mut [f32], &mut [f32]) =
            (&mut spec_re[..m], &mut spec_im[..m]);

        if (num_passes & 1) == 0 {
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
        }

        let mut s = if first_is_r8 {
            stockham_r8_pass0_time_aosoa::<S, V, W>(simd, time_in, cur_lo, cur_hi, m);
            8
        } else {
            stockham_r4_pass0_time_aosoa::<S, V, W>(simd, time_in, cur_lo, cur_hi, m);
            4
        };

        while s < m {
            stockham_r4_stage_aosoa::<S, V, W, false>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m, s);
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
            s <<= 2;
        }
    }

    r2c_untangle_aosoa_simd::<S, V, W>(simd, sc_lo, sc_hi, spec_re, spec_im, m);
}

/// Complete AoSoA-`W` normalized inverse real FFT (split-complex `spec_re`, `spec_im` ->
/// `time_out`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn rfft_inverse_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_lo, sc_hi) = scratch[..2 * m].split_at_mut(m);
    {
        let (to_lo, to_hi) = time_out[..2 * m].split_at_mut(m);
        let (mut cur_lo, mut cur_hi): (&mut [f32], &mut [f32]) = (sc_lo, sc_hi);
        let (mut nxt_lo, mut nxt_hi): (&mut [f32], &mut [f32]) = (to_lo, to_hi);

        if (num_passes & 1) == 0 {
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
        }

        c2r_preprocess_aosoa_simd::<S, V, W>(simd, spec_re, spec_im, cur_lo, cur_hi, m);

        let mut s = if first_is_r8 {
            stockham_r8_pass0_aosoa_inv::<S, V, W>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m);
            8
        } else {
            stockham_r4_pass0_aosoa_inv::<S, V, W>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m);
            4
        };
        core::mem::swap(&mut cur_lo, &mut nxt_lo);
        core::mem::swap(&mut cur_hi, &mut nxt_hi);

        while s * 4 < m {
            stockham_r4_stage_aosoa::<S, V, W, true>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m, s);
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
            s <<= 2;
        }
    }

    stockham_r4_final_inv_interleave_aosoa::<S, V, W>(simd, sc_lo, sc_hi, time_out, m);
}

/// AoSoA-4 forward real FFT (`f32x4`, `S::f32s::LEN == 4`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_forward_aosoa4<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_forward_aosoa::<S, f32x4<S>, 4>(simd, time_in, spec_re, spec_im, scratch, m);
}

/// AoSoA-4 normalized inverse real FFT (`f32x4`, `S::f32s::LEN == 4`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_inverse_aosoa4<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_inverse_aosoa::<S, f32x4<S>, 4>(simd, spec_re, spec_im, time_out, scratch, m);
}

/// AoSoA-8 forward real FFT (`f32x8`); test-only until it wins on hardware (see module docs).
#[cfg(test)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_forward_aosoa8<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    // shortcut: N = 64 (M = 32) R8 pass-0 streams hold 4 complex < W = 8 lanes, so it runs the
    // W = 4 kernel at 128-bit; add a split-width R8 pass 0 if N = 64 matters on AVX2.
    if m < 64 {
        rfft_forward_aosoa4(simd, time_in, spec_re, spec_im, scratch, m);
    } else {
        rfft_forward_aosoa::<S, f32x8<S>, 8>(simd, time_in, spec_re, spec_im, scratch, m);
    }
}

/// AoSoA-8 normalized inverse real FFT (`f32x8`); test-only (see `rfft_forward_aosoa8`).
#[cfg(test)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_inverse_aosoa8<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    // shortcut: see `rfft_forward_aosoa8` (N = 64 runs AoSoA-4).
    if m < 64 {
        rfft_inverse_aosoa4(simd, spec_re, spec_im, time_out, scratch, m);
    } else {
        rfft_inverse_aosoa::<S, f32x8<S>, 8>(simd, spec_re, spec_im, time_out, scratch, m);
    }
}

#[cfg(test)]
mod tests {
    //! Direct AoSoA-8 (`f32x8<S>`) verification on any host (NEON / fallback here, AVX2 on x86-64)
    //! against an independent `f64` oracle, so the AVX2 path is never untested dead code.
    extern crate std;

    use super::{rfft_forward_aosoa8, rfft_inverse_aosoa8};
    use core::f64::consts::PI;
    use fearless_simd::{Fallback, Level, Simd, dispatch};
    use std::{println, vec, vec::Vec};

    /// Deterministic xorshift64 signal in `[-1, 1)`.
    fn signal(n: usize, mut x: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// `f64` radix-2 DIT oracle (bins `0..=N/2`), cross-checked against direct DFT bins.
    fn oracle(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let n = x.len();
        let bits = n.trailing_zeros();
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for (i, &v) in x.iter().enumerate() {
            re[i.reverse_bits() >> (usize::BITS - bits)] = f64::from(v);
        }
        let mut half = 1;
        while half < n {
            let ang = -PI / half as f64;
            for base in (0..n).step_by(2 * half) {
                for j in 0..half {
                    let (si, co) = (ang * j as f64).sin_cos();
                    let (i0, i1) = (base + j, base + j + half);
                    let tr = re[i1] * co - im[i1] * si;
                    let ti = re[i1] * si + im[i1] * co;
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                }
            }
            half *= 2;
        }
        for k in [0, 1, n / 3, n / 2] {
            let (mut dr, mut di) = (0.0f64, 0.0f64);
            for (t, &v) in x.iter().enumerate() {
                let a = -2.0 * PI * ((k * t) % n) as f64 / n as f64;
                dr += f64::from(v) * a.cos();
                di += f64::from(v) * a.sin();
            }
            assert!(
                (re[k] - dr).abs() < 1e-9 && (im[k] - di).abs() < 1e-9,
                "f64 oracle diverged from direct DFT at N={n} k={k}"
            );
        }
        re.truncate(n / 2 + 1);
        im.truncate(n / 2 + 1);
        (re, im)
    }

    /// Returns `(min forward SNR, min inverse SNR, max Parseval error)` over `N = 64..=16384`.
    fn check_w8<S: Simd>(simd: S) -> (f64, f64, f64) {
        let (mut fwd_min, mut inv_min, mut parseval_max) = (f64::INFINITY, f64::INFINITY, 0.0f64);
        for log2n in 6..=14 {
            let n = 1usize << log2n;
            let m = n / 2;
            let x = signal(n, 0x9E37_79B9_7F4A_7C15 ^ n as u64);
            let (xr, xi) = oracle(&x);

            // NaN-poisoned outputs/scratch: any element the kernel fails to write breaks the SNR.
            let mut sr = vec![f32::NAN; m + 1];
            let mut si = vec![f32::NAN; m + 1];
            let mut scratch = vec![f32::NAN; n];
            rfft_forward_aosoa8(simd, &x, &mut sr, &mut si, &mut scratch, m);
            assert!(si[0] == 0.0 && si[m] == 0.0, "N={n}: DC/Nyquist imag not 0");

            let (mut sig, mut err, mut e_f) = (0.0f64, 0.0f64, 0.0f64);
            for k in 0..=m {
                let w = if k == 0 || k == m { 1.0 } else { 2.0 };
                let (cr, ci) = (f64::from(sr[k]), f64::from(si[k]));
                sig += w * (xr[k] * xr[k] + xi[k] * xi[k]);
                err += w * ((cr - xr[k]).powi(2) + (ci - xi[k]).powi(2));
                e_f += w * (cr * cr + ci * ci);
            }
            let snr_fwd = 10.0 * (sig / err).log10();
            let e_t: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
            let parseval = (e_f / n as f64 - e_t).abs() / e_t;
            assert!(
                snr_fwd > 120.0,
                "N={n}: forward SNR {snr_fwd:.2} dB <= 120 dB"
            );
            assert!(
                parseval < 1e-5,
                "N={n}: Parseval error {parseval:e} >= 1e-5"
            );

            let spec_re: Vec<f32> = xr.iter().map(|&v| v as f32).collect();
            let mut spec_im: Vec<f32> = xi.iter().map(|&v| v as f32).collect();
            spec_im[0] = 0.0;
            spec_im[m] = 0.0;
            let mut y = vec![f32::NAN; n];
            scratch.fill(f32::NAN);
            rfft_inverse_aosoa8(simd, &spec_re, &spec_im, &mut y, &mut scratch, m);
            let (mut sig, mut err) = (0.0f64, 0.0f64);
            for (&a, &b) in x.iter().zip(&y) {
                sig += f64::from(a).powi(2);
                err += (f64::from(b) - f64::from(a)).powi(2);
            }
            let snr_inv = 10.0 * (sig / err).log10();
            assert!(
                snr_inv > 120.0,
                "N={n}: inverse SNR {snr_inv:.2} dB <= 120 dB"
            );

            fwd_min = fwd_min.min(snr_fwd);
            inv_min = inv_min.min(snr_inv);
            parseval_max = parseval_max.max(parseval);
        }
        (fwd_min, inv_min, parseval_max)
    }

    #[test]
    fn aosoa8_matches_f64_oracle_all_sizes() {
        let fb = check_w8(Fallback::new());
        let level = Level::try_detect().unwrap_or(Level::baseline());
        let best = dispatch!(level, simd => check_w8(simd));
        let rom = crate::SimdFft::rom_table_bytes();
        println!("AoSoA-8 ROM {rom} B fallback (fwd_snr_min, inv_snr_min, parseval_max) = {fb:?}");
        println!("AoSoA-8 {level:?} (fwd_snr_min, inv_snr_min, parseval_max) = {best:?}");
    }

    /// AoSoA-4 + FMA vs AoSoA-8 at the AVX2 level (forced even on AVX-512 hosts), plus the path
    /// `SimdBackend::detect()` dispatches on this host (AVX-512: SoA Stockham). Rounds rotate the
    /// variant order; each cell is the median of 31 batches.
    /// `cargo test --release --features std --lib aosoa8_vs_aosoa4_avx2 -- --ignored --nocapture`
    /// (needs `std` for `SimdBackend::detect()`).
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    #[ignore = "benchmark: run with --ignored --nocapture"]
    fn aosoa8_vs_aosoa4_avx2() {
        let Some(tok) = Level::try_detect().and_then(|l| l.as_avx2()) else {
            println!("AVX2 unavailable: skipped");
            return;
        };
        let cpu = std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("model name"))
                    .and_then(|l| l.split(':').nth(1))
                    .map(|v| v.trim().into())
            })
            .or_else(|| std::env::var("PROCESSOR_IDENTIFIER").ok())
            .unwrap_or_else(|| "unknown".into());
        let rounds = 21;
        // [log2n - 6][variant: AoSoA-4, AoSoA-8, detect()][round] = (fwd_ns, inv_ns)
        let v = vec![(0.0f64, 0.0f64); rounds];
        let mut t = vec![[v.clone(), v.clone(), v]; 9];
        dispatch!(Level::Avx2(tok), simd => bench_rounds(simd, &mut t));
        let best = crate::SimdBackend::detect().name();
        println!("CPU: {cpu}; AoSoA-4/8 at Avx2 (forced), detect() = {best}; {rounds} rounds");
        println!(
            "     N | AoSoA-4 fwd/inv ns (min) | AoSoA-8 fwd/inv ns (min) | W8 vs W4 min | median per-round | detect() fwd+inv | W8 vs detect()"
        );
        for (i, row) in t.iter().enumerate() {
            let min = |v: &[(f64, f64)]| {
                v.iter().fold((f64::INFINITY, f64::INFINITY), |a, b| {
                    (a.0.min(b.0), a.1.min(b.1))
                })
            };
            let (a, b) = (min(&row[0]), min(&row[1]));
            let mut d: Vec<f64> = row[0]
                .iter()
                .zip(&row[1])
                .map(|(x, y)| ((y.0 + y.1) / (x.0 + x.1) - 1.0) * 100.0)
                .collect();
            d.sort_by(f64::total_cmp);
            let c = min(&row[2]);
            println!(
                "{:>6} | {:>10.1} / {:>10.1} | {:>10.1} / {:>10.1} | {:>+11.1}% | {:>+15.1}% | {:>16.1} | {:>+13.1}%",
                64usize << i,
                a.0,
                a.1,
                b.0,
                b.1,
                ((b.0 + b.1) / (a.0 + a.1) - 1.0) * 100.0,
                d[rounds / 2],
                c.0 + c.1,
                ((b.0 + b.1) / (c.0 + c.1) - 1.0) * 100.0
            );
        }
    }

    /// Fills `t` (see `aosoa8_vs_aosoa4_avx2`); no closures, so every kernel inlines into the
    /// `vectorize` context of `S` (an outlined closure would lose `avx2,fma`).
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[inline(always)]
    fn bench_rounds<S: Simd>(simd: S, t: &mut [[Vec<(f64, f64)>; 3]]) {
        use super::{rfft_forward_aosoa4, rfft_inverse_aosoa4};
        use crate::{FftBackend, FftSize, SimdBackend, SimdFft};
        let fft = SimdFft::new(SimdBackend::detect());
        use std::time::Instant;
        macro_rules! median_ns {
            ($calls:expr, $body:expr) => {{
                let mut v = [0.0f64; 31];
                for b in &mut v {
                    let t0 = Instant::now();
                    for _ in 0..$calls {
                        $body;
                    }
                    *b = t0.elapsed().as_nanos() as f64 / $calls as f64;
                }
                v.sort_by(f64::total_cmp);
                v[15]
            }};
        }
        for r in 0..t[0][0].len() {
            for (i, cell) in t.iter_mut().enumerate() {
                let n = 64usize << i;
                let m = n / 2;
                let calls = (65536 / n).max(2);
                let x = signal(n, 0x5EED ^ n as u64);
                let (mut sr, mut si, mut y, mut sc) = (
                    vec![0.0f32; m + 1],
                    vec![0.0f32; m + 1],
                    vec![0.0f32; n],
                    vec![0.0f32; n],
                );
                for k in [r % 3, (r + 1) % 3, (r + 2) % 3] {
                    cell[k][r] = if k == 0 {
                        let f = median_ns!(calls, {
                            rfft_forward_aosoa4(simd, &x, &mut sr, &mut si, &mut sc, m);
                            core::hint::black_box(&sr);
                        });
                        let i = median_ns!(calls, {
                            rfft_inverse_aosoa4(simd, &sr, &si, &mut y, &mut sc, m);
                            core::hint::black_box(&y);
                        });
                        (f, i)
                    } else if k == 2 {
                        let size = FftSize::ALL[i];
                        let f = median_ns!(calls, {
                            fft.rfft_forward(size, &x, &mut sr, &mut si, &mut sc)
                                .unwrap();
                            core::hint::black_box(&sr);
                        });
                        let i = median_ns!(calls, {
                            fft.rfft_inverse(size, &sr, &si, &mut y, &mut sc).unwrap();
                            core::hint::black_box(&y);
                        });
                        (f, i)
                    } else {
                        let f = median_ns!(calls, {
                            rfft_forward_aosoa8(simd, &x, &mut sr, &mut si, &mut sc, m);
                            core::hint::black_box(&sr);
                        });
                        let i = median_ns!(calls, {
                            rfft_inverse_aosoa8(simd, &sr, &si, &mut y, &mut sc, m);
                            core::hint::black_box(&y);
                        });
                        (f, i)
                    };
                }
            }
        }
    }
}
