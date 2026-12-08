// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared `f32` SIMD mixed-radix complex multiply, Winograd R3/R5 butterfly codelets, and
//! re-anchored vector twiddle streamer (`REANCHOR = 32` elements, `0` vector `fneg`).

use crate::dsp::arch_policy::mul_diff;
use crate::dsp::two_table::{TWO_TABLE_MAX_N, twiddle_pow2_f32};
use crate::engine::mixed_radix::trig::float::{
    K51_F32, S3_F32, S51_F32, S52_F32, anchor_vec_f32, twiddle_f64_dir,
};
use fearless_simd::{Simd, prelude::*};

#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::mixed_radix) fn cmul_v<S: Simd, V: SimdFloat<S, Element = f32>>(
    xr: V,
    xi: V,
    wr: V,
    wi: V,
) -> (V, V) {
    (mul_diff!(xr, wr, xi, wi), xr.mul_add(wi, xi * wr))
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::mixed_radix) fn cmul_dir_v<
    S: Simd,
    V: SimdFloat<S, Element = f32>,
    const CONJ: bool,
>(
    xr: V,
    xi: V,
    wr: V,
    wi: V,
) -> (V, V) {
    if !CONJ {
        (mul_diff!(xr, wr, xi, wi), xr.mul_add(wi, xi * wr))
    } else {
        (xr.mul_add(wr, xi * wi), mul_diff!(xi, wr, xr, wi))
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::mixed_radix) fn r3_bfly_v<
    S: Simd,
    V: SimdFloat<S, Element = f32>,
    const INV: bool,
>(
    simd: S,
    x0: (V, V),
    x1: (V, V),
    x2: (V, V),
) -> [(V, V); 3] {
    let neg_half = V::splat(simd, -0.5f32);
    let s3 = V::splat(simd, if INV { -S3_F32 } else { S3_F32 });
    let (t1r, t1i) = (x1.0 + x2.0, x1.1 + x2.1);
    let (m1r, m1i) = (neg_half.mul_add(t1r, x0.0), neg_half.mul_add(t1i, x0.1));
    let (m2r, m2i) = (s3 * (x1.0 - x2.0), s3 * (x1.1 - x2.1));
    [
        (x0.0 + t1r, x0.1 + t1i),
        (m1r + m2i, m1i - m2r),
        (m1r - m2i, m1i + m2r),
    ]
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::mixed_radix) fn r5_bfly_v<
    S: Simd,
    V: SimdFloat<S, Element = f32>,
    const INV: bool,
>(
    simd: S,
    x: [(V, V); 5],
) -> [(V, V); 5] {
    let neg_qtr = V::splat(simd, -0.25f32);
    let k51 = V::splat(simd, K51_F32);
    let s51 = V::splat(simd, if INV { -S51_F32 } else { S51_F32 });
    let neg_s51 = V::splat(simd, if INV { S51_F32 } else { -S51_F32 });
    let s52 = V::splat(simd, if INV { -S52_F32 } else { S52_F32 });

    let (t1r, t1i, t3r, t3i) = (
        x[1].0 + x[4].0,
        x[1].1 + x[4].1,
        x[1].0 - x[4].0,
        x[1].1 - x[4].1,
    );
    let (t2r, t2i, t4r, t4i) = (
        x[2].0 + x[3].0,
        x[2].1 + x[3].1,
        x[2].0 - x[3].0,
        x[2].1 - x[3].1,
    );
    let (t5r, t5i) = (t1r + t2r, t1i + t2i);
    let (m0r, m0i) = (neg_qtr.mul_add(t5r, x[0].0), neg_qtr.mul_add(t5i, x[0].1));
    let (m1r, m1i) = (k51 * (t1r - t2r), k51 * (t1i - t2i));
    let (r1r, r1i, r2r, r2i) = (m0r + m1r, m0i + m1i, m0r - m1r, m0i - m1i);
    let (q1r, q1i) = (s51.mul_add(t3r, s52 * t4r), s51.mul_add(t3i, s52 * t4i));
    let (q2r, q2i) = (
        neg_s51.mul_add(t4r, s52 * t3r),
        neg_s51.mul_add(t4i, s52 * t3i),
    );
    [
        (x[0].0 + t5r, x[0].1 + t5i),
        (r1r + q1i, r1i - q1r),
        (r2r + q2i, r2i - q2r),
        (r2r - q2i, r2i + q2r),
        (r1r - q1i, r1i + q1r),
    ]
}

/// Vector twiddle stream over `p = 0, W, 2W, ... < l` (`REANCHOR = 32` elements), supporting
/// precomputed `tw_odd`, fast `two_table` pow2 lookup, and `f64`-anchored recurrence.
pub(in crate::engine::mixed_radix) struct TwStreamF32<S: Simd, const W: usize, const INV: bool> {
    den: u64,
    is_pow2_rom: bool,
    step1: (f64, f64),
    step_wr: S::f32s,
    step_wi: S::f32s,
    w1r: S::f32s,
    w1i: S::f32s,
}

impl<S: Simd, const W: usize, const INV: bool> TwStreamF32<S, W, INV> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::engine::mixed_radix) fn new(simd: S, den: u64) -> Self {
        let is_pow2_rom = den.is_power_of_two() && (den as usize) <= TWO_TABLE_MAX_N;
        let step1 = if is_pow2_rom {
            (1.0, 0.0)
        } else {
            twiddle_f64_dir(1, den, INV)
        };
        let step_w = if is_pow2_rom {
            (1.0, 0.0)
        } else {
            twiddle_f64_dir(W as u64, den, INV)
        };
        let z = S::f32s::splat(simd, 0.0);
        Self {
            den,
            is_pow2_rom,
            step1,
            step_wr: S::f32s::splat(simd, step_w.0 as f32),
            step_wi: S::f32s::splat(simd, step_w.1 as f32),
            w1r: z,
            w1i: z,
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn load_pow2(&self, simd: S, p: usize, u: usize) -> (S::f32s, S::f32s) {
        let (mut br, mut bi) = ([0.0f32; W], [0.0f32; W]);
        let den_u = self.den as usize;
        for (lane, (r_s, i_s)) in br.iter_mut().zip(bi.iter_mut()).enumerate() {
            let (c, s) = twiddle_pow2_f32(den_u, (p + lane) * u);
            (*r_s, *i_s) = (c, if INV { s } else { -s });
        }
        (
            S::f32s::from_slice(simd, &br),
            S::f32s::from_slice(simd, &bi),
        )
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::engine::mixed_radix) fn next_w1(
        &mut self,
        simd: S,
        p: usize,
        tw_odd: Option<&[f32]>,
    ) -> (S::f32s, S::f32s) {
        if let Some(tbl) = tw_odd {
            let len = tbl.len() / 2;
            return (
                S::f32s::from_slice(simd, &tbl[p..p + W]),
                S::f32s::from_slice(simd, &tbl[len + p..len + p + W]),
            );
        }
        if self.is_pow2_rom {
            return self.load_pow2(simd, p, 1);
        }
        if (p & 15) == 0 {
            let (br, bi) = anchor_vec_f32::<W>(0, p, 1, self.den, INV, self.step1);
            self.w1r = S::f32s::from_slice(simd, &br);
            self.w1i = S::f32s::from_slice(simd, &bi);
        } else {
            (self.w1r, self.w1i) =
                cmul_v::<S, S::f32s>(self.w1r, self.w1i, self.step_wr, self.step_wi);
        }
        (self.w1r, self.w1i)
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(in crate::engine::mixed_radix) fn harmonic(
        &self,
        simd: S,
        p: usize,
        u: usize,
        l: usize,
        tw_odd: Option<&[f32]>,
        w1: (S::f32s, S::f32s),
        w2: (S::f32s, S::f32s),
    ) -> (S::f32s, S::f32s) {
        if let Some(tbl) = tw_odd {
            let base = (u - 1) * 2 * l;
            return (
                S::f32s::from_slice(simd, &tbl[base + p..base + p + W]),
                S::f32s::from_slice(simd, &tbl[base + l + p..base + l + p + W]),
            );
        }
        if self.is_pow2_rom {
            return self.load_pow2(simd, p, u);
        }
        match u {
            2 => cmul_v::<S, S::f32s>(w1.0, w1.1, w1.0, w1.1),
            3 => cmul_v::<S, S::f32s>(w2.0, w2.1, w1.0, w1.1),
            _ => cmul_v::<S, S::f32s>(w2.0, w2.1, w2.0, w2.1),
        }
    }
}
