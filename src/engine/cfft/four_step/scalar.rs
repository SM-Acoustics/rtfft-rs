// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared Bailey Four-Step scalar numeric trait, aliasing-free `Step1Io`, and scalar
//! single-transpose Step 1+2 kernel (`I_{n2} ⊗ DFT_{n1}` + fused twiddles).

#[cfg(feature = "f32")]
use crate::dsp::tables::{FRAC_1_SQRT_2_F32, twiddle_w1_scalar};
#[cfg(feature = "f32")]
use crate::dsp::two_table::twiddle_pow2_f32;
#[cfg(feature = "f64")]
use crate::dsp::two_table::{FRAC_1_SQRT_2_F64, twiddle_pow2_f64};
use core::ops::{Add, Mul, Sub};
use fearless_simd::{Simd, prelude::*};

/// Scalar numeric operations shared by `f32` and `f64` Four-Step Step 1 kernels.
pub(crate) trait FourStepFloat:
    Copy + Sized + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const SQRT1_2: Self;
    fn scale_inv(n: usize) -> Self;
    fn tw_pow2(n: usize, k: usize) -> (Self, Self);
    fn tw_stage(stage_s: usize, k: usize) -> ((Self, Self), (Self, Self), (Self, Self));
    fn cmul_dir<const INV: bool>(xr: Self, xi: Self, wc: Self, ws: Self) -> (Self, Self);
}

#[cfg(feature = "f32")]
impl FourStepFloat for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const SQRT1_2: Self = FRAC_1_SQRT_2_F32;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn scale_inv(n: usize) -> Self {
        1.0f32 / (n as f32)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn tw_pow2(n: usize, k: usize) -> (Self, Self) {
        twiddle_pow2_f32(n, k)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn tw_stage(stage_s: usize, k: usize) -> ((Self, Self), (Self, Self), (Self, Self)) {
        if !(4..=4096).contains(&stage_s) {
            let span = stage_s << 2;
            return (
                twiddle_pow2_f32(span, k),
                twiddle_pow2_f32(span, 2 * k),
                twiddle_pow2_f32(span, 3 * k),
            );
        }
        let (c1, s1) = twiddle_w1_scalar(stage_s, k);
        let (c2, s2) = (c1 * c1 - s1 * s1, (c1 + c1) * s1);
        let (c3, s3) = (c1 * c2 - s1 * s2, c1 * s2 + s1 * c2);
        ((c1, s1), (c2, s2), (c3, s3))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn cmul_dir<const INV: bool>(xr: Self, xi: Self, wc: Self, ws: Self) -> (Self, Self) {
        if INV {
            (xr * wc - xi * ws, xr * ws + xi * wc)
        } else {
            (xr * wc + xi * ws, xi * wc - xr * ws)
        }
    }
}

#[cfg(feature = "f64")]
impl FourStepFloat for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const SQRT1_2: Self = FRAC_1_SQRT_2_F64;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn scale_inv(n: usize) -> Self {
        1.0f64 / (n as f64)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn tw_pow2(n: usize, k: usize) -> (Self, Self) {
        twiddle_pow2_f64(n, k)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn tw_stage(stage_s: usize, k: usize) -> ((Self, Self), (Self, Self), (Self, Self)) {
        let (c1, s1) = twiddle_pow2_f64(stage_s << 2, k);
        let (c2, s2) = (c1 * c1 - s1 * s1, (c1 + c1) * s1);
        let (c3, s3) = (c1 * c2 - s1 * s2, c1 * s2 + s1 * c2);
        ((c1, s1), (c2, s2), (c3, s3))
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn cmul_dir<const INV: bool>(xr: Self, xi: Self, wc: Self, ws: Self) -> (Self, Self) {
        if INV {
            (xr * wc - xi * ws, xr * ws + xi * wc)
        } else {
            (xr * wc + xi * ws, xi * wc - xr * ws)
        }
    }
}

/// Source/destination storage for Step 1 (`n1 x n2`), supporting disjoint out-of-place and safe
/// column-disjoint in-place overwrite without copying input.
pub(crate) enum Step1Io<'a, F> {
    OutOfPlace {
        in_re: &'a [F],
        in_im: &'a [F],
        out_re: &'a mut [F],
        out_im: &'a mut [F],
    },
    InPlace {
        re: &'a mut [F],
        im: &'a mut [F],
    },
}

impl<F: FourStepFloat> Step1Io<'_, F> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn ld<S: Simd, V: SimdFloat<S, Element = F>>(
        &self,
        simd: S,
        off: usize,
        w: usize,
    ) -> (V, V) {
        match self {
            Self::OutOfPlace { in_re, in_im, .. } => (
                V::from_slice(simd, &in_re[off..off + w]),
                V::from_slice(simd, &in_im[off..off + w]),
            ),
            Self::InPlace { re, im } => (
                V::from_slice(simd, &re[off..off + w]),
                V::from_slice(simd, &im[off..off + w]),
            ),
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn st<S: Simd, V: SimdFloat<S, Element = F>>(
        &mut self,
        off: usize,
        w: usize,
        vr: V,
        vi: V,
    ) {
        match self {
            Self::OutOfPlace { out_re, out_im, .. } => {
                vr.store_slice(&mut out_re[off..off + w]);
                vi.store_slice(&mut out_im[off..off + w]);
            }
            Self::InPlace { re, im } => {
                vr.store_slice(&mut re[off..off + w]);
                vi.store_slice(&mut im[off..off + w]);
            }
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld1(&self, off: usize) -> (F, F) {
        match self {
            Self::OutOfPlace { in_re, in_im, .. } => (in_re[off], in_im[off]),
            Self::InPlace { re, im } => (re[off], im[off]),
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn st1(&mut self, off: usize, vr: F, vi: F) {
        match self {
            Self::OutOfPlace { out_re, out_im, .. } => {
                out_re[off] = vr;
                out_im[off] = vi;
            }
            Self::InPlace { re, im } => {
                re[off] = vr;
                im[off] = vi;
            }
        }
    }
}

/// Pure scalar single-transpose Step 1+2 (`I_{n2} ⊗ DFT_{n1}` + fused twiddles) for `f32`/`f64`.
pub(crate) fn four_step_step1_scalar<F: FourStepFloat, const INV: bool>(
    io: &mut Step1Io<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    n1: usize,
    n2: usize,
) {
    let n = n1 * n2;
    let (a_re, b_re) = buf_re[..2 * n1].split_at_mut(n1);
    let (a_im, b_im) = buf_im[..2 * n1].split_at_mut(n1);
    let scale = if INV { F::scale_inv(n1) } else { F::ONE };
    let first_is_r8 = (n1.trailing_zeros() & 1) == 1;
    let dft4 = |xr: [F; 4], xi: [F; 4]| -> ([F; 4], [F; 4]) {
        let (a0r, a0i) = (xr[0] + xr[2], xi[0] + xi[2]);
        let (a1r, a1i) = (xr[0] - xr[2], xi[0] - xi[2]);
        let (a2r, a2i) = (xr[1] + xr[3], xi[1] + xi[3]);
        let (a3r, a3i) = (xr[1] - xr[3], xi[1] - xi[3]);
        if INV {
            (
                [a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i],
                [a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r],
            )
        } else {
            (
                [a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i],
                [a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r],
            )
        }
    };
    let ld_s = |io: &Step1Io<'_, F>, off: usize| -> (F, F) {
        let (r, i) = io.ld1(off);
        if INV { (r * scale, i * scale) } else { (r, i) }
    };

    for c in 0..n2 {
        let (mut cur_re, mut cur_im, mut nxt_re, mut nxt_im): (
            &mut [F],
            &mut [F],
            &mut [F],
            &mut [F],
        ) = (a_re, a_im, b_re, b_im);
        if !first_is_r8 {
            let q = n1 >> 2;
            for p in 0..q {
                let (x0r, x0i) = ld_s(io, p * n2 + c);
                let (x1r, x1i) = ld_s(io, (p + q) * n2 + c);
                let (x2r, x2i) = ld_s(io, (p + 2 * q) * n2 + c);
                let (x3r, x3i) = ld_s(io, (p + 3 * q) * n2 + c);
                let (yr, yi) = dft4([x0r, x1r, x2r, x3r], [x0i, x1i, x2i, x3i]);
                for k in 0..4 {
                    cur_re[p * 4 + k] = yr[k];
                    cur_im[p * 4 + k] = yi[k];
                }
            }
        } else {
            let q = n1 >> 3;
            let sq = F::SQRT1_2;
            for p in 0..q {
                let b = p * n2 + c;
                let s1 = q * n2;
                let (x0r, x0i) = ld_s(io, b);
                let (x1r, x1i) = ld_s(io, b + s1);
                let (x2r, x2i) = ld_s(io, b + 2 * s1);
                let (x3r, x3i) = ld_s(io, b + 3 * s1);
                let (x4r, x4i) = ld_s(io, b + 4 * s1);
                let (x5r, x5i) = ld_s(io, b + 5 * s1);
                let (x6r, x6i) = ld_s(io, b + 6 * s1);
                let (x7r, x7i) = ld_s(io, b + 7 * s1);
                let (er, ei) = dft4([x0r, x2r, x4r, x6r], [x0i, x2i, x4i, x6i]);
                let (or, oi) = dft4([x1r, x3r, x5r, x7r], [x1i, x3i, x5i, x7i]);
                let (t1r, t1i, t2r, t2i, t3r, t3i) = if INV {
                    (
                        (or[1] - oi[1]) * sq,
                        (or[1] + oi[1]) * sq,
                        F::ZERO - oi[2],
                        or[2],
                        F::ZERO - (or[3] + oi[3]) * sq,
                        (or[3] - oi[3]) * sq,
                    )
                } else {
                    (
                        (or[1] + oi[1]) * sq,
                        (oi[1] - or[1]) * sq,
                        oi[2],
                        F::ZERO - or[2],
                        (oi[3] - or[3]) * sq,
                        F::ZERO - (or[3] + oi[3]) * sq,
                    )
                };
                let o = p * 8;
                cur_re[o] = er[0] + or[0];
                cur_im[o] = ei[0] + oi[0];
                cur_re[o + 1] = er[1] + t1r;
                cur_im[o + 1] = ei[1] + t1i;
                cur_re[o + 2] = er[2] + t2r;
                cur_im[o + 2] = ei[2] + t2i;
                cur_re[o + 3] = er[3] + t3r;
                cur_im[o + 3] = ei[3] + t3i;
                cur_re[o + 4] = er[0] - or[0];
                cur_im[o + 4] = ei[0] - oi[0];
                cur_re[o + 5] = er[1] - t1r;
                cur_im[o + 5] = ei[1] - t1i;
                cur_re[o + 6] = er[2] - t2r;
                cur_im[o + 6] = ei[2] - t2i;
                cur_re[o + 7] = er[3] - t3r;
                cur_im[o + 7] = ei[3] - t3i;
            }
        }
        let mut s = if first_is_r8 { 8 } else { 4 };
        let q = n1 >> 2;
        while s < n1 {
            let blocks = q / s;
            let span = s << 2;
            let is_last = span == n1;
            for p in 0..blocks {
                for k in 0..s {
                    let ((c1, s1), (c2, s2), (c3, s3)) = F::tw_stage(s, k);
                    let ib = p * s + k;
                    let (a1r, a1i) = F::cmul_dir::<INV>(cur_re[ib + q], cur_im[ib + q], c1, s1);
                    let (a2r, a2i) =
                        F::cmul_dir::<INV>(cur_re[ib + 2 * q], cur_im[ib + 2 * q], c2, s2);
                    let (a3r, a3i) =
                        F::cmul_dir::<INV>(cur_re[ib + 3 * q], cur_im[ib + 3 * q], c3, s3);
                    let (yr, yi) = dft4([cur_re[ib], a1r, a2r, a3r], [cur_im[ib], a1i, a2i, a3i]);
                    let ob = p * span + k;
                    if !is_last {
                        for qi in 0..4 {
                            nxt_re[ob + qi * s] = yr[qi];
                            nxt_im[ob + qi * s] = yi[qi];
                        }
                    } else {
                        for qi in 0..4 {
                            let row = ob + qi * s;
                            let (wc, ws) = F::tw_pow2(n, row * c);
                            let (zr, zi) = F::cmul_dir::<INV>(yr[qi], yi[qi], wc, ws);
                            io.st1(row * n2 + c, zr, zi);
                        }
                    }
                }
            }
            core::mem::swap(&mut cur_re, &mut nxt_re);
            core::mem::swap(&mut cur_im, &mut nxt_im);
            s <<= 2;
        }
    }
}
