// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared Bailey Four-Step scalar numeric trait, aliasing-free `Step1Io`, and scalar
//! single-transpose Step 1+2 kernel (`I_{n2} ⊗ DFT_{n1}` + fused twiddles).

use crate::split::{
    blocks, blocks_mut, column, column_mut, lockstep4, lockstep8, parts, parts_mut, zip4, zip4_mut,
};
#[cfg(feature = "f32")]
use crate::tables::{FRAC_1_SQRT_2_F32, twiddle_w1_scalar};
#[cfg(feature = "f32")]
use crate::two_table::twiddle_pow2_f32;
#[cfg(feature = "f64")]
use crate::two_table::{FRAC_1_SQRT_2_F64, twiddle_pow2_f64};
use core::num::NonZero;
use core::ops::{Add, Mul, Sub};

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

impl<F> Step1Io<'_, F> {
    /// The planes Step 1 reads (`n1 x n2`, row-major).
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn src(&self) -> (&[F], &[F]) {
        match self {
            Self::OutOfPlace { in_re, in_im, .. } => (in_re, in_im),
            Self::InPlace { re, im } => (re, im),
        }
    }

    /// The planes Step 1 writes (`n1 x n2`, row-major).
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn dst(&mut self) -> (&mut [F], &mut [F]) {
        match self {
            Self::OutOfPlace { out_re, out_im, .. } => (out_re, out_im),
            Self::InPlace { re, im } => (re, im),
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn dft4<F: FourStepFloat, const INV: bool>(xr: [F; 4], xi: [F; 4]) -> ([F; 4], [F; 4]) {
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
}

/// Radix-4 butterfly of Stockham stage `s`, twiddle index `k`: `x[0] + W^k x[1] ..`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_bfly<F: FourStepFloat, const INV: bool>(
    s: usize,
    k: usize,
    xr: [F; 4],
    xi: [F; 4],
) -> ([F; 4], [F; 4]) {
    let ((c1, s1), (c2, s2), (c3, s3)) = F::tw_stage(s, k);
    let (a1r, a1i) = F::cmul_dir::<INV>(xr[1], xi[1], c1, s1);
    let (a2r, a2i) = F::cmul_dir::<INV>(xr[2], xi[2], c2, s2);
    let (a3r, a3i) = F::cmul_dir::<INV>(xr[3], xi[3], c3, s3);
    dft4::<F, INV>([xr[0], a1r, a2r, a3r], [xi[0], a1i, a2i, a3i])
}

/// Pure scalar single-transpose Step 1+2 (`I_{n2} ⊗ DFT_{n1}` + fused twiddles) for `f32`/`f64`.
///
/// Column `c` of the `n1 x n2` input is walked with stride `n2` (no per-load index), transformed
/// in `buf` by Stockham radix-4 (radix-8 first pass when `log2 n1` is odd) and written back to
/// column `c` of the output with the `W_N^{r c}` twiddles fused into the last stage.
pub(crate) fn four_step_step1_scalar<F: FourStepFloat, const INV: bool>(
    io: &mut Step1Io<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    n1: usize,
    n2: usize,
) {
    let n = n1 * n2;
    let Some(stride) = NonZero::new(n2) else {
        return;
    };
    let (Some([a_re, b_re]), Some([a_im, b_im])) =
        (parts_mut::<_, 2>(buf_re, n1), parts_mut::<_, 2>(buf_im, n1))
    else {
        return;
    };
    let scale = if INV { F::scale_inv(n1) } else { F::ONE };
    let first_is_r8 = (n1.trailing_zeros() & 1) == 1;
    let q = n1 >> 2;

    for c in 0..n2 {
        let (mut cur_re, mut cur_im, mut nxt_re, mut nxt_im): (
            &mut [F],
            &mut [F],
            &mut [F],
            &mut [F],
        ) = (&mut *a_re, &mut *a_im, &mut *b_re, &mut *b_im);
        let (src_re, src_im) = io.src();
        if first_is_r8 {
            pass0_r8_col::<F, INV>(src_re, src_im, cur_re, cur_im, n1 >> 3, c, stride, scale);
        } else {
            pass0_r4_col::<F, INV>(src_re, src_im, cur_re, cur_im, q, c, stride, scale);
        }
        let mut s = if first_is_r8 { 8 } else { 4 };
        while s < q {
            stage_r4_buf::<F, INV>(cur_re, cur_im, nxt_re, nxt_im, q, s);
            core::mem::swap(&mut cur_re, &mut nxt_re);
            core::mem::swap(&mut cur_im, &mut nxt_im);
            s <<= 2;
        }
        if s == q {
            let (dst_re, dst_im) = io.dst();
            final_r4_col::<F, INV>(cur_re, cur_im, dst_re, dst_im, n, s, c, stride);
        }
    }
}

/// First radix-4 pass of column `c`: quarter `k` is rows `k q .. (k + 1) q`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r4_col<F: FourStepFloat, const INV: bool>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    q: usize,
    c: usize,
    stride: NonZero<usize>,
    scale: F,
) {
    let rows = q * stride.get();
    let (Some(xr), Some(xi)) = (parts::<_, 4>(src_re, rows), parts::<_, 4>(src_im, rows)) else {
        return;
    };
    let ld = |x: &F| if INV { *x * scale } else { *x };
    let src = lockstep4(xr.map(|p| column(p, c, stride)))
        .zip(lockstep4(xi.map(|p| column(p, c, stride))));
    let dst = dst_re
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(dst_im.as_chunks_mut::<4>().0);
    for ((xr, xi), (dr, di)) in src.zip(dst) {
        (*dr, *di) = dft4::<F, INV>(xr.map(ld), xi.map(ld));
    }
}

/// First radix-8 pass of column `c`: eighth `k` is rows `k q .. (k + 1) q`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r8_col<F: FourStepFloat, const INV: bool>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    q: usize,
    c: usize,
    stride: NonZero<usize>,
    scale: F,
) {
    let rows = q * stride.get();
    let (Some(xr), Some(xi)) = (parts::<_, 8>(src_re, rows), parts::<_, 8>(src_im, rows)) else {
        return;
    };
    let ld = |x: &F| if INV { *x * scale } else { *x };
    let sq = F::SQRT1_2;
    let src = lockstep8(xr.map(|p| column(p, c, stride)))
        .zip(lockstep8(xi.map(|p| column(p, c, stride))));
    let dst = dst_re
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(dst_im.as_chunks_mut::<8>().0);
    for ((xr, xi), (dr, di)) in src.zip(dst) {
        let (x, y) = (xr.map(ld), xi.map(ld));
        let (er, ei) = dft4::<F, INV>([x[0], x[2], x[4], x[6]], [y[0], y[2], y[4], y[6]]);
        let (or, oi) = dft4::<F, INV>([x[1], x[3], x[5], x[7]], [y[1], y[3], y[5], y[7]]);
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
        *dr = [
            er[0] + or[0],
            er[1] + t1r,
            er[2] + t2r,
            er[3] + t3r,
            er[0] - or[0],
            er[1] - t1r,
            er[2] - t2r,
            er[3] - t3r,
        ];
        *di = [
            ei[0] + oi[0],
            ei[1] + t1i,
            ei[2] + t2i,
            ei[3] + t3i,
            ei[0] - oi[0],
            ei[1] - t1i,
            ei[2] - t2i,
            ei[3] - t3i,
        ];
    }
}

/// Inner Stockham radix-4 stage `s` (`4 s < n1`) between the two column buffers.
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r4_buf<F: FourStepFloat, const INV: bool>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    q: usize,
    s: usize,
) {
    let (Some(s_nz), Some(span)) = (NonZero::new(s), s.checked_mul(4).and_then(NonZero::new))
    else {
        return;
    };
    let (Some(sr), Some(si)) = (parts::<_, 4>(src_re, q), parts::<_, 4>(src_im, q)) else {
        return;
    };
    let dst = blocks_mut(dst_re, span).zip(blocks_mut(dst_im, span));
    for ((br, bi), (or, oi)) in lockstep4(sr.map(|x| blocks(x, s_nz)))
        .zip(lockstep4(si.map(|x| blocks(x, s_nz))))
        .zip(dst)
    {
        let (Some(or), Some(oi)) = (parts_mut::<_, 4>(or, s), parts_mut::<_, 4>(oi, s)) else {
            return;
        };
        let lanes = zip4(br).zip(zip4(bi)).zip(zip4_mut(or).zip(zip4_mut(oi)));
        for (k, ((xr, xi), (or, oi))) in lanes.enumerate() {
            let (yr, yi) = stage_bfly::<F, INV>(s, k, xr, xi);
            for ((o, y), (p, z)) in or.into_iter().zip(yr).zip(oi.into_iter().zip(yi)) {
                (*o, *p) = (y, z);
            }
        }
    }
}

/// Last Stockham radix-4 stage (`4 s == n1`): butterfly `k` yields rows `k + j s` of column `c`,
/// each multiplied by `W_N^{(k + j s) c}`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_r4_col<F: FourStepFloat, const INV: bool>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    n: usize,
    s: usize,
    c: usize,
    stride: NonZero<usize>,
) {
    let rows = s * stride.get();
    let (Some(sr), Some(si)) = (parts::<_, 4>(src_re, s), parts::<_, 4>(src_im, s)) else {
        return;
    };
    let (Some(dr), Some(di)) = (
        parts_mut::<_, 4>(dst_re, rows),
        parts_mut::<_, 4>(dst_im, rows),
    ) else {
        return;
    };
    let dst = lockstep4(dr.map(|p| column_mut(p, c, stride)))
        .zip(lockstep4(di.map(|p| column_mut(p, c, stride))));
    for (k, ((xr, xi), (or, oi))) in zip4(sr).zip(zip4(si)).zip(dst).enumerate() {
        let (yr, yi) = stage_bfly::<F, INV>(s, k, xr, xi);
        let mut row = k;
        for ((o, y), (p, z)) in or.into_iter().zip(yr).zip(oi.into_iter().zip(yi)) {
            let (wc, ws) = F::tw_pow2(n, row * c);
            (*o, *p) = F::cmul_dir::<INV>(y, z, wc, ws);
            row += s;
        }
    }
}
