// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! True Bailey Four-Step FFT (`N = n1 * n2 > 16384`, up to `N = 2^20`) with **1 single global
//! transpose**: `I_W ⊗ DFT_{n1}` directly on input (zero Transpose 0) + fused re-anchored
//! `W_N^{± k1 c}` twiddles -> contiguous `DFT_{n2}` (`cfft_aosoa_f32` / `cfft_direct_f64_simd_split`)
//! -> single L1d-tiled `W x W` transpose.

#[cfg(feature = "f32")]
use crate::cfft::f32_core::{cfft_direct_f32_scalar, cfft_direct_f32_simd};
#[cfg(feature = "f32")]
use crate::cfft::four_step_col::four_step_step1_f32_simd;
#[cfg(feature = "f64")]
use crate::cfft::four_step_col::four_step_step1_f64_simd;
use crate::cfft::four_step_factors;
use crate::cfft::four_step_scalar::{Step1Io, four_step_step1_scalar};
use crate::simd::prelude::*;
use crate::split::{blocks, blocks_mut};
#[cfg(feature = "f32")]
use crate::transpose::{transpose_tiled_f32, transpose_tiled_f32_scalar};
#[cfg(feature = "f64")]
use crate::transpose::{transpose_tiled_f64, transpose_tiled_f64_scalar};
use core::num::NonZero;

/// Shared Four-Step driver: Step 1+2 into the `n1 x n2` matrix held by `io`, `n1` row DFTs of
/// length `n2` from the matrix into the scratch planes, then the single transpose back into the
/// matrix. A buffer shorter than the plan's contract leaves the output untouched; the public
/// plans reject such buffers before any kernel runs.
#[cfg_attr(not(debug_assertions), inline(always))]
fn four_step<F>(
    mut io: Step1Io<'_, F>,
    scratch: &mut [F],
    n: usize,
    step1: impl FnOnce(&mut Step1Io<'_, F>, &mut [F], &mut [F], usize, usize),
    mut row: impl FnMut(&[F], &[F], &mut [F], &mut [F], &mut [F], usize),
    mut transpose: impl FnMut(&[F], &mut [F], usize, usize),
) {
    let (n1, n2) = four_step_factors(n);
    let Some(row_len) = NonZero::new(n2) else {
        return;
    };
    let Some((buf_re, rest)) = scratch.split_at_mut_checked(n) else {
        return;
    };
    let Some((buf_im, sub_sc)) = rest.split_at_mut_checked(n) else {
        return;
    };
    step1(&mut io, buf_re, buf_im, n1, n2);
    // Step 1 wrote the matrix into the output planes (`dst`) in both modes.
    let (mat_re, mat_im) = io.dst();
    let rows = blocks(&*mat_re, row_len).zip(blocks(&*mat_im, row_len));
    let dst = blocks_mut(&mut *buf_re, row_len).zip(blocks_mut(&mut *buf_im, row_len));
    for ((r_re, r_im), (b_re, b_im)) in rows.zip(dst) {
        row(r_re, r_im, b_re, b_im, &mut *sub_sc, n2);
    }
    transpose(buf_re, mat_re, n1, n2);
    transpose(buf_im, mat_im, n1, n2);
}

/// `Step1Io` over the first `n` elements of each plane, or `None` when a plane is shorter.
#[cfg_attr(not(debug_assertions), inline(always))]
fn out_of_place<'a, F>(
    in_re: &'a [F],
    in_im: &'a [F],
    out_re: &'a mut [F],
    out_im: &'a mut [F],
    n: usize,
) -> Option<Step1Io<'a, F>> {
    Some(Step1Io::OutOfPlace {
        in_re: in_re.get(..n)?,
        in_im: in_im.get(..n)?,
        out_re: out_re.get_mut(..n)?,
        out_im: out_im.get_mut(..n)?,
    })
}

/// In-place counterpart of [`out_of_place`].
#[cfg_attr(not(debug_assertions), inline(always))]
fn in_place<'a, F>(re: &'a mut [F], im: &'a mut [F], n: usize) -> Option<Step1Io<'a, F>> {
    Some(Step1Io::InPlace {
        re: re.get_mut(..n)?,
        im: im.get_mut(..n)?,
    })
}

/// `f64` SIMD row DFT: the AoSoA kernel takes the sub-scratch as two `n2` halves.
#[cfg(feature = "f64")]
#[cfg_attr(not(debug_assertions), inline(always))]
fn row_f64_simd<I: Isa, const INV: bool>(
    isa: I,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    sub_sc: &mut [f64],
    n2: usize,
) {
    use crate::f64_fft::aosoa::cfft_direct_f64_simd_split;
    if let Some((sub_lo, sub_hi)) = sub_sc.split_at_mut_checked(n2) {
        cfft_direct_f64_simd_split::<I, INV>(isa, in_re, in_im, out_re, out_im, sub_lo, sub_hi, n2);
    }
}

/// Bailey Four-Step `f32` out-of-place CFFT (`N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
pub(crate) fn four_step_cfft_f32_scalar<const INV: bool>(
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    if let Some(io) = out_of_place(in_re, in_im, out_re, out_im, n) {
        four_step(
            io,
            scratch,
            n,
            four_step_step1_scalar::<f32, INV>,
            cfft_direct_f32_scalar::<INV>,
            transpose_tiled_f32_scalar,
        );
    }
}

/// Bailey Four-Step `f32` in-place CFFT (scalar, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
pub(crate) fn four_step_cfft_f32_ip_scalar<const INV: bool>(
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    if let Some(io) = in_place(re, im, n) {
        four_step(
            io,
            scratch,
            n,
            four_step_step1_scalar::<f32, INV>,
            cfft_direct_f32_scalar::<INV>,
            transpose_tiled_f32_scalar,
        );
    }
}

/// Bailey Four-Step `f32` out-of-place CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_cfft_f32_simd<I: Isa, const INV: bool>(
    isa: I,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    if let Some(io) = out_of_place(in_re, in_im, out_re, out_im, n) {
        four_step(
            io,
            scratch,
            n,
            |io, br, bi, n1, n2| four_step_step1_f32_simd::<I, INV>(isa, io, br, bi, n1, n2),
            |ir, ii, or, oi, sc, n2| cfft_direct_f32_simd::<I, INV>(isa, ir, ii, or, oi, sc, n2),
            |src, dst, n1, n2| transpose_tiled_f32(isa, src, dst, n1, n2),
        );
    }
}

/// Bailey Four-Step `f32` in-place CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_cfft_f32_ip_simd<I: Isa, const INV: bool>(
    isa: I,
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    if let Some(io) = in_place(re, im, n) {
        four_step(
            io,
            scratch,
            n,
            |io, br, bi, n1, n2| four_step_step1_f32_simd::<I, INV>(isa, io, br, bi, n1, n2),
            |ir, ii, or, oi, sc, n2| cfft_direct_f32_simd::<I, INV>(isa, ir, ii, or, oi, sc, n2),
            |src, dst, n1, n2| transpose_tiled_f32(isa, src, dst, n1, n2),
        );
    }
}

/// Bailey Four-Step `f64` out-of-place CFFT (scalar, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
pub(crate) fn four_step_cfft_f64_scalar<const INV: bool>(
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    use crate::f64_fft::scalar::cfft_direct_f64_scalar;
    if let Some(io) = out_of_place(in_re, in_im, out_re, out_im, n) {
        four_step(
            io,
            scratch,
            n,
            four_step_step1_scalar::<f64, INV>,
            cfft_direct_f64_scalar::<INV>,
            transpose_tiled_f64_scalar,
        );
    }
}

/// Bailey Four-Step `f64` in-place CFFT (scalar, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
pub(crate) fn four_step_cfft_f64_ip_scalar<const INV: bool>(
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    use crate::f64_fft::scalar::cfft_direct_f64_scalar;
    if let Some(io) = in_place(re, im, n) {
        four_step(
            io,
            scratch,
            n,
            four_step_step1_scalar::<f64, INV>,
            cfft_direct_f64_scalar::<INV>,
            transpose_tiled_f64_scalar,
        );
    }
}

/// Bailey Four-Step `f64` out-of-place CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_cfft_f64_simd<I: Isa, const INV: bool>(
    isa: I,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if let Some(io) = out_of_place(in_re, in_im, out_re, out_im, n) {
        four_step(
            io,
            scratch,
            n,
            |io, br, bi, n1, n2| four_step_step1_f64_simd::<I, INV>(isa, io, br, bi, n1, n2),
            |ir, ii, or, oi, sc, n2| row_f64_simd::<I, INV>(isa, ir, ii, or, oi, sc, n2),
            |src, dst, n1, n2| transpose_tiled_f64(isa, src, dst, n1, n2),
        );
    }
}

/// Bailey Four-Step `f64` in-place CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_cfft_f64_ip_simd<I: Isa, const INV: bool>(
    isa: I,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if let Some(io) = in_place(re, im, n) {
        four_step(
            io,
            scratch,
            n,
            |io, br, bi, n1, n2| four_step_step1_f64_simd::<I, INV>(isa, io, br, bi, n1, n2),
            |ir, ii, or, oi, sc, n2| row_f64_simd::<I, INV>(isa, ir, ii, or, oi, sc, n2),
            |src, dst, n1, n2| transpose_tiled_f64(isa, src, dst, n1, n2),
        );
    }
}
