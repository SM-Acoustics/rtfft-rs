// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Bailey Four-Step FFT (`N = N1 * N2 > 16384`, up to `N = 2^20`) with L1d-tiled SIMD `W x W`
//! in-register transposition and fused twiddle + transpose (Step 2+3).

#[cfg(feature = "f32")]
use crate::cfft::f32_core::{
    cfft_direct_f32_in_place_scalar, cfft_direct_f32_in_place_simd, cfft_direct_f32_scalar,
    cfft_direct_f32_simd,
};
use crate::cfft::four_step_factors;
#[cfg(feature = "f32")]
use crate::transpose::{
    transpose_tiled_f32, transpose_tiled_f32_scalar, transpose_twiddle_f32,
    transpose_twiddle_f32_scalar,
};
#[cfg(feature = "f64")]
use crate::transpose::{
    transpose_tiled_f64, transpose_tiled_f64_scalar, transpose_twiddle_f64,
    transpose_twiddle_f64_scalar,
};
use fearless_simd::Simd;

/// Bailey Four-Step `f32` CFFT (pure scalar, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
pub(crate) fn four_step_cfft_f32_scalar<const INV: bool>(
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    // Step 0: transpose N1 x N2 -> N2 x N1 into `buf`.
    transpose_tiled_f32_scalar(&in_re[..n], buf_re, n1, n2);
    transpose_tiled_f32_scalar(&in_im[..n], buf_im, n1, n2);

    // Step 1: N2 contiguous length-N1 CFFTs (`buf` -> `out`).
    for r in 0..n2 {
        let off = r * n1;
        cfft_direct_f32_scalar::<INV>(
            &buf_re[off..off + n1],
            &buf_im[off..off + n1],
            &mut out_re[off..off + n1],
            &mut out_im[off..off + n1],
            sub_sc,
            n1,
        );
    }

    // Step 2+3 fused: multiply W_N^{± r*c} + transpose N2 x N1 -> N1 x N2 (`out` -> `buf`).
    transpose_twiddle_f32_scalar::<INV>(out_re, out_im, buf_re, buf_im, n2, n1);

    // Step 4: N1 contiguous length-N2 CFFTs in-place in `buf`.
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f32_in_place_scalar::<INV>(
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }

    // Step 5: final transpose N1 x N2 -> N2 x N1 (`buf` -> `out`) to natural order.
    transpose_tiled_f32_scalar(buf_re, &mut out_re[..n], n1, n2);
    transpose_tiled_f32_scalar(buf_im, &mut out_im[..n], n1, n2);
}

/// Bailey Four-Step `f32` CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
#[inline(always)]
pub(crate) fn four_step_cfft_f32_simd<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    transpose_tiled_f32(simd, &in_re[..n], buf_re, n1, n2);
    transpose_tiled_f32(simd, &in_im[..n], buf_im, n1, n2);

    for r in 0..n2 {
        let off = r * n1;
        cfft_direct_f32_simd::<S, INV>(
            simd,
            &buf_re[off..off + n1],
            &buf_im[off..off + n1],
            &mut out_re[off..off + n1],
            &mut out_im[off..off + n1],
            sub_sc,
            n1,
        );
    }

    transpose_twiddle_f32::<S, INV>(simd, out_re, out_im, buf_re, buf_im, n2, n1);

    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f32_in_place_simd::<S, INV>(
            simd,
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }

    transpose_tiled_f32(simd, buf_re, &mut out_re[..n], n1, n2);
    transpose_tiled_f32(simd, buf_im, &mut out_im[..n], n1, n2);
}

/// Bailey Four-Step `f64` CFFT (pure scalar, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
pub(crate) fn four_step_cfft_f64_scalar<const INV: bool>(
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    use crate::f64_fft::scalar::{cfft_direct_f64_in_place_scalar, cfft_direct_f64_scalar};
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    transpose_tiled_f64_scalar(&in_re[..n], buf_re, n1, n2);
    transpose_tiled_f64_scalar(&in_im[..n], buf_im, n1, n2);

    for r in 0..n2 {
        let off = r * n1;
        cfft_direct_f64_scalar::<INV>(
            &buf_re[off..off + n1],
            &buf_im[off..off + n1],
            &mut out_re[off..off + n1],
            &mut out_im[off..off + n1],
            sub_sc,
            n1,
        );
    }

    transpose_twiddle_f64_scalar::<INV>(out_re, out_im, buf_re, buf_im, n2, n1);

    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f64_in_place_scalar::<INV>(
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }

    transpose_tiled_f64_scalar(buf_re, &mut out_re[..n], n1, n2);
    transpose_tiled_f64_scalar(buf_im, &mut out_im[..n], n1, n2);
}

/// Bailey Four-Step `f64` CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
#[inline(always)]
pub(crate) fn four_step_cfft_f64_simd<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    use crate::f64_fft::aosoa::{cfft_direct_f64_in_place_simd, cfft_direct_f64_simd};
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    transpose_tiled_f64(simd, &in_re[..n], buf_re, n1, n2);
    transpose_tiled_f64(simd, &in_im[..n], buf_im, n1, n2);

    for r in 0..n2 {
        let off = r * n1;
        cfft_direct_f64_simd::<S, INV>(
            simd,
            &buf_re[off..off + n1],
            &buf_im[off..off + n1],
            &mut out_re[off..off + n1],
            &mut out_im[off..off + n1],
            sub_sc,
            n1,
        );
    }

    transpose_twiddle_f64::<S, INV>(simd, out_re, out_im, buf_re, buf_im, n2, n1);

    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f64_in_place_simd::<S, INV>(
            simd,
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }

    transpose_tiled_f64(simd, buf_re, &mut out_re[..n], n1, n2);
    transpose_tiled_f64(simd, buf_im, &mut out_im[..n], n1, n2);
}
