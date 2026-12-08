// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! True Bailey Four-Step FFT (`N = n1 * n2 > 16384`, up to `N = 2^20`) with **1 single global
//! transpose**: `I_W ⊗ DFT_{n1}` directly on input (zero Transpose 0) + fused re-anchored
//! `W_N^{± k1 c}` twiddles -> contiguous `DFT_{n2}` (`cfft_aosoa_f32` / `cfft_direct_f64_simd_split`)
//! -> single L1d-tiled `W x W` transpose.

pub(crate) mod col;
pub(crate) mod scalar;

#[cfg(feature = "f32")]
use crate::dsp::transpose::{transpose_tiled_f32, transpose_tiled_f32_scalar};
#[cfg(feature = "f64")]
use crate::dsp::transpose::{transpose_tiled_f64, transpose_tiled_f64_scalar};
#[cfg(feature = "f32")]
use crate::engine::cfft::f32::direct::{cfft_direct_f32_scalar, cfft_direct_f32_simd};
#[cfg(feature = "f32")]
use crate::engine::cfft::four_step::col::four_step_step1_f32_simd;
#[cfg(feature = "f64")]
use crate::engine::cfft::four_step::col::four_step_step1_f64_simd;
use crate::engine::cfft::four_step::scalar::{Step1Io, four_step_step1_scalar};
use crate::engine::cfft::four_step_factors;
use fearless_simd::Simd;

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
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    let mut io = Step1Io::OutOfPlace {
        in_re: &in_re[..n],
        in_im: &in_im[..n],
        out_re: &mut out_re[..n],
        out_im: &mut out_im[..n],
    };
    four_step_step1_scalar::<f32, INV>(&mut io, buf_re, buf_im, n1, n2);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f32_scalar::<INV>(
            &out_re[off..off + n2],
            &out_im[off..off + n2],
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }
    transpose_tiled_f32_scalar(buf_re, &mut out_re[..n], n1, n2);
    transpose_tiled_f32_scalar(buf_im, &mut out_im[..n], n1, n2);
}

/// Bailey Four-Step `f32` in-place CFFT (scalar, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
pub(crate) fn four_step_cfft_f32_ip_scalar<const INV: bool>(
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    let mut io = Step1Io::InPlace {
        re: &mut re[..n],
        im: &mut im[..n],
    };
    four_step_step1_scalar::<f32, INV>(&mut io, buf_re, buf_im, n1, n2);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f32_scalar::<INV>(
            &re[off..off + n2],
            &im[off..off + n2],
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }
    transpose_tiled_f32_scalar(buf_re, &mut re[..n], n1, n2);
    transpose_tiled_f32_scalar(buf_im, &mut im[..n], n1, n2);
}

/// Bailey Four-Step `f32` out-of-place CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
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

    let mut io = Step1Io::OutOfPlace {
        in_re: &in_re[..n],
        in_im: &in_im[..n],
        out_re: &mut out_re[..n],
        out_im: &mut out_im[..n],
    };
    four_step_step1_f32_simd::<S, INV>(simd, &mut io, buf_re, buf_im, n1, n2);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f32_simd::<S, INV>(
            simd,
            &out_re[off..off + n2],
            &out_im[off..off + n2],
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }
    transpose_tiled_f32(simd, buf_re, &mut out_re[..n], n1, n2);
    transpose_tiled_f32(simd, buf_im, &mut out_im[..n], n1, n2);
}

/// Bailey Four-Step `f32` in-place CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_cfft_f32_ip_simd<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    let mut io = Step1Io::InPlace {
        re: &mut re[..n],
        im: &mut im[..n],
    };
    four_step_step1_f32_simd::<S, INV>(simd, &mut io, buf_re, buf_im, n1, n2);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f32_simd::<S, INV>(
            simd,
            &re[off..off + n2],
            &im[off..off + n2],
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }
    transpose_tiled_f32(simd, buf_re, &mut re[..n], n1, n2);
    transpose_tiled_f32(simd, buf_im, &mut im[..n], n1, n2);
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
    use crate::engine::cfft::f64::scalar::cfft_direct_f64_scalar;
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    let mut io = Step1Io::OutOfPlace {
        in_re: &in_re[..n],
        in_im: &in_im[..n],
        out_re: &mut out_re[..n],
        out_im: &mut out_im[..n],
    };
    four_step_step1_scalar::<f64, INV>(&mut io, buf_re, buf_im, n1, n2);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f64_scalar::<INV>(
            &out_re[off..off + n2],
            &out_im[off..off + n2],
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }
    transpose_tiled_f64_scalar(buf_re, &mut out_re[..n], n1, n2);
    transpose_tiled_f64_scalar(buf_im, &mut out_im[..n], n1, n2);
}

/// Bailey Four-Step `f64` in-place CFFT (scalar, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
pub(crate) fn four_step_cfft_f64_ip_scalar<const INV: bool>(
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    use crate::engine::cfft::f64::scalar::cfft_direct_f64_scalar;
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    let mut io = Step1Io::InPlace {
        re: &mut re[..n],
        im: &mut im[..n],
    };
    four_step_step1_scalar::<f64, INV>(&mut io, buf_re, buf_im, n1, n2);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f64_scalar::<INV>(
            &re[off..off + n2],
            &im[off..off + n2],
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }
    transpose_tiled_f64_scalar(buf_re, &mut re[..n], n1, n2);
    transpose_tiled_f64_scalar(buf_im, &mut im[..n], n1, n2);
}

/// Bailey Four-Step `f64` out-of-place CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_cfft_f64_simd<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    use crate::engine::cfft::f64::aosoa::cfft_direct_f64_simd_split;
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);
    let (sub_lo, sub_hi) = sub_sc.split_at_mut(n2);

    let mut io = Step1Io::OutOfPlace {
        in_re: &in_re[..n],
        in_im: &in_im[..n],
        out_re: &mut out_re[..n],
        out_im: &mut out_im[..n],
    };
    four_step_step1_f64_simd::<S, INV>(simd, &mut io, buf_re, buf_im, n1, n2);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f64_simd_split::<S, INV>(
            simd,
            &out_re[off..off + n2],
            &out_im[off..off + n2],
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_lo,
            sub_hi,
            n2,
        );
    }
    transpose_tiled_f64(simd, buf_re, &mut out_re[..n], n1, n2);
    transpose_tiled_f64(simd, buf_im, &mut out_im[..n], n1, n2);
}

/// Bailey Four-Step `f64` in-place CFFT (SIMD, `N > 16384`, `scratch.len() >= 2*N + 2*N2`).
#[cfg(feature = "f64")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_cfft_f64_ip_simd<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    use crate::engine::cfft::f64::aosoa::cfft_direct_f64_simd_split;
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);
    let (sub_lo, sub_hi) = sub_sc.split_at_mut(n2);

    let mut io = Step1Io::InPlace {
        re: &mut re[..n],
        im: &mut im[..n],
    };
    four_step_step1_f64_simd::<S, INV>(simd, &mut io, buf_re, buf_im, n1, n2);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f64_simd_split::<S, INV>(
            simd,
            &re[off..off + n2],
            &im[off..off + n2],
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_lo,
            sub_hi,
            n2,
        );
    }
    transpose_tiled_f64(simd, buf_re, &mut re[..n], n1, n2);
    transpose_tiled_f64(simd, buf_im, &mut im[..n], n1, n2);
}
