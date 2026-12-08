// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD direct split-complex power-of-two `f32` CFFT (`N = 2..=16384`) backed by `AoSoA-W`.

use crate::dsp::tables::FRAC_1_SQRT_2_F32;
use crate::engine::rfft::f32::aosoa::{cfft_aosoa_f32, cfft_aosoa_f32_in_place};
use fearless_simd::{Simd, SimdBase};

#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_2_f32(r0: f32, i0: f32, r1: f32, i1: f32, scale: f32) -> (f32, f32, f32, f32) {
    (
        (r0 + r1) * scale,
        (i0 + i1) * scale,
        (r0 - r1) * scale,
        (i0 - i1) * scale,
    )
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_4_f32<const INV: bool>(xr: [f32; 4], xi: [f32; 4], scale: f32) -> ([f32; 4], [f32; 4]) {
    let (x0r, x0i) = (xr[0] * scale, xi[0] * scale);
    let (x1r, x1i) = (xr[1] * scale, xi[1] * scale);
    let (x2r, x2i) = (xr[2] * scale, xi[2] * scale);
    let (x3r, x3i) = (xr[3] * scale, xi[3] * scale);
    let (a0r, a0i) = (x0r + x2r, x0i + x2i);
    let (a1r, a1i) = (x0r - x2r, x0i - x2i);
    let (a2r, a2i) = (x1r + x3r, x1i + x3i);
    let (a3r, a3i) = (x1r - x3r, x1i - x3i);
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

#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_8_f32<const INV: bool>(in_re: &[f32], in_im: &[f32], scale: f32) -> ([f32; 8], [f32; 8]) {
    let (er, ei) = cfft_4_f32::<INV>(
        [in_re[0], in_re[2], in_re[4], in_re[6]],
        [in_im[0], in_im[2], in_im[4], in_im[6]],
        scale,
    );
    let (or, oi) = cfft_4_f32::<INV>(
        [in_re[1], in_re[3], in_re[5], in_re[7]],
        [in_im[1], in_im[3], in_im[5], in_im[7]],
        scale,
    );
    let c = FRAC_1_SQRT_2_F32;
    let (t1r, t1i, t2r, t2i, t3r, t3i) = if INV {
        (
            (or[1] - oi[1]) * c,
            (or[1] + oi[1]) * c,
            -oi[2],
            or[2],
            -(or[3] + oi[3]) * c,
            (or[3] - oi[3]) * c,
        )
    } else {
        (
            (or[1] + oi[1]) * c,
            (oi[1] - or[1]) * c,
            oi[2],
            -or[2],
            (oi[3] - or[3]) * c,
            -(or[3] + oi[3]) * c,
        )
    };
    (
        [
            er[0] + or[0],
            er[1] + t1r,
            er[2] + t2r,
            er[3] + t3r,
            er[0] - or[0],
            er[1] - t1r,
            er[2] - t2r,
            er[3] - t3r,
        ],
        [
            ei[0] + oi[0],
            ei[1] + t1i,
            ei[2] + t2i,
            ei[3] + t3i,
            ei[0] - oi[0],
            ei[1] - t1i,
            ei[2] - t2i,
            ei[3] - t3i,
        ],
    )
}

#[cfg_attr(not(debug_assertions), inline(always))]
const fn use_w8_cfft<S: Simd>(n: usize) -> bool {
    cfg!(any(target_arch = "x86", target_arch = "x86_64")) && S::f32s::LEN >= 16 && n >= 64
}

/// Executes a direct split-complex power-of-two CFFT (`2 <= n <= 16384`) using `AoSoA-W` Stockham.
/// `scratch.len() >= 2 * n`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_direct_f32_simd<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let scale = if INV { 1.0f32 / (n as f32) } else { 1.0f32 };
    match n {
        2 => {
            let (y0r, y0i, y1r, y1i) = cfft_2_f32(in_re[0], in_im[0], in_re[1], in_im[1], scale);
            out_re[0] = y0r;
            out_im[0] = y0i;
            out_re[1] = y1r;
            out_im[1] = y1i;
        }
        4 => {
            let (yr, yi) = cfft_4_f32::<INV>(
                [in_re[0], in_re[1], in_re[2], in_re[3]],
                [in_im[0], in_im[1], in_im[2], in_im[3]],
                scale,
            );
            out_re[..4].copy_from_slice(&yr);
            out_im[..4].copy_from_slice(&yi);
        }
        8 => {
            let (yr, yi) = cfft_8_f32::<INV>(in_re, in_im, scale);
            out_re[..8].copy_from_slice(&yr);
            out_im[..8].copy_from_slice(&yi);
        }
        _ => {
            let (sc_lo, sc_hi) = scratch[..2 * n].split_at_mut(n);
            cfft_aosoa_f32::<S, INV, INV>(
                simd,
                use_w8_cfft::<S>(n),
                in_re,
                in_im,
                out_re,
                out_im,
                sc_lo,
                sc_hi,
                n,
                scale,
            );
        }
    }
}

/// Executes an in-place direct split-complex power-of-two CFFT (`2 <= n <= 16384`) using `AoSoA-W`
/// Stockham. `scratch.len() >= 2 * n`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_direct_f32_in_place_simd<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let scale = if INV { 1.0f32 / (n as f32) } else { 1.0f32 };
    match n {
        2 => {
            let (y0r, y0i, y1r, y1i) = cfft_2_f32(re[0], im[0], re[1], im[1], scale);
            re[0] = y0r;
            im[0] = y0i;
            re[1] = y1r;
            im[1] = y1i;
        }
        4 => {
            let (yr, yi) = cfft_4_f32::<INV>(
                [re[0], re[1], re[2], re[3]],
                [im[0], im[1], im[2], im[3]],
                scale,
            );
            re[..4].copy_from_slice(&yr);
            im[..4].copy_from_slice(&yi);
        }
        8 => {
            let (yr, yi) = cfft_8_f32::<INV>(re, im, scale);
            re[..8].copy_from_slice(&yr);
            im[..8].copy_from_slice(&yi);
        }
        _ => {
            let (sc_lo, sc_hi) = scratch[..2 * n].split_at_mut(n);
            cfft_aosoa_f32_in_place::<S, INV, INV>(
                simd,
                use_w8_cfft::<S>(n),
                re,
                im,
                sc_lo,
                sc_hi,
                n,
                scale,
            );
        }
    }
}
