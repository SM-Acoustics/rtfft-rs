// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD direct split-complex power-of-two `f32` CFFT (`N = 2..=16384`) backed by `AoSoA-W`.

use crate::engines::aosoa::{cfft_aosoa_f32, cfft_aosoa_f32_in_place};
use crate::simd::prelude::*;
use crate::tables::FRAC_1_SQRT_2_F32;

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
    let ([r0, r1, r2, r3], [i0, i1, i2, i3]) = (xr, xi);
    let (x0r, x0i) = (r0 * scale, i0 * scale);
    let (x1r, x1i) = (r1 * scale, i1 * scale);
    let (x2r, x2i) = (r2 * scale, i2 * scale);
    let (x3r, x3i) = (r3 * scale, i3 * scale);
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
fn cfft_8_f32<const INV: bool>(xr: [f32; 8], xi: [f32; 8], scale: f32) -> ([f32; 8], [f32; 8]) {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = xr;
    let [i0, i1, i2, i3, i4, i5, i6, i7] = xi;
    let (er, ei) = cfft_4_f32::<INV>([r0, r2, r4, r6], [i0, i2, i4, i6], scale);
    let (or, oi) = cfft_4_f32::<INV>([r1, r3, r5, r7], [i1, i3, i5, i7], scale);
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

/// Size-2 CFFT on split planes.
#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_2x([r0, r1]: [f32; 2], [i0, i1]: [f32; 2], scale: f32) -> ([f32; 2], [f32; 2]) {
    let (y0r, y0i, y1r, y1i) = cfft_2_f32(r0, i0, r1, i1, scale);
    ([y0r, y1r], [y0i, y1i])
}

/// Applies the fixed-size kernel `f` to the leading `N` samples; shorter buffers are left as they
/// are (the plans reject them before any kernel runs).
#[cfg_attr(not(debug_assertions), inline(always))]
fn small<const N: usize>(
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    f: impl FnOnce([f32; N], [f32; N]) -> ([f32; N], [f32; N]),
) {
    if let (Some(xr), Some(xi), Some(yr), Some(yi)) = (
        in_re.first_chunk::<N>(),
        in_im.first_chunk::<N>(),
        out_re.first_chunk_mut::<N>(),
        out_im.first_chunk_mut::<N>(),
    ) {
        (*yr, *yi) = f(*xr, *xi);
    }
}

/// In-place [`small`].
#[cfg_attr(not(debug_assertions), inline(always))]
fn small_in_place<const N: usize>(
    re: &mut [f32],
    im: &mut [f32],
    f: impl FnOnce([f32; N], [f32; N]) -> ([f32; N], [f32; N]),
) {
    if let (Some(xr), Some(xi)) = (re.first_chunk_mut::<N>(), im.first_chunk_mut::<N>()) {
        (*xr, *xi) = f(*xr, *xi);
    }
}

/// Splits `scratch` into the two `n`-sample halves of the AoSoA ping-pong buffer.
#[cfg_attr(not(debug_assertions), inline(always))]
fn scratch_halves(scratch: &mut [f32], n: usize) -> Option<(&mut [f32], &mut [f32])> {
    let (lo, rest) = scratch.split_at_mut_checked(n)?;
    Some((lo, rest.get_mut(..n)?))
}

#[cfg_attr(not(debug_assertions), inline(always))]
const fn use_w8_cfft<I: Isa>(n: usize) -> bool {
    cfg!(any(target_arch = "x86", target_arch = "x86_64")) && I::F32::LANES >= 16 && n >= 64
}

/// Executes a direct split-complex power-of-two CFFT (`2 <= n <= 16384`) using `AoSoA-W` Stockham.
/// `scratch.len() >= 2 * n`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_direct_f32_simd<I: Isa, const INV: bool>(
    isa: I,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let scale = if INV { 1.0f32 / (n as f32) } else { 1.0f32 };
    match n {
        2 => small(in_re, in_im, out_re, out_im, |x, y| cfft_2x(x, y, scale)),
        4 => small(in_re, in_im, out_re, out_im, |x, y| {
            cfft_4_f32::<INV>(x, y, scale)
        }),
        8 => small(in_re, in_im, out_re, out_im, |x, y| {
            cfft_8_f32::<INV>(x, y, scale)
        }),
        _ => {
            let Some((sc_lo, sc_hi)) = scratch_halves(scratch, n) else {
                return;
            };
            cfft_aosoa_f32::<I, INV, INV>(
                isa,
                use_w8_cfft::<I>(n),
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
pub(crate) fn cfft_direct_f32_in_place_simd<I: Isa, const INV: bool>(
    isa: I,
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let scale = if INV { 1.0f32 / (n as f32) } else { 1.0f32 };
    match n {
        2 => small_in_place(re, im, |x, y| cfft_2x(x, y, scale)),
        4 => small_in_place(re, im, |x, y| cfft_4_f32::<INV>(x, y, scale)),
        8 => small_in_place(re, im, |x, y| cfft_8_f32::<INV>(x, y, scale)),
        _ => {
            let Some((sc_lo, sc_hi)) = scratch_halves(scratch, n) else {
                return;
            };
            cfft_aosoa_f32_in_place::<I, INV, INV>(
                isa,
                use_w8_cfft::<I>(n),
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
