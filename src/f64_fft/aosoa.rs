// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` (`f64x2` / `f64x4` / `f64x8`) SIMD Stockham Radix-4 / Radix-8 `f64` CFFT engine.
//!
//! Uses fused `pass0 -> AoSoA<W>` writes and initial ping-pong parity selection (same zero-copy
//! invariant as `src/engines/aosoa/mod.rs`) so the final stage always reads from `scratch` and
//! writes directly to `(out_re, out_im)` with zero `pack_soa_to_aosoa` and zero trailing copy.

use super::scalar::{
    cfft_direct_f64_in_place_scalar, cfft_direct_f64_scalar, pass0_r4_f64_scalar,
    pass0_r8_f64_scalar, stage_r4_f64_scalar,
};
use super::vec::{F64Vec, pass0_r4_to_aosoa_f64, pass0_r8_to_aosoa_f64, r4_bfly_f64, r4_tw_iter};
use crate::simd::prelude::*;

/// Executes a split-scratch AoSoA-`W` out-of-place `f64` power-of-two CFFT (`16 <= n <= 16384`).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_direct_f64_simd_split<I: Isa, const INV: bool>(
    isa: I,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    sc_lo: &mut [f64],
    sc_hi: &mut [f64],
    n: usize,
) {
    match I::F64::LANES {
        8 if n >= 64 => cfft_aosoa_f64::<I, I::F64x8, 8, INV>(
            isa, in_re, in_im, out_re, out_im, sc_lo, sc_hi, n,
        ),
        4 | 8 => cfft_aosoa_f64::<I, I::F64x4, 4, INV>(
            isa, in_re, in_im, out_re, out_im, sc_lo, sc_hi, n,
        ),
        _ => cfft_aosoa_f64::<I, I::F64x2, 2, INV>(
            isa, in_re, in_im, out_re, out_im, sc_lo, sc_hi, n,
        ),
    }
}

/// Executes a direct split-complex `f64` power-of-two CFFT (`2 <= n <= 16384`) using AoSoA-`W`
/// (`f64x2`, `f64x4`, or `f64x8`) SIMD.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_direct_f64_simd<I: Isa, const INV: bool>(
    isa: I,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n < 16 {
        cfft_direct_f64_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
        return;
    }
    let Some((sc_lo, sc_hi)) = scratch_halves(scratch, n) else {
        return;
    };
    cfft_direct_f64_simd_split::<I, INV>(isa, in_re, in_im, out_re, out_im, sc_lo, sc_hi, n);
}

/// Executes an in-place direct split-complex `f64` power-of-two CFFT (`2 <= n <= 16384`) using
/// SIMD Stockham Radix-4/8.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_direct_f64_in_place_simd<I: Isa, const INV: bool>(
    isa: I,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n < 16 {
        cfft_direct_f64_in_place_scalar::<INV>(re, im, scratch, n);
        return;
    }
    let scale = if INV { 1.0f64 / (n as f64) } else { 1.0f64 };
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;
    let (Some((sc_re, sc_im)), Some(re), Some(im)) =
        (scratch_halves(scratch, n), re.get_mut(..n), im.get_mut(..n))
    else {
        return;
    };

    let mut s = if first_is_r8 {
        pass0_r8_f64_scalar::<INV>(re, im, sc_re, sc_im, n, scale);
        8
    } else {
        pass0_r4_f64_scalar::<INV>(re, im, sc_re, sc_im, n, scale);
        4
    };
    let mut in_scratch = true;
    while s < n {
        if in_scratch {
            stage_soa_dispatch::<I, INV>(isa, sc_re, sc_im, re, im, n, s);
        } else {
            stage_soa_dispatch::<I, INV>(isa, re, im, sc_re, sc_im, n, s);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }
    if in_scratch {
        copy(re, sc_re);
        copy(im, sc_im);
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_soa_dispatch<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    s: usize,
) {
    match I::F64::LANES {
        8 if s >= 8 => {
            let _ =
                stage_r4_soa_f64::<I, I::F64x8, 8, INV>(isa, src_re, src_im, dst_re, dst_im, n, s);
        }
        4 | 8 if s >= 4 => {
            let _ =
                stage_r4_soa_f64::<I, I::F64x4, 4, INV>(isa, src_re, src_im, dst_re, dst_im, n, s);
        }
        _ if s >= 2 => {
            let _ =
                stage_r4_soa_f64::<I, I::F64x2, 2, INV>(isa, src_re, src_im, dst_re, dst_im, n, s);
        }
        _ => stage_r4_f64_scalar::<INV>(src_re, src_im, dst_re, dst_im, n, s),
    }
}

/// Complete AoSoA-`W` out-of-place `f64` CFFT (`in_re, in_im` -> `out_re, out_im`).
///
/// Fuses `pass0` directly into AoSoA-`W` and picks the initial ping-pong parity so the final
/// Stockham stage always reads from `scratch` and writes straight into `(out_re, out_im)` with
/// zero extra copy passes.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_aosoa_f64<I: Isa, V: F64Vec<I, W>, const W: usize, const INV: bool>(
    isa: I,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    sc_lo: &mut [f64],
    sc_hi: &mut [f64],
    n: usize,
) {
    let (Some(out_re), Some(out_im), Some(sc_lo), Some(sc_hi)) = (
        out_re.get_mut(..n),
        out_im.get_mut(..n),
        sc_lo.get_mut(..n),
        sc_hi.get_mut(..n),
    ) else {
        return;
    };
    let scale = if INV { 1.0f64 / (n as f64) } else { 1.0f64 };
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;
    let s_init: usize = if first_is_r8 {
        8
    } else if W <= 4 {
        4
    } else {
        16
    };
    let num_mid = ((log2_n - s_init.trailing_zeros()) / 2) - 1;
    let start_in_out = (num_mid & 1) == 1;

    let (mut cur_lo, mut cur_hi, mut nxt_lo, mut nxt_hi): (
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
    ) = if start_in_out {
        (out_re, out_im, sc_lo, sc_hi)
    } else {
        (sc_lo, sc_hi, out_re, out_im)
    };

    if first_is_r8 {
        pass0_r8_to_aosoa_f64::<W, INV>(in_re, in_im, cur_lo, cur_hi, n, scale);
    } else if W <= 4 {
        pass0_r4_to_aosoa_f64::<W, INV>(in_re, in_im, cur_lo, cur_hi, n, scale);
    } else {
        // W == 8 with even log2_n (n >= 64): pass0_r4 writes SoA into `nxt`, then
        // `stage_r4_s4_soa_to_aosoa8_f64` fuses the s=4 stage and AoSoA-8 pack into `cur`.
        pass0_r4_f64_scalar::<INV>(in_re, in_im, nxt_lo, nxt_hi, n, scale);
        let _ = stage_r4_s4_soa_to_aosoa8_f64::<I, INV>(isa, nxt_lo, nxt_hi, cur_lo, cur_hi, n);
    }

    let mut s = s_init;
    while (s << 2) < n {
        let _ = stage_r4_aosoa_f64::<I, V, W, INV>(isa, cur_lo, cur_hi, nxt_lo, nxt_hi, n, s);
        core::mem::swap(&mut cur_lo, &mut nxt_lo);
        core::mem::swap(&mut cur_hi, &mut nxt_hi);
        s <<= 2;
    }

    // By parity invariant, `cur` is `(sc_lo, sc_hi)` and `nxt` is `(out_re, out_im)`.
    let _ = stage_r4_aosoa_final_to_soa::<I, V, W, INV>(isa, cur_lo, cur_hi, nxt_lo, nxt_hi, n, s);
}

/// Fused `s = 4` Radix-4 stage reading SoA `(src_re, src_im)` with `f64x4` and storing directly
/// into two-half `AoSoA<8>` `(dst_lo, dst_hi)` (`n >= 64`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r4_s4_soa_to_aosoa8_f64<I: Isa, const INV: bool>(
    isa: I,
    src_re: &[f64],
    src_im: &[f64],
    dst_lo: &mut [f64],
    dst_hi: &mut [f64],
    n: usize,
) -> Option<()> {
    let q = n >> 2;
    let blocks = q >> 2;
    let half_blocks = blocks >> 1;
    let tw = r4_tw_iter::<I, I::F64x4, 4>(isa, 16).next()?;
    for p in 0..blocks {
        let i0 = p << 2;
        let (a0r, a0i) = (
            I::F64x4::ld_at(isa, src_re, i0)?,
            I::F64x4::ld_at(isa, src_im, i0)?,
        );
        let (x1r, x1i) = (
            I::F64x4::ld_at(isa, src_re, i0 + q)?,
            I::F64x4::ld_at(isa, src_im, i0 + q)?,
        );
        let (x2r, x2i) = (
            I::F64x4::ld_at(isa, src_re, i0 + 2 * q)?,
            I::F64x4::ld_at(isa, src_im, i0 + 2 * q)?,
        );
        let (x3r, x3i) = (
            I::F64x4::ld_at(isa, src_re, i0 + 3 * q)?,
            I::F64x4::ld_at(isa, src_im, i0 + 3 * q)?,
        );
        let [y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i] =
            r4_bfly_f64::<I, I::F64x4, 4, INV>([a0r, a0i, x1r, x1i, x2r, x2i, x3r, x3i], tw);
        let (dst, ph) = if p < half_blocks {
            (&mut *dst_lo, p)
        } else {
            (&mut *dst_hi, p - half_blocks)
        };
        let o = ph << 5;
        y0r.st_at(dst, o)?;
        y1r.st_at(dst, o + 4)?;
        y0i.st_at(dst, o + 8)?;
        y1i.st_at(dst, o + 12)?;
        y2r.st_at(dst, o + 16)?;
        y3r.st_at(dst, o + 20)?;
        y2i.st_at(dst, o + 24)?;
        y3i.st_at(dst, o + 28)?;
    }
    Some(())
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r4_aosoa_f64<I: Isa, V: F64Vec<I, W>, const W: usize, const INV: bool>(
    isa: I,
    src_lo: &[f64],
    src_hi: &[f64],
    dst_lo: &mut [f64],
    dst_hi: &mut [f64],
    n: usize,
    s: usize,
) -> Option<()> {
    let q = n >> 2;
    let blocks = q.checked_div(s)?;
    let half_blocks = blocks >> 1;
    let span = s << 2;
    let q_f = q << 1;
    let s_f = s << 1;
    let step_f = span << 1;

    for (kc, tw) in r4_tw_iter::<I, V, W>(isa, span).enumerate() {
        let k = kc * W;
        let kf = k << 1;
        for p in 0..blocks {
            let i_lo = p * s_f + kf;
            let (a0r, a0i) = V::ld_pkt(isa, src_lo, i_lo)?;
            let (x1r, x1i) = V::ld_pkt(isa, src_lo, q_f + i_lo)?;
            let (x2r, x2i) = V::ld_pkt(isa, src_hi, i_lo)?;
            let (x3r, x3i) = V::ld_pkt(isa, src_hi, q_f + i_lo)?;
            let [y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i] =
                r4_bfly_f64::<I, V, W, INV>([a0r, a0i, x1r, x1i, x2r, x2i, x3r, x3i], tw);
            if p < half_blocks {
                let o = p * step_f + kf;
                V::st_pkt(y0r, y0i, dst_lo, o)?;
                V::st_pkt(y1r, y1i, dst_lo, o + s_f)?;
                V::st_pkt(y2r, y2i, dst_lo, o + 2 * s_f)?;
                V::st_pkt(y3r, y3i, dst_lo, o + 3 * s_f)?;
            } else {
                let o = (p - half_blocks) * step_f + kf;
                V::st_pkt(y0r, y0i, dst_hi, o)?;
                V::st_pkt(y1r, y1i, dst_hi, o + s_f)?;
                V::st_pkt(y2r, y2i, dst_hi, o + 2 * s_f)?;
                V::st_pkt(y3r, y3i, dst_hi, o + 3 * s_f)?;
            }
        }
    }
    Some(())
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r4_aosoa_final_to_soa<I: Isa, V: F64Vec<I, W>, const W: usize, const INV: bool>(
    isa: I,
    src_lo: &[f64],
    src_hi: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    s: usize,
) -> Option<()> {
    let q = n >> 2;
    let span = s << 2;
    let q_f = q << 1;
    for (kc, tw) in r4_tw_iter::<I, V, W>(isa, span).enumerate() {
        let k = kc * W;
        let kf = k << 1;
        let (a0r, a0i) = V::ld_pkt(isa, src_lo, kf)?;
        let (x1r, x1i) = V::ld_pkt(isa, src_lo, q_f + kf)?;
        let (x2r, x2i) = V::ld_pkt(isa, src_hi, kf)?;
        let (x3r, x3i) = V::ld_pkt(isa, src_hi, q_f + kf)?;
        let [y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i] =
            r4_bfly_f64::<I, V, W, INV>([a0r, a0i, x1r, x1i, x2r, x2i, x3r, x3i], tw);
        y0r.st_at(dst_re, k)?;
        y0i.st_at(dst_im, k)?;
        y1r.st_at(dst_re, k + s)?;
        y1i.st_at(dst_im, k + s)?;
        y2r.st_at(dst_re, k + 2 * s)?;
        y2i.st_at(dst_im, k + 2 * s)?;
        y3r.st_at(dst_re, k + 3 * s)?;
        y3i.st_at(dst_im, k + 3 * s)?;
    }
    Some(())
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r4_soa_f64<I: Isa, V: F64Vec<I, W>, const W: usize, const INV: bool>(
    isa: I,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    s: usize,
) -> Option<()> {
    let q = n >> 2;
    let blocks = q.checked_div(s)?;
    let span = s << 2;
    for (kc, tw) in r4_tw_iter::<I, V, W>(isa, span).enumerate() {
        let k = kc * W;
        for p in 0..blocks {
            let i0 = p * s + k;
            let o0 = p * span + k;
            let (a0r, a0i) = (V::ld_at(isa, src_re, i0)?, V::ld_at(isa, src_im, i0)?);
            let (x1r, x1i) = (
                V::ld_at(isa, src_re, i0 + q)?,
                V::ld_at(isa, src_im, i0 + q)?,
            );
            let (x2r, x2i) = (
                V::ld_at(isa, src_re, i0 + 2 * q)?,
                V::ld_at(isa, src_im, i0 + 2 * q)?,
            );
            let (x3r, x3i) = (
                V::ld_at(isa, src_re, i0 + 3 * q)?,
                V::ld_at(isa, src_im, i0 + 3 * q)?,
            );
            let [y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i] =
                r4_bfly_f64::<I, V, W, INV>([a0r, a0i, x1r, x1i, x2r, x2i, x3r, x3i], tw);
            y0r.st_at(dst_re, o0)?;
            y0i.st_at(dst_im, o0)?;
            y1r.st_at(dst_re, o0 + s)?;
            y1i.st_at(dst_im, o0 + s)?;
            y2r.st_at(dst_re, o0 + 2 * s)?;
            y2i.st_at(dst_im, o0 + 2 * s)?;
            y3r.st_at(dst_re, o0 + 3 * s)?;
            y3i.st_at(dst_im, o0 + 3 * s)?;
        }
    }
    Some(())
}

/// Splits `scratch` into the two `n`-sample halves of the ping-pong buffer.
#[cfg_attr(not(debug_assertions), inline(always))]
fn scratch_halves(scratch: &mut [f64], n: usize) -> Option<(&mut [f64], &mut [f64])> {
    let (lo, rest) = scratch.split_at_mut_checked(n)?;
    Some((lo, rest.get_mut(..n)?))
}

/// Copies `src` into `dst` element-wise (no length-mismatch panic edge).
#[cfg_attr(not(debug_assertions), inline(always))]
fn copy(dst: &mut [f64], src: &[f64]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = *s;
    }
}
