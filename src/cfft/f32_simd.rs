// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD (`fearless_simd`) direct Stockham Radix-4 / Radix-8 split-complex `f32` CFFT stages.

use super::f32_core::{
    cfft_direct_f32_in_place_scalar, cfft_direct_f32_scalar, pass0_r4_scalar, pass0_r8_scalar,
    r4_tw12_f32, stage_r4_scalar,
};
use crate::arch_policy::mul_diff;
use fearless_simd::{Simd, prelude::*};

/// Executes a direct split-complex power-of-two CFFT (`2 <= n <= 16384`) using `fearless_simd`.
#[inline(always)]
pub(crate) fn cfft_direct_f32_simd<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    if n < 16 {
        cfft_direct_f32_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
        return;
    }
    let scale = if INV { 1.0f32 / (n as f32) } else { 1.0f32 };
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;
    let num_passes = (log2_n as usize) / 2;
    let (sc_re, sc_im) = scratch[..2 * n].split_at_mut(n);
    let start_in_out = (num_passes & 1) == 1;
    let (mut cur_re, mut cur_im, mut nxt_re, mut nxt_im): (
        &mut [f32],
        &mut [f32],
        &mut [f32],
        &mut [f32],
    ) = if start_in_out {
        (&mut out_re[..n], &mut out_im[..n], sc_re, sc_im)
    } else {
        (sc_re, sc_im, &mut out_re[..n], &mut out_im[..n])
    };

    let mut s = if first_is_r8 {
        pass0_r8_scalar::<INV>(in_re, in_im, cur_re, cur_im, n, scale);
        8
    } else {
        pass0_r4_scalar::<INV>(in_re, in_im, cur_re, cur_im, n, scale);
        4
    };

    while s < n {
        if s >= S::f32s::LEN {
            stage_r4_simd::<S, INV>(simd, cur_re, cur_im, nxt_re, nxt_im, n, s);
        } else {
            stage_r4_scalar::<INV>(cur_re, cur_im, nxt_re, nxt_im, n, s);
        }
        core::mem::swap(&mut cur_re, &mut nxt_re);
        core::mem::swap(&mut cur_im, &mut nxt_im);
        s <<= 2;
    }
}

/// Executes an in-place direct split-complex power-of-two CFFT (`2 <= n <= 16384`) using SIMD.
#[inline(always)]
pub(crate) fn cfft_direct_f32_in_place_simd<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    if n < 16 {
        cfft_direct_f32_in_place_scalar::<INV>(re, im, scratch, n);
        return;
    }
    let scale = if INV { 1.0f32 / (n as f32) } else { 1.0f32 };
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;
    let (sc_re, sc_im) = scratch[..2 * n].split_at_mut(n);

    let mut s = if first_is_r8 {
        pass0_r8_scalar::<INV>(&re[..n], &im[..n], sc_re, sc_im, n, scale);
        8
    } else {
        pass0_r4_scalar::<INV>(&re[..n], &im[..n], sc_re, sc_im, n, scale);
        4
    };
    let mut in_scratch = true;
    while s < n {
        if in_scratch {
            if s >= S::f32s::LEN {
                stage_r4_simd::<S, INV>(simd, sc_re, sc_im, &mut re[..n], &mut im[..n], n, s);
            } else {
                stage_r4_scalar::<INV>(sc_re, sc_im, &mut re[..n], &mut im[..n], n, s);
            }
        } else if s >= S::f32s::LEN {
            stage_r4_simd::<S, INV>(simd, &re[..n], &im[..n], sc_re, sc_im, n, s);
        } else {
            stage_r4_scalar::<INV>(&re[..n], &im[..n], sc_re, sc_im, n, s);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }
    if in_scratch {
        re[..n].copy_from_slice(sc_re);
        im[..n].copy_from_slice(sc_im);
    }
}

#[inline(always)]
fn stage_r4_simd<S: Simd, const INV: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    n: usize,
    s: usize,
) {
    let lanes = S::f32s::LEN;
    let q = n >> 2;
    let blocks = q / s;
    let mut k = 0;
    while k < s {
        let mut c1a = [0.0f32; 16];
        let mut s1a = [0.0f32; 16];
        let mut c2a = [0.0f32; 16];
        let mut s2a = [0.0f32; 16];
        for l in 0..lanes {
            let (c1, s1, c2, s2) = r4_tw12_f32(s, k + l);
            c1a[l] = c1;
            s1a[l] = s1;
            c2a[l] = c2;
            s2a[l] = s2;
        }
        let c1 = S::f32s::from_slice(simd, &c1a[..lanes]);
        let s1 = S::f32s::from_slice(simd, &s1a[..lanes]);
        let c2 = S::f32s::from_slice(simd, &c2a[..lanes]);
        let s2 = S::f32s::from_slice(simd, &s2a[..lanes]);
        let c3 = mul_diff!(c1, c2, s1, s2);
        let s3 = c1.mul_add(s2, s1 * c2);

        for p in 0..blocks {
            let i0 = p * s + k;
            let o0 = p * (s << 2) + k;
            let a0r = S::f32s::from_slice(simd, &src_re[i0..i0 + lanes]);
            let a0i = S::f32s::from_slice(simd, &src_im[i0..i0 + lanes]);
            let x1r = S::f32s::from_slice(simd, &src_re[i0 + q..i0 + q + lanes]);
            let x1i = S::f32s::from_slice(simd, &src_im[i0 + q..i0 + q + lanes]);
            let x2r = S::f32s::from_slice(simd, &src_re[i0 + 2 * q..i0 + 2 * q + lanes]);
            let x2i = S::f32s::from_slice(simd, &src_im[i0 + 2 * q..i0 + 2 * q + lanes]);
            let x3r = S::f32s::from_slice(simd, &src_re[i0 + 3 * q..i0 + 3 * q + lanes]);
            let x3i = S::f32s::from_slice(simd, &src_im[i0 + 3 * q..i0 + 3 * q + lanes]);

            let (a1r, a1i, a2r, a2i, a3r, a3i) = if INV {
                (
                    mul_diff!(x1r, c1, x1i, s1),
                    x1r.mul_add(s1, x1i * c1),
                    mul_diff!(x2r, c2, x2i, s2),
                    x2r.mul_add(s2, x2i * c2),
                    mul_diff!(x3r, c3, x3i, s3),
                    x3r.mul_add(s3, x3i * c3),
                )
            } else {
                (
                    x1r.mul_add(c1, x1i * s1),
                    mul_diff!(x1i, c1, x1r, s1),
                    x2r.mul_add(c2, x2i * s2),
                    mul_diff!(x2i, c2, x2r, s2),
                    x3r.mul_add(c3, x3i * s3),
                    mul_diff!(x3i, c3, x3r, s3),
                )
            };

            let (t0r, t0i) = (a0r + a2r, a0i + a2i);
            let (t1r, t1i) = (a0r - a2r, a0i - a2i);
            let (t2r, t2i) = (a1r + a3r, a1i + a3i);
            let (t3r, t3i) = (a1r - a3r, a1i - a3i);

            (t0r + t2r).store_slice(&mut dst_re[o0..o0 + lanes]);
            (t0i + t2i).store_slice(&mut dst_im[o0..o0 + lanes]);
            (t0r - t2r).store_slice(&mut dst_re[o0 + 2 * s..o0 + 2 * s + lanes]);
            (t0i - t2i).store_slice(&mut dst_im[o0 + 2 * s..o0 + 2 * s + lanes]);
            if INV {
                (t1r - t3i).store_slice(&mut dst_re[o0 + s..o0 + s + lanes]);
                (t1i + t3r).store_slice(&mut dst_im[o0 + s..o0 + s + lanes]);
                (t1r + t3i).store_slice(&mut dst_re[o0 + 3 * s..o0 + 3 * s + lanes]);
                (t1i - t3r).store_slice(&mut dst_im[o0 + 3 * s..o0 + 3 * s + lanes]);
            } else {
                (t1r + t3i).store_slice(&mut dst_re[o0 + s..o0 + s + lanes]);
                (t1i - t3r).store_slice(&mut dst_im[o0 + s..o0 + s + lanes]);
                (t1r - t3i).store_slice(&mut dst_re[o0 + 3 * s..o0 + 3 * s + lanes]);
                (t1i + t3r).store_slice(&mut dst_im[o0 + 3 * s..o0 + 3 * s + lanes]);
            }
        }
        k += lanes;
    }
}
