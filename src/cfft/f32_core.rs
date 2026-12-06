// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Direct Stockham Radix-4 / Radix-8 split-complex (`SoA`) CFFT core in `f32` (`N = 2..=16384`),
//! with SIMD (`fearless_simd`) and pure scalar paths.

use crate::arch_policy::mul_diff;
use crate::tables::{FRAC_1_SQRT_2_F32, twiddle_w1_scalar};
use fearless_simd::{Simd, prelude::*};

/// Executes a direct split-complex power-of-two CFFT (`2 <= n <= 16384`) using pure scalar
/// Stockham Radix-4/8. `scratch.len() >= 2 * n`.
pub(crate) fn cfft_direct_f32_scalar<const INV: bool>(
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let scale = if INV { 1.0f32 / (n as f32) } else { 1.0f32 };
    if n == 2 {
        let (r0, i0, r1, i1) = (in_re[0], in_im[0], in_re[1], in_im[1]);
        out_re[0] = (r0 + r1) * scale;
        out_im[0] = (i0 + i1) * scale;
        out_re[1] = (r0 - r1) * scale;
        out_im[1] = (i0 - i1) * scale;
        return;
    }
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;
    let num_passes = (log2_n as usize) / 2;
    let (sc_re, sc_im) = scratch[..2 * n].split_at_mut(n);

    // Ping-pong so final pass lands directly in `(out_re, out_im)`.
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
        stage_r4_scalar::<INV>(cur_re, cur_im, nxt_re, nxt_im, n, s);
        core::mem::swap(&mut cur_re, &mut nxt_re);
        core::mem::swap(&mut cur_im, &mut nxt_im);
        s <<= 2;
    }
}

/// Executes an in-place direct split-complex power-of-two CFFT (`2 <= n <= 16384`) using pure
/// scalar Stockham Radix-4/8. `scratch.len() >= 2 * n`.
pub(crate) fn cfft_direct_f32_in_place_scalar<const INV: bool>(
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    let scale = if INV { 1.0f32 / (n as f32) } else { 1.0f32 };
    if n == 2 {
        let (r0, i0, r1, i1) = (re[0], im[0], re[1], im[1]);
        re[0] = (r0 + r1) * scale;
        im[0] = (i0 + i1) * scale;
        re[1] = (r0 - r1) * scale;
        im[1] = (i0 - i1) * scale;
        return;
    }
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
            stage_r4_scalar::<INV>(sc_re, sc_im, &mut re[..n], &mut im[..n], n, s);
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
fn pass0_r4_scalar<const INV: bool>(
    in_re: &[f32],
    in_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    n: usize,
    scale: f32,
) {
    let q = n >> 2;
    for p in 0..q {
        let (x0r, x0i) = (in_re[p] * scale, in_im[p] * scale);
        let (x1r, x1i) = (in_re[p + q] * scale, in_im[p + q] * scale);
        let (x2r, x2i) = (in_re[p + 2 * q] * scale, in_im[p + 2 * q] * scale);
        let (x3r, x3i) = (in_re[p + 3 * q] * scale, in_im[p + 3 * q] * scale);
        let (a0r, a0i) = (x0r + x2r, x0i + x2i);
        let (a1r, a1i) = (x0r - x2r, x0i - x2i);
        let (a2r, a2i) = (x1r + x3r, x1i + x3i);
        let (a3r, a3i) = (x1r - x3r, x1i - x3i);
        let o = p << 2;
        dst_re[o] = a0r + a2r;
        dst_im[o] = a0i + a2i;
        dst_re[o + 2] = a0r - a2r;
        dst_im[o + 2] = a0i - a2i;
        if INV {
            dst_re[o + 1] = a1r - a3i;
            dst_im[o + 1] = a1i + a3r;
            dst_re[o + 3] = a1r + a3i;
            dst_im[o + 3] = a1i - a3r;
        } else {
            dst_re[o + 1] = a1r + a3i;
            dst_im[o + 1] = a1i - a3r;
            dst_re[o + 3] = a1r - a3i;
            dst_im[o + 3] = a1i + a3r;
        }
    }
}

#[inline(always)]
fn pass0_r8_scalar<const INV: bool>(
    in_re: &[f32],
    in_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    n: usize,
    scale: f32,
) {
    let q = n >> 3;
    let c = FRAC_1_SQRT_2_F32;
    for p in 0..q {
        let r = |k: usize| in_re[p + k * q] * scale;
        let im = |k: usize| in_im[p + k * q] * scale;
        let (e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i) =
            dft4_pair::<INV>([r(0), r(2), r(4), r(6)], [im(0), im(2), im(4), im(6)]);
        let (o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i) =
            dft4_pair::<INV>([r(1), r(3), r(5), r(7)], [im(1), im(3), im(5), im(7)]);
        let (t1r, t1i, t2r, t2i, t3r, t3i) = if INV {
            (
                (o1r - o1i) * c,
                (o1r + o1i) * c,
                -o2i,
                o2r,
                -(o3r + o3i) * c,
                (o3r - o3i) * c,
            )
        } else {
            (
                (o1r + o1i) * c,
                (o1i - o1r) * c,
                o2i,
                -o2r,
                (o3i - o3r) * c,
                -(o3r + o3i) * c,
            )
        };
        let o = p << 3;
        dst_re[o] = e0r + o0r;
        dst_im[o] = e0i + o0i;
        dst_re[o + 1] = e1r + t1r;
        dst_im[o + 1] = e1i + t1i;
        dst_re[o + 2] = e2r + t2r;
        dst_im[o + 2] = e2i + t2i;
        dst_re[o + 3] = e3r + t3r;
        dst_im[o + 3] = e3i + t3i;
        dst_re[o + 4] = e0r - o0r;
        dst_im[o + 4] = e0i - o0i;
        dst_re[o + 5] = e1r - t1r;
        dst_im[o + 5] = e1i - t1i;
        dst_re[o + 6] = e2r - t2r;
        dst_im[o + 6] = e2i - t2i;
        dst_re[o + 7] = e3r - t3r;
        dst_im[o + 7] = e3i - t3i;
    }
}

#[inline(always)]
fn dft4_pair<const INV: bool>(
    xr: [f32; 4],
    xi: [f32; 4],
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let (a0r, a0i) = (xr[0] + xr[2], xi[0] + xi[2]);
    let (a1r, a1i) = (xr[0] - xr[2], xi[0] - xi[2]);
    let (a2r, a2i) = (xr[1] + xr[3], xi[1] + xi[3]);
    let (a3r, a3i) = (xr[1] - xr[3], xi[1] - xi[3]);
    if INV {
        (
            a0r + a2r,
            a0i + a2i,
            a1r - a3i,
            a1i + a3r,
            a0r - a2r,
            a0i - a2i,
            a1r + a3i,
            a1i - a3r,
        )
    } else {
        (
            a0r + a2r,
            a0i + a2i,
            a1r + a3i,
            a1i - a3r,
            a0r - a2r,
            a0i - a2i,
            a1r - a3i,
            a1i + a3r,
        )
    }
}

/// Evaluates `(c1, s1, c2, s2)` for `W_{4*s}^k` and `W_{4*s}^{2k}` (`s >= 4`, `k < s`).
#[inline(always)]
fn r4_tw12_f32(s: usize, k: usize) -> (f32, f32, f32, f32) {
    let (c1, s1) = twiddle_w1_scalar(s, k);
    let h = s >> 1;
    let (c2, s2) = if k == 0 {
        (1.0, 0.0)
    } else if s == 4 {
        match k {
            1 => (FRAC_1_SQRT_2_F32, FRAC_1_SQRT_2_F32),
            2 => (0.0, 1.0),
            _ => (-FRAC_1_SQRT_2_F32, FRAC_1_SQRT_2_F32),
        }
    } else if k < h {
        twiddle_w1_scalar(h, k)
    } else if k == h {
        (0.0, 1.0)
    } else {
        let (cb, sb) = twiddle_w1_scalar(h, k - h);
        (-sb, cb)
    };
    (c1, s1, c2, s2)
}

#[inline(always)]
fn stage_r4_scalar<const INV: bool>(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    n: usize,
    s: usize,
) {
    let q = n >> 2;
    let blocks = q / s;
    for p in 0..blocks {
        let base_in = p * s;
        let base_out = p * (s << 2);
        for k in 0..s {
            let (c1, s1, c2, s2) = r4_tw12_f32(s, k);
            let (c3, s3) = (c1 * c2 - s1 * s2, c1 * s2 + s1 * c2);
            let i0 = base_in + k;
            let (a0r, a0i) = (src_re[i0], src_im[i0]);
            let (x1r, x1i) = (src_re[i0 + q], src_im[i0 + q]);
            let (x2r, x2i) = (src_re[i0 + 2 * q], src_im[i0 + 2 * q]);
            let (x3r, x3i) = (src_re[i0 + 3 * q], src_im[i0 + 3 * q]);
            let (a1r, a1i, a2r, a2i, a3r, a3i) = if INV {
                (
                    x1r * c1 - x1i * s1,
                    x1r * s1 + x1i * c1,
                    x2r * c2 - x2i * s2,
                    x2r * s2 + x2i * c2,
                    x3r * c3 - x3i * s3,
                    x3r * s3 + x3i * c3,
                )
            } else {
                (
                    x1r * c1 + x1i * s1,
                    x1i * c1 - x1r * s1,
                    x2r * c2 + x2i * s2,
                    x2i * c2 - x2r * s2,
                    x3r * c3 + x3i * s3,
                    x3i * c3 - x3r * s3,
                )
            };
            let (t0r, t0i) = (a0r + a2r, a0i + a2i);
            let (t1r, t1i) = (a0r - a2r, a0i - a2i);
            let (t2r, t2i) = (a1r + a3r, a1i + a3i);
            let (t3r, t3i) = (a1r - a3r, a1i - a3i);
            let o0 = base_out + k;
            dst_re[o0] = t0r + t2r;
            dst_im[o0] = t0i + t2i;
            dst_re[o0 + 2 * s] = t0r - t2r;
            dst_im[o0 + 2 * s] = t0i - t2i;
            if INV {
                dst_re[o0 + s] = t1r - t3i;
                dst_im[o0 + s] = t1i + t3r;
                dst_re[o0 + 3 * s] = t1r + t3i;
                dst_im[o0 + 3 * s] = t1i - t3r;
            } else {
                dst_re[o0 + s] = t1r + t3i;
                dst_im[o0 + s] = t1i - t3r;
                dst_re[o0 + 3 * s] = t1r - t3i;
                dst_im[o0 + 3 * s] = t1i + t3r;
            }
        }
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
