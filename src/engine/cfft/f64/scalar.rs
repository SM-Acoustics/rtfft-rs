// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Pure scalar `f64` Stockham Radix-4 / Radix-8 CFFT (`N = 2..=16384`) and Sorensen R2C/C2R
//! packing (`twiddle_pow2_f64`, bounded `<= 2 ulp` error).

use crate::dsp::two_table::{FRAC_1_SQRT_2_F64, twiddle_pow2_f64};

/// Executes a direct split-complex `f64` power-of-two CFFT (`2 <= n <= 16384`) using pure scalar
/// Stockham Radix-4/8. `scratch.len() >= 2 * n`.
pub(crate) fn cfft_direct_f64_scalar<const INV: bool>(
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    let scale = if INV { 1.0f64 / (n as f64) } else { 1.0f64 };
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

    let start_in_out = (num_passes & 1) == 1;
    let (mut cur_re, mut cur_im, mut nxt_re, mut nxt_im): (
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
    ) = if start_in_out {
        (&mut out_re[..n], &mut out_im[..n], sc_re, sc_im)
    } else {
        (sc_re, sc_im, &mut out_re[..n], &mut out_im[..n])
    };

    let mut s = if first_is_r8 {
        pass0_r8_f64_scalar::<INV>(in_re, in_im, cur_re, cur_im, n, scale);
        8
    } else {
        pass0_r4_f64_scalar::<INV>(in_re, in_im, cur_re, cur_im, n, scale);
        4
    };

    while s < n {
        stage_r4_f64_scalar::<INV>(cur_re, cur_im, nxt_re, nxt_im, n, s);
        core::mem::swap(&mut cur_re, &mut nxt_re);
        core::mem::swap(&mut cur_im, &mut nxt_im);
        s <<= 2;
    }
}

/// Executes an in-place direct split-complex `f64` power-of-two CFFT (`2 <= n <= 16384`).
pub(crate) fn cfft_direct_f64_in_place_scalar<const INV: bool>(
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    let scale = if INV { 1.0f64 / (n as f64) } else { 1.0f64 };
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
        pass0_r8_f64_scalar::<INV>(&re[..n], &im[..n], sc_re, sc_im, n, scale);
        8
    } else {
        pass0_r4_f64_scalar::<INV>(&re[..n], &im[..n], sc_re, sc_im, n, scale);
        4
    };
    let mut in_scratch = true;
    while s < n {
        if in_scratch {
            stage_r4_f64_scalar::<INV>(sc_re, sc_im, &mut re[..n], &mut im[..n], n, s);
        } else {
            stage_r4_f64_scalar::<INV>(&re[..n], &im[..n], sc_re, sc_im, n, s);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }
    if in_scratch {
        re[..n].copy_from_slice(sc_re);
        im[..n].copy_from_slice(sc_im);
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn pass0_r4_f64_scalar<const INV: bool>(
    in_re: &[f64],
    in_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    scale: f64,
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

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn pass0_r8_f64_scalar<const INV: bool>(
    in_re: &[f64],
    in_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    scale: f64,
) {
    let q = n >> 3;
    let c = FRAC_1_SQRT_2_F64;
    for p in 0..q {
        let r = |k: usize| in_re[p + k * q] * scale;
        let im = |k: usize| in_im[p + k * q] * scale;
        let (e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i) =
            dft4_f64::<INV>([r(0), r(2), r(4), r(6)], [im(0), im(2), im(4), im(6)]);
        let (o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i) =
            dft4_f64::<INV>([r(1), r(3), r(5), r(7)], [im(1), im(3), im(5), im(7)]);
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

#[cfg_attr(not(debug_assertions), inline(always))]
fn dft4_f64<const INV: bool>(
    xr: [f64; 4],
    xi: [f64; 4],
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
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

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stage_r4_f64_scalar<const INV: bool>(
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    s: usize,
) {
    let q = n >> 2;
    let blocks = q / s;
    let span = s << 2;
    for p in 0..blocks {
        let base_in = p * s;
        let base_out = p * span;
        for k in 0..s {
            let (c1, s1) = twiddle_pow2_f64(span, k);
            let (c2, s2) = twiddle_pow2_f64(span, 2 * k);
            let (c3, s3) = twiddle_pow2_f64(span, 3 * k);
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

/// Sorensen real-to-complex untangling in `f64` (`z[..m]` -> `spec_re[..=m]`, `spec_im[..=m]`).
pub(crate) fn r2c_untangle_f64(
    z_re: &[f64],
    z_im: &[f64],
    spec_re: &mut [f64],
    spec_im: &mut [f64],
    m: usize,
) {
    let n = m << 1;
    spec_re[0] = z_re[0] + z_im[0];
    spec_im[0] = 0.0;
    spec_re[m] = z_re[0] - z_im[0];
    spec_im[m] = 0.0;

    let half_m = m >> 1;
    spec_re[half_m] = z_re[half_m];
    spec_im[half_m] = -z_im[half_m];

    for k in 1..half_m {
        let mk = m - k;
        let (a, b, c, d) = (z_re[k], z_im[k], z_re[mk], z_im[mk]);
        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);
        let (wc, ws) = twiddle_pow2_f64(n, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;
        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = -a_im + wb_im;
    }
}

/// Sorensen complex-to-real preprocessing in `f64` (unscaled; `1/m` applied by the inverse CFFT).
pub(crate) fn c2r_preprocess_f64(
    spec_re: &[f64],
    spec_im: &[f64],
    z_re: &mut [f64],
    z_im: &mut [f64],
    m: usize,
) {
    let n = m << 1;
    z_re[0] = 0.5 * (spec_re[0] + spec_re[m]);
    z_im[0] = 0.5 * (spec_re[0] - spec_re[m]);

    let half_m = m >> 1;
    z_re[half_m] = spec_re[half_m];
    z_im[half_m] = -spec_im[half_m];

    for k in 1..half_m {
        let mk = m - k;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = 0.5 * (xr1 + xr2);
        let e_im = 0.5 * (xi1 - xi2);
        let d_re = 0.5 * (xr1 - xr2);
        let d_im = 0.5 * (xi1 + xi2);
        let (wc, ws) = twiddle_pow2_f64(n, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;
        z_re[k] = e_re - o_im;
        z_im[k] = e_im + o_re;
        z_re[mk] = e_re + o_im;
        z_im[mk] = o_re - e_im;
    }
}
