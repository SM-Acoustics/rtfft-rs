// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Generic Bailey Four-Step Step 1+2 (`I_W ⊗ DFT_{n1}` direct from row-major `n1 x n2` + fused
//! re-anchored `W_N^{± k1 c}` twiddles) with zero Transpose 0 and zero `heap`/unsafe.

use crate::arch_policy::mul_diff;
use crate::cfft::four_step_scalar::{FourStepFloat, Step1Io};
use fearless_simd::{Simd, prelude::*};

#[cfg(feature = "f32")]
use fearless_simd::{f32x4, f32x8, f32x16};
#[cfg(feature = "f64")]
use fearless_simd::{f64x2, f64x4, f64x8};

#[inline(always)]
fn cmul_pos_v<S: Simd, V: SimdFloat<S>>(ar: V, ai: V, br: V, bi: V) -> (V, V) {
    (mul_diff!(ar, br, ai, bi), ar.mul_add(bi, ai * br))
}

#[inline(always)]
fn cmul_dir_v<S: Simd, V: SimdFloat<S>, const INV: bool>(xr: V, xi: V, wc: V, ws: V) -> (V, V) {
    if INV {
        (mul_diff!(xr, wc, xi, ws), xr.mul_add(ws, xi * wc))
    } else {
        (xr.mul_add(wc, xi * ws), mul_diff!(xi, wc, xr, ws))
    }
}

#[inline(always)]
fn dft4_v<S: Simd, V: SimdFloat<S>, const INV: bool>(r: [V; 4], i: [V; 4]) -> ([V; 4], [V; 4]) {
    let (a0r, a0i) = (r[0] + r[2], i[0] + i[2]);
    let (a1r, a1i) = (r[0] - r[2], i[0] - i[2]);
    let (a2r, a2i) = (r[1] + r[3], i[1] + i[3]);
    let (a3r, a3i) = (r[1] - r[3], i[1] - i[3]);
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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn pass0_col<
    S: Simd,
    V: SimdFloat<S, Element = F>,
    F: FourStepFloat,
    const W: usize,
    const INV: bool,
>(
    simd: S,
    io: &Step1Io<'_, F>,
    dst_re: &mut [F],
    dst_im: &mut [F],
    n1: usize,
    n2: usize,
    c0: usize,
    scale: F,
    first_is_r8: bool,
) {
    let sv = V::splat(simd, scale);
    let dr = dst_re[..n1 * W].as_chunks_mut::<W>().0;
    let di = dst_im[..n1 * W].as_chunks_mut::<W>().0;
    if !first_is_r8 {
        let q = n1 >> 2;
        for (p, (out_r, out_i)) in dr
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(di.as_chunks_mut::<4>().0.iter_mut())
            .enumerate()
        {
            let b = p * n2 + c0;
            let s1 = q * n2;
            let (x0r, x0i) = io.ld::<S, V>(simd, b, W);
            let (x1r, x1i) = io.ld::<S, V>(simd, b + s1, W);
            let (x2r, x2i) = io.ld::<S, V>(simd, b + 2 * s1, W);
            let (x3r, x3i) = io.ld::<S, V>(simd, b + 3 * s1, W);
            let (yr, yi) = dft4_v::<S, V, INV>(
                if INV {
                    [x0r * sv, x1r * sv, x2r * sv, x3r * sv]
                } else {
                    [x0r, x1r, x2r, x3r]
                },
                if INV {
                    [x0i * sv, x1i * sv, x2i * sv, x3i * sv]
                } else {
                    [x0i, x1i, x2i, x3i]
                },
            );
            for k in 0..4 {
                yr[k].store_slice(&mut out_r[k]);
                yi[k].store_slice(&mut out_i[k]);
            }
        }
    } else {
        let q = n1 >> 3;
        let sq = V::splat(simd, F::SQRT1_2);
        let ld_scaled = |idx: usize| -> (V, V) {
            let (r, i) = io.ld::<S, V>(simd, idx, W);
            if INV { (r * sv, i * sv) } else { (r, i) }
        };
        for (p, (out_r, out_i)) in dr
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(di.as_chunks_mut::<8>().0.iter_mut())
            .enumerate()
        {
            let b = p * n2 + c0;
            let s1 = q * n2;
            let (x0r, x0i) = ld_scaled(b);
            let (x1r, x1i) = ld_scaled(b + s1);
            let (x2r, x2i) = ld_scaled(b + 2 * s1);
            let (x3r, x3i) = ld_scaled(b + 3 * s1);
            let (x4r, x4i) = ld_scaled(b + 4 * s1);
            let (x5r, x5i) = ld_scaled(b + 5 * s1);
            let (x6r, x6i) = ld_scaled(b + 6 * s1);
            let (x7r, x7i) = ld_scaled(b + 7 * s1);
            let (er, ei) = dft4_v::<S, V, INV>([x0r, x2r, x4r, x6r], [x0i, x2i, x4i, x6i]);
            let (or, oi) = dft4_v::<S, V, INV>([x1r, x3r, x5r, x7r], [x1i, x3i, x5i, x7i]);
            let t1r = (if INV { or[1] - oi[1] } else { or[1] + oi[1] }) * sq;
            let t1i = (if INV { or[1] + oi[1] } else { oi[1] - or[1] }) * sq;
            let t3sum = (or[3] + oi[3]) * sq;
            let t3dif = (or[3] - oi[3]) * sq;
            let yrs = [
                er[0] + or[0],
                er[1] + t1r,
                if INV { er[2] - oi[2] } else { er[2] + oi[2] },
                if INV { er[3] - t3sum } else { er[3] - t3dif },
                er[0] - or[0],
                er[1] - t1r,
                if INV { er[2] + oi[2] } else { er[2] - oi[2] },
                if INV { er[3] + t3sum } else { er[3] + t3dif },
            ];
            let yis = [
                ei[0] + oi[0],
                ei[1] + t1i,
                if INV { ei[2] + or[2] } else { ei[2] - or[2] },
                if INV { ei[3] + t3dif } else { ei[3] - t3sum },
                ei[0] - oi[0],
                ei[1] - t1i,
                if INV { ei[2] - or[2] } else { ei[2] + or[2] },
                if INV { ei[3] - t3dif } else { ei[3] + t3sum },
            ];
            for k in 0..8 {
                yrs[k].store_slice(&mut out_r[k]);
                yis[k].store_slice(&mut out_i[k]);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r4_col<
    S: Simd,
    V: SimdFloat<S, Element = F>,
    F: FourStepFloat,
    const W: usize,
    const INV: bool,
>(
    simd: S,
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    n1: usize,
    s: usize,
) {
    let q = n1 >> 2;
    let blocks = q / s;
    let span = s << 2;
    let sr = src_re[..n1 * W].as_chunks::<W>().0;
    let si = src_im[..n1 * W].as_chunks::<W>().0;
    let dr = dst_re[..n1 * W].as_chunks_mut::<W>().0;
    let di = dst_im[..n1 * W].as_chunks_mut::<W>().0;

    for k in 0..s {
        let (c1s, s1s) = F::tw_pow2(span, k);
        let (c2s, s2s) = F::tw_pow2(span, 2 * k);
        let (c3s, s3s) = F::tw_pow2(span, 3 * k);
        let (c1, s1) = (V::splat(simd, c1s), V::splat(simd, s1s));
        let (c2, s2) = (V::splat(simd, c2s), V::splat(simd, s2s));
        let (c3, s3) = (V::splat(simd, c3s), V::splat(simd, s3s));
        for p in 0..blocks {
            let ib = p * s + k;
            let ob = p * span + k;
            let a0r = V::from_slice(simd, &sr[ib]);
            let a0i = V::from_slice(simd, &si[ib]);
            let (a1r, a1i) = cmul_dir_v::<S, V, INV>(
                V::from_slice(simd, &sr[ib + q]),
                V::from_slice(simd, &si[ib + q]),
                c1,
                s1,
            );
            let (a2r, a2i) = cmul_dir_v::<S, V, INV>(
                V::from_slice(simd, &sr[ib + 2 * q]),
                V::from_slice(simd, &si[ib + 2 * q]),
                c2,
                s2,
            );
            let (a3r, a3i) = cmul_dir_v::<S, V, INV>(
                V::from_slice(simd, &sr[ib + 3 * q]),
                V::from_slice(simd, &si[ib + 3 * q]),
                c3,
                s3,
            );
            let (yr, yi) = dft4_v::<S, V, INV>([a0r, a1r, a2r, a3r], [a0i, a1i, a2i, a3i]);
            yr[0].store_slice(&mut dr[ob]);
            yi[0].store_slice(&mut di[ob]);
            yr[1].store_slice(&mut dr[ob + s]);
            yi[1].store_slice(&mut di[ob + s]);
            yr[2].store_slice(&mut dr[ob + 2 * s]);
            yi[2].store_slice(&mut di[ob + 2 * s]);
            yr[3].store_slice(&mut dr[ob + 3 * s]);
            yi[3].store_slice(&mut di[ob + 3 * s]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn final_tw_col<
    S: Simd,
    V: SimdFloat<S, Element = F>,
    F: FourStepFloat,
    const W: usize,
    const INV: bool,
>(
    simd: S,
    src_re: &[F],
    src_im: &[F],
    io: &mut Step1Io<'_, F>,
    n_total: usize,
    n1: usize,
    n2: usize,
    c0: usize,
) {
    let s = n1 >> 2;
    let sr = src_re[..n1 * W].as_chunks::<W>().0;
    let si = src_im[..n1 * W].as_chunks::<W>().0;

    let mut step_r_a = [F::ZERO; 16];
    let mut step_i_a = [F::ZERO; 16];
    let mut q1_r_a = [F::ZERO; 16];
    let mut q1_i_a = [F::ZERO; 16];
    let mut q2_r_a = [F::ZERO; 16];
    let mut q2_i_a = [F::ZERO; 16];
    let mut q3_r_a = [F::ZERO; 16];
    let mut q3_i_a = [F::ZERO; 16];
    for j in 0..W {
        let c = c0 + j;
        let (sr_j, si_j) = F::tw_pow2(n_total, c);
        step_r_a[j] = sr_j;
        step_i_a[j] = si_j;
        let (q1r, q1i) = F::tw_pow2(n_total, s * c);
        let (q2r, q2i) = F::cmul_pos(q1r, q1i, q1r, q1i);
        let (q3r, q3i) = F::cmul_pos(q1r, q1i, q2r, q2i);
        q1_r_a[j] = q1r;
        q1_i_a[j] = q1i;
        q2_r_a[j] = q2r;
        q2_i_a[j] = q2i;
        q3_r_a[j] = q3r;
        q3_i_a[j] = q3i;
    }

    let (mut w0r, mut w0i) = (V::splat(simd, F::ONE), V::splat(simd, F::ZERO));
    for k in 0..s {
        if (k & 15) == 0 && k > 0 {
            let mut ar = [F::ZERO; 16];
            let mut ai = [F::ZERO; 16];
            for j in 0..W {
                let (cr, ci) = F::tw_pow2(n_total, k * (c0 + j));
                ar[j] = cr;
                ai[j] = ci;
            }
            w0r = V::from_slice(simd, &ar[..W]);
            w0i = V::from_slice(simd, &ai[..W]);
        }

        let (yr, yi) = {
            let (c1s, s1s) = F::tw_pow2(n1, k);
            let (c2s, s2s) = F::tw_pow2(n1, 2 * k);
            let (c3s, s3s) = F::tw_pow2(n1, 3 * k);
            let a0r = V::from_slice(simd, &sr[k]);
            let a0i = V::from_slice(simd, &si[k]);
            let (a1r, a1i) = cmul_dir_v::<S, V, INV>(
                V::from_slice(simd, &sr[k + s]),
                V::from_slice(simd, &si[k + s]),
                V::splat(simd, c1s),
                V::splat(simd, s1s),
            );
            let (a2r, a2i) = cmul_dir_v::<S, V, INV>(
                V::from_slice(simd, &sr[k + 2 * s]),
                V::from_slice(simd, &si[k + 2 * s]),
                V::splat(simd, c2s),
                V::splat(simd, s2s),
            );
            let (a3r, a3i) = cmul_dir_v::<S, V, INV>(
                V::from_slice(simd, &sr[k + 3 * s]),
                V::from_slice(simd, &si[k + 3 * s]),
                V::splat(simd, c3s),
                V::splat(simd, s3s),
            );
            dft4_v::<S, V, INV>([a0r, a1r, a2r, a3r], [a0i, a1i, a2i, a3i])
        };

        let (z0r, z0i) = cmul_dir_v::<S, V, INV>(yr[0], yi[0], w0r, w0i);
        io.st(k * n2 + c0, W, z0r, z0i);

        let (w1r, w1i) = cmul_pos_v(
            w0r,
            w0i,
            V::from_slice(simd, &q1_r_a[..W]),
            V::from_slice(simd, &q1_i_a[..W]),
        );
        let (z1r, z1i) = cmul_dir_v::<S, V, INV>(yr[1], yi[1], w1r, w1i);
        io.st((k + s) * n2 + c0, W, z1r, z1i);

        let (w2r, w2i) = cmul_pos_v(
            w0r,
            w0i,
            V::from_slice(simd, &q2_r_a[..W]),
            V::from_slice(simd, &q2_i_a[..W]),
        );
        let (z2r, z2i) = cmul_dir_v::<S, V, INV>(yr[2], yi[2], w2r, w2i);
        io.st((k + 2 * s) * n2 + c0, W, z2r, z2i);

        let (w3r, w3i) = cmul_pos_v(
            w0r,
            w0i,
            V::from_slice(simd, &q3_r_a[..W]),
            V::from_slice(simd, &q3_i_a[..W]),
        );
        let (z3r, z3i) = cmul_dir_v::<S, V, INV>(yr[3], yi[3], w3r, w3i);
        io.st((k + 3 * s) * n2 + c0, W, z3r, z3i);

        (w0r, w0i) = cmul_pos_v(
            w0r,
            w0i,
            V::from_slice(simd, &step_r_a[..W]),
            V::from_slice(simd, &step_i_a[..W]),
        );
    }
}

#[inline(always)]
fn step1_col_simd<
    S: Simd,
    V: SimdFloat<S, Element = F>,
    F: FourStepFloat,
    const W: usize,
    const INV: bool,
>(
    simd: S,
    io: &mut Step1Io<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    n_total: usize,
    n1: usize,
    n2: usize,
) {
    let tile = n1 * W;
    let (a_re, b_re) = buf_re[..2 * tile].split_at_mut(tile);
    let (a_im, b_im) = buf_im[..2 * tile].split_at_mut(tile);
    let first_is_r8 = (n1.trailing_zeros() & 1) == 1;
    let scale = if INV { F::scale_inv(n1) } else { F::ONE };

    let mut c0 = 0usize;
    while c0 < n2 {
        let mut cur_re: &mut [F] = a_re;
        let mut cur_im: &mut [F] = a_im;
        let mut nxt_re: &mut [F] = b_re;
        let mut nxt_im: &mut [F] = b_im;

        pass0_col::<S, V, F, W, INV>(simd, io, cur_re, cur_im, n1, n2, c0, scale, first_is_r8);

        let mut s = if first_is_r8 { 8 } else { 4 };
        while (s << 2) < n1 {
            stage_r4_col::<S, V, F, W, INV>(simd, cur_re, cur_im, nxt_re, nxt_im, n1, s);
            core::mem::swap(&mut cur_re, &mut nxt_re);
            core::mem::swap(&mut cur_im, &mut nxt_im);
            s <<= 2;
        }
        final_tw_col::<S, V, F, W, INV>(simd, cur_re, cur_im, io, n_total, n1, n2, c0);
        c0 += W;
    }
}

#[cfg(feature = "f32")]
#[inline(always)]
pub(crate) fn four_step_step1_f32_simd<S: Simd, const INV: bool>(
    simd: S,
    io: &mut Step1Io<'_, f32>,
    buf_re: &mut [f32],
    buf_im: &mut [f32],
    n1: usize,
    n2: usize,
) {
    let n = n1 * n2;
    match S::f32s::LEN {
        16 => step1_col_simd::<S, f32x16<S>, f32, 16, INV>(simd, io, buf_re, buf_im, n, n1, n2),
        8 => step1_col_simd::<S, f32x8<S>, f32, 8, INV>(simd, io, buf_re, buf_im, n, n1, n2),
        _ => step1_col_simd::<S, f32x4<S>, f32, 4, INV>(simd, io, buf_re, buf_im, n, n1, n2),
    }
}

#[cfg(feature = "f64")]
#[inline(always)]
pub(crate) fn four_step_step1_f64_simd<S: Simd, const INV: bool>(
    simd: S,
    io: &mut Step1Io<'_, f64>,
    buf_re: &mut [f64],
    buf_im: &mut [f64],
    n1: usize,
    n2: usize,
) {
    let n = n1 * n2;
    match S::f64s::LEN {
        8 => step1_col_simd::<S, f64x8<S>, f64, 8, INV>(simd, io, buf_re, buf_im, n, n1, n2),
        4 => step1_col_simd::<S, f64x4<S>, f64, 4, INV>(simd, io, buf_re, buf_im, n, n1, n2),
        _ => step1_col_simd::<S, f64x2<S>, f64, 2, INV>(simd, io, buf_re, buf_im, n, n1, n2),
    }
}
