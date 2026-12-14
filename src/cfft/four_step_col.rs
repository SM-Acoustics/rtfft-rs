// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Generic Bailey Four-Step Step 1+2 (`I_W ⊗ DFT_{n1}` direct from row-major `n1 x n2` + fused
//! re-anchored `W_N^{± k1 c}` twiddles) with zero Transpose 0 and zero `heap`/unsafe.

use crate::arch_policy::mul_diff;
use crate::cfft::four_step_scalar::{FourStepFloat, Step1Io};
use crate::simd::prelude::*;
use crate::split::{column, column_mut, group4, lockstep4, lockstep8, parts, parts_mut};
use core::num::NonZero;

#[cfg_attr(not(debug_assertions), inline(always))]
fn cmul_pos_v<I: Isa, V: FloatVec<I>>(ar: V, ai: V, br: V, bi: V) -> (V, V) {
    (mul_diff!(ar, br, ai, bi), ar.mul_add(bi, ai * br))
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn cmul_dir_v<I: Isa, V: FloatVec<I>, const INV: bool>(xr: V, xi: V, wc: V, ws: V) -> (V, V) {
    if INV {
        (mul_diff!(xr, wc, xi, ws), xr.mul_add(ws, xi * wc))
    } else {
        (xr.mul_add(wc, xi * ws), mul_diff!(xi, wc, xr, ws))
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn dft4_v<I: Isa, V: FloatVec<I>, const INV: bool>(r: [V; 4], i: [V; 4]) -> ([V; 4], [V; 4]) {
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

/// Loads one `[F; W]` cell (`W == V::LANES` by construction).
#[cfg_attr(not(debug_assertions), inline(always))]
fn ld<I: Isa, V: FloatVec<I>>(isa: I, r: &[V::Elem], i: &[V::Elem]) -> Option<(V, V)> {
    Some((V::split_load(isa, r)?.0, V::split_load(isa, i)?.0))
}

/// Stores one complex vector into a `[F; W]` cell pair.
#[cfg_attr(not(debug_assertions), inline(always))]
fn st<I: Isa, V: FloatVec<I>>(vr: V, vi: V, r: &mut [V::Elem], i: &mut [V::Elem]) -> Option<()> {
    vr.split_store(r).ok()?;
    vi.split_store(i).ok()?;
    Some(())
}

/// Splats `W` twiddles `W_N^{f(c0 + j)}` into a complex vector.
#[cfg_attr(not(debug_assertions), inline(always))]
fn tw_vec<I: Isa, V: FloatVec<I, Elem = F>, F: FourStepFloat, const W: usize>(
    isa: I,
    n_total: usize,
    exp: impl Fn(usize) -> usize,
) -> Option<(V, V)> {
    let w: [(F, F); W] = core::array::from_fn(|j| F::tw_pow2(n_total, exp(j)));
    ld::<I, V>(isa, &w.map(|t| t.0), &w.map(|t| t.1))
}

/// Matrix planes viewed as `[F; W]` cells: `n2 / W` cells per row.
type Cells<'a, F, const W: usize> = (&'a [[F; W]], &'a [[F; W]]);

/// First pass of column block `b`: radix-4 (`R = 4`) or radix-8 (`R = 8`) over rows
/// `p + k (n1 / R)`, scaled by `1 / n1` on the inverse.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_col<
    I: Isa,
    V: FloatVec<I, Elem = F>,
    F: FourStepFloat,
    const W: usize,
    const INV: bool,
>(
    isa: I,
    (src_re, src_im): Cells<'_, F, W>,
    dst_re: &mut [[F; W]],
    dst_im: &mut [[F; W]],
    n1: usize,
    b: usize,
    stride: NonZero<usize>,
    scale: F,
    first_is_r8: bool,
) -> Option<()> {
    let sv = V::splat(isa, scale);
    let ld_s = |r: &[F; W], i: &[F; W]| -> Option<(V, V)> {
        let (r, i) = ld::<I, V>(isa, r, i)?;
        Some(if INV { (r * sv, i * sv) } else { (r, i) })
    };
    if !first_is_r8 {
        let rows = (n1 >> 2) * stride.get();
        let (xr, xi) = (parts::<_, 4>(src_re, rows)?, parts::<_, 4>(src_im, rows)?);
        let src = lockstep4(xr.map(|p| column(p, b, stride)))
            .zip(lockstep4(xi.map(|p| column(p, b, stride))));
        let dst = dst_re
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(dst_im.as_chunks_mut::<4>().0);
        for ((xr, xi), (out_r, out_i)) in src.zip(dst) {
            let (x0r, x0i) = ld_s(xr[0], xi[0])?;
            let (x1r, x1i) = ld_s(xr[1], xi[1])?;
            let (x2r, x2i) = ld_s(xr[2], xi[2])?;
            let (x3r, x3i) = ld_s(xr[3], xi[3])?;
            let (yr, yi) = dft4_v::<I, V, INV>([x0r, x1r, x2r, x3r], [x0i, x1i, x2i, x3i]);
            for (((y, z), r), i) in yr.into_iter().zip(yi).zip(out_r).zip(out_i) {
                st::<I, V>(y, z, r, i)?;
            }
        }
    } else {
        let rows = (n1 >> 3) * stride.get();
        let (xr, xi) = (parts::<_, 8>(src_re, rows)?, parts::<_, 8>(src_im, rows)?);
        let sq = V::splat(isa, F::SQRT1_2);
        let src = lockstep8(xr.map(|p| column(p, b, stride)))
            .zip(lockstep8(xi.map(|p| column(p, b, stride))));
        let dst = dst_re
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(dst_im.as_chunks_mut::<8>().0);
        for ((xr, xi), (out_r, out_i)) in src.zip(dst) {
            let (x0r, x0i) = ld_s(xr[0], xi[0])?;
            let (x1r, x1i) = ld_s(xr[1], xi[1])?;
            let (x2r, x2i) = ld_s(xr[2], xi[2])?;
            let (x3r, x3i) = ld_s(xr[3], xi[3])?;
            let (x4r, x4i) = ld_s(xr[4], xi[4])?;
            let (x5r, x5i) = ld_s(xr[5], xi[5])?;
            let (x6r, x6i) = ld_s(xr[6], xi[6])?;
            let (x7r, x7i) = ld_s(xr[7], xi[7])?;
            let (er, ei) = dft4_v::<I, V, INV>([x0r, x2r, x4r, x6r], [x0i, x2i, x4i, x6i]);
            let (or, oi) = dft4_v::<I, V, INV>([x1r, x3r, x5r, x7r], [x1i, x3i, x5i, x7i]);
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
            for (((y, z), r), i) in yrs.into_iter().zip(yis).zip(out_r).zip(out_i) {
                st::<I, V>(y, z, r, i)?;
            }
        }
    }
    Some(())
}

/// Radix-4 butterfly of Stockham stage `s` on four cells, twiddles pre-splatted.
#[cfg_attr(not(debug_assertions), inline(always))]
fn bfly_col<I: Isa, V: FloatVec<I>, const INV: bool>(
    isa: I,
    xr: [&[V::Elem]; 4],
    xi: [&[V::Elem]; 4],
    tw: [(V, V); 3],
) -> Option<([V; 4], [V; 4])> {
    let (a0r, a0i) = ld::<I, V>(isa, xr[0], xi[0])?;
    let (x1r, x1i) = ld::<I, V>(isa, xr[1], xi[1])?;
    let (x2r, x2i) = ld::<I, V>(isa, xr[2], xi[2])?;
    let (x3r, x3i) = ld::<I, V>(isa, xr[3], xi[3])?;
    let (a1r, a1i) = cmul_dir_v::<I, V, INV>(x1r, x1i, tw[0].0, tw[0].1);
    let (a2r, a2i) = cmul_dir_v::<I, V, INV>(x2r, x2i, tw[1].0, tw[1].1);
    let (a3r, a3i) = cmul_dir_v::<I, V, INV>(x3r, x3i, tw[2].0, tw[2].1);
    Some(dft4_v::<I, V, INV>(
        [a0r, a1r, a2r, a3r],
        [a0i, a1i, a2i, a3i],
    ))
}

/// Splats the three stage-`s` twiddles of butterfly `k`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_tw<I: Isa, V: FloatVec<I, Elem = F>, F: FourStepFloat>(
    isa: I,
    s: usize,
    k: usize,
) -> [(V, V); 3] {
    let ((c1, s1), (c2, s2), (c3, s3)) = F::tw_stage(s, k);
    [(c1, s1), (c2, s2), (c3, s3)].map(|(c, s)| (V::splat(isa, c), V::splat(isa, s)))
}

/// Inner Stockham radix-4 stage `s` (`4 s < n1`) between the two column buffers: butterfly
/// `(p, k)` reads cells `p s + k + j q` and writes `p 4 s + k + j s`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r4_col<
    I: Isa,
    V: FloatVec<I, Elem = F>,
    F: FourStepFloat,
    const W: usize,
    const INV: bool,
>(
    isa: I,
    (src_re, src_im): Cells<'_, F, W>,
    dst_re: &mut [[F; W]],
    dst_im: &mut [[F; W]],
    q: usize,
    s: NonZero<usize>,
) -> Option<()> {
    let (sr, si) = (parts::<_, 4>(src_re, q)?, parts::<_, 4>(src_im, q)?);
    for k in 0..s.get() {
        let tw = stage_tw::<I, V, F>(isa, s.get(), k);
        let src =
            lockstep4(sr.map(|p| column(p, k, s))).zip(lockstep4(si.map(|p| column(p, k, s))));
        let dst = group4(column_mut(dst_re, k, s)).zip(group4(column_mut(dst_im, k, s)));
        for ((xr, xi), (or, oi)) in src.zip(dst) {
            let (yr, yi) =
                bfly_col::<I, V, INV>(isa, xr.map(|x| x.as_slice()), xi.map(|x| x.as_slice()), tw)?;
            for (((y, z), r), i) in yr.into_iter().zip(yi).zip(or).zip(oi) {
                st::<I, V>(y, z, r, i)?;
            }
        }
    }
    Some(())
}

/// Last Stockham stage (`4 s == n1`) of column block `b`, fused with `W_N^{r (c0 + j)}`:
/// butterfly `k` yields rows `k + j s`, written straight into the output matrix.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn final_tw_col<
    I: Isa,
    V: FloatVec<I, Elem = F>,
    F: FourStepFloat,
    const W: usize,
    const INV: bool,
>(
    isa: I,
    (src_re, src_im): Cells<'_, F, W>,
    dst_re: &mut [[F; W]],
    dst_im: &mut [[F; W]],
    n_total: usize,
    s: usize,
    b: usize,
    stride: NonZero<usize>,
) -> Option<()> {
    let c0 = b * W;
    let (step_r, step_i) = tw_vec::<I, V, F, W>(isa, n_total, |j| c0 + j)?;
    let (q1r, q1i) = tw_vec::<I, V, F, W>(isa, n_total, |j| s * (c0 + j))?;
    let (q2r, q2i) = cmul_pos_v(q1r, q1i, q1r, q1i);
    let (q3r, q3i) = cmul_pos_v(q1r, q1i, q2r, q2i);

    let rows = s * stride.get();
    let (sr, si) = (parts::<_, 4>(src_re, s)?, parts::<_, 4>(src_im, s)?);
    let (dr, di) = (
        parts_mut::<_, 4>(dst_re, rows)?,
        parts_mut::<_, 4>(dst_im, rows)?,
    );
    let src = lockstep4(sr.map(|p| p.iter())).zip(lockstep4(si.map(|p| p.iter())));
    let dst = lockstep4(dr.map(|p| column_mut(p, b, stride)))
        .zip(lockstep4(di.map(|p| column_mut(p, b, stride))));

    let (mut w0r, mut w0i) = (V::splat(isa, F::ONE), V::splat(isa, F::ZERO));
    for (k, ((xr, xi), (or, oi))) in src.zip(dst).enumerate() {
        if (k & 15) == 0 && k > 0 {
            (w0r, w0i) = tw_vec::<I, V, F, W>(isa, n_total, |j| k * (c0 + j))?;
        }
        let tw = stage_tw::<I, V, F>(isa, s, k);
        let (yr, yi) =
            bfly_col::<I, V, INV>(isa, xr.map(|x| x.as_slice()), xi.map(|x| x.as_slice()), tw)?;
        let [or0, or1, or2, or3] = or;
        let [oi0, oi1, oi2, oi3] = oi;

        let (z0r, z0i) = cmul_dir_v::<I, V, INV>(yr[0], yi[0], w0r, w0i);
        st::<I, V>(z0r, z0i, or0, oi0)?;

        let (w1r, w1i) = cmul_pos_v(w0r, w0i, q1r, q1i);
        let (z1r, z1i) = cmul_dir_v::<I, V, INV>(yr[1], yi[1], w1r, w1i);
        st::<I, V>(z1r, z1i, or1, oi1)?;

        let (w2r, w2i) = cmul_pos_v(w0r, w0i, q2r, q2i);
        let (z2r, z2i) = cmul_dir_v::<I, V, INV>(yr[2], yi[2], w2r, w2i);
        st::<I, V>(z2r, z2i, or2, oi2)?;

        let (w3r, w3i) = cmul_pos_v(w0r, w0i, q3r, q3i);
        let (z3r, z3i) = cmul_dir_v::<I, V, INV>(yr[3], yi[3], w3r, w3i);
        st::<I, V>(z3r, z3i, or3, oi3)?;

        (w0r, w0i) = cmul_pos_v(w0r, w0i, step_r, step_i);
    }
    Some(())
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn step1_col_simd<
    I: Isa,
    V: FloatVec<I, Elem = F>,
    F: FourStepFloat,
    const W: usize,
    const INV: bool,
>(
    isa: I,
    io: &mut Step1Io<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    n_total: usize,
    n1: usize,
    n2: usize,
) -> Option<()> {
    let stride = NonZero::new(n2 / W)?;
    let [a_re, b_re] = parts_mut::<_, 2>(buf_re.as_chunks_mut::<W>().0, n1)?;
    let [a_im, b_im] = parts_mut::<_, 2>(buf_im.as_chunks_mut::<W>().0, n1)?;
    let first_is_r8 = (n1.trailing_zeros() & 1) == 1;
    let scale = if INV { F::scale_inv(n1) } else { F::ONE };
    let q = n1 >> 2;

    for b in 0..stride.get() {
        let mut cur_re: &mut [[F; W]] = &mut *a_re;
        let mut cur_im: &mut [[F; W]] = &mut *a_im;
        let mut nxt_re: &mut [[F; W]] = &mut *b_re;
        let mut nxt_im: &mut [[F; W]] = &mut *b_im;

        let (src_re, src_im) = io.src();
        let src = (src_re.as_chunks::<W>().0, src_im.as_chunks::<W>().0);
        pass0_col::<I, V, F, W, INV>(isa, src, cur_re, cur_im, n1, b, stride, scale, first_is_r8)?;

        let mut s = NonZero::new(if first_is_r8 { 8 } else { 4 })?;
        while s.get() < q {
            stage_r4_col::<I, V, F, W, INV>(isa, (cur_re, cur_im), nxt_re, nxt_im, q, s)?;
            core::mem::swap(&mut cur_re, &mut nxt_re);
            core::mem::swap(&mut cur_im, &mut nxt_im);
            s = s.checked_mul(NonZero::new(4)?)?;
        }
        let (dst_re, dst_im) = io.dst();
        let (dst_re, dst_im) = (dst_re.as_chunks_mut::<W>().0, dst_im.as_chunks_mut::<W>().0);
        final_tw_col::<I, V, F, W, INV>(
            isa,
            (cur_re, cur_im),
            dst_re,
            dst_im,
            n_total,
            q,
            b,
            stride,
        )?;
    }
    Some(())
}

#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_step1_f32_simd<I: Isa, const INV: bool>(
    isa: I,
    io: &mut Step1Io<'_, f32>,
    buf_re: &mut [f32],
    buf_im: &mut [f32],
    n1: usize,
    n2: usize,
) {
    let n = n1 * n2;
    // The plans validate both buffers, so `None` cannot happen here.
    let _ = match I::F32::LANES {
        16 if n1 <= 128 => {
            step1_col_simd::<I, I::F32x16, f32, 16, INV>(isa, io, buf_re, buf_im, n, n1, n2)
        }
        8 | 16 => step1_col_simd::<I, I::F32x8, f32, 8, INV>(isa, io, buf_re, buf_im, n, n1, n2),
        _ => step1_col_simd::<I, I::F32x4, f32, 4, INV>(isa, io, buf_re, buf_im, n, n1, n2),
    };
}

#[cfg(feature = "f64")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn four_step_step1_f64_simd<I: Isa, const INV: bool>(
    isa: I,
    io: &mut Step1Io<'_, f64>,
    buf_re: &mut [f64],
    buf_im: &mut [f64],
    n1: usize,
    n2: usize,
) {
    let n = n1 * n2;
    // The plans validate both buffers, so `None` cannot happen here.
    let _ = match I::F64::LANES {
        8 if n1 <= 128 => {
            step1_col_simd::<I, I::F64x8, f64, 8, INV>(isa, io, buf_re, buf_im, n, n1, n2)
        }
        4 | 8 => step1_col_simd::<I, I::F64x4, f64, 4, INV>(isa, io, buf_re, buf_im, n, n1, n2),
        _ => step1_col_simd::<I, I::F64x2, f64, 2, INV>(isa, io, buf_re, buf_im, n, n1, n2),
    };
}
