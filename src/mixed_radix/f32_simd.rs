// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Vertical SIMD (`I_W ⊗ DFT_r`, Franchetti & Püschel ICASSP 2007) Stockham DIT mixed-radix
//! (`2, 3, 4, 5`) stages in `f32` (`feature = "f32"`).
//!
//! Uses `(-a).mul_add(b, acc)` (`fmls` on NEON with `0` vector `fneg`, `vfnmadd231ps` on
//! AVX2+FMA), `split_at_checked`/`split_at_mut_checked` for compile-time bounds-check elision
//! without inner-loop divisions, and `two_table::twiddle_pow2_f32` for power-of-two stages.

use super::f32_scalar::{
    stage_r2_scalar_f32, stage_r3_scalar_f32, stage_r4_scalar_f32, stage_r5_scalar_f32,
};
use crate::mixed_radix::FactorPlan;
use crate::mixed_radix::trig_float::{K51_F32, S3_F32, S51_F32, S52_F32, twiddle_f64_rational};
use crate::two_table::{TWO_TABLE_MAX_N, twiddle_pow2_f32};
use fearless_simd::{Simd, prelude::*};

#[inline(always)]
fn cmul_vec_f32<S: Simd>(xr: S::f32s, xi: S::f32s, wr: S::f32s, wi: S::f32s) -> (S::f32s, S::f32s) {
    ((-xi).mul_add(wi, xr * wr), xr.mul_add(wi, xi * wr))
}

#[inline(always)]
fn ld_pair<S: Simd, const W: usize>(simd: S, r: &[f32], i: &[f32]) -> (S::f32s, S::f32s) {
    (S::f32s::from_slice(simd, r), S::f32s::from_slice(simd, i))
}

#[inline(always)]
fn st_pair<S: Simd, const W: usize>(vr: S::f32s, vi: S::f32s, dr: &mut [f32], di: &mut [f32]) {
    vr.store_slice(dr);
    vi.store_slice(di);
}

#[inline(always)]
fn split_bands<const R: usize>(mut s: &[f32], stride: usize) -> Option<[&[f32]; R]> {
    let mut out = [&[][..]; R];
    for slot in &mut out {
        let (head, tail) = s.split_at_checked(stride)?;
        *slot = head;
        s = tail;
    }
    Some(out)
}

#[inline(always)]
fn split_win_mut<const R: usize, const W: usize>(
    mut s: &mut [f32],
    l: usize,
    p_off: usize,
) -> Option<[&mut [f32]; R]> {
    let mut out = core::array::from_fn(|_| &mut [][..]);
    for slot in &mut out {
        let (head, tail) = s.split_at_mut_checked(l)?;
        *slot = head
            .split_at_mut_checked(p_off)?
            .1
            .split_at_mut_checked(W)?
            .0;
        s = tail;
    }
    Some(out)
}

#[inline(never)]
fn load_tw_vec_f32<S: Simd, const W: usize, const INV: bool>(
    simd: S,
    p: usize,
    u: usize,
    den: u64,
) -> (S::f32s, S::f32s) {
    let (mut br, mut bi) = ([0.0f32; W], [0.0f32; W]);
    if den.is_power_of_two() && (den as usize) <= TWO_TABLE_MAX_N {
        let den_u = den as usize;
        for (lane, (r_s, i_s)) in br.iter_mut().zip(bi.iter_mut()).enumerate() {
            let (c, s) = twiddle_pow2_f32(den_u, (p + lane) * u);
            (*r_s, *i_s) = (c, if INV { s } else { -s });
        }
    } else {
        for (lane, (r_s, i_s)) in br.iter_mut().zip(bi.iter_mut()).enumerate() {
            let (tr, ti) = twiddle_f64_rational(((p + lane) * u) as u64, den);
            (*r_s, *i_s) = (tr as f32, if INV { -(ti as f32) } else { ti as f32 });
        }
    }
    ld_pair::<S, W>(simd, &br, &bi)
}

struct Bands<'a, 'b, const R: usize> {
    rl: usize,
    sr: [&'a [f32]; R],
    si: [&'a [f32]; R],
    dr: &'b mut [f32],
    di: &'b mut [f32],
}

#[inline(always)]
fn take_win<'a, const W: usize>(s: &mut &'a [f32], l: usize, p_off: usize) -> Option<&'a [f32]> {
    let (head, tail) = s.split_at_checked(l)?;
    *s = tail;
    head.split_at_checked(p_off)?
        .1
        .split_at_checked(W)
        .map(|x| x.0)
}

impl<const R: usize> Bands<'_, '_, R> {
    #[inline(always)]
    fn for_each_group<const W: usize>(
        &mut self,
        l: usize,
        p_off: usize,
        mut f: impl FnMut([&[f32]; R], [&[f32]; R], [&mut [f32]; R], [&mut [f32]; R]),
    ) {
        let (mut s_re, mut s_im) = (self.sr, self.si);
        let (mut dr, mut di) = (&mut *self.dr, &mut *self.di);
        while let (Some((dor, dr_r)), Some((doi, di_r))) = (
            dr.split_at_mut_checked(self.rl),
            di.split_at_mut_checked(self.rl),
        ) {
            dr = dr_r;
            di = di_r;
            let (mut r_re, mut r_im) = ([&[][..]; R], [&[][..]; R]);
            for k in 0..R {
                let (Some(wr), Some(wi)) = (
                    take_win::<W>(&mut s_re[k], l, p_off),
                    take_win::<W>(&mut s_im[k], l, p_off),
                ) else {
                    return;
                };
                r_re[k] = wr;
                r_im[k] = wi;
            }
            let (Some(d_re), Some(d_im)) = (
                split_win_mut::<R, W>(dor, l, p_off),
                split_win_mut::<R, W>(doi, l, p_off),
            ) else {
                return;
            };
            f(r_re, r_im, d_re, d_im);
        }
    }
}

#[inline(always)]
fn prep_bands<'a, 'b, const R: usize>(
    src_re: &'a [f32],
    src_im: &'a [f32],
    dst_re: &'b mut [f32],
    dst_im: &'b mut [f32],
    l: usize,
    m: usize,
) -> Option<Bands<'a, 'b, R>> {
    let (rl, ml) = (R.checked_mul(l)?, m.checked_mul(l)?);
    let total = (l != 0 && m != 0).then(|| R.checked_mul(ml))??;
    let (sr, si) = (
        src_re.split_at_checked(total)?.0,
        src_im.split_at_checked(total)?.0,
    );
    let (dr, di) = (
        dst_re.split_at_mut_checked(total)?.0,
        dst_im.split_at_mut_checked(total)?.0,
    );
    Some(Bands {
        rl,
        sr: split_bands(sr, ml)?,
        si: split_bands(si, ml)?,
        dr,
        di,
    })
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r2_simd_f32<S: Simd, const W: usize, const INV: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
) {
    let Some(mut bands) = prep_bands::<2>(src_re, src_im, dst_re, dst_im, l, m) else {
        return;
    };
    let (n_chunks, den) = (l / W, bands.rl as u64);
    for p_blk in 0..n_chunks {
        let p = p_blk * W;
        let (wr, wi) = load_tw_vec_f32::<S, W, INV>(simd, p, 1, den);
        bands.for_each_group::<W>(l, p, |[r0r, r1r], [r0i, r1i], [d0r, d1r], [d0i, d1i]| {
            let (x0r, x0i) = ld_pair::<S, W>(simd, r0r, r0i);
            let (a1r, a1i) = ld_pair::<S, W>(simd, r1r, r1i);
            let (t1r, t1i) = cmul_vec_f32::<S>(a1r, a1i, wr, wi);
            st_pair::<S, W>(x0r + t1r, x0i + t1i, d0r, d0i);
            st_pair::<S, W>(x0r - t1r, x0i - t1i, d1r, d1i);
        });
    }
    if n_chunks * W < l {
        stage_r2_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, n_chunks * W, INV);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r3_simd_f32<S: Simd, const W: usize, const INV: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
) {
    let Some(mut bands) = prep_bands::<3>(src_re, src_im, dst_re, dst_im, l, m) else {
        return;
    };
    let (n_chunks, den) = (l / W, bands.rl as u64);
    let half = S::f32s::splat(simd, 0.5f32);
    let s3 = S::f32s::splat(simd, if INV { -S3_F32 } else { S3_F32 });
    for p_blk in 0..n_chunks {
        let p = p_blk * W;
        let (w1r, w1i) = load_tw_vec_f32::<S, W, INV>(simd, p, 1, den);
        let (w2r, w2i) = load_tw_vec_f32::<S, W, INV>(simd, p, 2, den);
        bands.for_each_group::<W>(
            l,
            p,
            |[r0r, r1r, r2r], [r0i, r1i, r2i], [d0r, d1r, d2r], [d0i, d1i, d2i]| {
                let (x0r, x0i) = ld_pair::<S, W>(simd, r0r, r0i);
                let (a1r, a1i) = ld_pair::<S, W>(simd, r1r, r1i);
                let (a2r, a2i) = ld_pair::<S, W>(simd, r2r, r2i);
                let (x1r, x1i) = cmul_vec_f32::<S>(a1r, a1i, w1r, w1i);
                let (x2r, x2i) = cmul_vec_f32::<S>(a2r, a2i, w2r, w2i);
                let (t1r, t1i) = (x1r + x2r, x1i + x2i);
                let (m1r, m1i) = ((-half).mul_add(t1r, x0r), (-half).mul_add(t1i, x0i));
                let (m2r, m2i) = (s3 * (x1r - x2r), s3 * (x1i - x2i));
                st_pair::<S, W>(x0r + t1r, x0i + t1i, d0r, d0i);
                st_pair::<S, W>(m1r + m2i, m1i - m2r, d1r, d1i);
                st_pair::<S, W>(m1r - m2i, m1i + m2r, d2r, d2i);
            },
        );
    }
    if n_chunks * W < l {
        stage_r3_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, n_chunks * W, INV);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r4_simd_f32<S: Simd, const W: usize, const INV: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
) {
    let Some(mut bands) = prep_bands::<4>(src_re, src_im, dst_re, dst_im, l, m) else {
        return;
    };
    let (n_chunks, den) = (l / W, bands.rl as u64);
    for p_blk in 0..n_chunks {
        let p = p_blk * W;
        let (w1r, w1i) = load_tw_vec_f32::<S, W, INV>(simd, p, 1, den);
        let (w2r, w2i) = load_tw_vec_f32::<S, W, INV>(simd, p, 2, den);
        let (w3r, w3i) = load_tw_vec_f32::<S, W, INV>(simd, p, 3, den);
        bands.for_each_group::<W>(
            l,
            p,
            |[r0r, r1r, r2r, r3r],
             [r0i, r1i, r2i, r3i],
             [d0r, d1r, d2r, d3r],
             [d0i, d1i, d2i, d3i]| {
                let (x0r, x0i) = ld_pair::<S, W>(simd, r0r, r0i);
                let (u1r, u1i) = ld_pair::<S, W>(simd, r1r, r1i);
                let (u2r, u2i) = ld_pair::<S, W>(simd, r2r, r2i);
                let (u3r, u3i) = ld_pair::<S, W>(simd, r3r, r3i);
                let (x1r, x1i) = cmul_vec_f32::<S>(u1r, u1i, w1r, w1i);
                let (x2r, x2i) = cmul_vec_f32::<S>(u2r, u2i, w2r, w2i);
                let (x3r, x3i) = cmul_vec_f32::<S>(u3r, u3i, w3r, w3i);
                let (a0r, a0i, a1r, a1i) = (x0r + x2r, x0i + x2i, x0r - x2r, x0i - x2i);
                let (b0r, b0i, b1r, b1i) = (x1r + x3r, x1i + x3i, x1r - x3r, x1i - x3i);
                st_pair::<S, W>(a0r + b0r, a0i + b0i, d0r, d0i);
                st_pair::<S, W>(a0r - b0r, a0i - b0i, d2r, d2i);
                if INV {
                    st_pair::<S, W>(a1r - b1i, a1i + b1r, d1r, d1i);
                    st_pair::<S, W>(a1r + b1i, a1i - b1r, d3r, d3i);
                } else {
                    st_pair::<S, W>(a1r + b1i, a1i - b1r, d1r, d1i);
                    st_pair::<S, W>(a1r - b1i, a1i + b1r, d3r, d3i);
                }
            },
        );
    }
    if n_chunks * W < l {
        stage_r4_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, n_chunks * W, INV);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_r5_simd_f32<S: Simd, const W: usize, const INV: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
) {
    let Some(mut bands) = prep_bands::<5>(src_re, src_im, dst_re, dst_im, l, m) else {
        return;
    };
    let (n_chunks, den) = (l / W, bands.rl as u64);
    let qtr = S::f32s::splat(simd, 0.25f32);
    let k51 = S::f32s::splat(simd, K51_F32);
    let s51 = S::f32s::splat(simd, if INV { -S51_F32 } else { S51_F32 });
    let s52 = S::f32s::splat(simd, if INV { -S52_F32 } else { S52_F32 });
    for p_blk in 0..n_chunks {
        let p = p_blk * W;
        let (w1r, w1i) = load_tw_vec_f32::<S, W, INV>(simd, p, 1, den);
        let (w2r, w2i) = load_tw_vec_f32::<S, W, INV>(simd, p, 2, den);
        let (w3r, w3i) = load_tw_vec_f32::<S, W, INV>(simd, p, 3, den);
        let (w4r, w4i) = load_tw_vec_f32::<S, W, INV>(simd, p, 4, den);
        bands.for_each_group::<W>(
            l,
            p,
            |[r0r, r1r, r2r, r3r, r4r],
             [r0i, r1i, r2i, r3i, r4i],
             [d0r, d1r, d2r, d3r, d4r],
             [d0i, d1i, d2i, d3i, d4i]| {
                let (u1r, u1i) = ld_pair::<S, W>(simd, r1r, r1i);
                let (u4r, u4i) = ld_pair::<S, W>(simd, r4r, r4i);
                let (x1r, x1i) = cmul_vec_f32::<S>(u1r, u1i, w1r, w1i);
                let (x4r, x4i) = cmul_vec_f32::<S>(u4r, u4i, w4r, w4i);
                let (t1r, t1i, t3r, t3i) = (x1r + x4r, x1i + x4i, x1r - x4r, x1i - x4i);
                let (u2r, u2i) = ld_pair::<S, W>(simd, r2r, r2i);
                let (u3r, u3i) = ld_pair::<S, W>(simd, r3r, r3i);
                let (x2r, x2i) = cmul_vec_f32::<S>(u2r, u2i, w2r, w2i);
                let (x3r, x3i) = cmul_vec_f32::<S>(u3r, u3i, w3r, w3i);
                let (t2r, t2i, t4r, t4i) = (x2r + x3r, x2i + x3i, x2r - x3r, x2i - x3i);
                let (x0r, x0i) = ld_pair::<S, W>(simd, r0r, r0i);
                let (t5r, t5i) = (t1r + t2r, t1i + t2i);
                let (m0r, m0i) = ((-qtr).mul_add(t5r, x0r), (-qtr).mul_add(t5i, x0i));
                let (m1r, m1i) = (k51 * (t1r - t2r), k51 * (t1i - t2i));
                let (r1r, r1i, r2r, r2i) = (m0r + m1r, m0i + m1i, m0r - m1r, m0i - m1i);
                let (q1r, q1i) = (s51.mul_add(t3r, s52 * t4r), s51.mul_add(t3i, s52 * t4i));
                let (q2r, q2i) = (
                    (-s51).mul_add(t4r, s52 * t3r),
                    (-s51).mul_add(t4i, s52 * t3i),
                );
                st_pair::<S, W>(x0r + t5r, x0i + t5i, d0r, d0i);
                st_pair::<S, W>(r1r + q1i, r1i - q1r, d1r, d1i);
                st_pair::<S, W>(r2r + q2i, r2i - q2r, d2r, d2i);
                st_pair::<S, W>(r2r - q2i, r2i + q2r, d3r, d3i);
                st_pair::<S, W>(r1r - q1i, r1i + q1r, d4r, d4i);
            },
        );
    }
    if n_chunks * W < l {
        stage_r5_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, n_chunks * W, INV);
    }
}

#[inline(always)]
fn run_stages_f32<S: Simd, const W: usize, const INV: bool>(
    simd: S,
    plan: &FactorPlan,
    re: &mut [f32],
    im: &mut [f32],
    scr_re: &mut [f32],
    scr_im: &mut [f32],
) {
    if S::f32s::LEN != W {
        return;
    }
    let n = plan.len;
    let mut l = 1usize;
    let mut primary = true;
    for &radix in plan.stages() {
        let r = radix as usize;
        let Some(rl) = r.checked_mul(l) else { return };
        let Some(m) = n.checked_div(rl) else { return };
        let (sr, si, dr, di): (&[f32], &[f32], &mut [f32], &mut [f32]) = if primary {
            (re, im, scr_re, scr_im)
        } else {
            (scr_re, scr_im, re, im)
        };
        if l >= W {
            match radix {
                2 => stage_r2_simd_f32::<S, W, INV>(simd, sr, si, dr, di, l, m),
                3 => stage_r3_simd_f32::<S, W, INV>(simd, sr, si, dr, di, l, m),
                4 => stage_r4_simd_f32::<S, W, INV>(simd, sr, si, dr, di, l, m),
                _ => stage_r5_simd_f32::<S, W, INV>(simd, sr, si, dr, di, l, m),
            }
        } else {
            match radix {
                2 => stage_r2_scalar_f32(sr, si, dr, di, l, m, 0, INV),
                3 => stage_r3_scalar_f32(sr, si, dr, di, l, m, 0, INV),
                4 => stage_r4_scalar_f32(sr, si, dr, di, l, m, 0, INV),
                _ => stage_r5_scalar_f32(sr, si, dr, di, l, m, 0, INV),
            }
        }
        primary = !primary;
        l *= r;
    }
    if !primary {
        re.iter_mut().zip(scr_re.iter()).for_each(|(d, &s)| *d = s);
        im.iter_mut().zip(scr_im.iter()).for_each(|(d, &s)| *d = s);
    }
    if INV {
        let scale = 1.0f32 / (n as f32);
        re.iter_mut().zip(im.iter_mut()).for_each(|(r, i)| {
            *r *= scale;
            *i *= scale;
        });
    }
}

/// SIMD-accelerated mixed-radix Stockham DIT in-place (`f32`).
#[fearless_simd_macros::simd]
pub(crate) fn mixed_cfft_f32_simd_in_place<S: Simd>(
    simd: S,
    plan: &FactorPlan,
    re: &mut [f32],
    im: &mut [f32],
    scr_re: &mut [f32],
    scr_im: &mut [f32],
    inv: bool,
) {
    let n = plan.len;
    let (Some((re, _)), Some((im, _)), Some((scr_re, _)), Some((scr_im, _))) = (
        re.split_at_mut_checked(n),
        im.split_at_mut_checked(n),
        scr_re.split_at_mut_checked(n),
        scr_im.split_at_mut_checked(n),
    ) else {
        return;
    };
    match (S::f32s::LEN, inv) {
        (4, false) => run_stages_f32::<S, 4, false>(simd, plan, re, im, scr_re, scr_im),
        (4, true) => run_stages_f32::<S, 4, true>(simd, plan, re, im, scr_re, scr_im),
        (8, false) => run_stages_f32::<S, 8, false>(simd, plan, re, im, scr_re, scr_im),
        (8, true) => run_stages_f32::<S, 8, true>(simd, plan, re, im, scr_re, scr_im),
        (16, false) => run_stages_f32::<S, 16, false>(simd, plan, re, im, scr_re, scr_im),
        (16, true) => run_stages_f32::<S, 16, true>(simd, plan, re, im, scr_re, scr_im),
        _ => super::f32_scalar::mixed_cfft_f32_scalar_in_place(plan, re, im, scr_re, scr_im, inv),
    }
}
