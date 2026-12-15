// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Vertical SIMD (`I_W ⊗ DFT_r`, Franchetti & Püschel ICASSP 2007) Stockham DIT mixed-radix
//! (`2, 3, 4, 5`) stages in `f32` (`feature = "f32"`).

use super::f32_kernels::{TwStreamF32, cmul_dir_v, cmul_v, r3_bfly_v, r5_bfly_v};
use super::f32_scalar::{
    stage_r2_scalar_f32, stage_r3_scalar_f32, stage_r4_scalar_f32, stage_r5_scalar_f32,
};
use super::simd_bands::prep_bands;
use crate::mixed_radix::{FactorPlan, FloatFactorPlan};
use crate::simd::prelude::*;

#[cfg_attr(not(debug_assertions), inline(always))]
fn ld_pair<I: Isa, const W: usize>(isa: I, r: &[f32], i: &[f32]) -> (I::F32, I::F32) {
    (I::F32::from_slice(isa, r), I::F32::from_slice(isa, i))
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn st_pair<I: Isa, const W: usize>(vr: I::F32, vi: I::F32, dr: &mut [f32], di: &mut [f32]) {
    vr.store_slice(dr);
    vi.store_slice(di);
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r2_simd_f32<I: Isa, const W: usize, const INV: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
) {
    let Some(mut bands) = prep_bands::<_, 2>(src_re, src_im, dst_re, dst_im, l, m) else {
        return;
    };
    let (n_chunks, den) = (l / W, bands.rl as u64);
    let mut tw = TwStreamF32::<I, W, INV>::new(isa, den);
    for p_blk in 0..n_chunks {
        let p = p_blk * W;
        let (wr, wi) = tw.next_w1(isa, p, None);
        bands.for_each_group::<W>(l, p, |[r0r, r1r], [r0i, r1i], [d0r, d1r], [d0i, d1i]| {
            let (x0r, x0i) = ld_pair::<I, W>(isa, r0r, r0i);
            let (a1r, a1i) = ld_pair::<I, W>(isa, r1r, r1i);
            let (t1r, t1i) = cmul_v::<I, I::F32>(a1r, a1i, wr, wi);
            st_pair::<I, W>(x0r + t1r, x0i + t1i, d0r, d0i);
            st_pair::<I, W>(x0r - t1r, x0i - t1i, d1r, d1i);
        });
    }
    if n_chunks * W < l {
        stage_r2_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, n_chunks * W, INV);
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r3_simd_f32<I: Isa, const W: usize, const INV: bool, const CONJ_TBL: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    tw_odd: Option<&[f32]>,
) {
    let Some(mut bands) = prep_bands::<_, 3>(src_re, src_im, dst_re, dst_im, l, m) else {
        return;
    };
    let (n_chunks, den) = (l / W, bands.rl as u64);
    let mut tw = TwStreamF32::<I, W, INV>::new(isa, den);
    for p_blk in 0..n_chunks {
        let p = p_blk * W;
        let w1 = tw.next_w1(isa, p, tw_odd.map(|t| &t[..2 * l]));
        let w2 = tw.harmonic(isa, p, 2, l, tw_odd, w1, w1);
        bands.for_each_group::<W>(
            l,
            p,
            |[r0r, r1r, r2r], [r0i, r1i, r2i], [d0r, d1r, d2r], [d0i, d1i, d2i]| {
                let x0 = ld_pair::<I, W>(isa, r0r, r0i);
                let (a1r, a1i) = ld_pair::<I, W>(isa, r1r, r1i);
                let (a2r, a2i) = ld_pair::<I, W>(isa, r2r, r2i);
                let x1 = cmul_dir_v::<I, I::F32, CONJ_TBL>(a1r, a1i, w1.0, w1.1);
                let x2 = cmul_dir_v::<I, I::F32, CONJ_TBL>(a2r, a2i, w2.0, w2.1);
                let [y0, y1, y2] = r3_bfly_v::<I, I::F32, INV>(isa, x0, x1, x2);
                st_pair::<I, W>(y0.0, y0.1, d0r, d0i);
                st_pair::<I, W>(y1.0, y1.1, d1r, d1i);
                st_pair::<I, W>(y2.0, y2.1, d2r, d2i);
            },
        );
    }
    if n_chunks * W < l {
        stage_r3_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, n_chunks * W, INV);
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r4_simd_f32<I: Isa, const W: usize, const INV: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
) {
    let Some(mut bands) = prep_bands::<_, 4>(src_re, src_im, dst_re, dst_im, l, m) else {
        return;
    };
    let (n_chunks, den) = (l / W, bands.rl as u64);
    let mut tw = TwStreamF32::<I, W, INV>::new(isa, den);
    for p_blk in 0..n_chunks {
        let p = p_blk * W;
        let w1 = tw.next_w1(isa, p, None);
        let w2 = tw.harmonic(isa, p, 2, l, None, w1, w1);
        let w3 = tw.harmonic(isa, p, 3, l, None, w1, w2);
        bands.for_each_group::<W>(
            l,
            p,
            |[r0r, r1r, r2r, r3r],
             [r0i, r1i, r2i, r3i],
             [d0r, d1r, d2r, d3r],
             [d0i, d1i, d2i, d3i]| {
                let (x0r, x0i) = ld_pair::<I, W>(isa, r0r, r0i);
                let (u1r, u1i) = ld_pair::<I, W>(isa, r1r, r1i);
                let (u2r, u2i) = ld_pair::<I, W>(isa, r2r, r2i);
                let (u3r, u3i) = ld_pair::<I, W>(isa, r3r, r3i);
                let (x1r, x1i) = cmul_v::<I, I::F32>(u1r, u1i, w1.0, w1.1);
                let (x2r, x2i) = cmul_v::<I, I::F32>(u2r, u2i, w2.0, w2.1);
                let (x3r, x3i) = cmul_v::<I, I::F32>(u3r, u3i, w3.0, w3.1);
                let (a0r, a0i, a1r, a1i) = (x0r + x2r, x0i + x2i, x0r - x2r, x0i - x2i);
                let (b0r, b0i, b1r, b1i) = (x1r + x3r, x1i + x3i, x1r - x3r, x1i - x3i);
                st_pair::<I, W>(a0r + b0r, a0i + b0i, d0r, d0i);
                st_pair::<I, W>(a0r - b0r, a0i - b0i, d2r, d2i);
                if INV {
                    st_pair::<I, W>(a1r - b1i, a1i + b1r, d1r, d1i);
                    st_pair::<I, W>(a1r + b1i, a1i - b1r, d3r, d3i);
                } else {
                    st_pair::<I, W>(a1r + b1i, a1i - b1r, d1r, d1i);
                    st_pair::<I, W>(a1r - b1i, a1i + b1r, d3r, d3i);
                }
            },
        );
    }
    if n_chunks * W < l {
        stage_r4_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, n_chunks * W, INV);
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn stage_r5_simd_f32<I: Isa, const W: usize, const INV: bool, const CONJ_TBL: bool>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    l: usize,
    m: usize,
    tw_odd: Option<&[f32]>,
) {
    let Some(mut bands) = prep_bands::<_, 5>(src_re, src_im, dst_re, dst_im, l, m) else {
        return;
    };
    let (n_chunks, den) = (l / W, bands.rl as u64);
    let mut tw = TwStreamF32::<I, W, INV>::new(isa, den);
    for p_blk in 0..n_chunks {
        let p = p_blk * W;
        let w1 = tw.next_w1(isa, p, tw_odd.map(|t| &t[..2 * l]));
        let w2 = tw.harmonic(isa, p, 2, l, tw_odd, w1, w1);
        let w3 = tw.harmonic(isa, p, 3, l, tw_odd, w1, w2);
        let w4 = tw.harmonic(isa, p, 4, l, tw_odd, w1, w2);
        bands.for_each_group::<W>(
            l,
            p,
            |[r0r, r1r, r2r, r3r, r4r],
             [r0i, r1i, r2i, r3i, r4i],
             [d0r, d1r, d2r, d3r, d4r],
             [d0i, d1i, d2i, d3i, d4i]| {
                let x0 = ld_pair::<I, W>(isa, r0r, r0i);
                let (u1r, u1i) = ld_pair::<I, W>(isa, r1r, r1i);
                let (u2r, u2i) = ld_pair::<I, W>(isa, r2r, r2i);
                let (u3r, u3i) = ld_pair::<I, W>(isa, r3r, r3i);
                let (u4r, u4i) = ld_pair::<I, W>(isa, r4r, r4i);
                let x1 = cmul_dir_v::<I, I::F32, CONJ_TBL>(u1r, u1i, w1.0, w1.1);
                let x2 = cmul_dir_v::<I, I::F32, CONJ_TBL>(u2r, u2i, w2.0, w2.1);
                let x3 = cmul_dir_v::<I, I::F32, CONJ_TBL>(u3r, u3i, w3.0, w3.1);
                let x4 = cmul_dir_v::<I, I::F32, CONJ_TBL>(u4r, u4i, w4.0, w4.1);
                let [y0, y1, y2, y3, y4] = r5_bfly_v::<I, I::F32, INV>(isa, [x0, x1, x2, x3, x4]);
                st_pair::<I, W>(y0.0, y0.1, d0r, d0i);
                st_pair::<I, W>(y1.0, y1.1, d1r, d1i);
                st_pair::<I, W>(y2.0, y2.1, d2r, d2i);
                st_pair::<I, W>(y3.0, y3.1, d3r, d3i);
                st_pair::<I, W>(y4.0, y4.1, d4r, d4i);
            },
        );
    }
    if n_chunks * W < l {
        stage_r5_scalar_f32(src_re, src_im, dst_re, dst_im, l, m, n_chunks * W, INV);
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn run_stage_slice_f32<I: Isa, const W: usize, const INV: bool>(
    isa: I,
    n: usize,
    stages: &[u8],
    re: &mut [f32],
    im: &mut [f32],
    scr_re: &mut [f32],
    scr_im: &mut [f32],
    mut tw_buf: Option<&[f32]>,
) {
    if I::F32::LANES != W {
        return;
    }
    let mut l = 1usize;
    let mut primary = true;
    for &radix in stages {
        let r = radix as usize;
        let Some(rl) = r.checked_mul(l) else { return };
        let Some(m) = n.checked_div(rl) else { return };
        let stage_tw = if l > 1 {
            let lt = 2 * (r - 1) * l;
            if let Some(t) = tw_buf.take() {
                let (head, tail) = t.split_at(lt);
                tw_buf = Some(tail);
                Some(head)
            } else {
                None
            }
        } else {
            None
        };
        let (sr, si, dr, di): (&[f32], &[f32], &mut [f32], &mut [f32]) = if primary {
            (re, im, scr_re, scr_im)
        } else {
            (scr_re, scr_im, re, im)
        };
        if l >= W {
            match (radix, INV && stage_tw.is_some()) {
                (2, _) => stage_r2_simd_f32::<I, W, INV>(isa, sr, si, dr, di, l, m),
                (3, true) => {
                    stage_r3_simd_f32::<I, W, INV, true>(isa, sr, si, dr, di, l, m, stage_tw)
                }
                (3, false) => {
                    stage_r3_simd_f32::<I, W, INV, false>(isa, sr, si, dr, di, l, m, stage_tw)
                }
                (4, _) => stage_r4_simd_f32::<I, W, INV>(isa, sr, si, dr, di, l, m),
                (_, true) => {
                    stage_r5_simd_f32::<I, W, INV, true>(isa, sr, si, dr, di, l, m, stage_tw)
                }
                (_, false) => {
                    stage_r5_simd_f32::<I, W, INV, false>(isa, sr, si, dr, di, l, m, stage_tw)
                }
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

/// Pure-odd `3^b * 5^c` SIMD Stockham DIT in-place (`f32`) with optional `tw_buf`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn mixed_odd_table_f32_simd_in_place<I: Isa>(
    isa: I,
    plan: &FloatFactorPlan,
    re: &mut [f32],
    im: &mut [f32],
    scr_re: &mut [f32],
    scr_im: &mut [f32],
    tw_buf: Option<&[f32]>,
    inv: bool,
) {
    let n = plan.len;
    let stages = plan.odd_stages();
    match (I::F32::LANES, inv) {
        (4, false) => {
            run_stage_slice_f32::<I, 4, false>(isa, n, stages, re, im, scr_re, scr_im, tw_buf)
        }
        (4, true) => {
            run_stage_slice_f32::<I, 4, true>(isa, n, stages, re, im, scr_re, scr_im, tw_buf)
        }
        (8, false) => {
            run_stage_slice_f32::<I, 8, false>(isa, n, stages, re, im, scr_re, scr_im, tw_buf)
        }
        (8, true) => {
            run_stage_slice_f32::<I, 8, true>(isa, n, stages, re, im, scr_re, scr_im, tw_buf)
        }
        (16, false) => {
            run_stage_slice_f32::<I, 16, false>(isa, n, stages, re, im, scr_re, scr_im, tw_buf)
        }
        (16, true) => {
            run_stage_slice_f32::<I, 16, true>(isa, n, stages, re, im, scr_re, scr_im, tw_buf)
        }
        _ => super::f32_scalar::mixed_cfft_f32_scalar_in_place(
            &plan.factor_plan,
            re,
            im,
            scr_re,
            scr_im,
            inv,
        ),
    }
}

/// SIMD-accelerated mixed-radix Stockham DIT in-place (`f32`).
pub(crate) fn mixed_cfft_f32_simd_in_place<I: Isa>(
    isa: I,
    plan: &FactorPlan,
    re: &mut [f32],
    im: &mut [f32],
    scr_re: &mut [f32],
    scr_im: &mut [f32],
    inv: bool,
) {
    isa.vectorize(
        #[cfg_attr(not(debug_assertions), inline(always))]
        || {
            let n = plan.len;
            let (Some((re, _)), Some((im, _)), Some((scr_re, _)), Some((scr_im, _))) = (
                re.split_at_mut_checked(n),
                im.split_at_mut_checked(n),
                scr_re.split_at_mut_checked(n),
                scr_im.split_at_mut_checked(n),
            ) else {
                return;
            };
            let stages = plan.stages();
            match (I::F32::LANES, inv) {
                (4, false) => {
                    run_stage_slice_f32::<I, 4, false>(isa, n, stages, re, im, scr_re, scr_im, None)
                }
                (4, true) => {
                    run_stage_slice_f32::<I, 4, true>(isa, n, stages, re, im, scr_re, scr_im, None)
                }
                (8, false) => {
                    run_stage_slice_f32::<I, 8, false>(isa, n, stages, re, im, scr_re, scr_im, None)
                }
                (8, true) => {
                    run_stage_slice_f32::<I, 8, true>(isa, n, stages, re, im, scr_re, scr_im, None)
                }
                (16, false) => run_stage_slice_f32::<I, 16, false>(
                    isa, n, stages, re, im, scr_re, scr_im, None,
                ),
                (16, true) => {
                    run_stage_slice_f32::<I, 16, true>(isa, n, stages, re, im, scr_re, scr_im, None)
                }
                _ => super::f32_scalar::mixed_cfft_f32_scalar_in_place(
                    plan, re, im, scr_re, scr_im, inv,
                ),
            }
        },
    )
}
