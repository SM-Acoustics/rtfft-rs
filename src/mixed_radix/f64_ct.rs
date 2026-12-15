// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Cooley-Tukey `f64` mixed-radix dispatch (`N = odd_len * pow2_len`): focused
//! `Isa::vectorize` entrypoints keep register pressure and stack frames small.

use super::FloatFactorPlan;
use super::f64_ct_odd::run_odd_width_stages_f64;
use super::f64_ct_small::small_pow2_fuse_f64;
use super::f64_simd::mixed_odd_table_f64_simd_in_place;
use super::trig_float::ScalarTwRec;
use crate::f64_fft::aosoa::cfft_direct_f64_simd_split;
use crate::simd::prelude::*;
use crate::transpose::transpose_tiled_f64;

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn run_odd_for_lanes_f64<I: Isa, const INV: bool, const SCALE_ODD: bool>(
    isa: I,
    plan: &FloatFactorPlan,
    in_re: Option<&[f64]>,
    in_im: Option<&[f64]>,
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    tw_buf: Option<&[f64]>,
    end_in_scr: bool,
) {
    let n2 = plan.pow2_len;
    let lanes = I::F64::LANES;
    match (n2 >= lanes, lanes) {
        (true, 2) => run_odd_width_stages_f64::<I, I::F64x2, 2, INV, SCALE_ODD>(
            isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, end_in_scr,
        ),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        (true, 4) => run_odd_width_stages_f64::<I, I::F64x4, 4, INV, SCALE_ODD>(
            isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, end_in_scr,
        ),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        (true, 8) => run_odd_width_stages_f64::<I, I::F64x8, 8, INV, SCALE_ODD>(
            isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, end_in_scr,
        ),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        (false, 8) if n2 >= 4 => run_odd_width_stages_f64::<I, I::F64x4, 4, INV, SCALE_ODD>(
            isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, end_in_scr,
        ),
        _ => run_odd_width_stages_f64::<I, I::F64x2, 2, INV, SCALE_ODD>(
            isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, end_in_scr,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn run_large_n2_body_f64<I: Isa, const INV: bool>(
    isa: I,
    plan: &FloatFactorPlan,
    in_re: Option<&[f64]>,
    in_im: Option<&[f64]>,
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    tw_buf: Option<&[f64]>,
) {
    let n2 = plan.pow2_len;
    let odd_len = plan.odd_len;
    run_odd_for_lanes_f64::<I, INV, INV>(
        isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, false,
    );

    {
        let (d0r, rest_r) = scr_re.split_at_mut(n2);
        let (d0i, rest_i) = scr_im.split_at_mut(n2);
        cfft_direct_f64_simd_split::<I, INV>(
            isa,
            &re[..n2],
            &im[..n2],
            d0r,
            d0i,
            &mut rest_r[..n2],
            &mut rest_i[..n2],
            n2,
        );
    }
    let (sc_lo, rem_src_r) = re.split_at_mut(n2);
    let (sc_hi, rem_src_i) = im.split_at_mut(n2);
    for k1 in 1..odd_len {
        let s_off = (k1 - 1) * n2;
        let d_off = k1 * n2;
        cfft_direct_f64_simd_split::<I, INV>(
            isa,
            &rem_src_r[s_off..s_off + n2],
            &rem_src_i[s_off..s_off + n2],
            &mut scr_re[d_off..d_off + n2],
            &mut scr_im[d_off..d_off + n2],
            sc_lo,
            sc_hi,
            n2,
        );
    }
    transpose_tiled_f64(isa, scr_re, re, odd_len, n2);
    transpose_tiled_f64(isa, scr_im, im, odd_len, n2);
}

/// Focused Cooley-Tukey kernel for `odd_len >= 3` and `16 <= pow2_len <= 16384`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixed_ct_large_f64_simd<I: Isa>(
    isa: I,
    plan: &FloatFactorPlan,
    in_re: Option<&[f64]>,
    in_im: Option<&[f64]>,
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    tw_buf: Option<&[f64]>,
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
            if inv {
                run_large_n2_body_f64::<I, true>(
                    isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf,
                );
            } else {
                run_large_n2_body_f64::<I, false>(
                    isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf,
                );
            }
        },
    )
}

/// Focused Cooley-Tukey kernel for `odd_len >= 3` and `pow2_len in {2, 4, 8}`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixed_ct_small_f64_simd<I: Isa>(
    isa: I,
    plan: &FloatFactorPlan,
    in_re: Option<&[f64]>,
    in_im: Option<&[f64]>,
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    tw_buf: Option<&[f64]>,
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
            let n2 = plan.pow2_len;
            let odd_len = plan.odd_len;
            if inv {
                run_odd_for_lanes_f64::<I, true, false>(
                    isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, true,
                );
                small_pow2_fuse_f64::<I, true>(
                    isa,
                    scr_re,
                    scr_im,
                    re,
                    im,
                    odd_len,
                    n2,
                    1.0f64 / (n as f64),
                );
            } else {
                run_odd_for_lanes_f64::<I, false, false>(
                    isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, true,
                );
                small_pow2_fuse_f64::<I, false>(isa, scr_re, scr_im, re, im, odd_len, n2, 1.0f64);
            }
        },
    )
}

/// Focused pure-odd `3^b * 5^c`, `odd_len == 1` AoSoA pow2, and `pow2_len > 16384` fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixed_ct_other_f64_simd<I: Isa>(
    isa: I,
    plan: &FloatFactorPlan,
    in_re: Option<&[f64]>,
    in_im: Option<&[f64]>,
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    tw_buf: Option<&[f64]>,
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
            if plan.odd_len == 1
                && (16..=16384).contains(&n)
                && let (Some(ir), Some(ii)) = (in_re, in_im)
            {
                if inv {
                    cfft_direct_f64_simd_split::<I, true>(isa, ir, ii, re, im, scr_re, scr_im, n);
                } else {
                    cfft_direct_f64_simd_split::<I, false>(isa, ir, ii, re, im, scr_re, scr_im, n);
                }
                return;
            }
            if let (Some(ir), Some(ii)) = (in_re, in_im) {
                re.copy_from_slice(ir);
                im.copy_from_slice(ii);
            }
            if plan.pow2_len == 1 {
                mixed_odd_table_f64_simd_in_place(isa, plan, re, im, scr_re, scr_im, tw_buf, inv);
            } else {
                super::f64_simd::mixed_cfft_f64_simd_in_place(
                    isa,
                    &plan.factor_plan,
                    re,
                    im,
                    scr_re,
                    scr_im,
                    inv,
                );
            }
        },
    )
}

/// Initializes a caller-owned `f64` twiddle buffer (`plan.twiddle_buf_len()` floats).
pub(crate) fn init_twiddle_buf_f64(plan: &FloatFactorPlan, buf: &mut [f64]) {
    if plan.odd_len <= 1 {
        return;
    }
    let mut off = 0usize;
    let mut l = 1usize;
    for &r_u8 in plan.odd_radices.iter().take(plan.odd_stages) {
        let r = r_u8 as usize;
        if l > 1 {
            let den = (r * l) as u64;
            for u in 1..r {
                let mut rec = ScalarTwRec::new(0, 0, u as u64, den, false);
                for k in 0..l {
                    buf[off + k] = rec.re;
                    buf[off + l + k] = rec.im;
                    if k + 1 < l {
                        rec.advance();
                    }
                }
                off += 2 * l;
            }
        }
        l *= r;
    }
    let n2 = plan.pow2_len;
    if n2 >= 2 {
        let n = plan.len as u64;
        for k1 in 1..plan.odd_len {
            let mut rec = ScalarTwRec::new(0, 0, k1 as u64, n, false);
            for l2 in 0..n2 {
                buf[off + l2] = rec.re;
                buf[off + n2 + l2] = rec.im;
                if l2 + 1 < n2 {
                    rec.advance();
                }
            }
            off += 2 * n2;
        }
    }
}
