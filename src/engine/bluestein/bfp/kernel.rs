// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared FPU-free BFP-32 Bluestein core (CORDIC chirps + Gauss 3-mul spectral product in `i64`).

use crate::engine::bluestein::chirp_phase_num;
use crate::engine::mixed_radix::bfp::kernel::{mixed_cfft_bfp32_in_place, scan_or_abs};
use crate::engine::mixed_radix::trig::fixed::twiddle_q31_rational;
use crate::plan::factor::FactorPlan;
use ::rtcore_dsp::fixed::round::{round_shift_even_i32, round_shift_even_i64};

#[cfg(feature = "q15")]
#[inline]
fn rshift_i32(v: i32, sh: u32) -> i32 {
    if sh == 0 {
        v
    } else {
        round_shift_even_i32(v, sh)
    }
}

/// Ensures every element of `(re, im)` has magnitude `< 2^limit_bits`, returning shift applied.
#[inline(never)]
pub(in crate::engine::bluestein) fn clamp_headroom(
    re: &mut [i32],
    im: &mut [i32],
    limit_bits: u32,
) -> i32 {
    let peak = scan_or_abs(re, im);
    if peak == 0 {
        return 0;
    }
    let used = 32 - peak.leading_zeros();
    if used > limit_bits {
        let sh = used - limit_bits;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r = round_shift_even_i32(*r, sh);
            *i = round_shift_even_i32(*i, sh);
        }
        sh as i32
    } else {
        0
    }
}

/// Normalizes `(re, im)` up or down so peak sits just below `2^limit_bits`.
#[inline(never)]
pub(in crate::engine::bluestein) fn normalize_to_bits(
    re: &mut [i32],
    im: &mut [i32],
    peak: u32,
    limit_bits: u32,
) -> i32 {
    let used = 32 - peak.leading_zeros();
    if used > limit_bits {
        let sh = used - limit_bits;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r = round_shift_even_i32(*r, sh);
            *i = round_shift_even_i32(*i, sh);
        }
        sh as i32
    } else if used < limit_bits {
        let sh = limit_bits - used;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r <<= sh;
            *i <<= sh;
        }
        -(sh as i32)
    } else {
        0
    }
}

/// Gauss 3-mul complex spectral product in `i64` (Zlateski et al., arXiv:1809.07851).
///
/// Requires `|a|, |b| < 2^30` (guaranteed by `clamp_headroom(..., 30)`), ensuring
/// `|k1|, |k2|, |k3| < 2^61` and bit-exact identity with 4-mul before single RNE `>> 31`.
#[inline(never)]
pub(in crate::engine::bluestein) fn gauss_3mul_spectrum_in_place(
    a_re: &mut [i32],
    a_im: &mut [i32],
    b_re: &[i32],
    b_im: &[i32],
) {
    for (((ar_s, ai_s), &br_v), &bi_v) in a_re
        .iter_mut()
        .zip(a_im.iter_mut())
        .zip(b_re.iter())
        .zip(b_im.iter())
    {
        let ar = *ar_s as i64;
        let ai = *ai_s as i64;
        let br = br_v as i64;
        let bi = bi_v as i64;
        let k1 = br * (ar + ai);
        let k2 = ar * (bi - br);
        let k3 = ai * (br + bi);
        *ar_s = round_shift_even_i64(k1 - k3, 31) as i32;
        *ai_s = round_shift_even_i64(k1 + k2, 31) as i32;
    }
}

/// Runs the power-of-two Bluestein convolution FFT of length `L`, dispatching `4 <= L <= 2048`
/// directly to the Q1.31 Radix-4 ROM engine (`2,052 B`, zero CORDIC) whenever `feature = "q31"`
/// is enabled, and falling back to `mixed_cfft_bfp32_in_place` otherwise.
#[inline]
fn pow2_cfft_bfp32(
    l_plan: &FactorPlan,
    re: &mut [i32],
    im: &mut [i32],
    scr_re: &mut [i32],
    scr_im: &mut [i32],
    inverse: bool,
) -> (i32, bool) {
    #[cfg(feature = "q31")]
    {
        let l = l_plan.len;
        if (crate::engine::cfft::q31::MIN_CFFT_Q31_SIZE
            ..=crate::engine::cfft::q31::MAX_CFFT_Q31_SIZE)
            .contains(&l)
        {
            return crate::engine::cfft::q31::cfft_q31_unnormalized_in_place(re, im, inverse);
        }
    }
    let (exp, _, is_zero) = mixed_cfft_bfp32_in_place(l_plan, re, im, scr_re, scr_im, inverse);
    (exp, is_zero)
}

#[inline(never)]
pub(in crate::engine::bluestein) fn init_bluestein_bfp32(
    n: usize,
    l: usize,
    l_plan: &FactorPlan,
    plan_buf: &mut [i32],
    scratch: &mut [i32],
) {
    let Some((plan_head, _)) = plan_buf.split_at_mut_checked(2 * (n + l) + 1) else {
        return;
    };
    let (data, exp_slot) = plan_head.split_at_mut(2 * (n + l));
    let (chirp_slice, b_slice) = data.split_at_mut(2 * n);
    let (w_re, w_im) = chirp_slice.split_at_mut(n);
    let (b_re, b_im) = b_slice.split_at_mut(l);

    let two_n = (2 * n) as u64;
    for k in 0..n {
        let num = chirp_phase_num(k, n);
        let (wr, wi) = twiddle_q31_rational(num, two_n);
        w_re[k] = wr;
        w_im[k] = wi;
    }

    b_re.fill(0);
    b_im.fill(0);
    b_re[0] = i32::MAX;
    for k in 1..n {
        let (br, bi) = (w_re[k], w_im[k].saturating_neg());
        b_re[k] = br;
        b_im[k] = bi;
        b_re[l - k] = br;
        b_im[l - k] = bi;
    }

    let Some((scr_head, _)) = scratch.split_at_mut_checked(2 * l) else {
        return;
    };
    let (scr_re, scr_im) = scr_head.split_at_mut(l);
    let (mut b_exp, _) = pow2_cfft_bfp32(l_plan, b_re, b_im, scr_re, scr_im, false);
    b_exp += clamp_headroom(b_re, b_im, 30);
    exp_slot[0] = b_exp;
}

#[inline(never)]
pub(in crate::engine::bluestein) fn exec_bluestein_bfp32_forward(
    n: usize,
    l: usize,
    l_plan: &FactorPlan,
    re: &mut [i32],
    im: &mut [i32],
    plan_buf: &[i32],
    scratch: &mut [i32],
) -> (i32, bool) {
    let peak = scan_or_abs(re, im);
    if peak == 0 {
        return (0, true);
    }

    let Some((plan_head, _)) = plan_buf.split_at_checked(2 * (n + l) + 1) else {
        return (0, true);
    };
    let Some((data, exp_slot)) = plan_head.split_at_checked(2 * (n + l)) else {
        return (0, true);
    };
    let Some(&b_exp) = exp_slot.first() else {
        return (0, true);
    };
    let Some((chirp_slice, b_slice)) = data.split_at_checked(2 * n) else {
        return (0, true);
    };
    let (Some((w_re, w_im)), Some((b_re, b_im))) =
        (chirp_slice.split_at_checked(n), b_slice.split_at_checked(l))
    else {
        return (0, true);
    };

    let Some((scr_head, _)) = scratch.split_at_mut_checked(4 * l) else {
        return (0, true);
    };
    let Some((a_buf, cfft_scr)) = scr_head.split_at_mut_checked(2 * l) else {
        return (0, true);
    };
    let (Some((a_re, a_im)), Some((s_re, s_im))) = (
        a_buf.split_at_mut_checked(l),
        cfft_scr.split_at_mut_checked(l),
    ) else {
        return (0, true);
    };

    let (Some((a_re_n, a_re_tail)), Some((a_im_n, a_im_tail))) =
        (a_re.split_at_mut_checked(n), a_im.split_at_mut_checked(n))
    else {
        return (0, true);
    };

    let exp_in = normalize_to_bits(re, im, peak, 29);

    for (((ar, ai), (&xr, &xi)), (&wr, &wi)) in a_re_n
        .iter_mut()
        .zip(a_im_n.iter_mut())
        .zip(re.iter().zip(im.iter()))
        .zip(w_re.iter().zip(w_im.iter()))
    {
        let (xr, xi, wr, wi) = (xr as i64, xi as i64, wr as i64, wi as i64);
        *ar = round_shift_even_i64(xr * wr - xi * wi, 31) as i32;
        *ai = round_shift_even_i64(xr * wi + xi * wr, 31) as i32;
    }
    a_re_tail.fill(0);
    a_im_tail.fill(0);

    let (mut exp_a, a_zero) = pow2_cfft_bfp32(l_plan, a_re, a_im, s_re, s_im, false);
    if a_zero {
        re.fill(0);
        im.fill(0);
        return (0, true);
    }
    exp_a += clamp_headroom(a_re, a_im, 30);

    gauss_3mul_spectrum_in_place(a_re, a_im, b_re, b_im);

    let (exp_inv, c_zero) = pow2_cfft_bfp32(l_plan, a_re, a_im, s_re, s_im, true);
    if c_zero {
        re.fill(0);
        im.fill(0);
        return (0, true);
    }

    let (Some((a_re_out, _)), Some((a_im_out, _))) =
        (a_re.split_at_mut_checked(n), a_im.split_at_mut_checked(n))
    else {
        return (0, true);
    };
    let sh_out = clamp_headroom(a_re_out, a_im_out, 29);
    for (((or, oi), (&cr, &ci)), (&wr, &wi)) in re
        .iter_mut()
        .zip(im.iter_mut())
        .zip(a_re_out.iter().zip(a_im_out.iter()))
        .zip(w_re.iter().zip(w_im.iter()))
    {
        let (cr, ci, wr, wi) = (cr as i64, ci as i64, wr as i64, wi as i64);
        *or = round_shift_even_i64(cr * wr - ci * wi, 31) as i32;
        *oi = round_shift_even_i64(cr * wi + ci * wr, 31) as i32;
    }

    let exp_out = exp_in + exp_a + b_exp + exp_inv + sh_out - (l.trailing_zeros() as i32);
    (exp_out, false)
}

#[cfg(feature = "q15")]
#[inline(never)]
pub(in crate::engine::bluestein) fn pack_bfp32_to_q15(
    in_re: &[i32],
    in_im: &[i32],
    exp: i32,
    out_re: &mut [i16],
    out_im: &mut [i16],
) -> i8 {
    let peak = scan_or_abs(in_re, in_im);
    if peak == 0 {
        out_re.fill(0);
        out_im.fill(0);
        return 0;
    }
    let used = 32 - peak.leading_zeros();
    let mut final_shift = used.saturating_sub(15);
    let mut max_r = 0u32;
    for (&r, &i) in in_re.iter().zip(in_im.iter()) {
        max_r |=
            rshift_i32(r, final_shift).unsigned_abs() | rshift_i32(i, final_shift).unsigned_abs();
    }
    if max_r > i16::MAX as u32 {
        final_shift += 1;
    }
    for ((or, oi), (&r, &i)) in out_re
        .iter_mut()
        .zip(out_im.iter_mut())
        .zip(in_re.iter().zip(in_im.iter()))
    {
        *or = rshift_i32(r, final_shift).clamp(-i16::MAX as i32, i16::MAX as i32) as i16;
        *oi = rshift_i32(i, final_shift).clamp(-i16::MAX as i32, i16::MAX as i32) as i16;
    }
    (exp + (final_shift as i32) - 16).clamp(i8::MIN as i32, i8::MAX as i32) as i8
}
