// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Q1.31 BFP-32 mixed-radix (`N = 2^a * 3^b * 5^c`) complex and real FFT plans (`feature = "q31"`).
//!
//! Zero heap allocation, `#![forbid(unsafe_code)]`, FPU-free integer arithmetic (`0` `f32`/`f64`),
//! symmetric saturation to `[-i32::MAX, +i32::MAX]`, and exact non-power-of-two `1/N` scaling.

use crate::engine::mixed_radix::bfp::cfft::{check_buf, check_scratch};
use crate::engine::mixed_radix::bfp::kernel::{mixed_cfft_bfp32_in_place, scan_or_abs};
use crate::engine::mixed_radix::trig::fixed::{recip_q62, scale_inv_q31_sym, twiddle_q31_rational};
use crate::error::FftError;
use crate::plan::factor::FactorPlan;
use ::rtcore_dsp::fixed::round::{round_shift_even_i32, round_shift_even_i64};

const PAIR_LIMIT_BITS: u32 = 28;

#[inline]
fn rshift_i32(v: i32, sh: u32) -> i32 {
    if sh == 0 {
        v
    } else {
        round_shift_even_i32(v, sh)
    }
}

#[inline]
fn rshift_i64(v: i64, sh: u32) -> i64 {
    if sh == 0 {
        v
    } else {
        round_shift_even_i64(v, sh)
    }
}

/// Allocation-free, FPU-free Q1.31 BFP-32 mixed-radix real FFT plan (`N = 2^a * 3^b * 5^c`,
/// both even and odd `N >= 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q31MixedRfftPlan {
    len: usize,
    pow2_exp: u32,
    odd_factor: usize,
    half_plan: Option<FactorPlan>,
    full_plan: FactorPlan,
}

impl Q31MixedRfftPlan {
    /// Creates a Q1.31 mixed-radix real FFT plan for 5-smooth `n >= 2` (even or odd).
    #[inline]
    pub const fn new(n: usize) -> Result<Self, FftError> {
        let Some(full_plan) = FactorPlan::new(n) else {
            return Err(FftError::UnsupportedSize { size: n });
        };
        let half_plan = if n.is_multiple_of(2) && n >= 4 {
            FactorPlan::new(n / 2)
        } else {
            None
        };
        Ok(Self {
            len: n,
            pow2_exp: full_plan.pow2_exp,
            odd_factor: full_plan.odd_factor,
            half_plan,
            full_plan,
        })
    }

    /// Real signal length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Non-redundant complex bin count `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub const fn bins(&self) -> usize {
        self.len / 2 + 1
    }

    /// Required `&mut [i32]` scratch length (`2 * N` for even `N`, `4 * N` for odd `N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        if self.half_plan.is_some() {
            2 * self.len
        } else {
            4 * self.len
        }
    }

    /// Forward real-to-complex Q1.31 BFP-32 FFT, returning the shared block exponent `exp`.
    pub fn forward(
        &self,
        time_in: &[i32],
        spec_re: &mut [i32],
        spec_im: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<i32, FftError> {
        let n = self.len;
        let bins = self.bins();
        check_buf(time_in.len(), n)?;
        check_buf(spec_re.len(), bins)?;
        check_buf(spec_im.len(), bins)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        if n == 2 {
            let x0 = time_in[0] as i64;
            let x1 = time_in[1] as i64;
            if x0 == 0 && x1 == 0 {
                spec_re.fill(0);
                spec_im.fill(0);
                return Ok(0);
            }
            let s0 = x0 + x1;
            let s1 = x0 - x1;
            let peak = s0.unsigned_abs() | s1.unsigned_abs();
            let shift = if peak > i32::MAX as u64 { 1 } else { 0 };
            spec_re[0] = rshift_i64(s0, shift) as i32;
            spec_re[1] = rshift_i64(s1, shift) as i32;
            spec_im[0] = 0;
            spec_im[1] = 0;
            return Ok(shift as i32);
        }

        if let Some(hp) = self.half_plan {
            let m = n / 2;
            let (buf, scr) = scratch[..2 * n].split_at_mut(n);
            let (z_re, z_im) = buf.split_at_mut(m);
            let (s_re, s_im) = scr.split_at_mut(m);
            for k in 0..m {
                z_re[k] = time_in[2 * k];
                z_im[k] = time_in[2 * k + 1];
            }
            let (mut exp, or_abs, is_zero) =
                mixed_cfft_bfp32_in_place(&hp, z_re, z_im, s_re, s_im, false);
            if is_zero {
                spec_re.fill(0);
                spec_im.fill(0);
                return Ok(0);
            }
            let used = 32 - or_abs.leading_zeros();
            if used > PAIR_LIMIT_BITS {
                let sh = used - PAIR_LIMIT_BITS;
                for (r, i) in z_re.iter_mut().zip(z_im.iter_mut()) {
                    *r = round_shift_even_i32(*r, sh);
                    *i = round_shift_even_i32(*i, sh);
                }
                exp += sh as i32;
            }
            spec_re[0] = (z_re[0] as i64 + z_im[0] as i64) as i32;
            spec_im[0] = 0;
            spec_re[m] = (z_re[0] as i64 - z_im[0] as i64) as i32;
            spec_im[m] = 0;
            for k in 1..m {
                let ar = z_re[k] as i64;
                let ai = z_im[k] as i64;
                let br = z_re[m - k] as i64;
                let bi = z_im[m - k] as i64;
                let er = round_shift_even_i64(ar + br, 1);
                let ei = round_shift_even_i64(ai - bi, 1);
                let or = round_shift_even_i64(ai + bi, 1);
                let oi = round_shift_even_i64(br - ar, 1);
                let (wr, wi) = twiddle_q31_rational(k as u64, n as u64);
                let tr = round_shift_even_i64(or * (wr as i64) - oi * (wi as i64), 31);
                let ti = round_shift_even_i64(or * (wi as i64) + oi * (wr as i64), 31);
                spec_re[k] = (er + tr) as i32;
                spec_im[k] = (ei + ti) as i32;
            }
            Ok(exp)
        } else {
            let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
            let (re, im) = buf.split_at_mut(n);
            let (s_re, s_im) = scr.split_at_mut(n);
            re.copy_from_slice(time_in);
            im.fill(0);
            let (exp, _, is_zero) =
                mixed_cfft_bfp32_in_place(&self.full_plan, re, im, s_re, s_im, false);
            if is_zero {
                spec_re.fill(0);
                spec_im.fill(0);
                return Ok(0);
            }
            spec_re.copy_from_slice(&re[..bins]);
            spec_im.copy_from_slice(&im[..bins]);
            spec_im[0] = 0;
            Ok(exp)
        }
    }

    /// Inverse normalized (`1 / N`) complex-to-real Q1.31 BFP-32 FFT, returning saturation count.
    pub fn inverse(
        &self,
        spec_re: &[i32],
        spec_im: &[i32],
        exp: i32,
        time_out: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        let n = self.len;
        let bins = self.bins();
        check_buf(spec_re.len(), bins)?;
        check_buf(spec_im.len(), bins)?;
        check_buf(time_out.len(), n)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let or_in = scan_or_abs(spec_re, spec_im);
        if or_in == 0 {
            time_out.fill(0);
            return Ok(0);
        }

        if n == 2 {
            let (inv_m, rshift) = recip_q62(1);
            let s0 = spec_re[0] as i64 + spec_re[1] as i64;
            let s1 = spec_re[0] as i64 - spec_re[1] as i64;
            let peak = s0.unsigned_abs() | s1.unsigned_abs();
            let sh = if peak > i32::MAX as u64 { 1 } else { 0 };
            let v0 = rshift_i64(s0, sh) as i32;
            let v1 = rshift_i64(s1, sh) as i32;
            let exp_m = exp + (sh as i32) - 1;
            let (o0, sat0) = scale_inv_q31_sym(v0, inv_m, rshift, exp_m);
            let (o1, sat1) = scale_inv_q31_sym(v1, inv_m, rshift, exp_m);
            time_out[0] = o0;
            time_out[1] = o1;
            return Ok(u64::from(sat0) + u64::from(sat1));
        }

        let (inv_m, rshift) = recip_q62(self.odd_factor);
        if let Some(hp) = self.half_plan {
            Ok(inverse_even_q31(
                &hp,
                n,
                self.pow2_exp,
                inv_m,
                rshift,
                or_in,
                spec_re,
                spec_im,
                exp,
                time_out,
                scratch,
            ))
        } else {
            Ok(inverse_odd_q31(
                &self.full_plan,
                n,
                bins,
                self.pow2_exp,
                inv_m,
                rshift,
                spec_re,
                spec_im,
                exp,
                time_out,
                scratch,
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn inverse_even_q31(
    hp: &FactorPlan,
    n: usize,
    pow2_exp: u32,
    inv_m: u64,
    rshift: u32,
    or_in: u32,
    spec_re: &[i32],
    spec_im: &[i32],
    exp: i32,
    time_out: &mut [i32],
    scratch: &mut [i32],
) -> u64 {
    let m = n / 2;
    let (buf, scr) = scratch[..2 * n].split_at_mut(n);
    let (z_re, z_im) = buf.split_at_mut(m);
    let (s_re, s_im) = scr.split_at_mut(m);

    let used = 32 - or_in.leading_zeros();
    let sh_in = used.saturating_sub(PAIR_LIMIT_BITS);
    let x0 = rshift_i32(spec_re[0], sh_in) as i64;
    let xm = rshift_i32(spec_re[m], sh_in) as i64;
    z_re[0] = (x0 + xm) as i32;
    z_im[0] = (x0 - xm) as i32;
    for k in 1..m {
        let ar = rshift_i32(spec_re[k], sh_in) as i64;
        let ai = rshift_i32(spec_im[k], sh_in) as i64;
        let br = rshift_i32(spec_re[m - k], sh_in) as i64;
        let bi = rshift_i32(spec_im[m - k], sh_in) as i64;
        let er = ar + br;
        let ei = ai - bi;
        let dr = ar - br;
        let di = ai + bi;
        let (wr, wi_fwd) = twiddle_q31_rational(k as u64, n as u64);
        let wi_inv = -(wi_fwd as i64);
        let wr64 = wr as i64;
        let pr = round_shift_even_i64(dr * wr64 - di * wi_inv, 31);
        let pi = round_shift_even_i64(dr * wi_inv + di * wr64, 31);
        z_re[k] = (er - pi) as i32;
        z_im[k] = (ei + pr) as i32;
    }

    let (exp_delta, _, is_zero) = mixed_cfft_bfp32_in_place(hp, z_re, z_im, s_re, s_im, true);
    if is_zero {
        time_out.fill(0);
        return 0;
    }
    let exp_minus_a = exp + (sh_in as i32) + exp_delta - (pow2_exp as i32);
    let mut sat = 0u64;
    for k in 0..m {
        let (v0, s0) = scale_inv_q31_sym(z_re[k], inv_m, rshift, exp_minus_a);
        let (v1, s1) = scale_inv_q31_sym(z_im[k], inv_m, rshift, exp_minus_a);
        time_out[2 * k] = v0;
        time_out[2 * k + 1] = v1;
        sat += u64::from(s0) + u64::from(s1);
    }
    sat
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn inverse_odd_q31(
    full_plan: &FactorPlan,
    n: usize,
    bins: usize,
    pow2_exp: u32,
    inv_m: u64,
    rshift: u32,
    spec_re: &[i32],
    spec_im: &[i32],
    exp: i32,
    time_out: &mut [i32],
    scratch: &mut [i32],
) -> u64 {
    let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
    let (re, im) = buf.split_at_mut(n);
    let (s_re, s_im) = scr.split_at_mut(n);
    re[0] = spec_re[0];
    im[0] = 0;
    for k in 1..bins {
        re[k] = spec_re[k];
        im[k] = spec_im[k];
        re[n - k] = spec_re[k];
        im[n - k] = spec_im[k].saturating_neg();
    }
    let (exp_delta, _, is_zero) = mixed_cfft_bfp32_in_place(full_plan, re, im, s_re, s_im, true);
    if is_zero {
        time_out.fill(0);
        return 0;
    }
    let exp_minus_a = exp + exp_delta - (pow2_exp as i32);
    let mut sat = 0u64;
    for (dst, &val) in time_out.iter_mut().zip(re.iter()) {
        let (v, s) = scale_inv_q31_sym(val, inv_m, rshift, exp_minus_a);
        *dst = v;
        sat += u64::from(s);
    }
    sat
}
