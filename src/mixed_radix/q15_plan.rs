// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Q1.15 BFP-16 mixed-radix (`N = 2^a * 3^b * 5^c`) complex and real FFT plans (`feature = "q15"`).
//!
//! Promotes Q1.15 inputs into internal 32-bit BFP working slices (`scratch: &mut [i32]`),
//! runs the FPU-free BFP-32 mixed-radix Stockham engine, and rounds once (RNE) back to Q1.15
//! with normalized 15-bit mantissas (`SNR >= 75 dB` at `0 dBFS` and `>= 72 dB` at `-40 dBFS`).

use crate::error::FftError;
use crate::fixed_round::{round_shift_even_i32, round_shift_even_i64};
use crate::mixed_radix::FactorPlan;
use crate::mixed_radix::bfp_core::{mixed_cfft_bfp32_in_place, scan_or_abs};
use crate::mixed_radix::trig_fixed::{recip_q62, scale_inv_q15_sym, twiddle_q31_rational};

const PAIR_LIMIT_BITS: u32 = 28;

#[inline]
fn check_buf(actual: usize, expected: usize) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
fn check_scratch(provided: usize, required: usize) -> Result<(), FftError> {
    if provided < required {
        return Err(FftError::ScratchTooSmall { required, provided });
    }
    Ok(())
}

#[inline]
fn rshift_i32(v: i32, sh: u32) -> i32 {
    if sh == 0 {
        v
    } else {
        round_shift_even_i32(v, sh)
    }
}

/// Packs internal Q1.31 BFP mantissas `(in_re, in_im)` with exponent `exp` into normalized Q1.15
/// `(out_re, out_im)` using full 15-bit mantissa dynamic range and returns `exp_q15: i8`.
#[inline]
fn pack_q31_to_q15_bfp(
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
    let mut max_rounded = 0u32;
    for (&r, &i) in in_re.iter().zip(in_im.iter()) {
        let rr = rshift_i32(r, final_shift).unsigned_abs();
        let ri = rshift_i32(i, final_shift).unsigned_abs();
        max_rounded |= rr | ri;
    }
    if max_rounded > i16::MAX as u32 {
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
    let out_exp = exp + (final_shift as i32) - 16;
    out_exp.clamp(i8::MIN as i32, i8::MAX as i32) as i8
}

/// Allocation-free, FPU-free Q1.15 BFP-16 mixed-radix complex FFT plan (`N = 2^a * 3^b * 5^c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q15MixedCfftPlan {
    plan: FactorPlan,
}

impl Q15MixedCfftPlan {
    /// Creates a Q1.15 mixed-radix complex FFT plan for 5-smooth `n >= 2`.
    #[inline]
    pub const fn new(n: usize) -> Result<Self, FftError> {
        match FactorPlan::new(n) {
            Some(plan) => Ok(Self { plan }),
            None => Err(FftError::UnsupportedSize { size: n }),
        }
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.plan.len
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required `&mut [i32]` scratch length (`4 * N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        4 * self.plan.len
    }

    /// Forward unnormalized complex FFT in-place, returning block exponent `exp: i8`.
    ///
    /// Mathematical value: `X[k] ≈ ((re[k] + j * im[k]) / 32768.0) * 2^exp`.
    pub fn forward_in_place(
        &self,
        re: &mut [i16],
        im: &mut [i16],
        scratch: &mut [i32],
    ) -> Result<i8, FftError> {
        let n = self.plan.len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(scratch.len(), 4 * n)?;
        let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
        let (b_re, b_im) = buf.split_at_mut(n);
        let (s_re, s_im) = scr.split_at_mut(n);
        for k in 0..n {
            b_re[k] = (re[k] as i32) << 16;
            b_im[k] = (im[k] as i32) << 16;
        }
        let (exp, _, is_zero) =
            mixed_cfft_bfp32_in_place(&self.plan, b_re, b_im, s_re, s_im, false);
        if is_zero {
            re.fill(0);
            im.fill(0);
            return Ok(0);
        }
        Ok(pack_q31_to_q15_bfp(b_re, b_im, exp, re, im))
    }

    /// Inverse normalized (`1 / N`) complex FFT in-place, returning symmetric saturation count.
    pub fn inverse_in_place(
        &self,
        re: &mut [i16],
        im: &mut [i16],
        exp: i8,
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        let n = self.plan.len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(scratch.len(), 4 * n)?;
        let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
        let (b_re, b_im) = buf.split_at_mut(n);
        let (s_re, s_im) = scr.split_at_mut(n);
        for k in 0..n {
            b_re[k] = (re[k] as i32) << 16;
            b_im[k] = (im[k] as i32) << 16;
        }
        let (exp_delta, _, is_zero) =
            mixed_cfft_bfp32_in_place(&self.plan, b_re, b_im, s_re, s_im, true);
        if is_zero {
            re.fill(0);
            im.fill(0);
            return Ok(0);
        }
        let exp_minus_a = (exp as i32) + exp_delta - (self.plan.pow2_exp as i32);
        let (inv_m, rshift) = recip_q62(self.plan.odd_factor);
        let mut sat = 0u64;
        for k in 0..n {
            let (vr, sr) = scale_inv_q15_sym(b_re[k], inv_m, rshift, exp_minus_a);
            let (vi, si) = scale_inv_q15_sym(b_im[k], inv_m, rshift, exp_minus_a);
            re[k] = vr;
            im[k] = vi;
            sat += u64::from(sr) + u64::from(si);
        }
        Ok(sat)
    }
}

/// Allocation-free, FPU-free Q1.15 BFP-16 mixed-radix real FFT plan (`N = 2^a * 3^b * 5^c`,
/// both even and odd `N >= 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q15MixedRfftPlan {
    len: usize,
    pow2_exp: u32,
    odd_factor: usize,
    half_plan: Option<FactorPlan>,
    full_plan: FactorPlan,
}

impl Q15MixedRfftPlan {
    /// Creates a Q1.15 mixed-radix real FFT plan for 5-smooth `n >= 2` (even or odd).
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

    /// Required `&mut [i32]` scratch length (`4 * N` for both even and odd `N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        4 * self.len
    }

    /// Forward real-to-complex Q1.15 BFP-16 FFT, returning block exponent `exp: i8`.
    pub fn forward(
        &self,
        time_in: &[i16],
        spec_re: &mut [i16],
        spec_im: &mut [i16],
        scratch: &mut [i32],
    ) -> Result<i8, FftError> {
        let n = self.len;
        let bins = self.bins();
        check_buf(time_in.len(), n)?;
        check_buf(spec_re.len(), bins)?;
        check_buf(spec_im.len(), bins)?;
        check_scratch(scratch.len(), 4 * n)?;

        if n == 2 {
            let r0 = (time_in[0] as i32) << 16;
            let r1 = (time_in[1] as i32) << 16;
            let s_re = [
                round_shift_even_i64(r0 as i64 + r1 as i64, 1) as i32,
                round_shift_even_i64(r0 as i64 - r1 as i64, 1) as i32,
            ];
            let s_im = [0i32, 0i32];
            return Ok(pack_q31_to_q15_bfp(&s_re, &s_im, 1, spec_re, spec_im));
        }

        if let Some(hp) = self.half_plan {
            let m = n / 2;
            let (work, out_buf) = scratch[..4 * n].split_at_mut(2 * n);
            let (buf, scr) = work.split_at_mut(n);
            let (z_re, z_im) = buf.split_at_mut(m);
            let (s_re, s_im) = scr.split_at_mut(m);
            for k in 0..m {
                z_re[k] = (time_in[2 * k] as i32) << 16;
                z_im[k] = (time_in[2 * k + 1] as i32) << 16;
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
            let (o_re, o_im) = out_buf[..2 * bins].split_at_mut(bins);
            o_re[0] = (z_re[0] as i64 + z_im[0] as i64) as i32;
            o_im[0] = 0;
            o_re[m] = (z_re[0] as i64 - z_im[0] as i64) as i32;
            o_im[m] = 0;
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
                o_re[k] = (er + tr) as i32;
                o_im[k] = (ei + ti) as i32;
            }
            Ok(pack_q31_to_q15_bfp(o_re, o_im, exp, spec_re, spec_im))
        } else {
            let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
            let (re, im) = buf.split_at_mut(n);
            let (s_re, s_im) = scr.split_at_mut(n);
            for (d, &s) in re.iter_mut().zip(time_in.iter()) {
                *d = (s as i32) << 16;
            }
            im.fill(0);
            let (exp, _, is_zero) =
                mixed_cfft_bfp32_in_place(&self.full_plan, re, im, s_re, s_im, false);
            if is_zero {
                spec_re.fill(0);
                spec_im.fill(0);
                return Ok(0);
            }
            im[0] = 0;
            Ok(pack_q31_to_q15_bfp(
                &re[..bins],
                &im[..bins],
                exp,
                spec_re,
                spec_im,
            ))
        }
    }

    /// Inverse normalized (`1 / N`) complex-to-real Q1.15 BFP-16 FFT, returning saturation count.
    pub fn inverse(
        &self,
        spec_re: &[i16],
        spec_im: &[i16],
        exp: i8,
        time_out: &mut [i16],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        let n = self.len;
        let bins = self.bins();
        check_buf(spec_re.len(), bins)?;
        check_buf(spec_im.len(), bins)?;
        check_buf(time_out.len(), n)?;
        check_scratch(scratch.len(), 4 * n)?;

        let (inv_m, rshift) = recip_q62(self.odd_factor);
        if n == 2 {
            let x0 = (spec_re[0] as i32) << 15;
            let x1 = (spec_re[1] as i32) << 15;
            let exp_m = (exp as i32) + 1 - 1;
            let (o0, s0) = scale_inv_q15_sym(x0 + x1, inv_m, rshift, exp_m);
            let (o1, s1) = scale_inv_q15_sym(x0 - x1, inv_m, rshift, exp_m);
            time_out[0] = o0;
            time_out[1] = o1;
            return Ok(u64::from(s0) + u64::from(s1));
        }

        if let Some(hp) = self.half_plan {
            let m = n / 2;
            let (buf, scr) = scratch[..2 * n].split_at_mut(n);
            let (z_re, z_im) = buf.split_at_mut(m);
            let (s_re, s_im) = scr.split_at_mut(m);
            // Shift left by 12 instead of 16 so |X[k]| <= 2^27 < 2^28 during tangle (zero overflow).
            let x0 = (spec_re[0] as i64) << 12;
            let xm = (spec_re[m] as i64) << 12;
            z_re[0] = (x0 + xm) as i32;
            z_im[0] = (x0 - xm) as i32;
            for k in 1..m {
                let ar = (spec_re[k] as i64) << 12;
                let ai = (spec_im[k] as i64) << 12;
                let br = (spec_re[m - k] as i64) << 12;
                let bi = (spec_im[m - k] as i64) << 12;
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
            let (exp_delta, _, is_zero) =
                mixed_cfft_bfp32_in_place(&hp, z_re, z_im, s_re, s_im, true);
            if is_zero {
                time_out.fill(0);
                return Ok(0);
            }
            // Input was scaled by 2^-4 relative to << 16, so add +4 to exponent.
            let exp_minus_a = (exp as i32) + 4 + exp_delta - (self.pow2_exp as i32);
            let mut sat = 0u64;
            for k in 0..m {
                let (v0, s0) = scale_inv_q15_sym(z_re[k], inv_m, rshift, exp_minus_a);
                let (v1, s1) = scale_inv_q15_sym(z_im[k], inv_m, rshift, exp_minus_a);
                time_out[2 * k] = v0;
                time_out[2 * k + 1] = v1;
                sat += u64::from(s0) + u64::from(s1);
            }
            Ok(sat)
        } else {
            let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
            let (re, im) = buf.split_at_mut(n);
            let (s_re, s_im) = scr.split_at_mut(n);
            re[0] = (spec_re[0] as i32) << 16;
            im[0] = 0;
            for k in 1..bins {
                let r = (spec_re[k] as i32) << 16;
                let i = (spec_im[k] as i32) << 16;
                re[k] = r;
                im[k] = i;
                re[n - k] = r;
                im[n - k] = i.saturating_neg();
            }
            let (exp_delta, _, is_zero) =
                mixed_cfft_bfp32_in_place(&self.full_plan, re, im, s_re, s_im, true);
            if is_zero {
                time_out.fill(0);
                return Ok(0);
            }
            let exp_minus_a = (exp as i32) + exp_delta - (self.pow2_exp as i32);
            let mut sat = 0u64;
            for (dst, &val) in time_out.iter_mut().zip(re.iter()) {
                let (v, s) = scale_inv_q15_sym(val, inv_m, rshift, exp_minus_a);
                *dst = v;
                sat += u64::from(s);
            }
            Ok(sat)
        }
    }
}
