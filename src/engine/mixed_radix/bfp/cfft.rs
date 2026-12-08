// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Q1.31 and Q1.15 BFP mixed-radix complex FFT plans (`Q31MixedCfftPlan`, `Q15MixedCfftPlan`)
//! and Q1.31 -> Q1.15 BFP packing helper.

use crate::engine::mixed_radix::bfp::kernel::mixed_cfft_bfp32_in_place;
#[cfg(feature = "q15")]
use crate::engine::mixed_radix::bfp::kernel::scan_or_abs;
use crate::engine::mixed_radix::trig::fixed::recip_q62;
#[cfg(feature = "q15")]
use crate::engine::mixed_radix::trig::fixed::scale_inv_q15_sym;
#[cfg(feature = "q31")]
use crate::engine::mixed_radix::trig::fixed::scale_inv_q31_sym;
use crate::error::FftError;
use crate::plan::factor::FactorPlan;
#[cfg(feature = "q15")]
use ::rtcore_dsp::fixed::round::round_shift_even_i32;

#[inline]
pub(in crate::engine::mixed_radix) fn check_buf(
    actual: usize,
    expected: usize,
) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
pub(in crate::engine::mixed_radix) fn check_scratch(
    provided: usize,
    required: usize,
) -> Result<(), FftError> {
    if provided < required {
        return Err(FftError::ScratchTooSmall { required, provided });
    }
    Ok(())
}

#[cfg(feature = "q15")]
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
#[cfg(feature = "q15")]
#[inline(never)]
pub(in crate::engine::mixed_radix) fn pack_q31_to_q15_bfp(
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

/// Allocation-free, FPU-free Q1.31 BFP-32 mixed-radix complex FFT plan (`N = 2^a * 3^b * 5^c`).
#[cfg(feature = "q31")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q31MixedCfftPlan {
    plan: FactorPlan,
}

#[cfg(feature = "q31")]
impl Q31MixedCfftPlan {
    /// Creates a Q1.31 mixed-radix complex FFT plan for 5-smooth `n >= 2`.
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

    /// Always `false` because all supported sizes are `>= 2`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required `&mut [i32]` scratch length (`2 * N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.plan.len
    }

    /// Forward unnormalized complex FFT in-place, returning the shared block exponent `exp`.
    pub fn forward_in_place(
        &self,
        re: &mut [i32],
        im: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<i32, FftError> {
        let n = self.plan.len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(scratch.len(), 2 * n)?;
        let (scr_re, scr_im) = scratch[..2 * n].split_at_mut(n);
        let (exp, _, is_zero) =
            mixed_cfft_bfp32_in_place(&self.plan, re, im, scr_re, scr_im, false);
        Ok(if is_zero { 0 } else { exp })
    }

    /// Inverse normalized (`1 / N`) complex FFT in-place, returning symmetric saturation count.
    pub fn inverse_in_place(
        &self,
        re: &mut [i32],
        im: &mut [i32],
        exp: i32,
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        let n = self.plan.len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(scratch.len(), 2 * n)?;
        let (scr_re, scr_im) = scratch[..2 * n].split_at_mut(n);
        let (exp_delta, _, is_zero) =
            mixed_cfft_bfp32_in_place(&self.plan, re, im, scr_re, scr_im, true);
        if is_zero {
            return Ok(0);
        }
        let exp_minus_a = exp + exp_delta - (self.plan.pow2_exp as i32);
        let (inv_m, rshift) = recip_q62(self.plan.odd_factor);
        let mut sat = 0u64;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            let (vr, sr) = scale_inv_q31_sym(*r, inv_m, rshift, exp_minus_a);
            let (vi, si) = scale_inv_q31_sym(*i, inv_m, rshift, exp_minus_a);
            *r = vr;
            *i = vi;
            sat += u64::from(sr) + u64::from(si);
        }
        Ok(sat)
    }
}

/// Allocation-free, FPU-free Q1.15 BFP-16 mixed-radix complex FFT plan (`N = 2^a * 3^b * 5^c`).
#[cfg(feature = "q15")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q15MixedCfftPlan {
    plan: FactorPlan,
}

#[cfg(feature = "q15")]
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
