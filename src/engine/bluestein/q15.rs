// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free Q1.15 BFP-16 Bluestein arbitrary-length complex FFT plan (`#![no_std]`, zero heap,
//! zero float), computed on the shared BFP-32 kernel and packed to Q1.15.

use crate::engine::bluestein::bfp::kernel::{
    exec_bluestein_bfp32_forward, init_bluestein_bfp32, pack_bfp32_to_q15,
};
use crate::engine::bluestein::bfp::{check_buf, check_scratch};
use crate::engine::mixed_radix::trig::fixed::recip_q62;
use crate::engine::mixed_radix::trig::fixed::scale_inv_q15_sym;
use crate::error::FftError;
use crate::plan::factor::FactorPlan;
use crate::plan::sizing::{bluestein_conv_len, bluestein_fixed_plan_len};

/// Allocation-free, FPU-free Q1.15 BFP-16 Bluestein arbitrary-length complex FFT plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q15BluesteinPlan {
    len: usize,
    conv_len: usize,
    pow2_exp: u32,
    odd_factor: usize,
    l_plan: FactorPlan,
}

impl Q15BluesteinPlan {
    /// Creates a Q1.15 Bluestein plan for any `n` in `2..=MAX_BLUESTEIN_SIZE`.
    #[inline]
    pub const fn new(n: usize) -> Result<Self, FftError> {
        let Some(conv_len) = bluestein_conv_len(n) else {
            return Err(FftError::UnsupportedSize { size: n });
        };
        let Some(l_plan) = FactorPlan::new(conv_len) else {
            return Err(FftError::UnsupportedSize { size: n });
        };
        let pow2_exp = n.trailing_zeros();
        let odd_factor = n >> pow2_exp;
        Ok(Self {
            len: n,
            conv_len,
            pow2_exp,
            odd_factor,
            l_plan,
        })
    }

    /// Transform length `N`.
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

    /// Power-of-two circular convolution length `L`.
    #[must_use]
    #[inline]
    pub const fn conv_len(&self) -> usize {
        self.conv_len
    }

    /// Required `plan_buf` length in `i32` elements (`2 * (N + L) + 1`).
    #[must_use]
    #[inline]
    pub const fn plan_len(&self) -> usize {
        match bluestein_fixed_plan_len(self.len) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Required `scratch` length in `i32` elements (`2 * N + 4 * L`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.len + 4 * self.conv_len
    }

    /// Initializes `plan_buf` with exact CORDIC chirps and precomputed filter spectrum.
    pub fn init_plan_buf(&self, plan_buf: &mut [i32], scratch: &mut [i32]) -> Result<(), FftError> {
        check_scratch(plan_buf.len(), self.plan_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;
        let (_, conv_scr) = scratch[..self.scratch_len()].split_at_mut(2 * self.len);
        init_bluestein_bfp32(self.len, self.conv_len, &self.l_plan, plan_buf, conv_scr);
        Ok(())
    }

    /// Forward unnormalized Bluestein complex FFT in-place, returning block exponent `exp: i8`.
    pub fn forward_in_place(
        &self,
        re: &mut [i16],
        im: &mut [i16],
        plan_buf: &[i32],
        scratch: &mut [i32],
    ) -> Result<i8, FftError> {
        let n = self.len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(plan_buf.len(), self.plan_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (work, conv_scr) = scratch[..self.scratch_len()].split_at_mut(2 * n);
        let (w_re, w_im) = work.split_at_mut(n);
        for k in 0..n {
            w_re[k] = (re[k] as i32) << 16;
            w_im[k] = (im[k] as i32) << 16;
        }
        let (exp, is_zero) = exec_bluestein_bfp32_forward(
            n,
            self.conv_len,
            &self.l_plan,
            w_re,
            w_im,
            plan_buf,
            conv_scr,
        );
        if is_zero {
            re.fill(0);
            im.fill(0);
            return Ok(0);
        }
        Ok(pack_bfp32_to_q15(w_re, w_im, exp, re, im))
    }

    /// Inverse normalized (`1 / N`) Bluestein complex FFT in-place, returning saturation count.
    pub fn inverse_in_place(
        &self,
        re: &mut [i16],
        im: &mut [i16],
        exp: i8,
        plan_buf: &[i32],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        let n = self.len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(plan_buf.len(), self.plan_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (work, conv_scr) = scratch[..self.scratch_len()].split_at_mut(2 * n);
        let (w_re, w_im) = work.split_at_mut(n);
        for k in 0..n {
            w_re[k] = (re[k] as i32) << 16;
            w_im[k] = ((im[k] as i32) << 16).saturating_neg();
        }
        let (exp_delta, is_zero) = exec_bluestein_bfp32_forward(
            n,
            self.conv_len,
            &self.l_plan,
            w_re,
            w_im,
            plan_buf,
            conv_scr,
        );
        if is_zero {
            re.fill(0);
            im.fill(0);
            return Ok(0);
        }
        let exp_minus_a = (exp as i32) + exp_delta - (self.pow2_exp as i32);
        let (inv_m, rshift) = recip_q62(self.odd_factor);
        let mut sat = 0u64;
        for k in 0..n {
            let (vr, sr) = scale_inv_q15_sym(w_re[k], inv_m, rshift, exp_minus_a);
            let (vi, si) = scale_inv_q15_sym(w_im[k].saturating_neg(), inv_m, rshift, exp_minus_a);
            re[k] = vr;
            im[k] = vi;
            sat += u64::from(sr) + u64::from(si);
        }
        Ok(sat)
    }
}
