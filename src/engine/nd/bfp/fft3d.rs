// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free 3D separable BFP-32 (`Q31Fft3dPlan`) and BFP-16 (`Q15Fft3dPlan`) complex FFTs
//! (`d0 x d1 x d2`) with per-pencil exponents and orthogonal axis realignment.

use crate::engine::mixed_radix::trig::fixed::recip_q62;
#[cfg(feature = "q15")]
use crate::engine::mixed_radix::trig::fixed::scale_inv_q15_sym;
#[cfg(feature = "q31")]
use crate::engine::mixed_radix::trig::fixed::scale_inv_q31_sym;
use crate::engine::nd::bfp::common::{check_buf, check_scratch};
#[cfg(feature = "q15")]
use crate::engine::nd::bfp::common::{pack_one_q15, q15_pencil_shift};
use crate::engine::nd::bfp::fft3d_core::{forward_3d_bfp32_core, inverse_3d_bfp32_core, max3};
use crate::error::FftError;
use crate::plan::factor::FactorPlan;

/// FPU-free 3D Q1.31 BFP-32 complex FFT plan (`d0 x d1 x d2`, per-pencil exponents).
#[cfg(feature = "q31")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q31Fft3dPlan {
    d0: usize,
    d1: usize,
    d2: usize,
    p0: FactorPlan,
    p1: FactorPlan,
    p2: FactorPlan,
}

#[cfg(feature = "q31")]
impl Q31Fft3dPlan {
    /// Creates a 3D Q1.31 BFP-32 plan for 5-smooth dimensions `d0, d1, d2 >= 2`.
    #[inline]
    pub const fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, FftError> {
        let Some(p0) = FactorPlan::new(d0) else {
            return Err(FftError::UnsupportedSize { size: d0 });
        };
        let Some(p1) = FactorPlan::new(d1) else {
            return Err(FftError::UnsupportedSize { size: d1 });
        };
        let Some(p2) = FactorPlan::new(d2) else {
            return Err(FftError::UnsupportedSize { size: d2 });
        };
        Ok(Self {
            d0,
            d1,
            d2,
            p0,
            p1,
            p2,
        })
    }

    /// Total element count `d0 * d1 * d2`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required per-pencil exponent slice length (`d1 * d2`).
    #[must_use]
    #[inline]
    pub const fn exps_len(&self) -> usize {
        self.d1 * self.d2
    }

    /// Required `&mut [i32]` scratch length.
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        let max_d = max3(self.d0, self.d1, self.d2);
        self.d0 * self.d1 + self.d0 * self.d2 + self.d1 * self.d2 + 5 * max_d
    }

    /// Forward unnormalized 3D Q1.31 BFP-32 FFT in-place (`exps.len() == d1 * d2`).
    pub fn forward_in_place(
        &self,
        re: &mut [i32],
        im: &mut [i32],
        exps: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<(), FftError> {
        check_buf(re.len(), self.len())?;
        check_buf(im.len(), self.len())?;
        check_buf(exps.len(), self.exps_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;
        forward_3d_bfp32_core(
            self.d0, self.d1, self.d2, &self.p0, &self.p1, &self.p2, re, im, exps, scratch,
        );
        Ok(())
    }

    /// Inverse normalized (`1 / (d0 * d1 * d2)`) 3D Q1.31 BFP-32 FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [i32],
        im: &mut [i32],
        exps: &[i32],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        check_buf(re.len(), self.len())?;
        check_buf(im.len(), self.len())?;
        check_buf(exps.len(), self.exps_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;
        let (out_e2, rest) = scratch[..self.scratch_len()].split_at_mut(self.d0 * self.d1);
        inverse_3d_bfp32_core(
            self.d0, self.d1, self.d2, &self.p0, &self.p1, &self.p2, re, im, exps, out_e2, rest,
        );
        let total = self.len();
        let pow2_exp = total.trailing_zeros();
        let (inv_m, rshift) = recip_q62(total >> pow2_exp);
        let mut sat = 0u64;
        for (p, &ep) in out_e2.iter().enumerate() {
            let exp_minus_a = ep - (pow2_exp as i32);
            let off = p * self.d2;
            for x in 0..self.d2 {
                let (vr, sr) = scale_inv_q31_sym(re[off + x], inv_m, rshift, exp_minus_a);
                let (vi, si) = scale_inv_q31_sym(im[off + x], inv_m, rshift, exp_minus_a);
                re[off + x] = vr;
                im[off + x] = vi;
                sat += u64::from(sr) + u64::from(si);
            }
        }
        Ok(sat)
    }
}

/// FPU-free 3D Q1.15 BFP-16 complex FFT plan (`d0 x d1 x d2`, per-pencil exponents).
#[cfg(feature = "q15")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q15Fft3dPlan {
    d0: usize,
    d1: usize,
    d2: usize,
    p0: FactorPlan,
    p1: FactorPlan,
    p2: FactorPlan,
}

#[cfg(feature = "q15")]
impl Q15Fft3dPlan {
    /// Creates a 3D Q1.15 BFP-16 plan for 5-smooth dimensions `d0, d1, d2 >= 2`.
    #[inline]
    pub const fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, FftError> {
        let Some(p0) = FactorPlan::new(d0) else {
            return Err(FftError::UnsupportedSize { size: d0 });
        };
        let Some(p1) = FactorPlan::new(d1) else {
            return Err(FftError::UnsupportedSize { size: d1 });
        };
        let Some(p2) = FactorPlan::new(d2) else {
            return Err(FftError::UnsupportedSize { size: d2 });
        };
        Ok(Self {
            d0,
            d1,
            d2,
            p0,
            p1,
            p2,
        })
    }

    /// Total element count `d0 * d1 * d2`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required per-pencil exponent slice length (`d1 * d2`).
    #[must_use]
    #[inline]
    pub const fn exps_len(&self) -> usize {
        self.d1 * self.d2
    }

    /// Required `&mut [i32]` scratch length.
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        let max_d = max3(self.d0, self.d1, self.d2);
        2 * self.len() + 2 * self.d1 * self.d2 + self.d0 * self.d1 + self.d0 * self.d2 + 5 * max_d
    }

    /// Forward unnormalized 3D Q1.15 BFP-16 FFT in-place (`exps.len() == d1 * d2`).
    pub fn forward_in_place(
        &self,
        re: &mut [i16],
        im: &mut [i16],
        exps: &mut [i8],
        scratch: &mut [i32],
    ) -> Result<(), FftError> {
        let total = self.len();
        let plane = self.d1 * self.d2;
        check_buf(re.len(), total)?;
        check_buf(im.len(), total)?;
        check_buf(exps.len(), plane)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (work, rest) = scratch[..self.scratch_len()].split_at_mut(2 * total);
        let (w_re, w_im) = work.split_at_mut(total);
        for k in 0..total {
            w_re[k] = (re[k] as i32) << 16;
            w_im[k] = (im[k] as i32) << 16;
        }
        let (exps32, core_scr) = rest.split_at_mut(plane);
        forward_3d_bfp32_core(
            self.d0, self.d1, self.d2, &self.p0, &self.p1, &self.p2, w_re, w_im, exps32, core_scr,
        );
        let (l_re, rest2) = core_scr.split_at_mut(self.d0);
        let (l_im, _) = rest2.split_at_mut(self.d0);
        for yx in 0..plane {
            for z in 0..self.d0 {
                let idx = z * plane + yx;
                l_re[z] = w_re[idx];
                l_im[z] = w_im[idx];
            }
            if let Some((sh, out_exp)) = q15_pencil_shift(l_re, l_im, exps32[yx]) {
                exps[yx] = out_exp;
                for z in 0..self.d0 {
                    let idx = z * plane + yx;
                    re[idx] = pack_one_q15(l_re[z], sh);
                    im[idx] = pack_one_q15(l_im[z], sh);
                }
            } else {
                exps[yx] = 0;
                for z in 0..self.d0 {
                    let idx = z * plane + yx;
                    re[idx] = 0;
                    im[idx] = 0;
                }
            }
        }
        Ok(())
    }

    /// Inverse normalized (`1 / (d0 * d1 * d2)`) 3D Q1.15 BFP-16 FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [i16],
        im: &mut [i16],
        exps: &[i8],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        let total = self.len();
        let plane = self.d1 * self.d2;
        check_buf(re.len(), total)?;
        check_buf(im.len(), total)?;
        check_buf(exps.len(), plane)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (work, rest) = scratch[..self.scratch_len()].split_at_mut(2 * total);
        let (w_re, w_im) = work.split_at_mut(total);
        for k in 0..total {
            w_re[k] = (re[k] as i32) << 16;
            w_im[k] = (im[k] as i32) << 16;
        }
        let (exps32, rest) = rest.split_at_mut(plane);
        for (d, &e) in exps32.iter_mut().zip(exps.iter()) {
            *d = e as i32;
        }
        let (out_e2, core_scr) = rest.split_at_mut(self.d0 * self.d1);
        inverse_3d_bfp32_core(
            self.d0, self.d1, self.d2, &self.p0, &self.p1, &self.p2, w_re, w_im, exps32, out_e2,
            core_scr,
        );
        let pow2_exp = total.trailing_zeros();
        let (inv_m, rshift) = recip_q62(total >> pow2_exp);
        let mut sat = 0u64;
        for (p, &ep) in out_e2.iter().enumerate() {
            let exp_minus_a = ep - (pow2_exp as i32);
            let off = p * self.d2;
            for x in 0..self.d2 {
                let (vr, sr) = scale_inv_q15_sym(w_re[off + x], inv_m, rshift, exp_minus_a);
                let (vi, si) = scale_inv_q15_sym(w_im[off + x], inv_m, rshift, exp_minus_a);
                re[off + x] = vr;
                im[off + x] = vi;
                sat += u64::from(sr) + u64::from(si);
            }
        }
        Ok(sat)
    }
}
