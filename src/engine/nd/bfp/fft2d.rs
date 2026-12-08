// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free 2D separable BFP-32 (`Q31Fft2dPlan`) and BFP-16 (`Q15Fft2dPlan`) complex FFTs
//! with per-pencil exponents and orthogonal exponent realignment (Drumond et al., NeurIPS 2018).

use crate::engine::mixed_radix::trig::fixed::recip_q62;
#[cfg(feature = "q15")]
use crate::engine::mixed_radix::trig::fixed::scale_inv_q15_sym;
#[cfg(feature = "q31")]
use crate::engine::mixed_radix::trig::fixed::scale_inv_q31_sym;
use crate::engine::nd::bfp::common::{check_buf, check_scratch};
#[cfg(feature = "q15")]
use crate::engine::nd::bfp::common::{pack_one_q15, q15_pencil_shift};
use crate::engine::nd::bfp::fft2d_core::{forward_2d_bfp32_core, inverse_2d_bfp32_core};
use crate::error::FftError;
use crate::plan::factor::FactorPlan;
use crate::plan::layout::OutputLayout;

/// FPU-free 2D Q1.31 BFP-32 complex FFT plan (`rows x cols`, per-pencil exponents).
#[cfg(feature = "q31")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q31Fft2dPlan {
    rows: usize,
    cols: usize,
    row_plan: FactorPlan,
    col_plan: FactorPlan,
    layout: OutputLayout,
}

#[cfg(feature = "q31")]
impl Q31Fft2dPlan {
    /// Creates a 2D Q1.31 BFP-32 plan with [`OutputLayout::Normal`].
    #[inline]
    pub const fn new(rows: usize, cols: usize) -> Result<Self, FftError> {
        Self::with_layout(rows, cols, OutputLayout::Normal)
    }

    /// Creates a 2D Q1.31 BFP-32 plan with an explicit [`OutputLayout`].
    #[inline]
    pub const fn with_layout(
        rows: usize,
        cols: usize,
        layout: OutputLayout,
    ) -> Result<Self, FftError> {
        let Some(row_plan) = FactorPlan::new(cols) else {
            return Err(FftError::UnsupportedSize { size: cols });
        };
        let Some(col_plan) = FactorPlan::new(rows) else {
            return Err(FftError::UnsupportedSize { size: rows });
        };
        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
            layout,
        })
    }

    /// Total element count `rows * cols`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required per-pencil exponent slice length (`cols`).
    #[must_use]
    #[inline]
    pub const fn exps_len(&self) -> usize {
        self.cols
    }

    /// Required `&mut [i32]` scratch length.
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        let max_dim = if self.rows > self.cols {
            self.rows
        } else {
            self.cols
        };
        self.rows + self.cols + 4 * max_dim + 2 * self.rows * self.cols
    }

    /// Forward unnormalized 2D Q1.31 BFP-32 FFT in-place, writing per-column exponents into
    /// `col_exps` (`len == cols`).
    pub fn forward_in_place(
        &self,
        re: &mut [i32],
        im: &mut [i32],
        col_exps: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<(), FftError> {
        check_buf(re.len(), self.len())?;
        check_buf(im.len(), self.len())?;
        check_buf(col_exps.len(), self.cols)?;
        check_scratch(scratch.len(), self.scratch_len())?;
        forward_2d_bfp32_core(
            self.rows,
            self.cols,
            &self.row_plan,
            &self.col_plan,
            self.layout,
            re,
            im,
            col_exps,
            scratch,
        );
        Ok(())
    }

    /// Inverse normalized (`1 / (rows * cols)`) 2D Q1.31 BFP-32 FFT in-place, returning
    /// symmetric saturation count.
    pub fn inverse_in_place(
        &self,
        re: &mut [i32],
        im: &mut [i32],
        col_exps: &[i32],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        check_buf(re.len(), self.len())?;
        check_buf(im.len(), self.len())?;
        check_buf(col_exps.len(), self.cols)?;
        check_scratch(scratch.len(), self.scratch_len())?;
        let (row_exps, rest) = scratch[..self.scratch_len()].split_at_mut(self.rows);
        inverse_2d_bfp32_core(
            self.rows,
            self.cols,
            &self.row_plan,
            &self.col_plan,
            self.layout,
            re,
            im,
            col_exps,
            row_exps,
            rest,
        );
        let total = self.len();
        let pow2_exp = total.trailing_zeros();
        let (inv_m, rshift) = recip_q62(total >> pow2_exp);
        let mut sat = 0u64;
        for (r, &rexp) in row_exps.iter().enumerate() {
            let exp_minus_a = rexp - (pow2_exp as i32);
            let off = r * self.cols;
            for c in 0..self.cols {
                let (vr, sr) = scale_inv_q31_sym(re[off + c], inv_m, rshift, exp_minus_a);
                let (vi, si) = scale_inv_q31_sym(im[off + c], inv_m, rshift, exp_minus_a);
                re[off + c] = vr;
                im[off + c] = vi;
                sat += u64::from(sr) + u64::from(si);
            }
        }
        Ok(sat)
    }
}

/// FPU-free 2D Q1.15 BFP-16 complex FFT plan (`rows x cols`, per-pencil exponents).
#[cfg(feature = "q15")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q15Fft2dPlan {
    rows: usize,
    cols: usize,
    row_plan: FactorPlan,
    col_plan: FactorPlan,
    layout: OutputLayout,
}

#[cfg(feature = "q15")]
impl Q15Fft2dPlan {
    /// Creates a 2D Q1.15 BFP-16 plan with [`OutputLayout::Normal`].
    #[inline]
    pub const fn new(rows: usize, cols: usize) -> Result<Self, FftError> {
        Self::with_layout(rows, cols, OutputLayout::Normal)
    }

    /// Creates a 2D Q1.15 BFP-16 plan with an explicit [`OutputLayout`].
    #[inline]
    pub const fn with_layout(
        rows: usize,
        cols: usize,
        layout: OutputLayout,
    ) -> Result<Self, FftError> {
        let Some(row_plan) = FactorPlan::new(cols) else {
            return Err(FftError::UnsupportedSize { size: cols });
        };
        let Some(col_plan) = FactorPlan::new(rows) else {
            return Err(FftError::UnsupportedSize { size: rows });
        };
        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
            layout,
        })
    }

    /// Total element count `rows * cols`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required per-pencil exponent slice length (`cols`).
    #[must_use]
    #[inline]
    pub const fn exps_len(&self) -> usize {
        self.cols
    }

    /// Required `&mut [i32]` scratch length.
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        let max_dim = if self.rows > self.cols {
            self.rows
        } else {
            self.cols
        };
        4 * self.rows * self.cols + self.rows + 2 * self.cols + 4 * max_dim
    }

    /// Forward unnormalized 2D Q1.15 BFP-16 FFT in-place, writing per-column `i8` exponents.
    pub fn forward_in_place(
        &self,
        re: &mut [i16],
        im: &mut [i16],
        col_exps: &mut [i8],
        scratch: &mut [i32],
    ) -> Result<(), FftError> {
        let total = self.len();
        check_buf(re.len(), total)?;
        check_buf(im.len(), total)?;
        check_buf(col_exps.len(), self.cols)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (work, rest) = scratch[..self.scratch_len()].split_at_mut(2 * total);
        let (w_re, w_im) = work.split_at_mut(total);
        for k in 0..total {
            w_re[k] = (re[k] as i32) << 16;
            w_im[k] = (im[k] as i32) << 16;
        }
        let (exps32, core_scr) = rest.split_at_mut(self.cols);
        forward_2d_bfp32_core(
            self.rows,
            self.cols,
            &self.row_plan,
            &self.col_plan,
            self.layout,
            w_re,
            w_im,
            exps32,
            core_scr,
        );

        let (l_re, rest2) = core_scr.split_at_mut(self.rows);
        let (l_im, _) = rest2.split_at_mut(self.rows);
        for c in 0..self.cols {
            for r in 0..self.rows {
                let idx = match self.layout {
                    OutputLayout::Normal => r * self.cols + c,
                    OutputLayout::Transposed => c * self.rows + r,
                };
                l_re[r] = w_re[idx];
                l_im[r] = w_im[idx];
            }
            if let Some((sh, out_exp)) = q15_pencil_shift(l_re, l_im, exps32[c]) {
                col_exps[c] = out_exp;
                for r in 0..self.rows {
                    let idx = match self.layout {
                        OutputLayout::Normal => r * self.cols + c,
                        OutputLayout::Transposed => c * self.rows + r,
                    };
                    re[idx] = pack_one_q15(l_re[r], sh);
                    im[idx] = pack_one_q15(l_im[r], sh);
                }
            } else {
                col_exps[c] = 0;
                for r in 0..self.rows {
                    let idx = match self.layout {
                        OutputLayout::Normal => r * self.cols + c,
                        OutputLayout::Transposed => c * self.rows + r,
                    };
                    re[idx] = 0;
                    im[idx] = 0;
                }
            }
        }
        Ok(())
    }

    /// Inverse normalized (`1 / (rows * cols)`) 2D Q1.15 BFP-16 FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [i16],
        im: &mut [i16],
        col_exps: &[i8],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        let total = self.len();
        check_buf(re.len(), total)?;
        check_buf(im.len(), total)?;
        check_buf(col_exps.len(), self.cols)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (work, rest) = scratch[..self.scratch_len()].split_at_mut(2 * total);
        let (w_re, w_im) = work.split_at_mut(total);
        for k in 0..total {
            w_re[k] = (re[k] as i32) << 16;
            w_im[k] = (im[k] as i32) << 16;
        }
        let (exps32, rest) = rest.split_at_mut(self.cols);
        for (d, &e) in exps32.iter_mut().zip(col_exps.iter()) {
            *d = e as i32;
        }
        let (row_exps, core_scr) = rest.split_at_mut(self.rows);
        inverse_2d_bfp32_core(
            self.rows,
            self.cols,
            &self.row_plan,
            &self.col_plan,
            self.layout,
            w_re,
            w_im,
            exps32,
            row_exps,
            core_scr,
        );
        let pow2_exp = total.trailing_zeros();
        let (inv_m, rshift) = recip_q62(total >> pow2_exp);
        let mut sat = 0u64;
        for (r, &rexp) in row_exps.iter().enumerate() {
            let exp_minus_a = rexp - (pow2_exp as i32);
            let off = r * self.cols;
            for c in 0..self.cols {
                let (vr, sr) = scale_inv_q15_sym(w_re[off + c], inv_m, rshift, exp_minus_a);
                let (vi, si) = scale_inv_q15_sym(w_im[off + c], inv_m, rshift, exp_minus_a);
                re[off + c] = vr;
                im[off + c] = vi;
                sat += u64::from(sr) + u64::from(si);
            }
        }
        Ok(sat)
    }
}
