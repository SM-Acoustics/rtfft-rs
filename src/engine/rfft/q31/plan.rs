// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Fixed-size, `Copy + Clone + Send + Sync` Q1.31 / BFP-32 real FFT plan ([`Q31FftPlan`]).

use super::raw::{
    irfft_q31_bfp_step_with_scratch, irfft_q31_bfp_with_scratch, rfft_q31_bfp_step_with_scratch,
    rfft_q31_bfp_with_scratch,
};
use super::{
    Q31StepState, fft_q31_rom_bytes, fft_q31_staged_steps, fft_q31_supports_size,
    irfft_q31_scratch_len_i32, rfft_q31_scratch_len_i32,
};
use crate::error::FftError;
use crate::plan::fft::FftSize;

/// Fixed-size, allocation-free, FPU-free Q1.31 BFP-32 real FFT plan (`N = 64 ..= 2048`).
///
/// Primary ergonomic entry point for FPU-less microcontrollers and 24/32-bit fixed-point DSP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q31FftPlan {
    size: FftSize,
}

impl Q31FftPlan {
    /// Creates a `Q31FftPlan` for `size` (`N64..=N2048`).
    ///
    /// # Errors
    /// Returns [`FftError::UnsupportedSize`] when `size` is larger than `N2048`.
    #[inline]
    pub const fn new(size: FftSize) -> Result<Self, FftError> {
        if !fft_q31_supports_size(size) {
            return Err(FftError::UnsupportedSize { size: size.len() });
        }
        Ok(Self { size })
    }

    /// Configured FFT size (`N64..=N2048`).
    #[must_use]
    #[inline]
    pub const fn size(&self) -> FftSize {
        self.size
    }

    /// Real time-domain length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.size.len()
    }

    /// Always `false` since all supported FFT sizes are strictly positive.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Non-redundant split-complex bin count `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub const fn bins(&self) -> usize {
        self.size.bins()
    }

    /// Required `&mut [i32]` scratch length for [`Self::forward`] / [`Self::forward_step`] (`N + 2`).
    #[must_use]
    #[inline]
    pub const fn forward_scratch_len(&self) -> usize {
        rfft_q31_scratch_len_i32(self.size)
    }

    /// Required `&mut [i32]` scratch length for [`Self::inverse`] / [`Self::inverse_step`] (`2 * N + 2`).
    #[must_use]
    #[inline]
    pub const fn inverse_scratch_len(&self) -> usize {
        irfft_q31_scratch_len_i32(self.size)
    }

    /// Number of bounded-cost progressive steps (`floor(log2(N) / 2) + 1`).
    #[must_use]
    #[inline]
    pub const fn steps(&self) -> usize {
        fft_q31_staged_steps(self.size)
    }

    /// Exact read-only quarter-wave twiddle ROM size in bytes (`2,052 B`).
    #[must_use]
    #[inline]
    pub const fn rom_bytes() -> usize {
        fft_q31_rom_bytes()
    }

    /// Computes forward real-to-complex Q1.31 BFP-32 FFT, returning block exponent `exp`.
    ///
    /// Spectrum interpretation: `X[k] = ((spec_re[k] + j * spec_im[k]) / 2^31) * 2^exp`.
    pub fn forward(
        &self,
        time_in: &[i32],
        spec_re: &mut [i32],
        spec_im: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<i32, FftError> {
        rfft_q31_bfp_with_scratch(self.size, time_in, spec_re, spec_im, scratch)
    }

    /// Computes normalized `1 / N` inverse complex-to-real Q1.31 BFP-32 FFT, returning the
    /// symmetric saturation count.
    pub fn inverse(
        &self,
        spec_re: &[i32],
        spec_im: &[i32],
        exp: i32,
        time_out: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        irfft_q31_bfp_with_scratch(self.size, spec_re, spec_im, exp, time_out, scratch)
    }

    /// Executes one progressive forward step (`0..self.steps()`), returning `Ok(Some(exp))` on
    /// the final step.
    pub fn forward_step(
        &self,
        step: usize,
        time_in: &[i32],
        spec_re: &mut [i32],
        spec_im: &mut [i32],
        scratch: &mut [i32],
        state: &mut Q31StepState,
    ) -> Result<Option<i32>, FftError> {
        rfft_q31_bfp_step_with_scratch(self.size, step, time_in, spec_re, spec_im, scratch, state)
    }

    /// Executes one progressive inverse step (`0..self.steps()`), returning
    /// `Ok(Some(sat_count))` on the final step.
    #[allow(clippy::too_many_arguments)]
    pub fn inverse_step(
        &self,
        step: usize,
        spec_re: &[i32],
        spec_im: &[i32],
        exp: i32,
        time_out: &mut [i32],
        scratch: &mut [i32],
        state: &mut Q31StepState,
    ) -> Result<Option<u64>, FftError> {
        irfft_q31_bfp_step_with_scratch(
            self.size, step, spec_re, spec_im, exp, time_out, scratch, state,
        )
    }
}
