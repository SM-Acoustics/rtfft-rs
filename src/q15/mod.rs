// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Pure Rust `#![no_std]` Q1.15 Block-Floating-Point (BFP-16) real FFT/IFFT for
//! `N = 64 ..= 2048` (feature `q15`).
//!
//! Zero heap allocation, `#![forbid(unsafe_code)]`, FPU-free integer arithmetic using a single
//! Q1.15 quarter-wave twiddle ROM (`TWIDDLE_COS_Q_2048`, `1,026 B`).

pub mod cfft;
pub mod helpers;
mod real;
mod staged;
mod stages;
mod tables;

use crate::error::FftError;
use crate::fft::FftSize;
use tables::{FIXED_FFT_ROM_BYTES, MAX_Q15_FFT_SIZE};

pub use cfft::{MAX_CFFT_Q15_SIZE, MIN_CFFT_Q15_SIZE, Q15CfftPlan};
pub use helpers::{
    Q15_HALF, Q15_SCALE_F32, Q15_SCALE_F64, Q15_SHIFT, bfp_downscale_i32_stage, excess_shift_i32,
    f32_to_q15, f64_to_q15, mul_q15, q15_to_f32, q15_to_f64, round_even_sat_q15_from_i64,
    round_sat_q15_from_i64, round_shift_even_i32, round_shift_even_i64, sat_i16_from_i32,
};
pub use real::{
    irfft_q15_bfp, irfft_q15_bfp_with_scratch, rfft_q15_bfp, rfft_q15_bfp_with_scratch,
};
pub use staged::{irfft_q15_bfp_step_with_scratch, rfft_q15_bfp_step_with_scratch};

/// Maximum FFT length supported by the Q1.15 BFP FFT (`2048` samples).
pub const MAX_FIXED_FFT: usize = MAX_Q15_FFT_SIZE;

const LEGACY_STACK_MAX_FFT: usize = 256;

/// Returns `true` if `size` is supported by the Q1.15 BFP FFT (`N64` through `N2048`).
#[inline]
pub const fn fixed_fft_supports_size(size: FftSize) -> bool {
    size.len() <= MAX_FIXED_FFT
}

/// Required `&mut [i32]` scratch length for Q1.15 BFP FFT/IFFT (`2 * N` `i32` elements).
#[inline]
pub const fn fixed_fft_scratch_len_i32(size: FftSize) -> usize {
    size.len() * 2
}

/// Exact read-only twiddle table size in bytes for the Q1.15 FFT (`1,026 B`).
#[inline]
pub const fn fixed_fft_rom_bytes() -> usize {
    FIXED_FFT_ROM_BYTES
}

/// Number of bounded-cost radix-2 BFP stages for time-distributed Q1.15 FFT/IFFT (`log2(N)`).
#[inline]
pub const fn fixed_fft_staged_steps(size: FftSize) -> usize {
    size.log2() as usize
}

/// Compact per-stage state carried across calls to [`Q15FftPlan::forward_step`] or
/// [`Q15FftPlan::inverse_step`] (`#![no_std]`, zero heap, 8 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q15StepState {
    pub(super) exp_acc: i32,
    pub(super) is_zero: bool,
}

impl Q15StepState {
    /// Creates a clean initial staged Q1.15 BFP transform state.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            exp_acc: 0,
            is_zero: false,
        }
    }
}

/// Alias for [`Q15StepState`] matching `rtconv-simd`'s staged Q1.15 FFT state name.
pub type Q15StagedFftState = Q15StepState;

/// Fixed-size, allocation-free, FPU-free Q1.15 BFP-16 real FFT plan (`N = 64 ..= 2048`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q15FftPlan {
    size: FftSize,
}

impl Q15FftPlan {
    /// Creates a `Q15FftPlan` for `size` (`N64..=N2048`).
    ///
    /// # Errors
    /// Returns [`FftError::UnsupportedSize`] when `size` is larger than `N2048`.
    #[inline]
    pub const fn new(size: FftSize) -> Result<Self, FftError> {
        if !fixed_fft_supports_size(size) {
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

    /// Required `&mut [i32]` scratch length (`2 * N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        fixed_fft_scratch_len_i32(self.size)
    }

    /// Required `&mut [i32]` forward scratch length (`2 * N`).
    #[must_use]
    #[inline]
    pub const fn forward_scratch_len(&self) -> usize {
        self.scratch_len()
    }

    /// Required `&mut [i32]` inverse scratch length (`2 * N`).
    #[must_use]
    #[inline]
    pub const fn inverse_scratch_len(&self) -> usize {
        self.scratch_len()
    }

    /// Number of bounded-cost progressive steps (`log2(N)`).
    #[must_use]
    #[inline]
    pub const fn steps(&self) -> usize {
        fixed_fft_staged_steps(self.size)
    }

    /// Exact read-only Q1.15 quarter-wave twiddle ROM size in bytes (`1,026 B`).
    #[must_use]
    #[inline]
    pub const fn rom_bytes() -> usize {
        fixed_fft_rom_bytes()
    }

    /// Computes forward real-to-complex Q1.15 BFP FFT, returning block exponent `exp`.
    ///
    /// Spectrum interpretation: `X[k] ≈ ((spec_re[k] + j * spec_im[k]) / 32768.0) * 2^exp`.
    pub fn forward(
        &self,
        time_in: &[i16],
        spec_re: &mut [i16],
        spec_im: &mut [i16],
        scratch: &mut [i32],
    ) -> Result<i8, FftError> {
        rfft_q15_bfp_with_scratch(self.size, time_in, spec_re, spec_im, scratch)
    }

    /// Computes normalized `1 / N` inverse complex-to-real Q1.15 BFP FFT, returning the
    /// saturation count.
    pub fn inverse(
        &self,
        spec_re: &[i16],
        spec_im: &[i16],
        exp: i8,
        time_out: &mut [i16],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        irfft_q15_bfp_with_scratch(self.size, spec_re, spec_im, exp, time_out, scratch)
    }

    /// Executes one progressive forward step (`0..self.steps()`), returning `Ok(Some(exp))` on
    /// the final step.
    pub fn forward_step(
        &self,
        step: usize,
        time_in: &[i16],
        spec_re: &mut [i16],
        spec_im: &mut [i16],
        scratch: &mut [i32],
        state: &mut Q15StepState,
    ) -> Result<Option<i8>, FftError> {
        rfft_q15_bfp_step_with_scratch(self.size, step, time_in, spec_re, spec_im, scratch, state)
    }

    /// Executes one progressive inverse step (`0..self.steps()`), returning
    /// `Ok(Some(sat_count))` on the final step.
    #[allow(clippy::too_many_arguments)]
    pub fn inverse_step(
        &self,
        step: usize,
        spec_re: &[i16],
        spec_im: &[i16],
        exp: i8,
        time_out: &mut [i16],
        scratch: &mut [i32],
        state: &mut Q15StepState,
    ) -> Result<Option<u64>, FftError> {
        irfft_q15_bfp_step_with_scratch(
            self.size, step, spec_re, spec_im, exp, time_out, scratch, state,
        )
    }
}
