// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `FftEngine` trait implementation delegating to [`RtFft`] inherent methods.

use crate::engine::rfft::f32::RtFft;
use crate::error::FftError;
use crate::plan::fft::{FftEngine, FftSize};

impl FftEngine for RtFft {
    #[inline]
    fn name(&self) -> &'static str {
        Self::name(self)
    }

    #[inline]
    fn is_simd(&self) -> bool {
        Self::is_simd(self)
    }

    #[inline]
    fn supports_size(&self, size: FftSize) -> bool {
        Self::supports_size(self, size)
    }

    #[inline]
    fn scratch_len(&self, size: FftSize) -> usize {
        Self::scratch_len(self, size)
    }

    #[inline]
    fn forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        Self::forward(self, size, time_in, spec_re, spec_im, scratch)
    }

    #[inline]
    fn inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        Self::inverse(self, size, spec_re, spec_im, time_out, scratch)
    }

    #[inline]
    fn supports_staged(&self) -> bool {
        Self::supports_staged(self)
    }

    #[inline]
    fn forward_steps(&self, size: FftSize) -> usize {
        Self::forward_steps(self, size)
    }

    #[inline]
    fn inverse_steps(&self, size: FftSize) -> usize {
        Self::inverse_steps(self, size)
    }

    #[inline]
    fn forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        Self::forward_step(self, size, step, time_in, spec_re, spec_im, scratch)
    }

    #[inline]
    fn inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        Self::inverse_step(self, size, step, spec_re, spec_im, time_out, scratch)
    }
}
