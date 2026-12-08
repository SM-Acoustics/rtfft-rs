// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Fixed-size real FFT plan ([`RtFftPlan`]), zero-allocation and `Copy + Clone + Send + Sync`.

use crate::dsp::backend::Backend;
use crate::engine::rfft::f32::RtFft;
use crate::error::FftError;
use crate::plan::fft::FftSize;

/// Fixed-size, allocation-free, `#![no_std]` real FFT plan (`N = 64 ..= 16384`).
///
/// Primary entry point for fixed-size DSP, audio callbacks, and spectral pipelines.
#[derive(Clone, Copy, Debug)]
pub struct RtFftPlan {
    fft: RtFft,
    size: FftSize,
}

impl RtFftPlan {
    /// Creates a plan for `size` using [`Backend::auto()`].
    #[must_use]
    #[inline]
    pub fn new(size: FftSize) -> Self {
        Self::with_backend(size, Backend::auto())
    }

    /// Creates a pure scalar reference plan for `size`.
    #[must_use]
    #[inline]
    pub const fn scalar(size: FftSize) -> Self {
        Self::with_backend(size, Backend::scalar())
    }

    /// Creates a compile-time baseline plan for `size` (usable in `const`/`static` `#![no_std]`).
    #[must_use]
    #[inline]
    pub const fn baseline(size: FftSize) -> Self {
        Self::with_backend(size, Backend::baseline())
    }

    /// Creates a plan bound to a pre-validated [`Backend`].
    #[must_use]
    #[inline]
    pub const fn with_backend(size: FftSize, backend: Backend) -> Self {
        Self {
            fft: RtFft::with_backend(backend),
            size,
        }
    }

    /// Configured FFT size.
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

    /// Required scratch length in `f32` elements (`N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        self.size.scratch_len()
    }

    /// Number of progressive forward steps (`forward_step`) for `self.size()`.
    #[must_use]
    #[inline]
    pub const fn forward_steps(&self) -> usize {
        self.fft.forward_steps(self.size)
    }

    /// Number of progressive inverse steps (`inverse_step`) for `self.size()`.
    #[must_use]
    #[inline]
    pub const fn inverse_steps(&self) -> usize {
        self.fft.inverse_steps(self.size)
    }

    /// Returns the configured [`Backend`].
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.fft.backend()
    }

    /// Returns `true` if SIMD acceleration is active.
    #[must_use]
    #[inline]
    pub fn is_simd(&self) -> bool {
        self.fft.is_simd()
    }

    /// Human-readable plan backend name.
    #[must_use]
    #[inline]
    pub fn name(&self) -> &'static str {
        self.fft.name()
    }

    /// Computes forward real-to-complex FFT (`time_in[..N]` -> `spec_re[..bins]`, `spec_im[..bins]`).
    #[inline]
    pub fn forward(
        &self,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.fft
            .forward(self.size, time_in, spec_re, spec_im, scratch)
    }

    /// Computes normalized `1/N` inverse complex-to-real FFT (`spec_re`, `spec_im` -> `time_out[..N]`).
    #[inline]
    pub fn inverse(
        &self,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.fft
            .inverse(self.size, spec_re, spec_im, time_out, scratch)
    }

    /// Executes one zero-extra-RAM progressive forward step (`0..self.forward_steps()`).
    #[inline]
    pub fn forward_step(
        &self,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
    ) -> Result<(), FftError> {
        self.fft
            .forward_step(self.size, step, time_in, spec_re, spec_im, &mut [])
    }

    /// Executes one zero-extra-RAM progressive inverse step (`0..self.inverse_steps()`).
    #[inline]
    pub fn inverse_step(
        &self,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
    ) -> Result<(), FftError> {
        self.fft
            .inverse_step(self.size, step, spec_re, spec_im, time_out, &mut [])
    }
}
