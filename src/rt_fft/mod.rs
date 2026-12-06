// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Embedded `#![no_std]`, zero-allocation SIMD FFT engine ([`RtFft`]) and fixed-size plan
//! ([`RtFftPlan`]) for `N = 64 ..= 16384` using `fearless_simd 1.3.0`.
//!
//! ## Design
//! - Computes `N`-point RFFT and `N`-point normalized C2R IFFT via an inner
//!   `M = N / 2`-point split-complex (SoA) complex FFT (`M = 32 ..= 8192`).
//! - Uses caller-provided external scratch (`N` floats = `re[0..M]` + `im[0..M]`), or zero
//!   external scratch in time-distributed staged mode ([`RtFftPlan::forward_step`] /
//!   [`RtFftPlan::inverse_step`]).
//! - Uses precomputed `f64`-derived IEEE 754 RNE twiddle ROM (`163,616 B` by default;
//!   `16,388 B` single quarter-wave table under `--features compact-fft-rom`).
//! - All butterfly stages, R2C/C2R boundary untangling, and output interleaving use safe
//!   `fearless_simd 1.3.0` operations (`#![forbid(unsafe_code)]`), with clean scalar fallbacks.

mod plan;

pub use plan::RtFftPlan;

use crate::arch_policy::use_aosoa4_for_lanes;
use crate::backend::Backend;
use crate::engines::aosoa::{rfft_forward_aosoa4, rfft_inverse_aosoa4};
use crate::engines::scalar::{rfft_forward_scalar, rfft_inverse_scalar};
use crate::engines::soa_wide::{rfft_forward_soa_wide, rfft_inverse_soa_wide};
use crate::engines::staged::{staged_fwd_step, staged_inv_step};
use crate::error::FftError;
use crate::fft::{FftEngine, FftSize};
use fearless_simd::{Simd, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Multi-size allocation-free `#![no_std]` SIMD FFT engine supporting `N = 64 ..= 16384`.
#[derive(Clone, Copy, Debug)]
pub struct RtFft {
    backend: Backend,
}

impl Default for RtFft {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl RtFft {
    /// Creates an engine using [`Backend::auto()`].
    #[must_use]
    #[inline]
    pub fn new() -> Self {
        Self::with_backend(Backend::auto())
    }

    /// Creates a pure scalar reference engine.
    #[must_use]
    #[inline]
    pub const fn scalar() -> Self {
        Self::with_backend(Backend::scalar())
    }

    /// Creates a compile-time baseline engine (usable in `const`/`static` `#![no_std]`).
    #[must_use]
    #[inline]
    pub const fn baseline() -> Self {
        Self::with_backend(Backend::baseline())
    }

    /// Creates an engine bound to a pre-validated [`Backend`].
    #[must_use]
    #[inline]
    pub const fn with_backend(backend: Backend) -> Self {
        Self { backend }
    }

    /// Binds a fixed [`FftSize`] into a [`RtFftPlan`].
    #[must_use]
    #[inline]
    pub const fn plan(&self, size: FftSize) -> RtFftPlan {
        RtFftPlan::with_backend(size, self.backend)
    }

    /// Returns the configured [`Backend`].
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.backend
    }

    /// Human-readable engine name.
    #[must_use]
    #[inline]
    pub fn name(&self) -> &'static str {
        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            "rtfft (no_std scalar)"
        } else {
            "rtfft (no_std fearless_simd 1.3)"
        }
    }

    /// Returns `true` if SIMD instructions are active.
    #[must_use]
    #[inline]
    pub fn is_simd(&self) -> bool {
        self.backend.is_simd()
    }

    /// Returns `true` for every supported [`FftSize`] (`N64..=N16384`).
    #[must_use]
    #[inline]
    pub const fn supports_size(&self, _size: FftSize) -> bool {
        true
    }

    /// Returns `true`: `RtFft` supports zero-extra-RAM progressive execution.
    #[must_use]
    #[inline]
    pub const fn supports_staged(&self) -> bool {
        true
    }

    /// Required scratch buffer length in `f32` elements (`N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self, size: FftSize) -> usize {
        size.scratch_len()
    }

    /// Number of bounded-cost forward steps for `size`.
    #[must_use]
    #[inline]
    pub const fn forward_steps(&self, size: FftSize) -> usize {
        (size.log2() as usize) - 1
    }

    /// Number of bounded-cost inverse steps for `size`.
    #[must_use]
    #[inline]
    pub const fn inverse_steps(&self, size: FftSize) -> usize {
        (size.log2() as usize) - 1
    }

    /// Exact read-only twiddle table size in bytes, `0 B` bit-reversal ROM:
    /// - default: `163,616 B` = `65,504 B` contiguous per-stage `W^1` tables + `98,112 B` packed
    ///   Radix-4 `TW_R4_PKT` (`W^1, W^2, W^3`) of the AoSoA-4 kernel;
    /// - `compact-fft-rom`: `16,388 B` single quarter-wave table (`4,097` `f32`).
    #[must_use]
    #[inline]
    pub const fn rom_bytes() -> usize {
        crate::tables::rom_table_bytes()
    }

    /// Computes forward real-to-complex FFT (`time_in[..N]` -> `spec_re[..bins]`, `spec_im[..bins]`).
    pub fn forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = size.len();
        let bins = size.bins();
        if time_in.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: time_in.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::BufferLenMismatch {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < n {
            return Err(FftError::ScratchTooSmall {
                required: n,
                provided: scratch.len(),
            });
        }

        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            rfft_forward_scalar(size, time_in, spec_re, spec_im, scratch);
        } else {
            dispatch!(
                self.backend.level(),
                simd => rfft_forward_simd_impl(simd, size, time_in, spec_re, spec_im, scratch)
            );
        }
        Ok(())
    }

    /// Computes normalized `1/N` inverse complex-to-real FFT (`spec_re`, `spec_im` -> `time_out[..N]`).
    pub fn inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = size.len();
        let bins = size.bins();
        if time_out.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: time_out.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::BufferLenMismatch {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < n {
            return Err(FftError::ScratchTooSmall {
                required: n,
                provided: scratch.len(),
            });
        }

        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            rfft_inverse_scalar(size, spec_re, spec_im, time_out, scratch);
        } else {
            dispatch!(
                self.backend.level(),
                simd => rfft_inverse_simd_impl(simd, size, spec_re, spec_im, time_out, scratch)
            );
        }
        Ok(())
    }

    /// Executes one zero-extra-RAM progressive forward step (`step` in `0..self.forward_steps(size)`).
    pub fn forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = size.len();
        let m = size.half_len();
        let bins = size.bins();
        let total_steps = self.forward_steps(size);
        if step >= total_steps {
            return Err(FftError::InvalidStep);
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::BufferLenMismatch {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if step == 0 && time_in.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: time_in.len(),
            });
        }

        let is_scalar = self.backend.is_scalar() || self.backend.level().is_fallback();
        staged_fwd_step(
            self.backend.level(),
            is_scalar,
            step,
            total_steps,
            time_in,
            spec_re,
            spec_im,
            m,
        );
        Ok(())
    }

    /// Executes one zero-extra-RAM progressive inverse step (`step` in `0..self.inverse_steps(size)`).
    pub fn inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        _scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = size.len();
        let m = size.half_len();
        let bins = size.bins();
        let total_steps = self.inverse_steps(size);
        if step >= total_steps {
            return Err(FftError::InvalidStep);
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::BufferLenMismatch {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if step + 1 == total_steps && time_out.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: time_out.len(),
            });
        }

        let is_scalar = self.backend.is_scalar() || self.backend.level().is_fallback();
        staged_inv_step(
            self.backend.level(),
            is_scalar,
            step,
            total_steps,
            spec_re,
            spec_im,
            time_out,
            m,
        );
        Ok(())
    }
}

#[simd]
fn rfft_forward_simd_impl<S: Simd>(
    simd: S,
    size: FftSize,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    if use_aosoa4_for_lanes(S::f32s::LEN) {
        rfft_forward_aosoa4(simd, time_in, spec_re, spec_im, scratch, m);
    } else {
        rfft_forward_soa_wide(simd, time_in, spec_re, spec_im, scratch, m);
    }
}

#[simd]
fn rfft_inverse_simd_impl<S: Simd>(
    simd: S,
    size: FftSize,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    if use_aosoa4_for_lanes(S::f32s::LEN) {
        rfft_inverse_aosoa4(simd, spec_re, spec_im, time_out, scratch, m);
    } else {
        rfft_inverse_soa_wide(simd, spec_re, spec_im, time_out, scratch, m);
    }
}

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
