// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Allocation-free, `#![no_std]` FFT size descriptor ([`FftSize`]) and `f32` engine trait
//! (`FftEngine`).
//!
//! Spectra are represented in split-complex (SoA) non-redundant format:
//! - `spec_re` and `spec_im` each have length `N / 2 + 1` ([`FftSize::bins`]).
//! - Bin `0` is DC (`spec_im[0] == 0.0`).
//! - Bin `N / 2` is Nyquist (`spec_im[N / 2] == 0.0`).
//! - Bins `1..N/2` are the positive-frequency complex bins.

use crate::error::FftError;

/// Supported power-of-two real FFT sizes (`N = 64 ..= 16384`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FftSize {
    /// 64-point real FFT (33 complex bins).
    N64 = 64,
    /// 128-point real FFT (65 complex bins).
    N128 = 128,
    /// 256-point real FFT (129 complex bins).
    N256 = 256,
    /// 512-point real FFT (257 complex bins).
    N512 = 512,
    /// 1024-point real FFT (513 complex bins).
    N1024 = 1024,
    /// 2048-point real FFT (1025 complex bins).
    N2048 = 2048,
    /// 4096-point real FFT (2049 complex bins).
    N4096 = 4096,
    /// 8192-point real FFT (4097 complex bins).
    N8192 = 8192,
    /// 16384-point real FFT (8193 complex bins).
    N16384 = 16384,
}

impl FftSize {
    /// All supported FFT sizes in ascending order (`N64` through `N16384`).
    pub const ALL: [Self; 9] = [
        Self::N64,
        Self::N128,
        Self::N256,
        Self::N512,
        Self::N1024,
        Self::N2048,
        Self::N4096,
        Self::N8192,
        Self::N16384,
    ];

    /// Converts a raw FFT length into [`FftSize`].
    #[inline]
    pub const fn from_len(len: usize) -> Result<Self, FftError> {
        match len {
            64 => Ok(Self::N64),
            128 => Ok(Self::N128),
            256 => Ok(Self::N256),
            512 => Ok(Self::N512),
            1024 => Ok(Self::N1024),
            2048 => Ok(Self::N2048),
            4096 => Ok(Self::N4096),
            8192 => Ok(Self::N8192),
            16384 => Ok(Self::N16384),
            _ => Err(FftError::UnsupportedSize { size: len }),
        }
    }

    /// Full FFT length `N` in real time-domain samples.
    #[must_use]
    #[inline]
    pub const fn len(self) -> usize {
        self as usize
    }

    /// Base-2 logarithm of `N` (`6..=14`).
    #[must_use]
    #[inline]
    pub const fn log2(self) -> u32 {
        (self as usize).trailing_zeros()
    }

    /// Always `false` since all supported FFT sizes are strictly positive.
    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        false
    }

    /// Half FFT length `N / 2`.
    #[must_use]
    #[inline]
    pub const fn half_len(self) -> usize {
        self.len() / 2
    }

    /// Number of non-redundant complex frequency bins (`N / 2 + 1`: DC, `1..N/2`, Nyquist).
    #[must_use]
    #[inline]
    pub const fn bins(self) -> usize {
        self.half_len() + 1
    }

    /// Required scratch length in `f32` elements (`N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(self) -> usize {
        self.len()
    }
}

/// Core `#![no_std]`, allocation-free multi-size `f32` real FFT engine abstraction.
#[cfg(feature = "f32")]
pub trait FftEngine {
    /// Human-readable engine name.
    fn name(&self) -> &'static str;

    /// Whether the FFT/IFFT transform itself uses SIMD instructions.
    fn is_simd(&self) -> bool;

    /// Returns `true` if `size` is supported by this engine.
    fn supports_size(&self, size: FftSize) -> bool;

    /// Required `f32` scratch buffer length for `size`.
    fn scratch_len(&self, size: FftSize) -> usize;

    /// Computes forward real-to-complex FFT (`time_in[0..N]` -> `spec_re[0..N/2+1]`, `spec_im[0..N/2+1]`).
    fn forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError>;

    /// Computes normalized inverse complex-to-real FFT (`spec_re[0..N/2+1]`, `spec_im[0..N/2+1]` -> `time_out[0..N]`).
    ///
    /// Output is normalized by `1 / N` so `inverse(forward(x)) ≈ x`.
    fn inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError>;

    /// Returns `true` if this engine supports zero-extra-RAM, in-place time-distributed
    /// transform subdivision via [`Self::forward_step`] and [`Self::inverse_step`].
    #[inline]
    fn supports_staged(&self) -> bool {
        false
    }

    /// Number of bounded-cost forward RFFT steps for `size` (`1` for monolithic engines).
    #[inline]
    fn forward_steps(&self, _size: FftSize) -> usize {
        1
    }

    /// Number of bounded-cost inverse C2R IFFT steps for `size` (`1` for monolithic engines).
    #[inline]
    fn inverse_steps(&self, _size: FftSize) -> usize {
        1
    }

    /// Executes one bounded-cost forward RFFT step (`step` in `0..self.forward_steps(size)`).
    ///
    /// - `spec_re` and `spec_im` (`len >= N / 2 + 1`) carry the in-place transform state across
    ///   steps `0..total_steps` and hold the completed split-complex spectrum after the final step;
    ///   callers must preserve them untouched between steps.
    /// - When [`Self::supports_staged`] is `true`, `time_in` (`len == N`) is read on `step == 0`
    ///   (unused for `step > 0`) and `scratch` is unused.
    /// - Monolithic engines (`supports_staged() == false`) fall back to [`Self::forward`]
    ///   on `step == 0` and require `scratch.len() >= self.scratch_len(size)`.
    fn forward_step(
        &self,
        size: FftSize,
        step: usize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        if step == 0 {
            self.forward(size, time_in, spec_re, spec_im, scratch)
        } else {
            Err(FftError::InvalidStep)
        }
    }

    /// Executes one bounded-cost normalized inverse C2R IFFT step
    /// (`step` in `0..self.inverse_steps(size)`).
    ///
    /// - Unlike monolithic [`Self::inverse`], `spec_re` and `spec_im` (`len >= N / 2 + 1`) are
    ///   mutated in place across steps `0..total_steps` and must be preserved between steps.
    /// - When [`Self::supports_staged`] is `true`, `time_out` (`len == N`) is written only on
    ///   the final step (`step + 1 == self.inverse_steps(size)`) and `scratch` is unused.
    /// - Monolithic engines (`supports_staged() == false`) fall back to [`Self::inverse`]
    ///   on `step == 0` and require `scratch.len() >= self.scratch_len(size)`.
    fn inverse_step(
        &self,
        size: FftSize,
        step: usize,
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        if step == 0 {
            self.inverse(size, spec_re, spec_im, time_out, scratch)
        } else {
            Err(FftError::InvalidStep)
        }
    }
}
