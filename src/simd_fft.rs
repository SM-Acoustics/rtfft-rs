// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Embedded `#![no_std]`, zero-allocation SIMD FFT backend (`SimdFft`)
//! for `N = 64 ..= 16384` using `fearless_simd 1.3.0`.
//!
//! ## Design
//! - Computes `N`-point RFFT and `N`-point normalized C2R IFFT via an inner
//!   `M = N / 2`-point split-complex (SoA) complex FFT (`M = 32 ..= 8192`), halving
//!   the complex transform work compared to a full `N`-point complex IFFT.
//! - Uses caller-provided external scratch (`N` floats = `re[0..M]` + `im[0..M]`),
//!   avoiding large stack allocations on microcontrollers.
//! - Uses precomputed `f64`-derived IEEE 754 RNE twiddle ROM (`163,616 B` by default:
//!   `65,504 B` contiguous per-stage tables + `98,112 B` packed Radix-4 `TW_R4_PKT` used by
//!   AoSoA-4; or `16,388 B` single quarter-wave table under `--features compact-fft-rom`).
//! - All butterfly stages, R2C/C2R boundary untangling, and output interleaving use
//!   safe `fearless_simd 1.3.0` vector operations (`#![forbid(unsafe_code)]`), with
//!   clean scalar fallbacks when `SimdBackend::scalar()` is selected or on targets
//!   without SIMD support (e.g. RISC-V).

use crate::arch_policy::use_aosoa4_for_lanes;
use crate::backend::SimdBackend;
use crate::engines::aosoa::{rfft_forward_aosoa4, rfft_inverse_aosoa4};
use crate::engines::scalar::{rfft_forward_scalar, rfft_inverse_scalar};
use crate::engines::soa_wide::{rfft_forward_soa_wide, rfft_inverse_soa_wide};
use crate::engines::staged::{staged_fwd_step, staged_inv_step};
use crate::error::FftError;
use crate::fft::{FftBackend, FftSize};
use fearless_simd::{Simd, dispatch, prelude::*};
use fearless_simd_macros::simd;

/// Allocation-free, `#![no_std]` SIMD FFT backend supporting `N = 64 ..= 16384`.
#[derive(Clone, Copy, Debug)]
pub struct SimdFft {
    backend: SimdBackend,
}

impl SimdFft {
    /// Creates a new `SimdFft` bound to a pre-validated [`SimdBackend`].
    #[must_use]
    #[inline]
    pub const fn new(backend: SimdBackend) -> Self {
        Self { backend }
    }

    /// Returns the configured [`SimdBackend`].
    #[must_use]
    #[inline]
    pub const fn simd_backend(&self) -> SimdBackend {
        self.backend
    }

    /// Exact read-only twiddle table size in bytes, `0 B` bit-reversal ROM:
    /// - default: `163,616 B` = `65,504 B` contiguous per-stage `W^1` tables + `98,112 B` packed
    ///   Radix-4 `TW_R4_PKT` (`W^1, W^2, W^3`) of the AoSoA-4 kernel (NEON, SSE4.2, AVX2+FMA,
    ///   WASM128);
    /// - `compact-fft-rom`: `16,388 B` single quarter-wave table (`4,097` `f32`).
    #[must_use]
    #[inline]
    pub const fn rom_table_bytes() -> usize {
        crate::tables::rom_table_bytes()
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

impl FftBackend for SimdFft {
    #[inline]
    fn name(&self) -> &'static str {
        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            "simd_fft (no_std scalar)"
        } else {
            "simd_fft (no_std fearless_simd 1.3)"
        }
    }

    #[inline]
    fn is_simd_accelerated(&self) -> bool {
        !self.backend.is_scalar() && !self.backend.level().is_fallback()
    }

    #[inline]
    fn supports_size(&self, _size: FftSize) -> bool {
        true
    }

    #[inline]
    fn scratch_len_f32(&self, size: FftSize) -> usize {
        // External scratch: M floats for re + M floats for im = N floats.
        size.len()
    }

    fn rfft_forward(
        &self,
        size: FftSize,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = size.len();
        let bins = size.spectrum_bins();
        if time_in.len() != n {
            return Err(FftError::MismatchedBufferLength {
                expected: n,
                actual: time_in.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < n {
            return Err(FftError::WorkspaceTooSmall {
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

    fn rfft_inverse(
        &self,
        size: FftSize,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = size.len();
        let bins = size.spectrum_bins();
        if time_out.len() != n {
            return Err(FftError::MismatchedBufferLength {
                expected: n,
                actual: time_out.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < n {
            return Err(FftError::WorkspaceTooSmall {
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

    #[inline]
    fn supports_staged_fft(&self) -> bool {
        true
    }

    #[inline]
    fn staged_forward_steps(&self, size: FftSize) -> usize {
        // M = N / 2 complex DIT FFT: step 0 = pack+bitrev+radix4(half=1,2),
        // steps 1..log2(M)-1 = single butterfly stages half=4..M/2, final step = r2c untangle.
        (size.log2() as usize) - 1
    }

    #[inline]
    fn staged_inverse_steps(&self, size: FftSize) -> usize {
        // step 0 = c2r preprocess+bitrev+radix4(half=1,2),
        // steps 1..log2(M)-1 = single inverse butterfly stages half=4..M/2, final step = unpack.
        (size.log2() as usize) - 1
    }

    fn rfft_forward_step(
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
        let bins = size.spectrum_bins();
        let total_steps = self.staged_forward_steps(size);
        if step >= total_steps {
            return Err(FftError::InvalidStateTransition);
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if step == 0 && time_in.len() != n {
            return Err(FftError::MismatchedBufferLength {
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

    fn rfft_inverse_step(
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
        let bins = size.spectrum_bins();
        let total_steps = self.staged_inverse_steps(size);
        if step >= total_steps {
            return Err(FftError::InvalidStateTransition);
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::MismatchedBufferLength {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if step + 1 == total_steps && time_out.len() != n {
            return Err(FftError::MismatchedBufferLength {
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
