// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public `f64` power-of-two Complex FFT ([`CfftF64Plan`]) and Real FFT ([`RtFftF64Plan`]) plans.

use crate::dsp::backend::Backend;
use crate::engine::cfft::f64::aosoa::{cfft_direct_f64_in_place_simd, cfft_direct_f64_simd};
use crate::engine::cfft::f64::scalar::{cfft_direct_f64_in_place_scalar, cfft_direct_f64_scalar};
use crate::engine::cfft::four_step::{
    four_step_cfft_f64_ip_scalar, four_step_cfft_f64_ip_simd, four_step_cfft_f64_scalar,
    four_step_cfft_f64_simd,
};
use crate::engine::cfft::{DIRECT_POW2_MAX, MAX_POW2_CFFT_LEN, pow2_cfft_scratch_len};
use crate::error::FftError;
use fearless_simd::{Simd, dispatch};
use fearless_simd_macros::simd;

/// Fixed-size, allocation-free, `#![no_std]` split-complex (`SoA`) `f64` CFFT plan for any
/// power-of-two length `N` in `2 ..= 1,048,576` (`2^20`).
#[derive(Clone, Copy, Debug)]
pub struct CfftF64Plan {
    len: usize,
    backend: Backend,
}

impl CfftF64Plan {
    /// Creates a `CfftF64Plan` for power-of-two `len` (`2..=1,048,576`) using [`Backend::auto()`].
    #[inline]
    pub fn new(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::auto())
    }

    /// Creates a compile-time baseline `f64` CFFT plan.
    #[inline]
    pub const fn baseline(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::baseline())
    }

    /// Creates a pure scalar reference `f64` CFFT plan.
    #[inline]
    pub const fn scalar(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::scalar())
    }

    /// Creates a plan bound to a pre-validated [`Backend`].
    #[inline]
    pub const fn with_backend(len: usize, backend: Backend) -> Result<Self, FftError> {
        if !len.is_power_of_two() || len < 2 || len > MAX_POW2_CFFT_LEN {
            return Err(FftError::UnsupportedSize { size: len });
        }
        Ok(Self { len, backend })
    }

    /// Complex transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` since `len >= 2`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required `f64` scratch length (`2 * N` for `N <= 16384`; `2 * N + 2 * N2` for Four-Step).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        pow2_cfft_scratch_len(self.len)
    }

    /// Exact `f64` twiddle ROM size in bytes: the `16,400 B` two-table, plus the `393,024 B`
    /// contiguous per-stage Radix-4 rows (`N <= 16384` stages) unless `compact-fft-rom` is on.
    #[must_use]
    #[inline]
    pub const fn rom_bytes() -> usize {
        #[cfg(not(feature = "compact-fft-rom"))]
        return crate::dsp::two_table::TWO_TABLE_F64_ROM_BYTES
            + crate::dsp::tables::r4_f64::TW_R4_F64_BYTES;
        #[cfg(feature = "compact-fft-rom")]
        crate::dsp::two_table::TWO_TABLE_F64_ROM_BYTES
    }

    /// Returns the configured [`Backend`].
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.backend
    }

    /// Returns `true` if SIMD acceleration is active.
    #[must_use]
    #[inline]
    pub fn is_simd(&self) -> bool {
        self.backend.is_simd()
    }

    /// Human-readable backend name.
    #[must_use]
    #[inline]
    pub fn name(&self) -> &'static str {
        self.backend.name()
    }

    /// Computes unnormalized forward split-complex `f64` FFT.
    pub fn forward(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_oop::<false>(in_re, in_im, out_re, out_im, scratch)
    }

    /// Computes normalized `1/N` inverse split-complex `f64` FFT.
    pub fn inverse(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_oop::<true>(in_re, in_im, out_re, out_im, scratch)
    }

    /// Computes unnormalized forward split-complex `f64` FFT in place.
    pub fn forward_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_ip::<false>(re, im, scratch)
    }

    /// Computes normalized `1/N` inverse split-complex `f64` FFT in place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_ip::<true>(re, im, scratch)
    }

    fn run_oop<const INV: bool>(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.len;
        let req = self.scratch_len();
        if in_re.len() != n || in_im.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: in_re.len().min(in_im.len()),
            });
        }
        if out_re.len() != n || out_im.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: out_re.len().min(out_im.len()),
            });
        }
        if scratch.len() < req {
            return Err(FftError::ScratchTooSmall {
                required: req,
                provided: scratch.len(),
            });
        }
        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            if n <= DIRECT_POW2_MAX {
                cfft_direct_f64_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
            } else {
                four_step_cfft_f64_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
            }
        } else if n <= DIRECT_POW2_MAX {
            dispatch!(
                self.backend.level(),
                simd => cfft_direct_f64_simd_entry::<_, INV>(simd, in_re, in_im, out_re, out_im, scratch, n)
            );
        } else {
            dispatch!(
                self.backend.level(),
                simd => four_step_cfft_f64_simd_entry::<_, INV>(simd, in_re, in_im, out_re, out_im, scratch, n)
            );
        }
        Ok(())
    }

    fn run_ip<const INV: bool>(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.len;
        let req = self.scratch_len();
        if re.len() != n || im.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: re.len().min(im.len()),
            });
        }
        if scratch.len() < req {
            return Err(FftError::ScratchTooSmall {
                required: req,
                provided: scratch.len(),
            });
        }
        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            cfft_f64_ip_scalar::<INV>(re, im, scratch, n);
        } else if n <= DIRECT_POW2_MAX {
            dispatch!(
                self.backend.level(),
                simd => cfft_direct_f64_ip_simd_entry::<_, INV>(simd, re, im, scratch, n)
            );
        } else {
            dispatch!(
                self.backend.level(),
                simd => four_step_cfft_f64_ip_simd_entry::<_, INV>(simd, re, im, scratch, n)
            );
        }
        Ok(())
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_f64_ip_scalar<const INV: bool>(
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n <= DIRECT_POW2_MAX {
        cfft_direct_f64_in_place_scalar::<INV>(re, im, scratch, n);
    } else {
        four_step_cfft_f64_ip_scalar::<INV>(re, im, scratch, n);
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_f64_ip_simd_body<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n <= DIRECT_POW2_MAX {
        cfft_direct_f64_ip_simd_entry::<S, INV>(simd, re, im, scratch, n);
    } else {
        four_step_cfft_f64_ip_simd_entry::<S, INV>(simd, re, im, scratch, n);
    }
}

#[simd]
fn cfft_direct_f64_simd_entry<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    cfft_direct_f64_simd::<S, INV>(simd, in_re, in_im, out_re, out_im, scratch, n);
}

#[simd]
fn four_step_cfft_f64_simd_entry<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    four_step_cfft_f64_simd::<S, INV>(simd, in_re, in_im, out_re, out_im, scratch, n);
}

#[simd]
fn cfft_direct_f64_ip_simd_entry<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    cfft_direct_f64_in_place_simd::<S, INV>(simd, re, im, scratch, n);
}

#[simd]
fn four_step_cfft_f64_ip_simd_entry<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    four_step_cfft_f64_ip_simd::<S, INV>(simd, re, im, scratch, n);
}
