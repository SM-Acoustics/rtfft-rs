// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public `f64` power-of-two Complex FFT ([`CfftF64Plan`]) and Real FFT ([`RtFftF64Plan`]) plans.

use crate::backend::Backend;
use crate::cfft::four_step::{
    four_step_cfft_f64_ip_scalar, four_step_cfft_f64_ip_simd, four_step_cfft_f64_scalar,
    four_step_cfft_f64_simd,
};
use crate::cfft::{DIRECT_POW2_MAX, MAX_POW2_CFFT_LEN, pow2_cfft_scratch_len};
use crate::error::FftError;
use crate::f64_fft::aosoa::{cfft_direct_f64_in_place_simd, cfft_direct_f64_simd};
use crate::f64_fft::scalar::{cfft_direct_f64_in_place_scalar, cfft_direct_f64_scalar};
use crate::simd::prelude::*;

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
        return crate::two_table::TWO_TABLE_F64_ROM_BYTES + super::rom::TW_R4_F64_BYTES;
        #[cfg(feature = "compact-fft-rom")]
        crate::two_table::TWO_TABLE_F64_ROM_BYTES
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
        if !self.backend.is_simd() {
            if n <= DIRECT_POW2_MAX {
                cfft_direct_f64_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
            } else {
                four_step_cfft_f64_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
            }
        } else {
            self.backend.dispatch(CfftF64Kernel::<INV> {
                in_re,
                in_im,
                out_re,
                out_im,
                scratch,
                n,
            });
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
        if !self.backend.is_simd() {
            cfft_f64_ip_scalar::<INV>(re, im, scratch, n);
        } else {
            self.backend
                .dispatch(CfftF64InPlaceKernel::<INV> { re, im, scratch, n });
        }
        Ok(())
    }
}

/// Out-of-place `f64` CFFT of length `n` on the dispatched instruction set.
struct CfftF64Kernel<'a, const INV: bool> {
    in_re: &'a [f64],
    in_im: &'a [f64],
    out_re: &'a mut [f64],
    out_im: &'a mut [f64],
    scratch: &'a mut [f64],
    n: usize,
}

impl<const INV: bool> Kernel for CfftF64Kernel<'_, INV> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        let Self {
            in_re,
            in_im,
            out_re,
            out_im,
            scratch,
            n,
        } = self;
        if n <= DIRECT_POW2_MAX {
            cfft_direct_f64_simd_entry::<I, INV>(isa, in_re, in_im, out_re, out_im, scratch, n);
        } else {
            four_step_cfft_f64_simd_entry::<I, INV>(isa, in_re, in_im, out_re, out_im, scratch, n);
        }
    }
}

/// In-place `f64` CFFT of length `n` on the dispatched instruction set.
struct CfftF64InPlaceKernel<'a, const INV: bool> {
    re: &'a mut [f64],
    im: &'a mut [f64],
    scratch: &'a mut [f64],
    n: usize,
}

impl<const INV: bool> Kernel for CfftF64InPlaceKernel<'_, INV> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        cfft_f64_ip_simd_body::<I, INV>(isa, self.re, self.im, self.scratch, self.n);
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
pub(crate) fn cfft_f64_ip_simd_body<I: Isa, const INV: bool>(
    isa: I,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n <= DIRECT_POW2_MAX {
        cfft_direct_f64_ip_simd_entry::<I, INV>(isa, re, im, scratch, n);
    } else {
        four_step_cfft_f64_ip_simd_entry::<I, INV>(isa, re, im, scratch, n);
    }
}

fn cfft_direct_f64_simd_entry<I: Isa, const INV: bool>(
    isa: I,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    isa.vectorize(
        #[cfg_attr(not(debug_assertions), inline(always))]
        || {
            cfft_direct_f64_simd::<I, INV>(isa, in_re, in_im, out_re, out_im, scratch, n);
        },
    )
}

fn four_step_cfft_f64_simd_entry<I: Isa, const INV: bool>(
    isa: I,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    isa.vectorize(
        #[cfg_attr(not(debug_assertions), inline(always))]
        || {
            four_step_cfft_f64_simd::<I, INV>(isa, in_re, in_im, out_re, out_im, scratch, n);
        },
    )
}

fn cfft_direct_f64_ip_simd_entry<I: Isa, const INV: bool>(
    isa: I,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    isa.vectorize(
        #[cfg_attr(not(debug_assertions), inline(always))]
        || {
            cfft_direct_f64_in_place_simd::<I, INV>(isa, re, im, scratch, n);
        },
    )
}

fn four_step_cfft_f64_ip_simd_entry<I: Isa, const INV: bool>(
    isa: I,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    isa.vectorize(
        #[cfg_attr(not(debug_assertions), inline(always))]
        || {
            four_step_cfft_f64_ip_simd::<I, INV>(isa, re, im, scratch, n);
        },
    )
}
