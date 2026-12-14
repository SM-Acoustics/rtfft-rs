// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared 1D axis adapter and L1d-tiled SIMD transpose helpers for 2D/3D `f64` FFTs.

use crate::backend::Backend;
use crate::error::FftError;
use crate::f64_fft::CfftF64Plan;
use crate::mixed_radix::MixedCfftF64Plan;
use crate::simd::prelude::*;
use crate::transpose::{transpose_tiled_f64, transpose_tiled_f64_scalar};

#[inline]
pub(super) fn check_buf(actual: usize, expected: usize) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
pub(super) fn check_scratch(provided: usize, required: usize) -> Result<(), FftError> {
    if provided < required {
        return Err(FftError::ScratchTooSmall { required, provided });
    }
    Ok(())
}

#[inline]
pub(super) const fn max3(a: usize, b: usize, c: usize) -> usize {
    let ab = if a > b { a } else { b };
    if ab > c { ab } else { c }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Axis1dF64 {
    Pow2(CfftF64Plan),
    Smooth(MixedCfftF64Plan),
}

impl Axis1dF64 {
    pub(super) fn new(n: usize, backend: Backend) -> Result<Self, FftError> {
        if n.is_power_of_two() && n >= 2 {
            Ok(Self::Pow2(CfftF64Plan::with_backend(n, backend)?))
        } else {
            Ok(Self::Smooth(MixedCfftF64Plan::with_backend(n, backend)?))
        }
    }

    pub(super) const fn scratch_len(&self) -> usize {
        match self {
            Self::Pow2(p) => p.scratch_len(),
            Self::Smooth(p) => p.scratch_len(),
        }
    }

    pub(super) fn forward_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        match self {
            Self::Pow2(p) => p.forward_in_place(re, im, scratch),
            Self::Smooth(p) => p.forward_in_place(re, im, scratch),
        }
    }

    pub(super) fn inverse_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        match self {
            Self::Pow2(p) => p.inverse_in_place(re, im, scratch),
            Self::Smooth(p) => p.inverse_in_place(re, im, scratch),
        }
    }
}

#[inline]
pub(super) fn transpose_f64(
    backend: Backend,
    src: &[f64],
    dst: &mut [f64],
    rows: usize,
    cols: usize,
) {
    if backend.is_scalar() {
        transpose_tiled_f64_scalar(src, dst, rows, cols);
    } else {
        backend.dispatch(TransposeF64Kernel {
            src,
            dst,
            rows,
            cols,
        });
    }
}

/// L1d-tiled transpose on the dispatched instruction set.
struct TransposeF64Kernel<'a> {
    src: &'a [f64],
    dst: &'a mut [f64],
    rows: usize,
    cols: usize,
}

impl Kernel for TransposeF64Kernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        transpose_tiled_f64(isa, self.src, self.dst, self.rows, self.cols);
    }
}
