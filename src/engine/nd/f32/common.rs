// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared 1D axis adapter and L1d-tiled SIMD transpose helpers for 2D/3D `f32` FFTs.

use crate::dsp::backend::Backend;
use crate::dsp::transpose::{transpose_tiled_f32, transpose_tiled_f32_scalar};
use crate::engine::cfft::CfftF32Plan;
use crate::engine::mixed_radix::MixedCfftF32Plan;
use crate::error::FftError;
use fearless_simd::dispatch;

#[inline]
pub(in crate::engine::nd) fn check_buf(actual: usize, expected: usize) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
pub(in crate::engine::nd) fn check_scratch(
    provided: usize,
    required: usize,
) -> Result<(), FftError> {
    if provided < required {
        return Err(FftError::ScratchTooSmall { required, provided });
    }
    Ok(())
}

#[inline]
pub(in crate::engine::nd) const fn max3(a: usize, b: usize, c: usize) -> usize {
    let ab = if a > b { a } else { b };
    if ab > c { ab } else { c }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::engine::nd) enum Axis1dF32 {
    Pow2(CfftF32Plan),
    Smooth(MixedCfftF32Plan),
}

impl Axis1dF32 {
    pub(in crate::engine::nd) fn new(n: usize, backend: Backend) -> Result<Self, FftError> {
        if n.is_power_of_two() && n >= 2 {
            Ok(Self::Pow2(CfftF32Plan::with_backend(n, backend)?))
        } else {
            Ok(Self::Smooth(MixedCfftF32Plan::with_backend(n, backend)?))
        }
    }

    pub(in crate::engine::nd) const fn scratch_len(&self) -> usize {
        match self {
            Self::Pow2(p) => p.scratch_len(),
            Self::Smooth(p) => p.scratch_len(),
        }
    }

    pub(in crate::engine::nd) fn forward_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        match self {
            Self::Pow2(p) => p.forward_in_place(re, im, scratch),
            Self::Smooth(p) => p.forward_in_place(re, im, scratch),
        }
    }

    pub(in crate::engine::nd) fn inverse_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        match self {
            Self::Pow2(p) => p.inverse_in_place(re, im, scratch),
            Self::Smooth(p) => p.inverse_in_place(re, im, scratch),
        }
    }
}

#[inline]
pub(in crate::engine::nd) fn transpose_f32(
    backend: Backend,
    src: &[f32],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    if backend.is_scalar() {
        transpose_tiled_f32_scalar(src, dst, rows, cols);
    } else {
        dispatch!(backend.level(), simd => {
            transpose_tiled_f32(simd, src, dst, rows, cols);
        });
    }
}
