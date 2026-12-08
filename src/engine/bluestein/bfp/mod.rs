// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free Bluestein core shared by `Q31BluesteinPlan` and `Q15BluesteinPlan`: the BFP-32 kernel
//! (CORDIC chirps, Gauss 3-mul product) and the caller-buffer checks.

use crate::error::FftError;

pub(crate) mod kernel;

#[inline]
pub(in crate::engine::bluestein) fn check_buf(
    actual: usize,
    expected: usize,
) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
pub(in crate::engine::bluestein) fn check_scratch(
    provided: usize,
    required: usize,
) -> Result<(), FftError> {
    if provided < required {
        return Err(FftError::ScratchTooSmall { required, provided });
    }
    Ok(())
}
