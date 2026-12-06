// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Error types returned by [`crate::RtFftPlan`], [`crate::RtFft`], [`crate::FftEngine`], and
//! [`crate::Backend`].

use core::fmt;

/// Errors returned by FFT planning, backend selection, and transform execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FftError {
    /// Requested FFT length is not one of the supported power-of-two sizes (`N64..=N16384`).
    UnsupportedSize {
        /// Unsupported FFT length passed by the caller.
        size: usize,
    },
    /// Requested explicit SIMD backend is unavailable on the current host.
    BackendUnavailable,
    /// Input or output slice length does not match the transform size or spectrum bin count.
    BufferLenMismatch {
        /// Minimum or exact required slice length.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },
    /// Caller-provided scratch buffer is smaller than the required transform workspace.
    ScratchTooSmall {
        /// Minimum required length in `f32` elements.
        required: usize,
        /// Actual slice length provided.
        provided: usize,
    },
    /// Invalid staged FFT step index or transition.
    InvalidStep,
}

impl fmt::Display for FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSize { size } => {
                write!(
                    f,
                    "unsupported FFT size {size} (expected power of two in 64..=16384)"
                )
            }
            Self::BackendUnavailable => {
                write!(f, "requested SIMD backend is unavailable on this host")
            }
            Self::BufferLenMismatch { expected, actual } => {
                write!(
                    f,
                    "mismatched buffer length: expected {expected}, got {actual}"
                )
            }
            Self::ScratchTooSmall { required, provided } => {
                write!(
                    f,
                    "scratch buffer too small: required {required} f32s, got {provided}"
                )
            }
            Self::InvalidStep => {
                write!(f, "invalid staged FFT step")
            }
        }
    }
}

impl core::error::Error for FftError {}
