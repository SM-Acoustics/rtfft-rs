// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Error types returned by [`crate::SimdFft`], [`crate::FftBackend`], and [`crate::SimdBackend`].

use core::fmt;

/// Errors returned by FFT planning, backend selection, and transform execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FftError {
    /// Requested FFT length is not one of the supported power-of-two sizes (`N64..=N16384`).
    UnsupportedFftSize {
        /// Unsupported FFT length passed by the caller.
        fft_size: usize,
    },
    /// Requested explicit SIMD backend is unavailable on the current host.
    BackendUnavailable,
    /// Input or output slice length does not match the transform size or spectrum bin count.
    MismatchedBufferLength {
        /// Minimum or exact required slice length.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },
    /// Caller-provided scratch buffer is smaller than [`crate::FftBackend::scratch_len_f32`].
    WorkspaceTooSmall {
        /// Minimum required length in `f32` elements.
        required: usize,
        /// Actual slice length provided.
        provided: usize,
    },
    /// Invalid staged FFT step index or transition.
    InvalidStateTransition,
}

impl fmt::Display for FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFftSize { fft_size } => {
                write!(
                    f,
                    "unsupported FFT size {fft_size} (expected power of two in 64..=16384)"
                )
            }
            Self::BackendUnavailable => {
                write!(f, "requested SIMD backend is unavailable on this host")
            }
            Self::MismatchedBufferLength { expected, actual } => {
                write!(
                    f,
                    "mismatched buffer length: expected {expected}, got {actual}"
                )
            }
            Self::WorkspaceTooSmall { required, provided } => {
                write!(
                    f,
                    "scratch workspace too small: required {required} f32s, got {provided}"
                )
            }
            Self::InvalidStateTransition => {
                write!(f, "invalid staged FFT step")
            }
        }
    }
}

impl core::error::Error for FftError {}
