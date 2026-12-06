// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Separable 2D and 3D multi-dimensional FFTs (`C2C` and `R2C`/`C2R`) across `f32`, `f64`,
//! `q31`, and `q15` (`#![no_std]`, `#![forbid(unsafe_code)]`, zero heap allocation).
//!
//! Grounded in:
//! - Franchetti & Püschel (CC 2008, DOI 10.1007/978-3-540-78791-4_8): L1d-tiled `W x W`
//!   in-register SIMD transpositions (`src/transpose/`).
//! - FlashFFTConv (ICLR 2024): [`OutputLayout::Transposed`] omits the final global transpose in
//!   2D spectral convolution pipelines (50% fewer transposes).
//! - Drumond et al. (NeurIPS 2018, arXiv:1804.01526): per-pencil BFP exponents with orthogonal
//!   realignment so localized spatial outliers never collapse SNR on quiet pencils.

#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp_2d;
#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp_2d_core;
#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp_3d;
#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp_3d_core;
#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp_common;
#[cfg(feature = "f32")]
mod f32_2d;
#[cfg(feature = "f32")]
mod f32_3d;
#[cfg(feature = "f32")]
mod f32_common;
#[cfg(feature = "f64")]
mod f64_2d;
#[cfg(feature = "f64")]
mod f64_3d;
#[cfg(feature = "f64")]
mod f64_common;

#[cfg(feature = "q15")]
pub use bfp_2d::Q15Fft2dPlan;
#[cfg(feature = "q31")]
pub use bfp_2d::Q31Fft2dPlan;
#[cfg(feature = "q15")]
pub use bfp_3d::Q15Fft3dPlan;
#[cfg(feature = "q31")]
pub use bfp_3d::Q31Fft3dPlan;
#[cfg(feature = "f32")]
pub use f32_2d::{Fft2dF32Plan, Rfft2dF32Plan};
#[cfg(feature = "f32")]
pub use f32_3d::{Fft3dF32Plan, Rfft3dF32Plan};
#[cfg(feature = "f64")]
pub use f64_2d::{Fft2dF64Plan, Rfft2dF64Plan};
#[cfg(feature = "f64")]
pub use f64_3d::{Fft3dF64Plan, Rfft3dF64Plan};

/// Memory layout of the frequency-domain output (and inverse input) of 2D transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OutputLayout {
    /// Standard row-major `(rows, cols)` (or `(rows, cols / 2 + 1)` for `R2C`).
    Normal,
    /// Transposed `(cols, rows)` (or `(cols / 2 + 1, rows)` for `R2C`), skipping the final
    /// global transpose to save 50% of 2D transposition bandwidth in spectral convolutions
    /// (FlashFFTConv, ICLR 2024).
    Transposed,
}
