// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Separable 2D and 3D multi-dimensional FFTs (`C2C` and `R2C`/`C2R`) across `f32`, `f64`,
//! `q31`, and `q15` (`#![no_std]`, `#![forbid(unsafe_code)]`, zero heap allocation).
//!
//! ## Supported Axis Lengths (5-Smooth Contract)
//! Every 2D and 3D plan in this module is a fixed-size, `Copy`, zero-allocation descriptor whose
//! axes must be **5-smooth** (`N = 2^a * 3^b * 5^c` with `2 <= N <= MAX_MIXED_RADIX_SIZE`; check
//! via [`crate::is_smooth_235`]). Non-5-smooth prime axes return [`crate::FftError::UnsupportedSize`]
//! because Bluestein plans require a separate pre-initialized chirp/spectrum buffer (`plan_buf`)
//! per prime axis; for prime-length dimensions, either zero-pad to the next 5-smooth length or
//! apply [`crate::engine::bluestein`] 1D plans along the prime axis directly.
//!
//! ## Literature & Architecture
//! - Franchetti & Püschel (CC 2008, DOI 10.1007/978-3-540-78791-4_8): L1d-tiled `W x W`
//!   in-register SIMD transpositions (`src/transpose/`) and L1d-tiled `16 x 16` fixed-point
//!   transpositions (`bfp_2d_core.rs`).
//! - FlashFFTConv (ICLR 2024): [`OutputLayout::Transposed`] omits the final global transpose in
//!   2D spectral convolution pipelines (50% fewer transposes).
//! - Drumond et al. (NeurIPS 2018, arXiv:1804.01526): per-pencil BFP exponents with orthogonal
//!   realignment so localized spatial outliers never collapse SNR on quiet pencils.

#[cfg(any(feature = "q31", feature = "q15"))]
mod bfp;
#[cfg(feature = "f32")]
mod f32;
#[cfg(feature = "f64")]
mod f64;

#[cfg(feature = "q15")]
pub use crate::engine::nd::bfp::fft2d::Q15Fft2dPlan;
#[cfg(feature = "q31")]
pub use crate::engine::nd::bfp::fft2d::Q31Fft2dPlan;
#[cfg(feature = "q15")]
pub use crate::engine::nd::bfp::fft3d::Q15Fft3dPlan;
#[cfg(feature = "q31")]
pub use crate::engine::nd::bfp::fft3d::Q31Fft3dPlan;
#[cfg(feature = "f32")]
pub use crate::engine::nd::f32::fft2d::{Fft2dF32Plan, Rfft2dF32Plan};
#[cfg(feature = "f32")]
pub use crate::engine::nd::f32::fft3d::{Fft3dF32Plan, Rfft3dF32Plan};
#[cfg(feature = "f64")]
pub use crate::engine::nd::f64::fft2d::{Fft2dF64Plan, Rfft2dF64Plan};
#[cfg(feature = "f64")]
pub use crate::engine::nd::f64::fft3d::{Fft3dF64Plan, Rfft3dF64Plan};
