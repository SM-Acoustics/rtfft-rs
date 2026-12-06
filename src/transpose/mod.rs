// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! L1d-tiled matrix transposition with in-register SIMD `W x W` micro-transposes
//! (`zip_low`/`zip_high`, Franchetti & Püschel, CC 2008) and fused Bailey Four-Step twiddle
//! multiplication.

#[cfg(feature = "f32")]
mod f32_impl;
#[cfg(feature = "f64")]
mod f64_impl;

#[cfg(feature = "f32")]
pub(crate) use f32_impl::{
    transpose_tiled_f32, transpose_tiled_f32_scalar, transpose_twiddle_f32,
    transpose_twiddle_f32_scalar,
};
#[cfg(feature = "f64")]
pub(crate) use f64_impl::{
    transpose_tiled_f64, transpose_tiled_f64_scalar, transpose_twiddle_f64,
    transpose_twiddle_f64_scalar,
};
