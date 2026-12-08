// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Exact rational-angle twiddle synthesis (`fixed`: Q1.31 CORDIC, `float`: `f32`/`f64`).

#[cfg(any(feature = "q31", feature = "q15"))]
pub(crate) mod fixed;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod float;
