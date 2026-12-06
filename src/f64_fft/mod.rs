// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! IEEE 754 `f64` SIMD (`AoSoA<W>` over `f64x2`/`f64x4`/`f64x8`) and scalar power-of-two
//! Complex FFT ([`CfftF64Plan`]) and Real FFT ([`RtFftF64Plan`]) engines (`feature = "f64"`).

pub(crate) mod aosoa;
mod plan;
pub(crate) mod scalar;

pub use plan::{CfftF64Plan, RtFftF64Plan};
