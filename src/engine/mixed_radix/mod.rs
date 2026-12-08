// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Mixed-radix (`N = 2^a * 3^b * 5^c`) complex and real FFT/IFFT engines (`#![no_std]`,
//! `#![forbid(unsafe_code)]`, zero heap allocation).
//!
//! Implements Stockham DIT autosort with vertical SIMD vectorization (`I_W ⊗ DFT_r`,
//! Franchetti & Püschel, ICASSP 2007), Winograd Radix-3/5 codelets (Winograd, 1978),
//! exact rational-angle twiddle synthesis, and BFP-32/BFP-16 per-radix headroom scaling
//! (Kalliojärvi & Astola, IEEE Trans. SP 44(4), 1996).

#[cfg(any(feature = "q31", feature = "q15"))]
pub(crate) mod bfp;
#[cfg(feature = "f32")]
pub(crate) mod f32;
#[cfg(feature = "f64")]
pub(crate) mod f64;
#[cfg(feature = "q15")]
mod q15;
#[cfg(feature = "q31")]
mod q31;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod simd_bands;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod stockham_io;
#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
pub(crate) mod trig;

#[cfg(feature = "q15")]
pub use crate::engine::mixed_radix::bfp::cfft::Q15MixedCfftPlan;
#[cfg(feature = "q31")]
pub use crate::engine::mixed_radix::bfp::cfft::Q31MixedCfftPlan;
#[cfg(feature = "f32")]
pub use crate::engine::mixed_radix::f32::plan::{MixedCfftF32Plan, MixedCfftF32WithTwiddles};
#[cfg(feature = "f32")]
pub use crate::engine::mixed_radix::f32::rfft::MixedRfftF32Plan;
#[cfg(feature = "f64")]
pub use crate::engine::mixed_radix::f64::plan::{MixedCfftF64Plan, MixedCfftF64WithTwiddles};
#[cfg(feature = "f64")]
pub use crate::engine::mixed_radix::f64::rfft::MixedRfftF64Plan;
#[cfg(feature = "q15")]
pub use crate::engine::mixed_radix::q15::Q15MixedRfftPlan;
#[cfg(feature = "q31")]
pub use crate::engine::mixed_radix::q31::Q31MixedRfftPlan;
