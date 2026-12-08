// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `rtfft`: allocation-free, `#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

/// README code blocks compiled and run as doctests so documentation cannot drift.
#[cfg(all(doctest, feature = "f32", feature = "q31"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

mod dsp;
mod engine;
mod error;
mod plan;

#[cfg(feature = "q15")]
pub mod q15;
#[cfg(feature = "q31")]
pub mod q31;

#[cfg(any(feature = "f32", feature = "f64"))]
pub use dsp::backend::Backend;
#[cfg(feature = "f32")]
pub use engine::bluestein::BluesteinF32Plan;
#[cfg(feature = "f64")]
pub use engine::bluestein::BluesteinF64Plan;
#[cfg(all(feature = "alloc", feature = "f32"))]
pub use engine::bluestein::OwnedBluesteinF32;
#[cfg(all(feature = "alloc", feature = "f64"))]
pub use engine::bluestein::OwnedBluesteinF64;
#[cfg(all(feature = "alloc", feature = "q15"))]
pub use engine::bluestein::OwnedQ15Bluestein;
#[cfg(all(feature = "alloc", feature = "q31"))]
pub use engine::bluestein::OwnedQ31Bluestein;
#[cfg(feature = "q15")]
pub use engine::bluestein::Q15BluesteinPlan;
#[cfg(feature = "q31")]
pub use engine::bluestein::Q31BluesteinPlan;
#[cfg(feature = "f32")]
pub use engine::cfft::CfftF32Plan;
#[cfg(feature = "f64")]
pub use engine::cfft::f64::CfftF64Plan;
#[cfg(feature = "q15")]
pub use engine::cfft::q15::Q15CfftPlan;
#[cfg(feature = "q31")]
pub use engine::cfft::q31::Q31CfftPlan;
#[cfg(feature = "f32")]
pub use engine::mixed_radix::{MixedCfftF32Plan, MixedCfftF32WithTwiddles, MixedRfftF32Plan};
#[cfg(feature = "f64")]
pub use engine::mixed_radix::{MixedCfftF64Plan, MixedCfftF64WithTwiddles, MixedRfftF64Plan};
#[cfg(feature = "q15")]
pub use engine::mixed_radix::{Q15MixedCfftPlan, Q15MixedRfftPlan};
#[cfg(feature = "q31")]
pub use engine::mixed_radix::{Q31MixedCfftPlan, Q31MixedRfftPlan};
#[cfg(feature = "f32")]
pub use engine::nd::{Fft2dF32Plan, Fft3dF32Plan, Rfft2dF32Plan, Rfft3dF32Plan};
#[cfg(feature = "f64")]
pub use engine::nd::{Fft2dF64Plan, Fft3dF64Plan, Rfft2dF64Plan, Rfft3dF64Plan};
#[cfg(feature = "q15")]
pub use engine::nd::{Q15Fft2dPlan, Q15Fft3dPlan};
#[cfg(feature = "q31")]
pub use engine::nd::{Q31Fft2dPlan, Q31Fft3dPlan};
#[cfg(feature = "f32")]
pub use engine::rfft::f32::{RtFft, RtFftPlan};
#[cfg(feature = "f64")]
pub use engine::rfft::f64::RtFftF64Plan;
#[cfg(feature = "q15")]
pub use engine::rfft::q15::{Q15FftPlan, Q15StepState};
#[cfg(feature = "q31")]
pub use engine::rfft::q31::{Q31FftPlan, Q31StepState};
pub use error::FftError;
#[cfg(any(feature = "f32", feature = "f64"))]
pub use fearless_simd::Level;
pub use plan::factor::{MAX_MIXED_RADIX_SIZE, is_smooth_235};
#[cfg(feature = "f32")]
pub use plan::fft::FftEngine;
pub use plan::fft::FftSize;
pub use plan::layout::OutputLayout;
pub use plan::sizing::{
    MAX_BLUESTEIN_SIZE, bluestein_conv_len, bluestein_fixed_plan_len, bluestein_float_plan_len,
};

#[doc(hidden)]
#[cfg(all(feature = "__internal_bench", feature = "f32"))]
pub use engine::rfft::f32::bench_hooks as __internal_bench;
