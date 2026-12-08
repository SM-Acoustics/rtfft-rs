// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free Q1.31 Block-Floating-Point (BFP-32) transforms: power-of-two real ([`RfftPlan`],
//! staged via [`StepState`]) and complex ([`CfftPlan`]) FFTs, 5-smooth mixed-radix, Bluestein and
//! 2D/3D plans, plus the slice-level [`raw`] kernels. No `f32`/`f64` arithmetic on the hot path.

#[cfg(feature = "alloc")]
pub use crate::engine::bluestein::OwnedQ31Bluestein as OwnedBluestein;
pub use crate::engine::bluestein::Q31BluesteinPlan as BluesteinPlan;
pub use crate::engine::cfft::q31::Q31CfftPlan as CfftPlan;
pub use crate::engine::cfft::q31::{MAX_CFFT_Q31_SIZE, MIN_CFFT_Q31_SIZE};
pub use crate::engine::mixed_radix::Q31MixedCfftPlan as MixedCfftPlan;
pub use crate::engine::mixed_radix::Q31MixedRfftPlan as MixedRfftPlan;
pub use crate::engine::nd::Q31Fft2dPlan as Fft2dPlan;
pub use crate::engine::nd::Q31Fft3dPlan as Fft3dPlan;
pub use crate::engine::rfft::q31::Q31FftPlan as RfftPlan;
pub use crate::engine::rfft::q31::Q31StepState as StepState;
pub use crate::engine::rfft::q31::*;

/// Legacy path of the complex plan (`rtfft::q31::cfft::Q31CfftPlan`).
#[doc(hidden)]
pub mod cfft {
    #[allow(deprecated)]
    pub use crate::compat::Q31CfftPlan;
    pub use crate::engine::cfft::q31::{MAX_CFFT_Q31_SIZE, MIN_CFFT_Q31_SIZE};
}
#[doc(hidden)]
#[allow(deprecated)]
pub use crate::compat::{Q31CfftPlan, Q31FftPlan, Q31StepState};
