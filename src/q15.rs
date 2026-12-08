// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free Q1.15 Block-Floating-Point (BFP-16) transforms: power-of-two real ([`RfftPlan`],
//! staged via [`StepState`]) and complex ([`CfftPlan`]) FFTs, 5-smooth mixed-radix, Bluestein and
//! 2D/3D plans. No `f32`/`f64` arithmetic on the hot path.

#[cfg(feature = "alloc")]
pub use crate::engine::bluestein::OwnedQ15Bluestein as OwnedBluestein;
pub use crate::engine::bluestein::Q15BluesteinPlan as BluesteinPlan;
pub use crate::engine::cfft::q15::Q15CfftPlan as CfftPlan;
pub use crate::engine::cfft::q15::{MAX_CFFT_Q15_SIZE, MIN_CFFT_Q15_SIZE, helpers};
pub use crate::engine::mixed_radix::Q15MixedCfftPlan as MixedCfftPlan;
pub use crate::engine::mixed_radix::Q15MixedRfftPlan as MixedRfftPlan;
pub use crate::engine::nd::Q15Fft2dPlan as Fft2dPlan;
pub use crate::engine::nd::Q15Fft3dPlan as Fft3dPlan;
pub use crate::engine::rfft::q15::Q15FftPlan as RfftPlan;
pub use crate::engine::rfft::q15::Q15StepState as StepState;
pub use crate::engine::rfft::q15::*;

/// Legacy path of the complex plan (`rtfft::q15::cfft::Q15CfftPlan`).
#[doc(hidden)]
pub mod cfft {
    #[allow(deprecated)]
    pub use crate::compat::Q15CfftPlan;
    pub use crate::engine::cfft::q15::{MAX_CFFT_Q15_SIZE, MIN_CFFT_Q15_SIZE};
}
#[doc(hidden)]
#[allow(deprecated)]
pub use crate::compat::{Q15CfftPlan, Q15FftPlan, Q15StepState};
