// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! IEEE 754 `binary64` transforms: power-of-two real ([`RfftPlan`]) and complex ([`CfftPlan`])
//! FFTs, 5-smooth mixed-radix, Bluestein (any `N >= 2`) and separable 2D/3D plans.

pub use crate::engine::bluestein::BluesteinF64Plan as BluesteinPlan;
#[cfg(feature = "alloc")]
pub use crate::engine::bluestein::OwnedBluesteinF64 as OwnedBluestein;
pub use crate::engine::cfft::MAX_POW2_CFFT_LEN;
pub use crate::engine::cfft::f64::CfftF64Plan as CfftPlan;
pub use crate::engine::mixed_radix::MixedCfftF64Plan as MixedCfftPlan;
pub use crate::engine::mixed_radix::MixedCfftF64WithTwiddles as MixedCfftWithTwiddles;
pub use crate::engine::mixed_radix::MixedRfftF64Plan as MixedRfftPlan;
pub use crate::engine::nd::Fft2dF64Plan as Fft2dPlan;
pub use crate::engine::nd::Fft3dF64Plan as Fft3dPlan;
pub use crate::engine::nd::Rfft2dF64Plan as Rfft2dPlan;
pub use crate::engine::nd::Rfft3dF64Plan as Rfft3dPlan;
pub use crate::engine::rfft::f64::RtFftF64Plan as RfftPlan;
