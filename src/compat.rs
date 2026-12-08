// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Deprecated `0.1.0` names, kept as type aliases of the canonical per-domain plans so code
//! written against the flat API keeps compiling. Each alias says where its plan lives now; the
//! full table is in `docs/ARCHITECTURE.md`.

/// Deprecated name of [`crate::f32::RfftPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::RfftPlan")]
pub type RtFftPlan = crate::f32::RfftPlan;

/// Deprecated name of [`crate::f32::CfftPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::CfftPlan")]
pub type CfftF32Plan = crate::f32::CfftPlan;

/// Deprecated name of [`crate::f32::MixedRfftPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::MixedRfftPlan")]
pub type MixedRfftF32Plan = crate::f32::MixedRfftPlan;

/// Deprecated name of [`crate::f32::MixedCfftPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::MixedCfftPlan")]
pub type MixedCfftF32Plan = crate::f32::MixedCfftPlan;

/// Deprecated name of [`crate::f32::MixedCfftWithTwiddles`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::MixedCfftWithTwiddles")]
pub type MixedCfftF32WithTwiddles<'a> = crate::f32::MixedCfftWithTwiddles<'a>;

/// Deprecated name of [`crate::f32::BluesteinPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::BluesteinPlan")]
pub type BluesteinF32Plan = crate::f32::BluesteinPlan;

/// Deprecated name of [`crate::f32::Fft2dPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::Fft2dPlan")]
pub type Fft2dF32Plan = crate::f32::Fft2dPlan;

/// Deprecated name of [`crate::f32::Rfft2dPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::Rfft2dPlan")]
pub type Rfft2dF32Plan = crate::f32::Rfft2dPlan;

/// Deprecated name of [`crate::f32::Fft3dPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::Fft3dPlan")]
pub type Fft3dF32Plan = crate::f32::Fft3dPlan;

/// Deprecated name of [`crate::f32::Rfft3dPlan`].
#[cfg(feature = "f32")]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::Rfft3dPlan")]
pub type Rfft3dF32Plan = crate::f32::Rfft3dPlan;

/// Deprecated name of [`crate::f32::OwnedBluestein`].
#[cfg(all(feature = "alloc", feature = "f32"))]
#[deprecated(since = "0.1.0", note = "use rtfft::f32::OwnedBluestein")]
pub type OwnedBluesteinF32 = crate::f32::OwnedBluestein;

/// Deprecated name of [`crate::f64::RfftPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::RfftPlan")]
pub type RtFftF64Plan = crate::f64::RfftPlan;

/// Deprecated name of [`crate::f64::CfftPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::CfftPlan")]
pub type CfftF64Plan = crate::f64::CfftPlan;

/// Deprecated name of [`crate::f64::MixedRfftPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::MixedRfftPlan")]
pub type MixedRfftF64Plan = crate::f64::MixedRfftPlan;

/// Deprecated name of [`crate::f64::MixedCfftPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::MixedCfftPlan")]
pub type MixedCfftF64Plan = crate::f64::MixedCfftPlan;

/// Deprecated name of [`crate::f64::MixedCfftWithTwiddles`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::MixedCfftWithTwiddles")]
pub type MixedCfftF64WithTwiddles<'a> = crate::f64::MixedCfftWithTwiddles<'a>;

/// Deprecated name of [`crate::f64::BluesteinPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::BluesteinPlan")]
pub type BluesteinF64Plan = crate::f64::BluesteinPlan;

/// Deprecated name of [`crate::f64::Fft2dPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::Fft2dPlan")]
pub type Fft2dF64Plan = crate::f64::Fft2dPlan;

/// Deprecated name of [`crate::f64::Rfft2dPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::Rfft2dPlan")]
pub type Rfft2dF64Plan = crate::f64::Rfft2dPlan;

/// Deprecated name of [`crate::f64::Fft3dPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::Fft3dPlan")]
pub type Fft3dF64Plan = crate::f64::Fft3dPlan;

/// Deprecated name of [`crate::f64::Rfft3dPlan`].
#[cfg(feature = "f64")]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::Rfft3dPlan")]
pub type Rfft3dF64Plan = crate::f64::Rfft3dPlan;

/// Deprecated name of [`crate::f64::OwnedBluestein`].
#[cfg(all(feature = "alloc", feature = "f64"))]
#[deprecated(since = "0.1.0", note = "use rtfft::f64::OwnedBluestein")]
pub type OwnedBluesteinF64 = crate::f64::OwnedBluestein;

/// Deprecated name of [`crate::q31::RfftPlan`].
#[cfg(feature = "q31")]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::RfftPlan")]
pub type Q31FftPlan = crate::q31::RfftPlan;

/// Deprecated name of [`crate::q31::CfftPlan`].
#[cfg(feature = "q31")]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::CfftPlan")]
pub type Q31CfftPlan = crate::q31::CfftPlan;

/// Deprecated name of [`crate::q31::MixedRfftPlan`].
#[cfg(feature = "q31")]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::MixedRfftPlan")]
pub type Q31MixedRfftPlan = crate::q31::MixedRfftPlan;

/// Deprecated name of [`crate::q31::MixedCfftPlan`].
#[cfg(feature = "q31")]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::MixedCfftPlan")]
pub type Q31MixedCfftPlan = crate::q31::MixedCfftPlan;

/// Deprecated name of [`crate::q31::BluesteinPlan`].
#[cfg(feature = "q31")]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::BluesteinPlan")]
pub type Q31BluesteinPlan = crate::q31::BluesteinPlan;

/// Deprecated name of [`crate::q31::Fft2dPlan`].
#[cfg(feature = "q31")]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::Fft2dPlan")]
pub type Q31Fft2dPlan = crate::q31::Fft2dPlan;

/// Deprecated name of [`crate::q31::Fft3dPlan`].
#[cfg(feature = "q31")]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::Fft3dPlan")]
pub type Q31Fft3dPlan = crate::q31::Fft3dPlan;

/// Deprecated name of [`crate::q31::StepState`].
#[cfg(feature = "q31")]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::StepState")]
pub type Q31StepState = crate::q31::StepState;

/// Deprecated name of [`crate::q31::OwnedBluestein`].
#[cfg(all(feature = "alloc", feature = "q31"))]
#[deprecated(since = "0.1.0", note = "use rtfft::q31::OwnedBluestein")]
pub type OwnedQ31Bluestein = crate::q31::OwnedBluestein;

/// Deprecated name of [`crate::q15::RfftPlan`].
#[cfg(feature = "q15")]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::RfftPlan")]
pub type Q15FftPlan = crate::q15::RfftPlan;

/// Deprecated name of [`crate::q15::CfftPlan`].
#[cfg(feature = "q15")]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::CfftPlan")]
pub type Q15CfftPlan = crate::q15::CfftPlan;

/// Deprecated name of [`crate::q15::MixedRfftPlan`].
#[cfg(feature = "q15")]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::MixedRfftPlan")]
pub type Q15MixedRfftPlan = crate::q15::MixedRfftPlan;

/// Deprecated name of [`crate::q15::MixedCfftPlan`].
#[cfg(feature = "q15")]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::MixedCfftPlan")]
pub type Q15MixedCfftPlan = crate::q15::MixedCfftPlan;

/// Deprecated name of [`crate::q15::BluesteinPlan`].
#[cfg(feature = "q15")]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::BluesteinPlan")]
pub type Q15BluesteinPlan = crate::q15::BluesteinPlan;

/// Deprecated name of [`crate::q15::Fft2dPlan`].
#[cfg(feature = "q15")]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::Fft2dPlan")]
pub type Q15Fft2dPlan = crate::q15::Fft2dPlan;

/// Deprecated name of [`crate::q15::Fft3dPlan`].
#[cfg(feature = "q15")]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::Fft3dPlan")]
pub type Q15Fft3dPlan = crate::q15::Fft3dPlan;

/// Deprecated name of [`crate::q15::StepState`].
#[cfg(feature = "q15")]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::StepState")]
pub type Q15StepState = crate::q15::StepState;

/// Deprecated name of [`crate::q15::OwnedBluestein`].
#[cfg(all(feature = "alloc", feature = "q15"))]
#[deprecated(since = "0.1.0", note = "use rtfft::q15::OwnedBluestein")]
pub type OwnedQ15Bluestein = crate::q15::OwnedBluestein;
