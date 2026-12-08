// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! The 40 deprecated `0.1.0` names still resolve, at the crate root, in `rtfft::compat` and at
//! the `rtfft::q31` / `rtfft::q15` module paths of `0.1.0`, to exactly the canonical plan types.
#![allow(deprecated)]

#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
use core::any::TypeId;

#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
fn same<A: 'static, B: 'static>() -> bool {
    TypeId::of::<A>() == TypeId::of::<B>()
}

#[cfg(feature = "f32")]
#[test]
fn f32_aliases_are_canonical() {
    assert!(same::<rtfft::RtFftPlan, rtfft::f32::RfftPlan>());
    assert!(same::<rtfft::compat::RtFftPlan, rtfft::f32::RfftPlan>());
    assert!(same::<rtfft::CfftF32Plan, rtfft::f32::CfftPlan>());
    assert!(same::<rtfft::compat::CfftF32Plan, rtfft::f32::CfftPlan>());
    assert!(same::<rtfft::MixedRfftF32Plan, rtfft::f32::MixedRfftPlan>());
    assert!(same::<
        rtfft::compat::MixedRfftF32Plan,
        rtfft::f32::MixedRfftPlan,
    >());
    assert!(same::<rtfft::MixedCfftF32Plan, rtfft::f32::MixedCfftPlan>());
    assert!(same::<
        rtfft::compat::MixedCfftF32Plan,
        rtfft::f32::MixedCfftPlan,
    >());
    assert!(same::<
        rtfft::MixedCfftF32WithTwiddles<'static>,
        rtfft::f32::MixedCfftWithTwiddles<'static>,
    >());
    assert!(same::<
        rtfft::compat::MixedCfftF32WithTwiddles<'static>,
        rtfft::f32::MixedCfftWithTwiddles<'static>,
    >());
    assert!(same::<rtfft::BluesteinF32Plan, rtfft::f32::BluesteinPlan>());
    assert!(same::<
        rtfft::compat::BluesteinF32Plan,
        rtfft::f32::BluesteinPlan,
    >());
    assert!(same::<rtfft::Fft2dF32Plan, rtfft::f32::Fft2dPlan>());
    assert!(same::<rtfft::compat::Fft2dF32Plan, rtfft::f32::Fft2dPlan>());
    assert!(same::<rtfft::Rfft2dF32Plan, rtfft::f32::Rfft2dPlan>());
    assert!(same::<rtfft::compat::Rfft2dF32Plan, rtfft::f32::Rfft2dPlan>());
    assert!(same::<rtfft::Fft3dF32Plan, rtfft::f32::Fft3dPlan>());
    assert!(same::<rtfft::compat::Fft3dF32Plan, rtfft::f32::Fft3dPlan>());
    assert!(same::<rtfft::Rfft3dF32Plan, rtfft::f32::Rfft3dPlan>());
    assert!(same::<rtfft::compat::Rfft3dF32Plan, rtfft::f32::Rfft3dPlan>());
}

#[cfg(all(feature = "alloc", feature = "f32"))]
#[test]
fn f32_owned_aliases_are_canonical() {
    assert!(same::<rtfft::OwnedBluesteinF32, rtfft::f32::OwnedBluestein>());
    assert!(same::<
        rtfft::compat::OwnedBluesteinF32,
        rtfft::f32::OwnedBluestein,
    >());
}

#[cfg(feature = "f64")]
#[test]
fn f64_aliases_are_canonical() {
    assert!(same::<rtfft::RtFftF64Plan, rtfft::f64::RfftPlan>());
    assert!(same::<rtfft::compat::RtFftF64Plan, rtfft::f64::RfftPlan>());
    assert!(same::<rtfft::CfftF64Plan, rtfft::f64::CfftPlan>());
    assert!(same::<rtfft::compat::CfftF64Plan, rtfft::f64::CfftPlan>());
    assert!(same::<rtfft::MixedRfftF64Plan, rtfft::f64::MixedRfftPlan>());
    assert!(same::<
        rtfft::compat::MixedRfftF64Plan,
        rtfft::f64::MixedRfftPlan,
    >());
    assert!(same::<rtfft::MixedCfftF64Plan, rtfft::f64::MixedCfftPlan>());
    assert!(same::<
        rtfft::compat::MixedCfftF64Plan,
        rtfft::f64::MixedCfftPlan,
    >());
    assert!(same::<
        rtfft::MixedCfftF64WithTwiddles<'static>,
        rtfft::f64::MixedCfftWithTwiddles<'static>,
    >());
    assert!(same::<
        rtfft::compat::MixedCfftF64WithTwiddles<'static>,
        rtfft::f64::MixedCfftWithTwiddles<'static>,
    >());
    assert!(same::<rtfft::BluesteinF64Plan, rtfft::f64::BluesteinPlan>());
    assert!(same::<
        rtfft::compat::BluesteinF64Plan,
        rtfft::f64::BluesteinPlan,
    >());
    assert!(same::<rtfft::Fft2dF64Plan, rtfft::f64::Fft2dPlan>());
    assert!(same::<rtfft::compat::Fft2dF64Plan, rtfft::f64::Fft2dPlan>());
    assert!(same::<rtfft::Rfft2dF64Plan, rtfft::f64::Rfft2dPlan>());
    assert!(same::<rtfft::compat::Rfft2dF64Plan, rtfft::f64::Rfft2dPlan>());
    assert!(same::<rtfft::Fft3dF64Plan, rtfft::f64::Fft3dPlan>());
    assert!(same::<rtfft::compat::Fft3dF64Plan, rtfft::f64::Fft3dPlan>());
    assert!(same::<rtfft::Rfft3dF64Plan, rtfft::f64::Rfft3dPlan>());
    assert!(same::<rtfft::compat::Rfft3dF64Plan, rtfft::f64::Rfft3dPlan>());
}

#[cfg(all(feature = "alloc", feature = "f64"))]
#[test]
fn f64_owned_aliases_are_canonical() {
    assert!(same::<rtfft::OwnedBluesteinF64, rtfft::f64::OwnedBluestein>());
    assert!(same::<
        rtfft::compat::OwnedBluesteinF64,
        rtfft::f64::OwnedBluestein,
    >());
}

#[cfg(feature = "q31")]
#[test]
fn q31_aliases_are_canonical() {
    assert!(same::<rtfft::Q31FftPlan, rtfft::q31::RfftPlan>());
    assert!(same::<rtfft::compat::Q31FftPlan, rtfft::q31::RfftPlan>());
    assert!(same::<rtfft::Q31CfftPlan, rtfft::q31::CfftPlan>());
    assert!(same::<rtfft::compat::Q31CfftPlan, rtfft::q31::CfftPlan>());
    assert!(same::<rtfft::Q31MixedRfftPlan, rtfft::q31::MixedRfftPlan>());
    assert!(same::<
        rtfft::compat::Q31MixedRfftPlan,
        rtfft::q31::MixedRfftPlan,
    >());
    assert!(same::<rtfft::Q31MixedCfftPlan, rtfft::q31::MixedCfftPlan>());
    assert!(same::<
        rtfft::compat::Q31MixedCfftPlan,
        rtfft::q31::MixedCfftPlan,
    >());
    assert!(same::<rtfft::Q31BluesteinPlan, rtfft::q31::BluesteinPlan>());
    assert!(same::<
        rtfft::compat::Q31BluesteinPlan,
        rtfft::q31::BluesteinPlan,
    >());
    assert!(same::<rtfft::Q31Fft2dPlan, rtfft::q31::Fft2dPlan>());
    assert!(same::<rtfft::compat::Q31Fft2dPlan, rtfft::q31::Fft2dPlan>());
    assert!(same::<rtfft::Q31Fft3dPlan, rtfft::q31::Fft3dPlan>());
    assert!(same::<rtfft::compat::Q31Fft3dPlan, rtfft::q31::Fft3dPlan>());
    assert!(same::<rtfft::Q31StepState, rtfft::q31::StepState>());
    assert!(same::<rtfft::compat::Q31StepState, rtfft::q31::StepState>());
}

#[cfg(all(feature = "alloc", feature = "q31"))]
#[test]
fn q31_owned_aliases_are_canonical() {
    assert!(same::<rtfft::OwnedQ31Bluestein, rtfft::q31::OwnedBluestein>());
    assert!(same::<
        rtfft::compat::OwnedQ31Bluestein,
        rtfft::q31::OwnedBluestein,
    >());
}

#[cfg(feature = "q15")]
#[test]
fn q15_aliases_are_canonical() {
    assert!(same::<rtfft::Q15FftPlan, rtfft::q15::RfftPlan>());
    assert!(same::<rtfft::compat::Q15FftPlan, rtfft::q15::RfftPlan>());
    assert!(same::<rtfft::Q15CfftPlan, rtfft::q15::CfftPlan>());
    assert!(same::<rtfft::compat::Q15CfftPlan, rtfft::q15::CfftPlan>());
    assert!(same::<rtfft::Q15MixedRfftPlan, rtfft::q15::MixedRfftPlan>());
    assert!(same::<
        rtfft::compat::Q15MixedRfftPlan,
        rtfft::q15::MixedRfftPlan,
    >());
    assert!(same::<rtfft::Q15MixedCfftPlan, rtfft::q15::MixedCfftPlan>());
    assert!(same::<
        rtfft::compat::Q15MixedCfftPlan,
        rtfft::q15::MixedCfftPlan,
    >());
    assert!(same::<rtfft::Q15BluesteinPlan, rtfft::q15::BluesteinPlan>());
    assert!(same::<
        rtfft::compat::Q15BluesteinPlan,
        rtfft::q15::BluesteinPlan,
    >());
    assert!(same::<rtfft::Q15Fft2dPlan, rtfft::q15::Fft2dPlan>());
    assert!(same::<rtfft::compat::Q15Fft2dPlan, rtfft::q15::Fft2dPlan>());
    assert!(same::<rtfft::Q15Fft3dPlan, rtfft::q15::Fft3dPlan>());
    assert!(same::<rtfft::compat::Q15Fft3dPlan, rtfft::q15::Fft3dPlan>());
    assert!(same::<rtfft::Q15StepState, rtfft::q15::StepState>());
    assert!(same::<rtfft::compat::Q15StepState, rtfft::q15::StepState>());
}

#[cfg(all(feature = "alloc", feature = "q15"))]
#[test]
fn q15_owned_aliases_are_canonical() {
    assert!(same::<rtfft::OwnedQ15Bluestein, rtfft::q15::OwnedBluestein>());
    assert!(same::<
        rtfft::compat::OwnedQ15Bluestein,
        rtfft::q15::OwnedBluestein,
    >());
}

#[cfg(feature = "q31")]
#[test]
fn q31_module_paths_of_0_1_0_still_resolve() {
    assert!(same::<rtfft::q31::Q31FftPlan, rtfft::q31::RfftPlan>());
    assert!(same::<rtfft::q31::Q31CfftPlan, rtfft::q31::CfftPlan>());
    assert!(same::<rtfft::q31::cfft::Q31CfftPlan, rtfft::q31::CfftPlan>());
    assert!(same::<rtfft::q31::Q31StepState, rtfft::q31::StepState>());
    assert!(same::<rtfft::q31::Q31StagedFftState, rtfft::q31::StepState>());
    assert!(same::<rtfft::q31::Q31FftState, rtfft::q31::StepState>());
    assert_eq!(
        rtfft::q31::cfft::MAX_CFFT_Q31_SIZE,
        rtfft::q31::MAX_CFFT_Q31_SIZE
    );
    let plan = rtfft::q31::Q31FftPlan::new(rtfft::FftSize::N64).unwrap();
    assert_eq!(plan.size(), rtfft::FftSize::N64);
    let _state = rtfft::q31::Q31StepState::new();
}

#[cfg(feature = "q15")]
#[test]
fn q15_module_paths_of_0_1_0_still_resolve() {
    assert!(same::<rtfft::q15::Q15FftPlan, rtfft::q15::RfftPlan>());
    assert!(same::<rtfft::q15::Q15CfftPlan, rtfft::q15::CfftPlan>());
    assert!(same::<rtfft::q15::cfft::Q15CfftPlan, rtfft::q15::CfftPlan>());
    assert!(same::<rtfft::q15::Q15StepState, rtfft::q15::StepState>());
    assert!(same::<rtfft::q15::Q15StagedFftState, rtfft::q15::StepState>());
    assert_eq!(
        rtfft::q15::cfft::MAX_CFFT_Q15_SIZE,
        rtfft::q15::MAX_CFFT_Q15_SIZE
    );
    let plan = rtfft::q15::Q15FftPlan::new(rtfft::FftSize::N64).unwrap();
    assert_eq!(plan.size(), rtfft::FftSize::N64);
    let _state = rtfft::q15::Q15StepState::new();
}

#[cfg(feature = "f32")]
#[test]
fn f32_root_defaults_are_the_f32_domain() {
    assert!(same::<rtfft::RfftPlan, rtfft::f32::RfftPlan>());
    assert!(same::<rtfft::CfftPlan, rtfft::f32::CfftPlan>());
    assert!(same::<
        rtfft::MixedCfftWithTwiddles<'static>,
        rtfft::f32::MixedCfftWithTwiddles<'static>,
    >());
    assert!(same::<rtfft::RtFft, rtfft::f32::RtFft>());
    let legacy = rtfft::RtFftPlan::with_backend(rtfft::FftSize::N64, rtfft::Backend::scalar());
    let canonical = rtfft::RfftPlan::with_backend(rtfft::FftSize::N64, rtfft::Backend::scalar());
    let x: [f32; 64] = core::array::from_fn(|i| (i as f32 * 0.37).sin());
    let (mut ra, mut ia, mut rb, mut ib) = ([0f32; 33], [0f32; 33], [0f32; 33], [0f32; 33]);
    let mut sc = [0f32; 64];
    legacy.forward(&x, &mut ra, &mut ia, &mut sc).unwrap();
    canonical.forward(&x, &mut rb, &mut ib, &mut sc).unwrap();
    assert_eq!(
        (ra.map(f32::to_bits), ia.map(f32::to_bits)),
        (rb.map(f32::to_bits), ib.map(f32::to_bits))
    );
}
