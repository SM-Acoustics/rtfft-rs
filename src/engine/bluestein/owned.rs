// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Optional heap-owning ergonomic Bluestein wrappers enabled strictly behind `feature = "alloc"`.

#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
use alloc::vec;
#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
use alloc::vec::Vec;

#[cfg(any(feature = "f32", feature = "f64"))]
use crate::dsp::backend::Backend;
#[cfg(feature = "f32")]
use crate::engine::bluestein::BluesteinF32Plan;
#[cfg(feature = "f64")]
use crate::engine::bluestein::BluesteinF64Plan;
#[cfg(feature = "q15")]
use crate::engine::bluestein::Q15BluesteinPlan;
#[cfg(feature = "q31")]
use crate::engine::bluestein::Q31BluesteinPlan;
#[cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
use crate::error::FftError;

/// Ergonomic heap-owning `f32` Bluestein FFT wrapper (`feature = "alloc"` + `"f32"`).
#[cfg(feature = "f32")]
#[derive(Clone, Debug)]
pub struct OwnedBluesteinF32 {
    plan: BluesteinF32Plan,
    plan_buf: Vec<f32>,
    scratch: Vec<f32>,
}

#[cfg(feature = "f32")]
impl OwnedBluesteinF32 {
    /// Allocates and initializes a reusable `f32` Bluestein plan for any `n >= 2`.
    pub fn new(n: usize) -> Result<Self, FftError> {
        Self::with_backend(n, Backend::auto())
    }

    /// Allocates and initializes a reusable `f32` Bluestein plan with an explicit [`Backend`].
    pub fn with_backend(n: usize, backend: Backend) -> Result<Self, FftError> {
        let plan = BluesteinF32Plan::with_backend(n, backend)?;
        let mut plan_buf = vec![0.0f32; plan.plan_len()];
        let mut scratch = vec![0.0f32; plan.scratch_len()];
        plan.init_plan_buf(&mut plan_buf, &mut scratch)?;
        Ok(Self {
            plan,
            plan_buf,
            scratch,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.plan.len()
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Forward unnormalized Bluestein complex FFT in-place.
    pub fn forward_in_place(&mut self, re: &mut [f32], im: &mut [f32]) -> Result<(), FftError> {
        self.plan
            .forward_in_place(re, im, &self.plan_buf, &mut self.scratch)
    }

    /// Inverse normalized (`1 / N`) Bluestein complex FFT in-place.
    pub fn inverse_in_place(&mut self, re: &mut [f32], im: &mut [f32]) -> Result<(), FftError> {
        self.plan
            .inverse_in_place(re, im, &self.plan_buf, &mut self.scratch)
    }
}

/// Ergonomic heap-owning `f64` Bluestein FFT wrapper (`feature = "alloc"` + `"f64"`).
#[cfg(feature = "f64")]
#[derive(Clone, Debug)]
pub struct OwnedBluesteinF64 {
    plan: BluesteinF64Plan,
    plan_buf: Vec<f64>,
    scratch: Vec<f64>,
}

#[cfg(feature = "f64")]
impl OwnedBluesteinF64 {
    /// Allocates and initializes a reusable `f64` Bluestein plan for any `n >= 2`.
    pub fn new(n: usize) -> Result<Self, FftError> {
        Self::with_backend(n, Backend::auto())
    }

    /// Allocates and initializes a reusable `f64` Bluestein plan with an explicit [`Backend`].
    pub fn with_backend(n: usize, backend: Backend) -> Result<Self, FftError> {
        let plan = BluesteinF64Plan::with_backend(n, backend)?;
        let mut plan_buf = vec![0.0f64; plan.plan_len()];
        let mut scratch = vec![0.0f64; plan.scratch_len()];
        plan.init_plan_buf(&mut plan_buf, &mut scratch)?;
        Ok(Self {
            plan,
            plan_buf,
            scratch,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.plan.len()
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Forward unnormalized Bluestein complex FFT in-place.
    pub fn forward_in_place(&mut self, re: &mut [f64], im: &mut [f64]) -> Result<(), FftError> {
        self.plan
            .forward_in_place(re, im, &self.plan_buf, &mut self.scratch)
    }

    /// Inverse normalized (`1 / N`) Bluestein complex FFT in-place.
    pub fn inverse_in_place(&mut self, re: &mut [f64], im: &mut [f64]) -> Result<(), FftError> {
        self.plan
            .inverse_in_place(re, im, &self.plan_buf, &mut self.scratch)
    }
}

/// Ergonomic heap-owning Q1.31 Bluestein FFT wrapper (`feature = "alloc"` + `"q31"`).
#[cfg(feature = "q31")]
#[derive(Clone, Debug)]
pub struct OwnedQ31Bluestein {
    plan: Q31BluesteinPlan,
    plan_buf: Vec<i32>,
    scratch: Vec<i32>,
}

#[cfg(feature = "q31")]
impl OwnedQ31Bluestein {
    /// Allocates and initializes a reusable Q1.31 Bluestein plan for any `n >= 2`.
    pub fn new(n: usize) -> Result<Self, FftError> {
        let plan = Q31BluesteinPlan::new(n)?;
        let mut plan_buf = vec![0i32; plan.plan_len()];
        let mut scratch = vec![0i32; plan.scratch_len()];
        plan.init_plan_buf(&mut plan_buf, &mut scratch)?;
        Ok(Self {
            plan,
            plan_buf,
            scratch,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.plan.len()
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Forward unnormalized Bluestein complex FFT in-place, returning block exponent `exp`.
    pub fn forward_in_place(&mut self, re: &mut [i32], im: &mut [i32]) -> Result<i32, FftError> {
        self.plan
            .forward_in_place(re, im, &self.plan_buf, &mut self.scratch)
    }

    /// Inverse normalized (`1 / N`) Bluestein complex FFT in-place, returning saturation count.
    pub fn inverse_in_place(
        &mut self,
        re: &mut [i32],
        im: &mut [i32],
        exp: i32,
    ) -> Result<u64, FftError> {
        self.plan
            .inverse_in_place(re, im, exp, &self.plan_buf, &mut self.scratch)
    }
}

/// Ergonomic heap-owning Q1.15 Bluestein FFT wrapper (`feature = "alloc"` + `"q15"`).
#[cfg(feature = "q15")]
#[derive(Clone, Debug)]
pub struct OwnedQ15Bluestein {
    plan: Q15BluesteinPlan,
    plan_buf: Vec<i32>,
    scratch: Vec<i32>,
}

#[cfg(feature = "q15")]
impl OwnedQ15Bluestein {
    /// Allocates and initializes a reusable Q1.15 Bluestein plan for any `n >= 2`.
    pub fn new(n: usize) -> Result<Self, FftError> {
        let plan = Q15BluesteinPlan::new(n)?;
        let mut plan_buf = vec![0i32; plan.plan_len()];
        let mut scratch = vec![0i32; plan.scratch_len()];
        plan.init_plan_buf(&mut plan_buf, &mut scratch)?;
        Ok(Self {
            plan,
            plan_buf,
            scratch,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.plan.len()
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Forward unnormalized Bluestein complex FFT in-place, returning block exponent `exp: i8`.
    pub fn forward_in_place(&mut self, re: &mut [i16], im: &mut [i16]) -> Result<i8, FftError> {
        self.plan
            .forward_in_place(re, im, &self.plan_buf, &mut self.scratch)
    }

    /// Inverse normalized (`1 / N`) Bluestein complex FFT in-place, returning saturation count.
    pub fn inverse_in_place(
        &mut self,
        re: &mut [i16],
        im: &mut [i16],
        exp: i8,
    ) -> Result<u64, FftError> {
        self.plan
            .inverse_in_place(re, im, exp, &self.plan_buf, &mut self.scratch)
    }
}
