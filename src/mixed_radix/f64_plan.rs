// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public `f64` mixed-radix (`N = 2^a * 3^b * 5^c`) complex FFT plans (`feature = "f64"`).

use crate::backend::Backend;
use crate::error::FftError;
use crate::mixed_radix::FloatFactorPlan;
use crate::mixed_radix::f64_ct::{
    init_twiddle_buf_f64, mixed_ct_large_f64_simd, mixed_ct_other_f64_simd, mixed_ct_small_f64_simd,
};
use crate::mixed_radix::f64_scalar::mixed_cfft_f64_scalar_in_place;
use crate::simd::prelude::*;

#[inline]
pub(super) fn check_buf(actual: usize, expected: usize) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
fn check_min_buf(actual: usize, expected: usize) -> Result<(), FftError> {
    if actual < expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
pub(super) fn check_scratch(provided: usize, required: usize) -> Result<(), FftError> {
    if provided < required {
        return Err(FftError::ScratchTooSmall { required, provided });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn run_cfft_f64_opt(
    backend: Backend,
    plan: &FloatFactorPlan,
    in_src: Option<(&[f64], &[f64])>,
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    tw_buf: Option<&[f64]>,
    inv: bool,
) {
    if backend.is_scalar() {
        if let Some((ir, ii)) = in_src {
            re.copy_from_slice(ir);
            im.copy_from_slice(ii);
        }
        mixed_cfft_f64_scalar_in_place(&plan.factor_plan, re, im, scr_re, scr_im, inv);
    } else {
        let (in_re, in_im) = match in_src {
            Some((ir, ii)) => (Some(ir), Some(ii)),
            None => (None, None),
        };
        backend.dispatch(MixedCtF64Kernel {
            plan,
            in_re,
            in_im,
            re,
            im,
            scr_re,
            scr_im,
            tw_buf,
            inv,
        });
    }
}

/// Mixed-radix Cooley-Tukey pipeline on the dispatched instruction set.
struct MixedCtF64Kernel<'a> {
    plan: &'a FloatFactorPlan,
    in_re: Option<&'a [f64]>,
    in_im: Option<&'a [f64]>,
    re: &'a mut [f64],
    im: &'a mut [f64],
    scr_re: &'a mut [f64],
    scr_im: &'a mut [f64],
    tw_buf: Option<&'a [f64]>,
    inv: bool,
}

impl Kernel for MixedCtF64Kernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        let Self {
            plan,
            in_re,
            in_im,
            re,
            im,
            scr_re,
            scr_im,
            tw_buf,
            inv,
        } = self;
        if plan.odd_len >= 3 && (16..=16384).contains(&plan.pow2_len) {
            mixed_ct_large_f64_simd(isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, inv);
        } else if plan.odd_len >= 3 && (2..=8).contains(&plan.pow2_len) {
            mixed_ct_small_f64_simd(isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, inv);
        } else {
            mixed_ct_other_f64_simd(isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, inv);
        }
    }
}

#[inline]
fn exec_in_place(
    backend: Backend,
    plan: &FloatFactorPlan,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    tw_buf: Option<&[f64]>,
    inv: bool,
) -> Result<(), FftError> {
    let n = plan.len;
    check_buf(re.len(), n)?;
    check_buf(im.len(), n)?;
    check_scratch(scratch.len(), 2 * n)?;
    let (scr_re, scr_im) = scratch[..2 * n].split_at_mut(n);
    run_cfft_f64_opt(backend, plan, None, re, im, scr_re, scr_im, tw_buf, inv);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn exec_out_of_place(
    backend: Backend,
    plan: &FloatFactorPlan,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    tw_buf: Option<&[f64]>,
    inv: bool,
) -> Result<(), FftError> {
    let n = plan.len;
    check_buf(in_re.len(), n)?;
    check_buf(in_im.len(), n)?;
    check_buf(out_re.len(), n)?;
    check_buf(out_im.len(), n)?;
    check_scratch(scratch.len(), 2 * n)?;
    let (scr_re, scr_im) = scratch[..2 * n].split_at_mut(n);
    run_cfft_f64_opt(
        backend,
        plan,
        Some((in_re, in_im)),
        out_re,
        out_im,
        scr_re,
        scr_im,
        tw_buf,
        inv,
    );
    Ok(())
}

/// Allocation-free `f64` mixed-radix split-complex FFT plan (`N = 2^a * 3^b * 5^c`).
#[derive(Clone, Copy, Debug)]
pub struct MixedCfftF64Plan {
    plan: FloatFactorPlan,
    backend: Backend,
}

impl MixedCfftF64Plan {
    /// Creates a `MixedCfftF64Plan` using [`Backend::auto`].
    #[inline]
    pub fn new(n: usize) -> Result<Self, FftError> {
        Self::with_backend(n, Backend::auto())
    }

    /// Creates a `MixedCfftF64Plan` with an explicit [`Backend`].
    #[inline]
    pub const fn with_backend(n: usize, backend: Backend) -> Result<Self, FftError> {
        match FloatFactorPlan::new(n) {
            Some(plan) => Ok(Self { plan, backend }),
            None => Err(FftError::UnsupportedSize { size: n }),
        }
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.plan.len
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.backend
    }

    /// Required `&mut [f64]` scratch length (`2 * N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.plan.len
    }

    /// Required `&mut [f64]` length for caller-owned twiddle precomputation via
    /// [`Self::init_twiddle_buf`] and [`Self::with_twiddle_buf`].
    #[must_use]
    #[inline]
    pub const fn twiddle_buf_len(&self) -> usize {
        self.plan.twiddle_buf_len()
    }

    /// Precomputes all odd-stage and Cooley-Tukey cross twiddles into a caller-owned `buf`
    /// (`buf.len() >= self.twiddle_buf_len()`, zero heap allocation).
    pub fn init_twiddle_buf(&self, buf: &mut [f64]) -> Result<(), FftError> {
        let req = self.twiddle_buf_len();
        check_min_buf(buf.len(), req)?;
        init_twiddle_buf_f64(&self.plan, &mut buf[..req]);
        Ok(())
    }

    /// Binds a caller-owned twiddle buffer initialized via [`Self::init_twiddle_buf`].
    #[inline]
    pub fn with_twiddle_buf<'a>(
        &self,
        buf: &'a [f64],
    ) -> Result<MixedCfftF64WithTwiddles<'a>, FftError> {
        let req = self.twiddle_buf_len();
        check_min_buf(buf.len(), req)?;
        Ok(MixedCfftF64WithTwiddles {
            plan: self.plan,
            backend: self.backend,
            tw: &buf[..req],
        })
    }

    /// Forward unnormalized complex FFT in-place.
    pub fn forward_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        exec_in_place(self.backend, &self.plan, re, im, scratch, None, false)
    }

    /// Inverse normalized (`1 / N`) complex FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        exec_in_place(self.backend, &self.plan, re, im, scratch, None, true)
    }

    /// Out-of-place forward unnormalized complex FFT.
    pub fn forward(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        exec_out_of_place(
            self.backend,
            &self.plan,
            in_re,
            in_im,
            out_re,
            out_im,
            scratch,
            None,
            false,
        )
    }

    /// Out-of-place inverse normalized (`1 / N`) complex FFT.
    pub fn inverse(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        exec_out_of_place(
            self.backend,
            &self.plan,
            in_re,
            in_im,
            out_re,
            out_im,
            scratch,
            None,
            true,
        )
    }
}

/// [`MixedCfftF64Plan`] bound to a caller-owned precomputed twiddle slice (`#![no_std]`,
/// zero heap allocation).
#[derive(Clone, Copy, Debug)]
pub struct MixedCfftF64WithTwiddles<'a> {
    plan: FloatFactorPlan,
    backend: Backend,
    tw: &'a [f64],
}

impl MixedCfftF64WithTwiddles<'_> {
    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.plan.len
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.backend
    }

    /// Required `&mut [f64]` scratch length (`2 * N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.plan.len
    }

    /// Forward unnormalized complex FFT in-place.
    pub fn forward_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        exec_in_place(
            self.backend,
            &self.plan,
            re,
            im,
            scratch,
            Some(self.tw),
            false,
        )
    }

    /// Inverse normalized (`1 / N`) complex FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        exec_in_place(
            self.backend,
            &self.plan,
            re,
            im,
            scratch,
            Some(self.tw),
            true,
        )
    }

    /// Out-of-place forward unnormalized complex FFT.
    pub fn forward(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        exec_out_of_place(
            self.backend,
            &self.plan,
            in_re,
            in_im,
            out_re,
            out_im,
            scratch,
            Some(self.tw),
            false,
        )
    }

    /// Out-of-place inverse normalized (`1 / N`) complex FFT.
    pub fn inverse(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        exec_out_of_place(
            self.backend,
            &self.plan,
            in_re,
            in_im,
            out_re,
            out_im,
            scratch,
            Some(self.tw),
            true,
        )
    }
}
