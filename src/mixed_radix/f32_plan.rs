// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public `f32` mixed-radix (`N = 2^a * 3^b * 5^c`) complex and real FFT plans (`feature = "f32"`).

use crate::backend::Backend;
use crate::error::FftError;
use crate::mixed_radix::FloatFactorPlan;
use crate::mixed_radix::f32_ct::{
    init_twiddle_buf_f32, mixed_ct_large_f32_simd, mixed_ct_other_f32_simd, mixed_ct_small_f32_simd,
};
use crate::mixed_radix::f32_scalar::mixed_cfft_f32_scalar_in_place;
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
pub(super) fn run_cfft_f32_opt(
    backend: Backend,
    plan: &FloatFactorPlan,
    in_src: Option<(&[f32], &[f32])>,
    re: &mut [f32],
    im: &mut [f32],
    scr_re: &mut [f32],
    scr_im: &mut [f32],
    tw_buf: Option<&[f32]>,
    inv: bool,
) {
    if backend.is_scalar() {
        if let Some((ir, ii)) = in_src {
            re.copy_from_slice(ir);
            im.copy_from_slice(ii);
        }
        mixed_cfft_f32_scalar_in_place(&plan.factor_plan, re, im, scr_re, scr_im, inv);
    } else {
        let use_w8 = backend.is_avx2_wide();
        let (in_re, in_im) = match in_src {
            Some((ir, ii)) => (Some(ir), Some(ii)),
            None => (None, None),
        };
        backend.dispatch(MixedCtF32Kernel {
            use_w8,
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
struct MixedCtF32Kernel<'a> {
    use_w8: bool,
    plan: &'a FloatFactorPlan,
    in_re: Option<&'a [f32]>,
    in_im: Option<&'a [f32]>,
    re: &'a mut [f32],
    im: &'a mut [f32],
    scr_re: &'a mut [f32],
    scr_im: &'a mut [f32],
    tw_buf: Option<&'a [f32]>,
    inv: bool,
}

impl Kernel for MixedCtF32Kernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        let Self {
            use_w8,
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
        if plan.odd_len >= 3 && (16..=8192).contains(&plan.pow2_len) {
            mixed_ct_large_f32_simd(
                isa, use_w8, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, inv,
            );
        } else if plan.odd_len >= 3 && (plan.pow2_len == 4 || plan.pow2_len == 8) {
            mixed_ct_small_f32_simd(isa, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, inv);
        } else {
            mixed_ct_other_f32_simd(
                isa, use_w8, plan, in_re, in_im, re, im, scr_re, scr_im, tw_buf, inv,
            );
        }
    }
}

#[inline]
fn exec_in_place(
    backend: Backend,
    plan: &FloatFactorPlan,
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    tw_buf: Option<&[f32]>,
    inv: bool,
) -> Result<(), FftError> {
    let n = plan.len;
    check_buf(re.len(), n)?;
    check_buf(im.len(), n)?;
    check_scratch(scratch.len(), 2 * n)?;
    let (scr_re, scr_im) = scratch[..2 * n].split_at_mut(n);
    run_cfft_f32_opt(backend, plan, None, re, im, scr_re, scr_im, tw_buf, inv);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn exec_out_of_place(
    backend: Backend,
    plan: &FloatFactorPlan,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    tw_buf: Option<&[f32]>,
    inv: bool,
) -> Result<(), FftError> {
    let n = plan.len;
    check_buf(in_re.len(), n)?;
    check_buf(in_im.len(), n)?;
    check_buf(out_re.len(), n)?;
    check_buf(out_im.len(), n)?;
    check_scratch(scratch.len(), 2 * n)?;
    let (scr_re, scr_im) = scratch[..2 * n].split_at_mut(n);
    run_cfft_f32_opt(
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

/// Allocation-free `f32` mixed-radix split-complex FFT plan (`N = 2^a * 3^b * 5^c`).
#[derive(Clone, Copy, Debug)]
pub struct MixedCfftF32Plan {
    plan: FloatFactorPlan,
    backend: Backend,
}

impl MixedCfftF32Plan {
    /// Creates a `MixedCfftF32Plan` using [`Backend::auto`].
    #[inline]
    pub fn new(n: usize) -> Result<Self, FftError> {
        Self::with_backend(n, Backend::auto())
    }

    /// Creates a `MixedCfftF32Plan` with an explicit [`Backend`].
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

    /// Required `&mut [f32]` scratch length (`2 * N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.plan.len
    }

    /// Required `&mut [f32]` length for caller-owned twiddle precomputation via
    /// [`Self::init_twiddle_buf`] and [`Self::with_twiddle_buf`].
    #[must_use]
    #[inline]
    pub const fn twiddle_buf_len(&self) -> usize {
        self.plan.twiddle_buf_len()
    }

    /// Precomputes all odd-stage and Cooley-Tukey cross twiddles into a caller-owned `buf`
    /// (`buf.len() >= self.twiddle_buf_len()`, zero heap allocation).
    pub fn init_twiddle_buf(&self, buf: &mut [f32]) -> Result<(), FftError> {
        let req = self.twiddle_buf_len();
        check_min_buf(buf.len(), req)?;
        init_twiddle_buf_f32(&self.plan, &mut buf[..req]);
        Ok(())
    }

    /// Binds a caller-owned twiddle buffer initialized via [`Self::init_twiddle_buf`].
    #[inline]
    pub fn with_twiddle_buf<'a>(
        &self,
        buf: &'a [f32],
    ) -> Result<MixedCfftF32WithTwiddles<'a>, FftError> {
        let req = self.twiddle_buf_len();
        check_min_buf(buf.len(), req)?;
        Ok(MixedCfftF32WithTwiddles {
            plan: self.plan,
            backend: self.backend,
            tw: &buf[..req],
        })
    }

    /// Forward unnormalized complex FFT in-place.
    pub fn forward_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        exec_in_place(self.backend, &self.plan, re, im, scratch, None, false)
    }

    /// Inverse normalized (`1 / N`) complex FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        exec_in_place(self.backend, &self.plan, re, im, scratch, None, true)
    }

    /// Out-of-place forward unnormalized complex FFT.
    pub fn forward(
        &self,
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        scratch: &mut [f32],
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
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        scratch: &mut [f32],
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

/// [`MixedCfftF32Plan`] bound to a caller-owned precomputed twiddle slice (`#![no_std]`,
/// zero heap allocation).
#[derive(Clone, Copy, Debug)]
pub struct MixedCfftF32WithTwiddles<'a> {
    plan: FloatFactorPlan,
    backend: Backend,
    tw: &'a [f32],
}

impl MixedCfftF32WithTwiddles<'_> {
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

    /// Required `&mut [f32]` scratch length (`2 * N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.plan.len
    }

    /// Forward unnormalized complex FFT in-place.
    pub fn forward_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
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
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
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
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        scratch: &mut [f32],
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
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        scratch: &mut [f32],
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
