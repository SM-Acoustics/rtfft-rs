// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Allocation-free `f32` Bluestein arbitrary-length complex FFT plan (`feature = "f32"`).

use crate::backend::Backend;
use crate::bluestein::simd_ops::{
    bluestein_simd_exec, post_chirp_scalar, pre_chirp_scalar, spectral_mul_scalar,
};
use crate::bluestein::{bluestein_conv_len, chirp_phase_num};
use crate::cfft::{CfftF32Plan, cfft_f32_ip_scalar, cfft_f32_ip_simd_body};
use crate::error::FftError;
use crate::mixed_radix::trig_float::twiddle_f32_rational;
use fearless_simd::{Simd, dispatch, f32x4, f32x8, f32x16, prelude::*};
use fearless_simd_macros::simd;

#[inline]
fn check_buf(actual: usize, expected: usize) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
fn check_scratch(provided: usize, required: usize) -> Result<(), FftError> {
    if provided < required {
        return Err(FftError::ScratchTooSmall { required, provided });
    }
    Ok(())
}

/// Allocation-free `f32` Bluestein arbitrary-length split-complex FFT plan (`N = 2..=524,288`).
///
/// Caller allocates `plan_buf` of length [`Self::plan_len`] once via [`Self::init_plan_buf`],
/// then reuses it across arbitrary forward/inverse transforms with `scratch` of length
/// [`Self::scratch_len`].
#[derive(Clone, Copy, Debug)]
pub struct BluesteinF32Plan {
    len: usize,
    conv_len: usize,
    cfft: CfftF32Plan,
}

impl BluesteinF32Plan {
    /// Creates a `BluesteinF32Plan` using [`Backend::auto`].
    #[inline]
    pub fn new(n: usize) -> Result<Self, FftError> {
        Self::with_backend(n, Backend::auto())
    }

    /// Creates a `BluesteinF32Plan` with an explicit [`Backend`].
    #[inline]
    pub fn with_backend(n: usize, backend: Backend) -> Result<Self, FftError> {
        let Some(conv_len) = bluestein_conv_len(n) else {
            return Err(FftError::UnsupportedSize { size: n });
        };
        let cfft = CfftF32Plan::with_backend(conv_len, backend)?;
        Ok(Self {
            len: n,
            conv_len,
            cfft,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Power-of-two circular convolution length `L >= 2 * N - 1`.
    #[must_use]
    #[inline]
    pub const fn conv_len(&self) -> usize {
        self.conv_len
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.cfft.backend()
    }

    /// Required `plan_buf` length in `f32` elements (`2 * (N + L)`).
    #[must_use]
    #[inline]
    pub const fn plan_len(&self) -> usize {
        2 * (self.len + self.conv_len)
    }

    /// Required `scratch` length in `f32` elements (`2 * L + cfft.scratch_len()`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.conv_len + self.cfft.scratch_len()
    }

    /// Populates `plan_buf` with the exact quadratic chirp sequence and precomputed filter
    /// spectrum `FFT_L(b)`. Must be called once before transform execution.
    pub fn init_plan_buf(&self, plan_buf: &mut [f32], scratch: &mut [f32]) -> Result<(), FftError> {
        let n = self.len;
        let l = self.conv_len;
        check_scratch(plan_buf.len(), self.plan_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (chirp_slice, b_slice) = plan_buf[..2 * (n + l)].split_at_mut(2 * n);
        let (w_re, w_im) = chirp_slice.split_at_mut(n);
        let (b_re, b_im) = b_slice.split_at_mut(l);

        let two_n = (2 * n) as u64;
        for k in 0..n {
            let num = chirp_phase_num(k, n);
            let (wr, wi) = twiddle_f32_rational(num, two_n);
            w_re[k] = wr;
            w_im[k] = wi;
        }

        b_re.fill(0.0);
        b_im.fill(0.0);
        b_re[0] = 1.0;
        for k in 1..n {
            let (br, bi) = (w_re[k], -w_im[k]);
            b_re[k] = br;
            b_im[k] = bi;
            b_re[l - k] = br;
            b_im[l - k] = bi;
        }

        let (_, cfft_scr) = scratch[..self.scratch_len()].split_at_mut(2 * l);
        self.cfft.forward_in_place(b_re, b_im, cfft_scr)
    }

    /// Forward unnormalized Bluestein complex FFT in-place.
    pub fn forward_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        plan_buf: &[f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.run_in_place::<false>(re, im, plan_buf, scratch)
    }

    /// Inverse normalized (`1 / N`) Bluestein complex FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        plan_buf: &[f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.run_in_place::<true>(re, im, plan_buf, scratch)
    }

    fn run_in_place<const INV: bool>(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        plan_buf: &[f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = self.len;
        let l = self.conv_len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(plan_buf.len(), self.plan_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (chirp_slice, b_slice) = plan_buf[..2 * (n + l)].split_at(2 * n);
        let (w_re, w_im) = chirp_slice.split_at(n);
        let (b_re, b_im) = b_slice.split_at(l);

        let (a_buf, cfft_scr) = scratch[..self.scratch_len()].split_at_mut(2 * l);
        let (a_re, a_im) = a_buf.split_at_mut(l);
        let scale = 1.0f32 / (n as f32);

        let backend = self.cfft.backend();
        if backend.is_scalar() || backend.level().is_fallback() {
            pre_chirp_scalar::<f32, INV>(re, im, w_re, w_im, a_re, a_im);
            cfft_f32_ip_scalar::<false>(a_re, a_im, cfft_scr, l);
            spectral_mul_scalar(a_re, a_im, b_re, b_im);
            cfft_f32_ip_scalar::<true>(a_re, a_im, cfft_scr, l);
            post_chirp_scalar::<f32, INV>(
                &a_re[..n],
                &a_im[..n],
                w_re,
                w_im,
                re,
                im,
                scale,
                -scale,
            );
        } else {
            dispatch!(
                backend.level(),
                simd => bluestein_f32_simd::<_, INV>(
                    simd, re, im, w_re, w_im, b_re, b_im, a_re, a_im, cfft_scr, scale, -scale
                )
            );
        }
        Ok(())
    }

    /// Out-of-place forward unnormalized Bluestein complex FFT.
    pub fn forward(
        &self,
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        plan_buf: &[f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = self.len;
        check_buf(in_re.len(), n)?;
        check_buf(in_im.len(), n)?;
        check_buf(out_re.len(), n)?;
        check_buf(out_im.len(), n)?;
        out_re.copy_from_slice(in_re);
        out_im.copy_from_slice(in_im);
        self.forward_in_place(out_re, out_im, plan_buf, scratch)
    }

    /// Out-of-place inverse normalized (`1 / N`) Bluestein complex FFT.
    pub fn inverse(
        &self,
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        plan_buf: &[f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let n = self.len;
        check_buf(in_re.len(), n)?;
        check_buf(in_im.len(), n)?;
        check_buf(out_re.len(), n)?;
        check_buf(out_im.len(), n)?;
        out_re.copy_from_slice(in_re);
        out_im.copy_from_slice(in_im);
        self.inverse_in_place(out_re, out_im, plan_buf, scratch)
    }
}

#[allow(clippy::too_many_arguments)]
#[simd]
fn bluestein_f32_simd<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    w_re: &[f32],
    w_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    a_re: &mut [f32],
    a_im: &mut [f32],
    cfft_scr: &mut [f32],
    scale: f32,
    neg_scale: f32,
) {
    match S::f32s::LEN {
        16 => bluestein_simd_exec::<S, f32x16<S>, f32, 16, INV>(
            simd,
            re,
            im,
            w_re,
            w_im,
            b_re,
            b_im,
            a_re,
            a_im,
            cfft_scr,
            scale,
            neg_scale,
            cfft_f32_ip_simd_body::<S, false>,
            cfft_f32_ip_simd_body::<S, true>,
        ),
        8 => bluestein_simd_exec::<S, f32x8<S>, f32, 8, INV>(
            simd,
            re,
            im,
            w_re,
            w_im,
            b_re,
            b_im,
            a_re,
            a_im,
            cfft_scr,
            scale,
            neg_scale,
            cfft_f32_ip_simd_body::<S, false>,
            cfft_f32_ip_simd_body::<S, true>,
        ),
        _ => bluestein_simd_exec::<S, f32x4<S>, f32, 4, INV>(
            simd,
            re,
            im,
            w_re,
            w_im,
            b_re,
            b_im,
            a_re,
            a_im,
            cfft_scr,
            scale,
            neg_scale,
            cfft_f32_ip_simd_body::<S, false>,
            cfft_f32_ip_simd_body::<S, true>,
        ),
    }
}
