// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Allocation-free `f64` Bluestein arbitrary-length complex FFT plan (`feature = "f64"`).

use crate::backend::Backend;
use crate::bluestein::simd_ops::{
    BluesteinCfft, bluestein_simd_exec, post_chirp_scalar, pre_chirp_scalar, spectral_mul_scalar,
};
use crate::bluestein::{bluestein_conv_len, chirp_phase_num};
use crate::error::FftError;
use crate::f64_fft::{CfftF64Plan, cfft_f64_ip_scalar, cfft_f64_ip_simd_body};
use crate::mixed_radix::trig_float::twiddle_f64_rational;
use crate::simd::prelude::*;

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

/// Allocation-free `f64` Bluestein arbitrary-length split-complex FFT plan (`N = 2..=524,288`).
///
/// Achieves `SNR > 275 dB` against 50-digit `mpmath` golden vectors and Parseval `< 1e-13`.
#[derive(Clone, Copy, Debug)]
pub struct BluesteinF64Plan {
    len: usize,
    conv_len: usize,
    cfft: CfftF64Plan,
}

impl BluesteinF64Plan {
    /// Creates a `BluesteinF64Plan` using [`Backend::auto`].
    #[inline]
    pub fn new(n: usize) -> Result<Self, FftError> {
        Self::with_backend(n, Backend::auto())
    }

    /// Creates a `BluesteinF64Plan` with an explicit [`Backend`].
    #[inline]
    pub fn with_backend(n: usize, backend: Backend) -> Result<Self, FftError> {
        let Some(conv_len) = bluestein_conv_len(n) else {
            return Err(FftError::UnsupportedSize { size: n });
        };
        let cfft = CfftF64Plan::with_backend(conv_len, backend)?;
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

    /// Required `plan_buf` length in `f64` elements (`2 * (N + L)`).
    #[must_use]
    #[inline]
    pub const fn plan_len(&self) -> usize {
        2 * (self.len + self.conv_len)
    }

    /// Required `scratch` length in `f64` elements (`2 * L + cfft.scratch_len()`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.conv_len + self.cfft.scratch_len()
    }

    /// Populates `plan_buf` with the exact quadratic chirp sequence and precomputed filter
    /// spectrum `FFT_L(b)`. Must be called once before transform execution.
    pub fn init_plan_buf(&self, plan_buf: &mut [f64], scratch: &mut [f64]) -> Result<(), FftError> {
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
            let (wr, wi) = twiddle_f64_rational(num, two_n);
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
        re: &mut [f64],
        im: &mut [f64],
        plan_buf: &[f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_in_place::<false>(re, im, plan_buf, scratch)
    }

    /// Inverse normalized (`1 / N`) Bluestein complex FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        plan_buf: &[f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_in_place::<true>(re, im, plan_buf, scratch)
    }

    fn run_in_place<const INV: bool>(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        plan_buf: &[f64],
        scratch: &mut [f64],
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
        let scale = 1.0f64 / (n as f64);

        let backend = self.cfft.backend();
        if !backend.is_simd() {
            pre_chirp_scalar::<f64, INV>(re, im, w_re, w_im, a_re, a_im);
            cfft_f64_ip_scalar::<false>(a_re, a_im, cfft_scr, l);
            spectral_mul_scalar(a_re, a_im, b_re, b_im);
            cfft_f64_ip_scalar::<true>(a_re, a_im, cfft_scr, l);
            post_chirp_scalar::<f64, INV>(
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
            backend.dispatch(BluesteinF64Kernel::<INV> {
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
            });
        }
        Ok(())
    }

    /// Out-of-place forward unnormalized Bluestein complex FFT.
    pub fn forward(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        plan_buf: &[f64],
        scratch: &mut [f64],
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
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        plan_buf: &[f64],
        scratch: &mut [f64],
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

struct F64BluesteinCfft;

impl<I: Isa> BluesteinCfft<I, f64> for F64BluesteinCfft {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn exec_ip<const INV: bool>(
        isa: I,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
        l: usize,
    ) {
        cfft_f64_ip_simd_body::<I, INV>(isa, re, im, scratch, l);
    }
}

/// Bluestein chirp-z pipeline on the dispatched instruction set.
struct BluesteinF64Kernel<'a, const INV: bool> {
    re: &'a mut [f64],
    im: &'a mut [f64],
    w_re: &'a [f64],
    w_im: &'a [f64],
    b_re: &'a [f64],
    b_im: &'a [f64],
    a_re: &'a mut [f64],
    a_im: &'a mut [f64],
    cfft_scr: &'a mut [f64],
    scale: f64,
}

impl<const INV: bool> Kernel for BluesteinF64Kernel<'_, INV> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        let s = self;
        bluestein_f64_simd::<I, INV>(
            isa, s.re, s.im, s.w_re, s.w_im, s.b_re, s.b_im, s.a_re, s.a_im, s.cfft_scr, s.scale,
            -s.scale,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn bluestein_f64_simd<I: Isa, const INV: bool>(
    isa: I,
    re: &mut [f64],
    im: &mut [f64],
    w_re: &[f64],
    w_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    a_re: &mut [f64],
    a_im: &mut [f64],
    cfft_scr: &mut [f64],
    scale: f64,
    neg_scale: f64,
) {
    isa.vectorize(
        #[cfg_attr(not(debug_assertions), inline(always))]
        || match I::F64::LANES {
            8 => bluestein_simd_exec::<I, I::F64x8, f64, F64BluesteinCfft, 8, INV>(
                isa, re, im, w_re, w_im, b_re, b_im, a_re, a_im, cfft_scr, scale, neg_scale,
            ),
            4 => bluestein_simd_exec::<I, I::F64x4, f64, F64BluesteinCfft, 4, INV>(
                isa, re, im, w_re, w_im, b_re, b_im, a_re, a_im, cfft_scr, scale, neg_scale,
            ),
            _ => bluestein_simd_exec::<I, I::F64x2, f64, F64BluesteinCfft, 2, INV>(
                isa, re, im, w_re, w_im, b_re, b_im, a_re, a_im, cfft_scr, scale, neg_scale,
            ),
        },
    )
}
