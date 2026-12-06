// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public `f64` mixed-radix (`N = 2^a * 3^b * 5^c`) complex and real FFT plans (`feature = "f64"`).

use crate::backend::Backend;
use crate::error::FftError;
use crate::mixed_radix::FactorPlan;
use crate::mixed_radix::f64_scalar::mixed_cfft_f64_scalar_in_place;
use crate::mixed_radix::f64_simd::mixed_cfft_f64_simd_in_place;
use crate::mixed_radix::trig_float::twiddle_f64_rational;
use fearless_simd::dispatch;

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

#[inline]
fn run_cfft_f64(
    backend: Backend,
    plan: &FactorPlan,
    re: &mut [f64],
    im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    inv: bool,
) {
    if backend.is_scalar() {
        mixed_cfft_f64_scalar_in_place(plan, re, im, scr_re, scr_im, inv);
    } else {
        dispatch!(backend.level(), simd => {
            mixed_cfft_f64_simd_in_place(simd, plan, re, im, scr_re, scr_im, inv);
        });
    }
}

/// Allocation-free `f64` mixed-radix split-complex FFT plan (`N = 2^a * 3^b * 5^c`).
#[derive(Clone, Copy, Debug)]
pub struct MixedCfftF64Plan {
    plan: FactorPlan,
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
        match FactorPlan::new(n) {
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

    /// Forward unnormalized complex FFT in-place.
    pub fn forward_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.plan.len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(scratch.len(), 2 * n)?;
        let (scr_re, scr_im) = scratch[..2 * n].split_at_mut(n);
        run_cfft_f64(self.backend, &self.plan, re, im, scr_re, scr_im, false);
        Ok(())
    }

    /// Inverse normalized (`1 / N`) complex FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.plan.len;
        check_buf(re.len(), n)?;
        check_buf(im.len(), n)?;
        check_scratch(scratch.len(), 2 * n)?;
        let (scr_re, scr_im) = scratch[..2 * n].split_at_mut(n);
        run_cfft_f64(self.backend, &self.plan, re, im, scr_re, scr_im, true);
        Ok(())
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
        let n = self.plan.len;
        check_buf(in_re.len(), n)?;
        check_buf(in_im.len(), n)?;
        check_buf(out_re.len(), n)?;
        check_buf(out_im.len(), n)?;
        out_re.copy_from_slice(in_re);
        out_im.copy_from_slice(in_im);
        self.forward_in_place(out_re, out_im, scratch)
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
        let n = self.plan.len;
        check_buf(in_re.len(), n)?;
        check_buf(in_im.len(), n)?;
        check_buf(out_re.len(), n)?;
        check_buf(out_im.len(), n)?;
        out_re.copy_from_slice(in_re);
        out_im.copy_from_slice(in_im);
        self.inverse_in_place(out_re, out_im, scratch)
    }
}

/// Allocation-free `f64` mixed-radix real FFT plan (`N = 2^a * 3^b * 5^c`, even or odd `N >= 2`).
#[derive(Clone, Copy, Debug)]
pub struct MixedRfftF64Plan {
    len: usize,
    half_plan: Option<FactorPlan>,
    full_plan: FactorPlan,
    backend: Backend,
}

impl MixedRfftF64Plan {
    /// Creates a `MixedRfftF64Plan` using [`Backend::auto`].
    #[inline]
    pub fn new(n: usize) -> Result<Self, FftError> {
        Self::with_backend(n, Backend::auto())
    }

    /// Creates a `MixedRfftF64Plan` with an explicit [`Backend`].
    #[inline]
    pub const fn with_backend(n: usize, backend: Backend) -> Result<Self, FftError> {
        let Some(full_plan) = FactorPlan::new(n) else {
            return Err(FftError::UnsupportedSize { size: n });
        };
        let half_plan = if n.is_multiple_of(2) && n >= 4 {
            FactorPlan::new(n / 2)
        } else {
            None
        };
        Ok(Self {
            len: n,
            half_plan,
            full_plan,
            backend,
        })
    }

    /// Real signal length `N`.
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

    /// Non-redundant complex bin count `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub const fn bins(&self) -> usize {
        self.len / 2 + 1
    }

    /// Required `&mut [f64]` scratch length (`2 * N` for even `N`, `4 * N` for odd `N`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        if self.half_plan.is_some() {
            2 * self.len
        } else {
            4 * self.len
        }
    }

    /// Forward real-to-complex FFT (`N / 2 + 1` bins; `spec_im[0] == 0`, and for even `N`,
    /// `spec_im[N / 2] == 0`).
    pub fn forward(
        &self,
        time_in: &[f64],
        spec_re: &mut [f64],
        spec_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.len;
        let bins = self.bins();
        check_buf(time_in.len(), n)?;
        check_buf(spec_re.len(), bins)?;
        check_buf(spec_im.len(), bins)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        if n == 2 {
            spec_re[0] = time_in[0] + time_in[1];
            spec_im[0] = 0.0;
            spec_re[1] = time_in[0] - time_in[1];
            spec_im[1] = 0.0;
            return Ok(());
        }

        if let Some(hp) = self.half_plan {
            let m = n / 2;
            let (buf, scr) = scratch[..2 * n].split_at_mut(n);
            let (z_re, z_im) = buf.split_at_mut(m);
            let (s_re, s_im) = scr.split_at_mut(m);
            for k in 0..m {
                z_re[k] = time_in[2 * k];
                z_im[k] = time_in[2 * k + 1];
            }
            run_cfft_f64(self.backend, &hp, z_re, z_im, s_re, s_im, false);
            spec_re[0] = z_re[0] + z_im[0];
            spec_im[0] = 0.0;
            spec_re[m] = z_re[0] - z_im[0];
            spec_im[m] = 0.0;
            for k in 1..m {
                let (ar, ai) = (z_re[k], z_im[k]);
                let (br, bi) = (z_re[m - k], z_im[m - k]);
                let er = 0.5 * (ar + br);
                let ei = 0.5 * (ai - bi);
                let or = 0.5 * (ai + bi);
                let oi = 0.5 * (br - ar);
                let (wr, wi) = twiddle_f64_rational(k as u64, n as u64);
                spec_re[k] = er + (or * wr - oi * wi);
                spec_im[k] = ei + (or * wi + oi * wr);
            }
        } else {
            let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
            let (re, im) = buf.split_at_mut(n);
            let (s_re, s_im) = scr.split_at_mut(n);
            re.copy_from_slice(time_in);
            im.fill(0.0);
            run_cfft_f64(self.backend, &self.full_plan, re, im, s_re, s_im, false);
            spec_re.copy_from_slice(&re[..bins]);
            spec_im.copy_from_slice(&im[..bins]);
            spec_im[0] = 0.0;
        }
        Ok(())
    }

    /// Inverse normalized (`1 / N`) complex-to-real FFT.
    pub fn inverse(
        &self,
        spec_re: &[f64],
        spec_im: &[f64],
        time_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.len;
        let bins = self.bins();
        check_buf(spec_re.len(), bins)?;
        check_buf(spec_im.len(), bins)?;
        check_buf(time_out.len(), n)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        if n == 2 {
            time_out[0] = 0.5 * (spec_re[0] + spec_re[1]);
            time_out[1] = 0.5 * (spec_re[0] - spec_re[1]);
            return Ok(());
        }

        if let Some(hp) = self.half_plan {
            let m = n / 2;
            let (buf, scr) = scratch[..2 * n].split_at_mut(n);
            let (z_re, z_im) = buf.split_at_mut(m);
            let (s_re, s_im) = scr.split_at_mut(m);
            z_re[0] = 0.5 * (spec_re[0] + spec_re[m]);
            z_im[0] = 0.5 * (spec_re[0] - spec_re[m]);
            for k in 1..m {
                let (ar, ai) = (spec_re[k], spec_im[k]);
                let (br, bi) = (spec_re[m - k], spec_im[m - k]);
                let er = 0.5 * (ar + br);
                let ei = 0.5 * (ai - bi);
                let dr = 0.5 * (ar - br);
                let di = 0.5 * (ai + bi);
                let (wr, wi_fwd) = twiddle_f64_rational(k as u64, n as u64);
                let wi = -wi_fwd;
                let pr = dr * wr - di * wi;
                let pi = dr * wi + di * wr;
                z_re[k] = er - pi;
                z_im[k] = ei + pr;
            }
            run_cfft_f64(self.backend, &hp, z_re, z_im, s_re, s_im, true);
            for k in 0..m {
                time_out[2 * k] = z_re[k];
                time_out[2 * k + 1] = z_im[k];
            }
        } else {
            let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
            let (re, im) = buf.split_at_mut(n);
            let (s_re, s_im) = scr.split_at_mut(n);
            re[0] = spec_re[0];
            im[0] = 0.0;
            for k in 1..bins {
                re[k] = spec_re[k];
                im[k] = spec_im[k];
                re[n - k] = spec_re[k];
                im[n - k] = -spec_im[k];
            }
            run_cfft_f64(self.backend, &self.full_plan, re, im, s_re, s_im, true);
            time_out.copy_from_slice(re);
        }
        Ok(())
    }
}
