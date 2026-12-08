// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public `f32` mixed-radix (`N = 2^a * 3^b * 5^c`) real FFT plan (`feature = "f32"`).

use crate::dsp::backend::Backend;
use crate::engine::mixed_radix::f32::plan::{check_buf, check_scratch, run_cfft_f32_opt};
use crate::engine::mixed_radix::trig::float::ScalarTwRec;
use crate::error::FftError;
use crate::plan::factor::FloatFactorPlan;

/// Allocation-free `f32` mixed-radix real FFT plan (`N = 2^a * 3^b * 5^c`, even or odd `N >= 2`).
#[derive(Clone, Copy, Debug)]
pub struct MixedRfftF32Plan {
    len: usize,
    half_plan: Option<FloatFactorPlan>,
    full_plan: FloatFactorPlan,
    backend: Backend,
}

impl MixedRfftF32Plan {
    /// Creates a `MixedRfftF32Plan` using [`Backend::auto`].
    #[inline]
    pub fn new(n: usize) -> Result<Self, FftError> {
        Self::with_backend(n, Backend::auto())
    }

    /// Creates a `MixedRfftF32Plan` with an explicit [`Backend`].
    #[inline]
    pub const fn with_backend(n: usize, backend: Backend) -> Result<Self, FftError> {
        let Some(full_plan) = FloatFactorPlan::new(n) else {
            return Err(FftError::UnsupportedSize { size: n });
        };
        let half_plan = if n.is_multiple_of(2) && n >= 4 {
            FloatFactorPlan::new(n / 2)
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

    /// Required `&mut [f32]` scratch length (`2 * N` for even `N`, `4 * N` for odd `N`).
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
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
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
            run_cfft_f32_opt(self.backend, &hp, None, z_re, z_im, s_re, s_im, None, false);
            spec_re[0] = z_re[0] + z_im[0];
            spec_im[0] = 0.0;
            spec_re[m] = z_re[0] - z_im[0];
            spec_im[m] = 0.0;
            let mut tw = ScalarTwRec::new(1, 0, 1, n as u64, false);
            for k in 1..m {
                let (ar, ai) = (z_re[k], z_im[k]);
                let (br, bi) = (z_re[m - k], z_im[m - k]);
                let er = 0.5 * (ar + br);
                let ei = 0.5 * (ai - bi);
                let or = 0.5 * (ai + bi);
                let oi = 0.5 * (br - ar);
                let (wr, wi) = (tw.re as f32, tw.im as f32);
                spec_re[k] = er + (or * wr - oi * wi);
                spec_im[k] = ei + (or * wi + oi * wr);
                if k + 1 < m {
                    tw.advance();
                }
            }
        } else {
            let (buf, scr) = scratch[..4 * n].split_at_mut(2 * n);
            let (re, im) = buf.split_at_mut(n);
            let (s_re, s_im) = scr.split_at_mut(n);
            re.copy_from_slice(time_in);
            im.fill(0.0);
            run_cfft_f32_opt(
                self.backend,
                &self.full_plan,
                None,
                re,
                im,
                s_re,
                s_im,
                None,
                false,
            );
            spec_re.copy_from_slice(&re[..bins]);
            spec_im.copy_from_slice(&im[..bins]);
            spec_im[0] = 0.0;
        }
        Ok(())
    }

    /// Inverse normalized (`1 / N`) complex-to-real FFT.
    pub fn inverse(
        &self,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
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
            let mut tw = ScalarTwRec::new(1, 0, 1, n as u64, true);
            for k in 1..m {
                let (ar, ai) = (spec_re[k], spec_im[k]);
                let (br, bi) = (spec_re[m - k], spec_im[m - k]);
                let er = 0.5 * (ar + br);
                let ei = 0.5 * (ai - bi);
                let dr = 0.5 * (ar - br);
                let di = 0.5 * (ai + bi);
                let (wr, wi) = (tw.re as f32, tw.im as f32);
                let pr = dr * wr - di * wi;
                let pi = dr * wi + di * wr;
                z_re[k] = er - pi;
                z_im[k] = ei + pr;
                if k + 1 < m {
                    tw.advance();
                }
            }
            run_cfft_f32_opt(self.backend, &hp, None, z_re, z_im, s_re, s_im, None, true);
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
            run_cfft_f32_opt(
                self.backend,
                &self.full_plan,
                None,
                re,
                im,
                s_re,
                s_im,
                None,
                true,
            );
            time_out.copy_from_slice(re);
        }
        Ok(())
    }
}
