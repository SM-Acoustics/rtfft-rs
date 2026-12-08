// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public `f64` power-of-two real-to-complex / complex-to-real FFT plan ([`RtFftF64Plan`]).

use crate::dsp::backend::Backend;
use crate::engine::cfft::MAX_POW2_CFFT_LEN;
use crate::engine::cfft::f64::plan::CfftF64Plan;
use crate::engine::cfft::f64::scalar::{c2r_preprocess_f64, r2c_untangle_f64};
use crate::error::FftError;

/// Fixed-size, allocation-free, `#![no_std]` real-to-complex / complex-to-real `f64` FFT plan
/// for any power-of-two length `N` in `4 ..= 1,048,576` (`2^20`), using `N/2`-point
/// [`CfftF64Plan`] + Sorensen real-packing (`SNR > 290 dB`, Parseval `< 1e-13`).
#[derive(Clone, Copy, Debug)]
pub struct RtFftF64Plan {
    len: usize,
    cfft: CfftF64Plan,
}

impl RtFftF64Plan {
    /// Creates an `RtFftF64Plan` for power-of-two `len` (`4..=1,048,576`) via [`Backend::auto()`].
    #[inline]
    pub fn new(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::auto())
    }

    /// Creates a compile-time baseline `f64` real FFT plan.
    #[inline]
    pub const fn baseline(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::baseline())
    }

    /// Creates a pure scalar reference `f64` real FFT plan.
    #[inline]
    pub const fn scalar(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::scalar())
    }

    /// Creates a plan bound to a pre-validated [`Backend`].
    #[inline]
    pub const fn with_backend(len: usize, backend: Backend) -> Result<Self, FftError> {
        if !len.is_power_of_two() || len < 4 || len > MAX_POW2_CFFT_LEN {
            return Err(FftError::UnsupportedSize { size: len });
        }
        match CfftF64Plan::with_backend(len / 2, backend) {
            Ok(cfft) => Ok(Self { len, cfft }),
            Err(e) => Err(e),
        }
    }

    /// Real time-domain length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` since `len >= 4`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Non-redundant split-complex bin count `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub const fn bins(&self) -> usize {
        self.len / 2 + 1
    }

    /// Required `f64` scratch length (`N + cfft(N/2).scratch_len()`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        self.len + self.cfft.scratch_len()
    }

    /// Returns the configured [`Backend`].
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.cfft.backend()
    }

    /// Computes forward real-to-complex `f64` FFT (`time_in[..N]` -> `spec_re[..bins]`, `spec_im[..bins]`).
    pub fn forward(
        &self,
        time_in: &[f64],
        spec_re: &mut [f64],
        spec_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.len;
        let m = n >> 1;
        let bins = m + 1;
        let req = self.scratch_len();
        if time_in.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: time_in.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::BufferLenMismatch {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < req {
            return Err(FftError::ScratchTooSmall {
                required: req,
                provided: scratch.len(),
            });
        }
        let (z_buf, cfft_sc) = scratch.split_at_mut(n);
        let (z_re, z_im) = z_buf.split_at_mut(m);
        for (i, pair) in time_in.as_chunks::<2>().0.iter().enumerate() {
            z_re[i] = pair[0];
            z_im[i] = pair[1];
        }
        self.cfft.forward_in_place(z_re, z_im, cfft_sc)?;
        r2c_untangle_f64(z_re, z_im, spec_re, spec_im, m);
        Ok(())
    }

    /// Computes normalized `1/N` inverse complex-to-real `f64` FFT (`spec_re`, `spec_im` -> `time_out[..N]`).
    pub fn inverse(
        &self,
        spec_re: &[f64],
        spec_im: &[f64],
        time_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.len;
        let m = n >> 1;
        let bins = m + 1;
        let req = self.scratch_len();
        if time_out.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: time_out.len(),
            });
        }
        if spec_re.len() < bins || spec_im.len() < bins {
            return Err(FftError::BufferLenMismatch {
                expected: bins,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        if scratch.len() < req {
            return Err(FftError::ScratchTooSmall {
                required: req,
                provided: scratch.len(),
            });
        }
        let (z_buf, cfft_sc) = scratch.split_at_mut(n);
        let (z_re, z_im) = z_buf.split_at_mut(m);
        c2r_preprocess_f64(spec_re, spec_im, z_re, z_im, m);
        self.cfft.inverse_in_place(z_re, z_im, cfft_sc)?;
        for (i, pair) in time_out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            pair[0] = z_re[i];
            pair[1] = z_im[i];
        }
        Ok(())
    }
}
