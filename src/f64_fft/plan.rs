// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public `f64` power-of-two Complex FFT ([`CfftF64Plan`]) and Real FFT ([`RtFftF64Plan`]) plans.

use crate::backend::Backend;
use crate::cfft::four_step::{four_step_cfft_f64_scalar, four_step_cfft_f64_simd};
use crate::cfft::{DIRECT_POW2_MAX, MAX_POW2_CFFT_LEN, four_step_factors, pow2_cfft_scratch_len};
use crate::error::FftError;
use crate::f64_fft::aosoa::{cfft_direct_f64_in_place_simd, cfft_direct_f64_simd};
use crate::f64_fft::scalar::{
    c2r_preprocess_f64, cfft_direct_f64_in_place_scalar, cfft_direct_f64_scalar, r2c_untangle_f64,
};
use crate::transpose::{
    transpose_tiled_f64, transpose_tiled_f64_scalar, transpose_twiddle_f64,
    transpose_twiddle_f64_scalar,
};
use fearless_simd::{Simd, dispatch};
use fearless_simd_macros::simd;

/// Fixed-size, allocation-free, `#![no_std]` split-complex (`SoA`) `f64` CFFT plan for any
/// power-of-two length `N` in `2 ..= 1,048,576` (`2^20`).
#[derive(Clone, Copy, Debug)]
pub struct CfftF64Plan {
    len: usize,
    backend: Backend,
}

impl CfftF64Plan {
    /// Creates a `CfftF64Plan` for power-of-two `len` (`2..=1,048,576`) using [`Backend::auto()`].
    #[inline]
    pub fn new(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::auto())
    }

    /// Creates a compile-time baseline `f64` CFFT plan.
    #[inline]
    pub const fn baseline(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::baseline())
    }

    /// Creates a pure scalar reference `f64` CFFT plan.
    #[inline]
    pub const fn scalar(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::scalar())
    }

    /// Creates a plan bound to a pre-validated [`Backend`].
    #[inline]
    pub const fn with_backend(len: usize, backend: Backend) -> Result<Self, FftError> {
        if !len.is_power_of_two() || len < 2 || len > MAX_POW2_CFFT_LEN {
            return Err(FftError::UnsupportedSize { size: len });
        }
        Ok(Self { len, backend })
    }

    /// Complex transform length `N`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` since `len >= 2`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required `f64` scratch length (`2 * N` for `N <= 16384`; `2 * N + 2 * N2` for Four-Step).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        pow2_cfft_scratch_len(self.len)
    }

    /// Exact two-table `f64` twiddle ROM size in bytes (`16,400 B`).
    #[must_use]
    #[inline]
    pub const fn rom_bytes() -> usize {
        crate::two_table::TWO_TABLE_F64_ROM_BYTES
    }

    /// Returns the configured [`Backend`].
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> Backend {
        self.backend
    }

    /// Returns `true` if SIMD acceleration is active.
    #[must_use]
    #[inline]
    pub fn is_simd(&self) -> bool {
        self.backend.is_simd()
    }

    /// Human-readable backend name.
    #[must_use]
    #[inline]
    pub fn name(&self) -> &'static str {
        self.backend.name()
    }

    /// Computes unnormalized forward split-complex `f64` FFT.
    pub fn forward(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_oop::<false>(in_re, in_im, out_re, out_im, scratch)
    }

    /// Computes normalized `1/N` inverse split-complex `f64` FFT.
    pub fn inverse(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_oop::<true>(in_re, in_im, out_re, out_im, scratch)
    }

    /// Computes unnormalized forward split-complex `f64` FFT in place.
    pub fn forward_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_ip::<false>(re, im, scratch)
    }

    /// Computes normalized `1/N` inverse split-complex `f64` FFT in place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        self.run_ip::<true>(re, im, scratch)
    }

    fn run_oop<const INV: bool>(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.len;
        let req = self.scratch_len();
        if in_re.len() != n || in_im.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: in_re.len().min(in_im.len()),
            });
        }
        if out_re.len() != n || out_im.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: out_re.len().min(out_im.len()),
            });
        }
        if scratch.len() < req {
            return Err(FftError::ScratchTooSmall {
                required: req,
                provided: scratch.len(),
            });
        }
        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            if n <= DIRECT_POW2_MAX {
                cfft_direct_f64_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
            } else {
                four_step_cfft_f64_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
            }
        } else {
            dispatch!(
                self.backend.level(),
                simd => cfft_f64_oop_simd::<_, INV>(simd, in_re, in_im, out_re, out_im, scratch, n)
            );
        }
        Ok(())
    }

    fn run_ip<const INV: bool>(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let n = self.len;
        let req = self.scratch_len();
        if re.len() != n || im.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: re.len().min(im.len()),
            });
        }
        if scratch.len() < req {
            return Err(FftError::ScratchTooSmall {
                required: req,
                provided: scratch.len(),
            });
        }
        if self.backend.is_scalar() || self.backend.level().is_fallback() {
            if n <= DIRECT_POW2_MAX {
                cfft_direct_f64_in_place_scalar::<INV>(re, im, scratch, n);
            } else {
                four_step_ip_f64_scalar::<INV>(re, im, scratch, n);
            }
        } else {
            dispatch!(
                self.backend.level(),
                simd => cfft_f64_ip_simd::<_, INV>(simd, re, im, scratch, n)
            );
        }
        Ok(())
    }
}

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

fn four_step_ip_f64_scalar<const INV: bool>(
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);
    transpose_tiled_f64_scalar(&re[..n], buf_re, n1, n2);
    transpose_tiled_f64_scalar(&im[..n], buf_im, n1, n2);
    for r in 0..n2 {
        let off = r * n1;
        cfft_direct_f64_scalar::<INV>(
            &buf_re[off..off + n1],
            &buf_im[off..off + n1],
            &mut re[off..off + n1],
            &mut im[off..off + n1],
            sub_sc,
            n1,
        );
    }
    transpose_twiddle_f64_scalar::<INV>(re, im, buf_re, buf_im, n2, n1);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f64_in_place_scalar::<INV>(
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }
    transpose_tiled_f64_scalar(buf_re, &mut re[..n], n1, n2);
    transpose_tiled_f64_scalar(buf_im, &mut im[..n], n1, n2);
}

#[simd]
fn cfft_f64_oop_simd<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n <= DIRECT_POW2_MAX {
        cfft_direct_f64_simd::<S, INV>(simd, in_re, in_im, out_re, out_im, scratch, n);
    } else {
        four_step_cfft_f64_simd::<S, INV>(simd, in_re, in_im, out_re, out_im, scratch, n);
    }
}

#[simd]
fn cfft_f64_ip_simd<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n <= DIRECT_POW2_MAX {
        cfft_direct_f64_in_place_simd::<S, INV>(simd, re, im, scratch, n);
    } else {
        let (n1, n2) = four_step_factors(n);
        let (buf_re, rest) = scratch.split_at_mut(n);
        let (buf_im, sub_sc) = rest.split_at_mut(n);
        transpose_tiled_f64(simd, &re[..n], buf_re, n1, n2);
        transpose_tiled_f64(simd, &im[..n], buf_im, n1, n2);
        for r in 0..n2 {
            let off = r * n1;
            cfft_direct_f64_simd::<S, INV>(
                simd,
                &buf_re[off..off + n1],
                &buf_im[off..off + n1],
                &mut re[off..off + n1],
                &mut im[off..off + n1],
                sub_sc,
                n1,
            );
        }
        transpose_twiddle_f64::<S, INV>(simd, re, im, buf_re, buf_im, n2, n1);
        for r in 0..n1 {
            let off = r * n2;
            cfft_direct_f64_in_place_simd::<S, INV>(
                simd,
                &mut buf_re[off..off + n2],
                &mut buf_im[off..off + n2],
                sub_sc,
                n2,
            );
        }
        transpose_tiled_f64(simd, buf_re, &mut re[..n], n1, n2);
        transpose_tiled_f64(simd, buf_im, &mut im[..n], n1, n2);
    }
}
