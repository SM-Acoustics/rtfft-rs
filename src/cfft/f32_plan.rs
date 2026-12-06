// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public split-complex (`SoA`) `f32` power-of-two CFFT plan ([`CfftF32Plan`], `N = 2..=1,048,576`).

use crate::backend::Backend;
use crate::cfft::f32_core::{
    cfft_direct_f32_in_place_scalar, cfft_direct_f32_in_place_simd, cfft_direct_f32_scalar,
    cfft_direct_f32_simd,
};
use crate::cfft::four_step::{four_step_cfft_f32_scalar, four_step_cfft_f32_simd};
use crate::cfft::{DIRECT_POW2_MAX, MAX_POW2_CFFT_LEN, pow2_cfft_scratch_len};
use crate::error::FftError;
use fearless_simd::{Simd, dispatch};
use fearless_simd_macros::simd;

/// Fixed-size, allocation-free, `#![no_std]` split-complex (`SoA`) `f32` CFFT plan for any
/// power-of-two length `N` in `2 ..= 1,048,576` (`2^20`).
///
/// - For `N <= 16384`: executes a direct Stockham Radix-4 / Radix-8 SIMD/scalar kernel.
/// - For `N > 16384`: executes a Bailey Four-Step FFT with two-table `Theta(sqrt(N))` twiddle
///   synthesis and fused L1d-tiled in-register `W x W` SIMD transposition.
#[derive(Clone, Copy, Debug)]
pub struct CfftF32Plan {
    len: usize,
    backend: Backend,
}

impl CfftF32Plan {
    /// Creates a `CfftF32Plan` for power-of-two `len` (`2..=1,048,576`) using [`Backend::auto()`].
    ///
    /// # Errors
    /// Returns [`FftError::UnsupportedSize`] when `len` is not a power of two in `2..=1_048_576`.
    #[inline]
    pub fn new(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::auto())
    }

    /// Creates a compile-time baseline plan (`const`-constructible in `#![no_std]`).
    ///
    /// # Errors
    /// Returns [`FftError::UnsupportedSize`] when `len` is not a power of two in `2..=1_048_576`.
    #[inline]
    pub const fn baseline(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::baseline())
    }

    /// Creates a pure scalar reference plan (`const`-constructible in `#![no_std]`).
    ///
    /// # Errors
    /// Returns [`FftError::UnsupportedSize`] when `len` is not a power of two in `2..=1_048_576`.
    #[inline]
    pub const fn scalar(len: usize) -> Result<Self, FftError> {
        Self::with_backend(len, Backend::scalar())
    }

    /// Creates a plan bound to a pre-validated [`Backend`].
    ///
    /// # Errors
    /// Returns [`FftError::UnsupportedSize`] when `len` is not a power of two in `2..=1_048_576`.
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

    /// Required `f32` scratch length (`2 * N` for `N <= 16384`; `2 * N + 2 * N2` for Four-Step).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        pow2_cfft_scratch_len(self.len)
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

    /// Computes unnormalized forward split-complex FFT (`in_re`, `in_im` -> `out_re`, `out_im`).
    pub fn forward(
        &self,
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.run_oop::<false>(in_re, in_im, out_re, out_im, scratch)
    }

    /// Computes normalized `1/N` inverse split-complex FFT (`in_re`, `in_im` -> `out_re`, `out_im`).
    pub fn inverse(
        &self,
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.run_oop::<true>(in_re, in_im, out_re, out_im, scratch)
    }

    /// Computes unnormalized forward split-complex FFT in place.
    pub fn forward_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.run_ip::<false>(re, im, scratch)
    }

    /// Computes normalized `1/N` inverse split-complex FFT in place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.run_ip::<true>(re, im, scratch)
    }

    fn run_oop<const INV: bool>(
        &self,
        in_re: &[f32],
        in_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        scratch: &mut [f32],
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
                cfft_direct_f32_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
            } else {
                four_step_cfft_f32_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
            }
        } else {
            dispatch!(
                self.backend.level(),
                simd => cfft_f32_oop_simd::<_, INV>(simd, in_re, in_im, out_re, out_im, scratch, n)
            );
        }
        Ok(())
    }

    fn run_ip<const INV: bool>(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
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
                cfft_direct_f32_in_place_scalar::<INV>(re, im, scratch, n);
            } else {
                // Step 0 transposes `re/im` into `scratch` before writing `re/im`, so we use
                // separate scratch slice view via `four_step_cfft_f32_in_place_scalar`.
                four_step_ip_f32_scalar::<INV>(re, im, scratch, n);
            }
        } else {
            dispatch!(
                self.backend.level(),
                simd => cfft_f32_ip_simd::<_, INV>(simd, re, im, scratch, n)
            );
        }
        Ok(())
    }
}

fn four_step_ip_f32_scalar<const INV: bool>(
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    use crate::cfft::four_step_factors;
    use crate::transpose::{transpose_tiled_f32_scalar, transpose_twiddle_f32_scalar};
    let (n1, n2) = four_step_factors(n);
    let (buf_re, rest) = scratch.split_at_mut(n);
    let (buf_im, sub_sc) = rest.split_at_mut(n);

    transpose_tiled_f32_scalar(&re[..n], buf_re, n1, n2);
    transpose_tiled_f32_scalar(&im[..n], buf_im, n1, n2);
    for r in 0..n2 {
        let off = r * n1;
        cfft_direct_f32_scalar::<INV>(
            &buf_re[off..off + n1],
            &buf_im[off..off + n1],
            &mut re[off..off + n1],
            &mut im[off..off + n1],
            sub_sc,
            n1,
        );
    }
    transpose_twiddle_f32_scalar::<INV>(re, im, buf_re, buf_im, n2, n1);
    for r in 0..n1 {
        let off = r * n2;
        cfft_direct_f32_in_place_scalar::<INV>(
            &mut buf_re[off..off + n2],
            &mut buf_im[off..off + n2],
            sub_sc,
            n2,
        );
    }
    transpose_tiled_f32_scalar(buf_re, &mut re[..n], n1, n2);
    transpose_tiled_f32_scalar(buf_im, &mut im[..n], n1, n2);
}

#[simd]
fn cfft_f32_oop_simd<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    if n <= DIRECT_POW2_MAX {
        cfft_direct_f32_simd::<S, INV>(simd, in_re, in_im, out_re, out_im, scratch, n);
    } else {
        four_step_cfft_f32_simd::<S, INV>(simd, in_re, in_im, out_re, out_im, scratch, n);
    }
}

#[simd]
fn cfft_f32_ip_simd<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    scratch: &mut [f32],
    n: usize,
) {
    if n <= DIRECT_POW2_MAX {
        cfft_direct_f32_in_place_simd::<S, INV>(simd, re, im, scratch, n);
    } else {
        use crate::cfft::four_step_factors;
        use crate::transpose::{transpose_tiled_f32, transpose_twiddle_f32};
        let (n1, n2) = four_step_factors(n);
        let (buf_re, rest) = scratch.split_at_mut(n);
        let (buf_im, sub_sc) = rest.split_at_mut(n);
        transpose_tiled_f32(simd, &re[..n], buf_re, n1, n2);
        transpose_tiled_f32(simd, &im[..n], buf_im, n1, n2);
        for r in 0..n2 {
            let off = r * n1;
            cfft_direct_f32_simd::<S, INV>(
                simd,
                &buf_re[off..off + n1],
                &buf_im[off..off + n1],
                &mut re[off..off + n1],
                &mut im[off..off + n1],
                sub_sc,
                n1,
            );
        }
        transpose_twiddle_f32::<S, INV>(simd, re, im, buf_re, buf_im, n2, n1);
        for r in 0..n1 {
            let off = r * n2;
            cfft_direct_f32_in_place_simd::<S, INV>(
                simd,
                &mut buf_re[off..off + n2],
                &mut buf_im[off..off + n2],
                sub_sc,
                n2,
            );
        }
        transpose_tiled_f32(simd, buf_re, &mut re[..n], n1, n2);
        transpose_tiled_f32(simd, buf_im, &mut im[..n], n1, n2);
    }
}
