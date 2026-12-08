// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public split-complex (`SoA`) Q1.15 Block-Floating-Point (BFP-16) Complex FFT plan
//! ([`Q15CfftPlan`], `N = 4..=2048`, `0 B` extra ROM, zero heap, zero float).

pub mod helpers;
pub(crate) mod stages;
pub(crate) mod tables;

use crate::engine::cfft::q15::helpers::sat_i16_from_i32;
use crate::engine::cfft::q15::stages::{
    bit_reverse, cfft_radix2_bfp_stage, normalize_shift, write_q15_inverse_output,
};
use crate::engine::cfft::q15::tables::{FIXED_FFT_ROM_BYTES, MAX_Q15_FFT_SIZE};
use crate::error::FftError;

/// Minimum supported Q1.15 CFFT length (`4` complex samples).
pub const MIN_CFFT_Q15_SIZE: usize = 4;

/// Maximum supported Q1.15 CFFT length (`2048` complex samples, ROM-limited).
pub const MAX_CFFT_Q15_SIZE: usize = MAX_Q15_FFT_SIZE;

/// Fixed-size, allocation-free, FPU-free Q1.15 BFP-16 split-complex (`SoA`) CFFT plan
/// (`N = 4 ..= 2048`, power of two, `1,026 B` shared ROM).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q15CfftPlan {
    len: usize,
}

impl Q15CfftPlan {
    /// Creates a `Q15CfftPlan` for power-of-two `len` in `4..=2048`.
    ///
    /// # Errors
    /// Returns [`FftError::UnsupportedSize`] when `len` is not a power of two in `4..=2048`.
    #[inline]
    pub const fn new(len: usize) -> Result<Self, FftError> {
        if !len.is_power_of_two() || len < MIN_CFFT_Q15_SIZE || len > MAX_CFFT_Q15_SIZE {
            return Err(FftError::UnsupportedSize { size: len });
        }
        Ok(Self { len })
    }

    /// Complex transform length `N`.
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

    /// Required `&mut [i32]` scratch length (`2 * N` `i32` elements).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        2 * self.len
    }

    /// Exact shared quarter-wave ROM size in bytes (`1,026 B`, `0 B` extra over `Q15FftPlan`).
    #[must_use]
    #[inline]
    pub const fn rom_bytes() -> usize {
        FIXED_FFT_ROM_BYTES
    }

    /// Computes unnormalized forward BFP-16 CFFT (`in_re`, `in_im` -> `out_re`, `out_im`).
    ///
    /// Returns block exponent `exp` such that
    /// `X[k] = ((out_re[k] + j * out_im[k]) / 2^15) * 2^exp` (`0` for an all-zero input).
    pub fn forward(
        &self,
        in_re: &[i16],
        in_im: &[i16],
        out_re: &mut [i16],
        out_im: &mut [i16],
        scratch: &mut [i32],
    ) -> Result<i32, FftError> {
        let n = self.len;
        check_buffers(
            in_re.len().min(in_im.len()),
            out_re.len().min(out_im.len()),
            scratch.len(),
            n,
        )?;
        let peak = peak_i16(&in_re[..n], &in_im[..n]);
        if peak == 0 {
            out_re[..n].fill(0);
            out_im[..n].fill(0);
            return Ok(0);
        }

        let bits = n.trailing_zeros();
        let pre_shift = normalize_shift(peak);
        let (re, im) = scratch[..2 * n].split_at_mut(n);
        for k in 0..n {
            let r = bit_reverse(k, bits);
            re[r] = (in_re[k] as i32) << pre_shift;
            im[r] = (in_im[k] as i32) << pre_shift;
        }

        let mut exp_acc = -(pre_shift as i32);
        let mut half = 1usize;
        while half < n {
            exp_acc += cfft_radix2_bfp_stage(re, im, n, half, false);
            half <<= 1;
        }

        for k in 0..n {
            out_re[k] = sat_i16_from_i32(re[k]);
            out_im[k] = sat_i16_from_i32(im[k]);
        }
        Ok(exp_acc)
    }

    /// Computes normalized `1/N` inverse BFP-16 CFFT (`in_re`, `in_im`, `exp` -> `out_re`, `out_im`),
    /// returning the number of saturated output components (`0` when in range).
    pub fn inverse(
        &self,
        in_re: &[i16],
        in_im: &[i16],
        exp: i32,
        out_re: &mut [i16],
        out_im: &mut [i16],
        scratch: &mut [i32],
    ) -> Result<u64, FftError> {
        let n = self.len;
        check_buffers(
            in_re.len().min(in_im.len()),
            out_re.len().min(out_im.len()),
            scratch.len(),
            n,
        )?;
        let peak = peak_i16(&in_re[..n], &in_im[..n]);
        if peak == 0 {
            out_re[..n].fill(0);
            out_im[..n].fill(0);
            return Ok(0);
        }

        let bits = n.trailing_zeros();
        let pre_shift = normalize_shift(peak);
        let (re, im) = scratch[..2 * n].split_at_mut(n);
        for k in 0..n {
            let r = bit_reverse(k, bits);
            re[r] = (in_re[k] as i32) << pre_shift;
            im[r] = (in_im[k] as i32) << pre_shift;
        }

        let mut exp_acc = -(pre_shift as i32);
        let mut half = 1usize;
        while half < n {
            exp_acc += cfft_radix2_bfp_stage(re, im, n, half, true);
            half <<= 1;
        }

        let net_exp = exp + exp_acc - (bits as i32);
        let sats_re = write_q15_inverse_output(re, net_exp, &mut out_re[..n]);
        let sats_im = write_q15_inverse_output(im, net_exp, &mut out_im[..n]);
        Ok(sats_re.saturating_add(sats_im))
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn check_buffers(
    in_len: usize,
    out_len: usize,
    scratch_len: usize,
    n: usize,
) -> Result<(), FftError> {
    if in_len != n {
        return Err(FftError::BufferLenMismatch {
            expected: n,
            actual: in_len,
        });
    }
    if out_len != n {
        return Err(FftError::BufferLenMismatch {
            expected: n,
            actual: out_len,
        });
    }
    if scratch_len < 2 * n {
        return Err(FftError::ScratchTooSmall {
            required: 2 * n,
            provided: scratch_len,
        });
    }
    Ok(())
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn peak_i16(re: &[i16], im: &[i16]) -> u32 {
    let mut peak = 0u32;
    for (&r, &i) in re.iter().zip(im.iter()) {
        peak = peak.max((r as i32).unsigned_abs().max((i as i32).unsigned_abs()));
    }
    peak
}
