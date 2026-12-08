// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Public split-complex (`SoA`) Q1.31 Block-Floating-Point (BFP-32) Complex FFT plan
//! ([`Q31CfftPlan`], `N = 4..=2048`, `0 B` extra ROM, zero heap, zero float).

pub(crate) mod bfp;
pub(crate) mod radix4;
pub(crate) mod stages;
pub(crate) mod tables;

use crate::engine::cfft::q31::bfp::{
    Words32, bit_reverse, entry_shift_safe, headroom_shift_safe, scale_rne_sat, scale_to_fit,
};
use crate::engine::cfft::q31::radix4::cfft_stage_r4;
use crate::engine::cfft::q31::stages::cfft_stage_r2_half1;
use crate::engine::cfft::q31::tables::{FFT_Q31_ROM_BYTES, MAX_Q31_FFT_SIZE};
use crate::engine::rfft::q31::{RADIX4_Q1_SAFE_PEAK, RADIX4_SAFE_PEAK, ZERO_SPECTRUM_EXP};
use crate::error::FftError;

/// Minimum supported Q1.31 CFFT length (`4` complex samples).
pub const MIN_CFFT_Q31_SIZE: usize = 4;

/// Maximum supported Q1.31 CFFT length (`2048` complex samples, ROM-limited).
pub const MAX_CFFT_Q31_SIZE: usize = MAX_Q31_FFT_SIZE;

struct SplitWords<'a> {
    re: &'a mut [i32],
    im: &'a mut [i32],
}

impl Words32 for SplitWords<'_> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn ld(&self, i: usize) -> i32 {
        let n = self.re.len();
        if i < n {
            self.re.get(i).copied().unwrap_or(0)
        } else {
            self.im.get(i - n).copied().unwrap_or(0)
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn st(&mut self, i: usize, v: i32) {
        let n = self.re.len();
        if i < n {
            if let Some(slot) = self.re.get_mut(i) {
                *slot = v;
            }
        } else if let Some(slot) = self.im.get_mut(i - n) {
            *slot = v;
        }
    }
}

/// Fixed-size, allocation-free, FPU-free Q1.31 BFP-32 split-complex (`SoA`) CFFT plan
/// (`N = 4 ..= 2048`, power of two, `2,052 B` shared ROM, `0` external scratch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Q31CfftPlan {
    len: usize,
}

impl Q31CfftPlan {
    /// Creates a `Q31CfftPlan` for power-of-two `len` in `4..=2048`.
    ///
    /// # Errors
    /// Returns [`FftError::UnsupportedSize`] when `len` is not a power of two in `4..=2048`.
    #[inline]
    pub const fn new(len: usize) -> Result<Self, FftError> {
        if !len.is_power_of_two() || len < MIN_CFFT_Q31_SIZE || len > MAX_CFFT_Q31_SIZE {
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

    /// Exact shared quarter-wave ROM size in bytes (`2,052 B`, `0 B` extra over `Q31FftPlan`).
    #[must_use]
    #[inline]
    pub const fn rom_bytes() -> usize {
        FFT_Q31_ROM_BYTES
    }

    /// Computes unnormalized forward BFP-32 CFFT (`in_re`, `in_im` -> `out_re`, `out_im`).
    ///
    /// Returns shared block exponent `exp` such that
    /// `X[k] = ((out_re[k] + j * out_im[k]) / 2^31) * 2^exp` (`0` for an all-zero input).
    pub fn forward(
        &self,
        in_re: &[i32],
        in_im: &[i32],
        out_re: &mut [i32],
        out_im: &mut [i32],
    ) -> Result<i32, FftError> {
        let n = self.len;
        check_len(in_re.len().min(in_im.len()), n)?;
        check_len(out_re.len().min(out_im.len()), n)?;

        let peak = slice_peak(&in_re[..n], &in_im[..n]);
        if peak == 0 {
            out_re[..n].fill(0);
            out_im[..n].fill(0);
            return Ok(0);
        }

        let bits = n.trailing_zeros();
        let odd = (bits & 1) == 1;
        let first_safe = if odd { 1u32 << 29 } else { RADIX4_Q1_SAFE_PEAK };
        let sh = entry_shift_safe(peak, first_safe);
        let mut max_abs = 0u32;
        for k in 0..n {
            let r = bit_reverse(k, bits);
            let vr = scale_to_fit(in_re[k], sh);
            let vi = scale_to_fit(in_im[k], sh);
            out_re[r] = vr;
            out_im[r] = vi;
            max_abs = max_abs.max(vr.unsigned_abs().max(vi.unsigned_abs()));
        }

        let exp = run_bfp32_stages(&mut out_re[..n], &mut out_im[..n], -sh, max_abs, false);
        Ok(exp)
    }

    /// Computes normalized `1/N` inverse BFP-32 CFFT (`in_re`, `in_im`, `exp` -> `out_re`, `out_im`),
    /// applying RNE rounding and symmetric saturation to `[-i32::MAX, +i32::MAX]`.
    ///
    /// Returns the number of saturated components (`0` when in range).
    pub fn inverse(
        &self,
        in_re: &[i32],
        in_im: &[i32],
        exp: i32,
        out_re: &mut [i32],
        out_im: &mut [i32],
    ) -> Result<u64, FftError> {
        let n = self.len;
        check_len(in_re.len().min(in_im.len()), n)?;
        check_len(out_re.len().min(out_im.len()), n)?;

        if exp == ZERO_SPECTRUM_EXP {
            out_re[..n].fill(0);
            out_im[..n].fill(0);
            return Ok(0);
        }
        let peak = slice_peak(&in_re[..n], &in_im[..n]);
        if peak == 0 {
            out_re[..n].fill(0);
            out_im[..n].fill(0);
            return Ok(0);
        }

        let bits = n.trailing_zeros();
        let odd = (bits & 1) == 1;
        let first_safe = if odd { 1u32 << 29 } else { RADIX4_Q1_SAFE_PEAK };
        let sh = entry_shift_safe(peak, first_safe);
        let mut max_abs = 0u32;
        for k in 0..n {
            let r = bit_reverse(k, bits);
            let vr = scale_to_fit(in_re[k], sh);
            let vi = scale_to_fit(in_im[k], sh);
            out_re[r] = vr;
            out_im[r] = vi;
            max_abs = max_abs.max(vr.unsigned_abs().max(vi.unsigned_abs()));
        }

        let stage_exp = run_bfp32_stages(&mut out_re[..n], &mut out_im[..n], -sh, max_abs, true);
        let net_exp = exp + stage_exp - (bits as i32);
        Ok(apply_inverse_scale_sym(
            &mut out_re[..n],
            &mut out_im[..n],
            net_exp,
        ))
    }

    /// Computes unnormalized forward BFP-32 CFFT in place (`0` external scratch).
    pub fn forward_in_place(&self, re: &mut [i32], im: &mut [i32]) -> Result<i32, FftError> {
        let n = self.len;
        check_len(re.len().min(im.len()), n)?;
        let (exp, is_zero) = cfft_q31_unnormalized_in_place(&mut re[..n], &mut im[..n], false);
        Ok(if is_zero { 0 } else { exp })
    }

    /// Computes normalized `1/N` inverse BFP-32 CFFT in place (`0` external scratch).
    pub fn inverse_in_place(
        &self,
        re: &mut [i32],
        im: &mut [i32],
        exp: i32,
    ) -> Result<u64, FftError> {
        let n = self.len;
        check_len(re.len().min(im.len()), n)?;
        if exp == ZERO_SPECTRUM_EXP {
            re[..n].fill(0);
            im[..n].fill(0);
            return Ok(0);
        }
        let (stage_exp, is_zero) = cfft_q31_unnormalized_in_place(&mut re[..n], &mut im[..n], true);
        if is_zero {
            return Ok(0);
        }
        let net_exp = exp + stage_exp - (n.trailing_zeros() as i32);
        Ok(apply_inverse_scale_sym(&mut re[..n], &mut im[..n], net_exp))
    }
}

/// Unnormalized in-place power-of-two Q1.31 Radix-4 BFP-32 CFFT (`4 <= len <= 2048`,
/// `0` scratch, `2,052 B` shared ROM). Returns `(exp, is_zero)`.
#[inline(never)]
pub(crate) fn cfft_q31_unnormalized_in_place(
    re: &mut [i32],
    im: &mut [i32],
    inverse: bool,
) -> (i32, bool) {
    let n = re.len().min(im.len());
    if !n.is_power_of_two() || !(MIN_CFFT_Q31_SIZE..=MAX_CFFT_Q31_SIZE).contains(&n) {
        return (0, true);
    }
    let re = &mut re[..n];
    let im = &mut im[..n];
    let peak = slice_peak(re, im);
    if peak == 0 {
        return (0, true);
    }
    let bits = n.trailing_zeros();
    let odd = (bits & 1) == 1;
    let first_safe = if odd { 1u32 << 29 } else { RADIX4_Q1_SAFE_PEAK };
    let sh = entry_shift_safe(peak, first_safe);
    for k in 0..n {
        let r = bit_reverse(k, bits);
        if k < r {
            re.swap(k, r);
            im.swap(k, r);
        }
    }
    let mut max_abs = 0u32;
    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        *r = scale_to_fit(*r, sh);
        *i = scale_to_fit(*i, sh);
        max_abs = max_abs.max(r.unsigned_abs().max(i.unsigned_abs()));
    }
    let (exp, out_peak) = run_bfp32_stages_with_peak(re, im, -sh, max_abs, inverse);
    (exp, out_peak == 0)
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn check_len(actual: usize, expected: usize) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn slice_peak(re: &[i32], im: &[i32]) -> u32 {
    let mut peak = 0u32;
    for (&r, &i) in re.iter().zip(im.iter()) {
        peak = peak.max(r.unsigned_abs().max(i.unsigned_abs()));
    }
    peak
}

fn run_bfp32_stages(re: &mut [i32], im: &mut [i32], exp: i32, max_abs: u32, inverse: bool) -> i32 {
    run_bfp32_stages_with_peak(re, im, exp, max_abs, inverse).0
}

fn run_bfp32_stages_with_peak(
    re: &mut [i32],
    im: &mut [i32],
    mut exp: i32,
    mut max_abs: u32,
    inverse: bool,
) -> (i32, u32) {
    let n = re.len();
    let bits = n.trailing_zeros();
    let mut words = SplitWords { re, im };
    let mut q = if (bits & 1) == 1 {
        let s = headroom_shift_safe(max_abs, 1u32 << 29);
        exp += s as i32;
        max_abs = cfft_stage_r2_half1(&mut words, 0, n, n, s);
        2usize
    } else {
        1usize
    };

    while (q << 2) <= n {
        let safe = if q == 1 {
            RADIX4_Q1_SAFE_PEAK
        } else {
            RADIX4_SAFE_PEAK
        };
        let s = headroom_shift_safe(max_abs, safe);
        exp += s as i32;
        max_abs = cfft_stage_r4(&mut words, 0, n, n, q, inverse, s);
        q <<= 2;
    }
    (exp, max_abs)
}

fn apply_inverse_scale_sym(re: &mut [i32], im: &mut [i32], net_exp: i32) -> u64 {
    let lim = i32::MAX as i64;
    let mut sats = 0u64;
    for v in re.iter_mut().chain(im.iter_mut()) {
        let (out, sat) = scale_rne_sat(*v, net_exp, -lim, lim);
        *v = out as i32;
        if sat {
            sats = sats.saturating_add(1);
        }
    }
    sats
}
