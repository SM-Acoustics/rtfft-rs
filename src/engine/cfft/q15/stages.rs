// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Radix-2 BFP-16 butterfly stages and twiddle/normalization helpers.

use super::helpers::{bfp_downscale_i32_stage, round_shift_even_i32, round_shift_even_i64};
use super::tables::{Q15_TW_QUARTER, TWIDDLE_COS_Q_2048};
use crate::engine::rfft::q15::MAX_FIXED_FFT;
use crate::plan::fft::FftSize;

#[inline]
pub(crate) const fn bit_reverse(x: usize, bits: u32) -> usize {
    x.reverse_bits() >> (usize::BITS - bits)
}

/// Returns `(cos, sin)` of `2*pi*idx/2048` in Q1.15 held in `i32` (`idx in 0..1024`),
/// with exact unit values `cos(0) = 1` and `sin(pi/2) = 1` represented as `32768`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn twiddle_q15(idx: usize) -> (i32, i32) {
    let idx = idx & (2 * Q15_TW_QUARTER - 1);
    if idx == 0 {
        (32768, 0)
    } else if idx == Q15_TW_QUARTER {
        (0, 32768)
    } else if idx < Q15_TW_QUARTER {
        (
            TWIDDLE_COS_Q_2048[idx] as i32,
            TWIDDLE_COS_Q_2048[Q15_TW_QUARTER - idx] as i32,
        )
    } else {
        let rem = idx - Q15_TW_QUARTER;
        (
            -(TWIDDLE_COS_Q_2048[Q15_TW_QUARTER - rem] as i32),
            TWIDDLE_COS_Q_2048[rem] as i32,
        )
    }
}

/// Left shift that brings `peak` (`> 0`) into `[16384, 32767]` (full 15-bit mantissa).
/// Returns `0` when `peak` already uses 15 or more bits.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn normalize_shift(peak: u32) -> u32 {
    let bits = 32 - peak.leading_zeros();
    15u32.saturating_sub(bits)
}

/// Scales `v * 2^shift` with convergent rounding for negative shifts (saturating in `i64`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn scale_pow2(v: i64, shift: i32) -> i64 {
    if shift > 0 {
        v.saturating_mul(1i64 << (shift as u32).min(40))
    } else if shift < 0 {
        let s = ((-shift) as u32).min(62);
        round_shift_even_i64(v, s)
    } else {
        v
    }
}

/// Peak magnitude of a Hermitian split-complex spectrum (`spec_re[0..=half]`, `spec_im[1..half]`).
#[inline]
pub(crate) fn spectrum_peak(spec_re: &[i16], spec_im: &[i16], half: usize) -> u32 {
    let mut peak = (spec_re[0] as i32)
        .unsigned_abs()
        .max((spec_re[half] as i32).unsigned_abs());
    for k in 1..half {
        peak = peak
            .max((spec_re[k] as i32).unsigned_abs())
            .max((spec_im[k] as i32).unsigned_abs());
    }
    peak
}

/// Scales and saturates reconstructed time samples into `time_out`, returning saturation count.
#[inline]
pub(crate) fn write_q15_inverse_output(re: &[i32], net_exp: i32, time_out: &mut [i16]) -> u64 {
    let mut sat_count = 0u64;
    for (dst, &v) in time_out.iter_mut().zip(re.iter()) {
        let scaled = scale_pow2(v as i64, net_exp);
        if scaled > i16::MAX as i64 {
            *dst = i16::MAX;
            sat_count = sat_count.saturating_add(1);
        } else if scaled < i16::MIN as i64 {
            *dst = i16::MIN;
            sat_count = sat_count.saturating_add(1);
        } else {
            *dst = scaled as i16;
        }
    }
    sat_count
}

/// Executes one radix-2 DIT butterfly stage (`half = 1, 2, ..., n/2`) on `re[0..n]`, `im[0..n]`
/// plus per-stage BFP downscaling, returning the BFP right-shift applied (`0..=2`).
#[inline]
pub(crate) fn cfft_radix2_bfp_stage(
    re: &mut [i32],
    im: &mut [i32],
    n: usize,
    half: usize,
    inverse: bool,
) -> i32 {
    let step = half << 1;
    if step == 0 || re.len() < n || im.len() < n {
        return 0;
    }
    let tw_stride = MAX_FIXED_FFT / step;
    let re = &mut re[..n];
    let im = &mut im[..n];

    for (r_blk, i_blk) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
        let (r0, r1) = r_blk.split_at_mut(half);
        let (i0, i1) = i_blk.split_at_mut(half);
        for (k, (((ar, ai), br), bi)) in r0
            .iter_mut()
            .zip(i0.iter_mut())
            .zip(r1.iter_mut())
            .zip(i1.iter_mut())
            .enumerate()
        {
            let (wr, ws) = twiddle_q15(k * tw_stride);
            let wi = if inverse { ws } else { -ws };
            let (avr, avi, bvr, bvi) = (*ar, *ai, *br, *bi);
            let tr = round_shift_even_i32(wr * bvr - wi * bvi, 15);
            let ti = round_shift_even_i32(wr * bvi + wi * bvr, 15);
            *ar = avr + tr;
            *ai = avi + ti;
            *br = avr - tr;
            *bi = avi - ti;
        }
    }

    // Per-stage BFP downscaling guarantees |re|, |im| <= 32767 before next stage.
    bfp_downscale_i32_stage(re, im) as i32
}

/// Core in-place radix-2 DIT complex FFT on `re[0..n]`, `im[0..n]` in `i32` with per-stage
/// BFP downscaling. `inverse = false` uses `exp(-j 2*pi*k/N)`; `inverse = true` uses
/// `exp(+j 2*pi*k/N)` (unnormalized; caller subtracts `log2(N)` from the block exponent).
pub(crate) fn cfft_radix2_bfp(re: &mut [i32], im: &mut [i32], size: FftSize, inverse: bool) -> i8 {
    let n = size.len();
    let bits = size.log2();

    // Bit-reversal permutation
    for i in 0..n {
        let j = bit_reverse(i, bits);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut total_exp: i32 = 0;
    let mut half = 1usize;
    while half < n {
        total_exp += cfft_radix2_bfp_stage(re, im, n, half, inverse);
        half <<= 1;
    }

    total_exp.clamp(i8::MIN as i32, i8::MAX as i32) as i8
}
