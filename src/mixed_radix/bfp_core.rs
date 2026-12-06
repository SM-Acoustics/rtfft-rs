// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free BFP-32 Stockham DIT mixed-radix (`2, 3, 4, 5`) engine shared by `q31` and `q15`.
//!
//! Enforces Kalliojärvi & Astola (1996) per-radix headroom ceilings before every stage
//! (`R2 <= 2^29`, `R3/R4 <= 2^28`, `R5 <= 2^27`), computes all butterfly intermediates in `i64`
//! with single round-to-nearest-even stores to `i32`, and normalizes low-level inputs upward
//! on entry so `-60 dBFS` (`q31`) and `-40 dBFS` (`q15`) maintain full dynamic range.

use super::bfp_radix5::{stage_radix4_bfp32, stage_radix5_bfp32};
use crate::fixed_round::{round_shift_even_i32, round_shift_even_i64};
use crate::mixed_radix::FactorPlan;
use crate::mixed_radix::trig_fixed::{S3_Q31, twiddle_q31_rational};

const RADIX2_LIMIT_BITS: u32 = 29;
const RADIX3_LIMIT_BITS: u32 = 28;
const RADIX4_LIMIT_BITS: u32 = 28;
const RADIX5_LIMIT_BITS: u32 = 27;

#[inline]
const fn radix_limit_bits(radix: u8) -> u32 {
    match radix {
        2 => RADIX2_LIMIT_BITS,
        3 => RADIX3_LIMIT_BITS,
        4 => RADIX4_LIMIT_BITS,
        _ => RADIX5_LIMIT_BITS,
    }
}

/// Bitwise OR of absolute values of `re` and `im` (tracks peak magnitude without branching).
#[inline]
pub(crate) fn scan_or_abs(re: &[i32], im: &[i32]) -> u32 {
    let mut acc = 0u32;
    for (&r, &i) in re.iter().zip(im.iter()) {
        acc |= r.unsigned_abs() | i.unsigned_abs();
    }
    acc
}

/// Normalizes `(re, im)` before the first stage: shifts up for low-level signals or down for
/// near-full-scale signals so the peak sits just below `2^limit_bits`. Returns `exp_delta`.
#[inline]
fn normalize_initial(re: &mut [i32], im: &mut [i32], or_abs: u32, limit_bits: u32) -> i32 {
    let used_bits = 32 - or_abs.leading_zeros();
    if used_bits > limit_bits {
        let shift = used_bits - limit_bits;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r = round_shift_even_i32(*r, shift);
            *i = round_shift_even_i32(*i, shift);
        }
        shift as i32
    } else if used_bits < limit_bits {
        let shift = limit_bits - used_bits;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r <<= shift;
            *i <<= shift;
        }
        -(shift as i32)
    } else {
        0
    }
}

/// Downscales `(re, im)` if peak `>= 2^limit_bits`, returning the shift applied (`>= 0`).
#[inline]
fn ensure_headroom(re: &mut [i32], im: &mut [i32], or_abs: u32, limit_bits: u32) -> i32 {
    let used_bits = 32 - or_abs.leading_zeros();
    if used_bits > limit_bits {
        let shift = used_bits - limit_bits;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r = round_shift_even_i32(*r, shift);
            *i = round_shift_even_i32(*i, shift);
        }
        shift as i32
    } else {
        0
    }
}

/// Q1.31 complex multiply `(xr + j*xi) * (wr + j*wi)` returning `(i64, i64)` in Q1.31 scale.
#[inline(always)]
pub(super) fn cmul_q31_to_i64(xr: i32, xi: i32, wr: i32, wi: i32) -> (i64, i64) {
    let re = (xr as i64) * (wr as i64) - (xi as i64) * (wi as i64);
    let im = (xr as i64) * (wi as i64) + (xi as i64) * (wr as i64);
    (round_shift_even_i64(re, 31), round_shift_even_i64(im, 31))
}

#[inline(always)]
pub(super) fn mul_q31_i64(x: i64, c_q31: i32) -> i64 {
    round_shift_even_i64(x * (c_q31 as i64), 31)
}

#[inline(never)]
fn stage_radix2_bfp32(
    src_re: &[i32],
    src_im: &[i32],
    dst_re: &mut [i32],
    dst_im: &mut [i32],
    l: usize,
    m: usize,
    inverse: bool,
) -> u32 {
    let ml = m * l;
    let total = 2 * ml;
    if l == 0
        || m == 0
        || src_re.len() < total
        || src_im.len() < total
        || dst_re.len() < total
        || dst_im.len() < total
    {
        return 0;
    }
    let den = (2 * l) as u64;
    let mut or_abs = 0u32;
    for p in 0..l {
        let (wr, wi_raw) = twiddle_q31_rational(p as u64, den);
        let wi = if inverse { -wi_raw } else { wi_raw };
        for j in 0..m {
            let i0 = j * l + p;
            let i1 = ml + i0;
            let (Some(&v0r), Some(&v0i)) = (src_re.get(i0), src_im.get(i0)) else {
                continue;
            };
            let (Some(&v1r), Some(&v1i)) = (src_re.get(i1), src_im.get(i1)) else {
                continue;
            };
            let x0r = v0r as i64;
            let x0i = v0i as i64;
            let (t1r, t1i) = if p == 0 {
                (v1r as i64, v1i as i64)
            } else {
                cmul_q31_to_i64(v1r, v1i, wr, wi)
            };
            let y0r = (x0r + t1r) as i32;
            let y0i = (x0i + t1i) as i32;
            let y1r = (x0r - t1r) as i32;
            let y1i = (x0i - t1i) as i32;
            let o0 = j * (2 * l) + p;
            if let Some(s) = dst_re.get_mut(o0) {
                *s = y0r;
            }
            if let Some(s) = dst_im.get_mut(o0) {
                *s = y0i;
            }
            if let Some(s) = dst_re.get_mut(o0 + l) {
                *s = y1r;
            }
            if let Some(s) = dst_im.get_mut(o0 + l) {
                *s = y1i;
            }
            or_abs |=
                y0r.unsigned_abs() | y0i.unsigned_abs() | y1r.unsigned_abs() | y1i.unsigned_abs();
        }
    }
    or_abs
}

#[inline(never)]
fn stage_radix3_bfp32(
    src_re: &[i32],
    src_im: &[i32],
    dst_re: &mut [i32],
    dst_im: &mut [i32],
    l: usize,
    m: usize,
    inverse: bool,
) -> u32 {
    let ml = m * l;
    let total = 3 * ml;
    if l == 0
        || m == 0
        || src_re.len() < total
        || src_im.len() < total
        || dst_re.len() < total
        || dst_im.len() < total
    {
        return 0;
    }
    let den = (3 * l) as u64;
    let s3 = if inverse { -S3_Q31 } else { S3_Q31 };
    let mut or_abs = 0u32;
    for p in 0..l {
        let (w1r, w1i_raw) = twiddle_q31_rational(p as u64, den);
        let (w2r, w2i_raw) = twiddle_q31_rational((2 * p) as u64, den);
        let w1i = if inverse { -w1i_raw } else { w1i_raw };
        let w2i = if inverse { -w2i_raw } else { w2i_raw };
        for j in 0..m {
            let i0 = j * l + p;
            let (Some(&v0r), Some(&v0i)) = (src_re.get(i0), src_im.get(i0)) else {
                continue;
            };
            let (Some(&v1r), Some(&v1i)) = (src_re.get(ml + i0), src_im.get(ml + i0)) else {
                continue;
            };
            let (Some(&v2r), Some(&v2i)) = (src_re.get(2 * ml + i0), src_im.get(2 * ml + i0))
            else {
                continue;
            };
            let x0r = v0r as i64;
            let x0i = v0i as i64;
            let (x1r, x1i, x2r, x2i) = if p == 0 {
                (v1r as i64, v1i as i64, v2r as i64, v2i as i64)
            } else {
                let (a, b) = cmul_q31_to_i64(v1r, v1i, w1r, w1i);
                let (c, d) = cmul_q31_to_i64(v2r, v2i, w2r, w2i);
                (a, b, c, d)
            };
            let t1r = x1r + x2r;
            let t1i = x1i + x2i;
            let y0r = (x0r + t1r) as i32;
            let y0i = (x0i + t1i) as i32;
            let m1r = x0r - round_shift_even_i64(t1r, 1);
            let m1i = x0i - round_shift_even_i64(t1i, 1);
            let m2r = mul_q31_i64(x1r - x2r, s3);
            let m2i = mul_q31_i64(x1i - x2i, s3);
            let y1r = (m1r + m2i) as i32;
            let y1i = (m1i - m2r) as i32;
            let y2r = (m1r - m2i) as i32;
            let y2i = (m1i + m2r) as i32;
            let o0 = j * (3 * l) + p;
            if let Some(s) = dst_re.get_mut(o0) {
                *s = y0r;
            }
            if let Some(s) = dst_im.get_mut(o0) {
                *s = y0i;
            }
            if let Some(s) = dst_re.get_mut(o0 + l) {
                *s = y1r;
            }
            if let Some(s) = dst_im.get_mut(o0 + l) {
                *s = y1i;
            }
            if let Some(s) = dst_re.get_mut(o0 + 2 * l) {
                *s = y2r;
            }
            if let Some(s) = dst_im.get_mut(o0 + 2 * l) {
                *s = y2i;
            }
            or_abs |= y0r.unsigned_abs()
                | y0i.unsigned_abs()
                | y1r.unsigned_abs()
                | y1i.unsigned_abs()
                | y2r.unsigned_abs()
                | y2i.unsigned_abs();
        }
    }
    or_abs
}

/// Runs unnormalized BFP-32 mixed-radix Stockham DIT in-place on `(re, im)` using
/// `(scr_re, scr_im)` of length `plan.len` each.
pub(crate) fn mixed_cfft_bfp32_in_place(
    plan: &FactorPlan,
    re: &mut [i32],
    im: &mut [i32],
    scr_re: &mut [i32],
    scr_im: &mut [i32],
    inverse: bool,
) -> (i32, u32, bool) {
    let n = plan.len;
    if re.len() < n || im.len() < n || scr_re.len() < n || scr_im.len() < n {
        return (0, 0, true);
    }
    let re = &mut re[..n];
    let im = &mut im[..n];
    let scr_re = &mut scr_re[..n];
    let scr_im = &mut scr_im[..n];

    let mut or_abs = scan_or_abs(re, im);
    if or_abs == 0 {
        return (0, 0, true);
    }

    let stages = plan.stages();
    let mut exp = normalize_initial(re, im, or_abs, radix_limit_bits(stages[0]));
    or_abs = scan_or_abs(re, im);

    let mut l = 1usize;
    let mut src_is_primary = true;

    for (idx, &radix) in stages.iter().enumerate() {
        let r = radix as usize;
        let m = n / (r * l);
        if idx > 0 {
            let lim = radix_limit_bits(radix);
            if src_is_primary {
                exp += ensure_headroom(re, im, or_abs, lim);
            } else {
                exp += ensure_headroom(scr_re, scr_im, or_abs, lim);
            }
        }
        or_abs = if src_is_primary {
            match radix {
                2 => stage_radix2_bfp32(re, im, scr_re, scr_im, l, m, inverse),
                3 => stage_radix3_bfp32(re, im, scr_re, scr_im, l, m, inverse),
                4 => stage_radix4_bfp32(re, im, scr_re, scr_im, l, m, inverse),
                _ => stage_radix5_bfp32(re, im, scr_re, scr_im, l, m, inverse),
            }
        } else {
            match radix {
                2 => stage_radix2_bfp32(scr_re, scr_im, re, im, l, m, inverse),
                3 => stage_radix3_bfp32(scr_re, scr_im, re, im, l, m, inverse),
                4 => stage_radix4_bfp32(scr_re, scr_im, re, im, l, m, inverse),
                _ => stage_radix5_bfp32(scr_re, scr_im, re, im, l, m, inverse),
            }
        };
        src_is_primary = !src_is_primary;
        l *= r;
    }

    if !src_is_primary {
        re.copy_from_slice(scr_re);
        im.copy_from_slice(scr_im);
    }

    (exp, or_abs, or_abs == 0)
}
