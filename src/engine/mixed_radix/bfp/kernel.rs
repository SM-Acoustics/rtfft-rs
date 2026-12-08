// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free BFP-32 Stockham DIT mixed-radix (`2, 3, 4, 5`) engine shared by `q31` and `q15`.
//!
//! Enforces Kalliojärvi & Astola (1996) per-radix headroom ceilings before every stage
//! (`R2 <= 2^29`, `R3/R4 <= 2^28`, `R5 <= 2^27`), computes all butterfly intermediates in `i64`
//! with single round-to-nearest-even stores to `i32`, and normalizes low-level inputs upward
//! on entry so `-60 dBFS` (`q31`) and `-40 dBFS` (`q15`) maintain full dynamic range.
//!
//! Uses `split_at_checked` + `chunks_exact(l)` + `split_at_mut(l)` for compile-time bounds-check
//! elision without `.get()`/`.get_mut()` branches, and reuses `TWIDDLE_COS_Q31_2048` whenever
//! `den` divides `2048`.

use crate::engine::mixed_radix::bfp::radix5::{stage_radix4_bfp32, stage_radix5_bfp32};
use crate::engine::mixed_radix::trig::fixed::{S3_Q31, twiddle_q31_fast};
use crate::plan::factor::FactorPlan;
use ::rtcore_dsp::fixed::round::{round_shift_even_i32, round_shift_even_i64};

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
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::mixed_radix) fn cmul_q31_to_i64(
    xr: i32,
    xi: i32,
    wr: i32,
    wi: i32,
) -> (i64, i64) {
    let re = (xr as i64) * (wr as i64) - (xi as i64) * (wi as i64);
    let im = (xr as i64) * (wi as i64) + (xi as i64) * (wr as i64);
    (round_shift_even_i64(re, 31), round_shift_even_i64(im, 31))
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::mixed_radix) fn mul_q31_i64(x: i64, c_q31: i32) -> i64 {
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
    let Some(rl) = 2usize.checked_mul(l) else {
        return 0;
    };
    let Some(ml) = m.checked_mul(l) else {
        return 0;
    };
    let Some(total) = 2usize.checked_mul(ml) else {
        return 0;
    };
    if l == 0 || m == 0 {
        return 0;
    }
    let (Some((sr, _)), Some((si, _)), Some((dr, _)), Some((di, _))) = (
        src_re.split_at_checked(total),
        src_im.split_at_checked(total),
        dst_re.split_at_mut_checked(total),
        dst_im.split_at_mut_checked(total),
    ) else {
        return 0;
    };
    let (Some((s0r, s1r)), Some((s0i, s1i))) = (sr.split_at_checked(ml), si.split_at_checked(ml))
    else {
        return 0;
    };
    let den = rl as u64;
    let mut or_abs = 0u32;

    for p in 0..l {
        let (wr, wi_raw) = twiddle_q31_fast(p as u64, den);
        let wi = if inverse { -wi_raw } else { wi_raw };
        for (((r0r, r0i), (r1r, r1i)), (dor, doi)) in s0r
            .chunks_exact(l)
            .zip(s0i.chunks_exact(l))
            .zip(s1r.chunks_exact(l).zip(s1i.chunks_exact(l)))
            .zip(dr.chunks_exact_mut(rl).zip(di.chunks_exact_mut(rl)))
        {
            let (v0r, v0i) = (r0r[p], r0i[p]);
            let (v1r, v1i) = (r1r[p], r1i[p]);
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
            let (Some((d0r, d1r)), Some((d0i, d1i))) =
                (dor.split_at_mut_checked(l), doi.split_at_mut_checked(l))
            else {
                continue;
            };
            d0r[p] = y0r;
            d0i[p] = y0i;
            d1r[p] = y1r;
            d1i[p] = y1i;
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
    let Some(rl) = 3usize.checked_mul(l) else {
        return 0;
    };
    let Some(ml) = m.checked_mul(l) else {
        return 0;
    };
    let Some(total) = 3usize.checked_mul(ml) else {
        return 0;
    };
    if l == 0 || m == 0 {
        return 0;
    }
    let (Some((sr, _)), Some((si, _)), Some((dr, _)), Some((di, _))) = (
        src_re.split_at_checked(total),
        src_im.split_at_checked(total),
        dst_re.split_at_mut_checked(total),
        dst_im.split_at_mut_checked(total),
    ) else {
        return 0;
    };
    let Some((s0r, rem)) = sr.split_at_checked(ml) else {
        return 0;
    };
    let Some((s1r, s2r)) = rem.split_at_checked(ml) else {
        return 0;
    };
    let Some((s0i, rem)) = si.split_at_checked(ml) else {
        return 0;
    };
    let Some((s1i, s2i)) = rem.split_at_checked(ml) else {
        return 0;
    };
    let den = rl as u64;
    let s3 = if inverse { -S3_Q31 } else { S3_Q31 };
    let mut or_abs = 0u32;

    for p in 0..l {
        let (w1r, w1i_raw) = twiddle_q31_fast(p as u64, den);
        let (w2r, w2i_raw) = twiddle_q31_fast((2 * p) as u64, den);
        let w1i = if inverse { -w1i_raw } else { w1i_raw };
        let w2i = if inverse { -w2i_raw } else { w2i_raw };
        for ((((r0r, r0i), (r1r, r1i)), (r2r, r2i)), (dor, doi)) in s0r
            .chunks_exact(l)
            .zip(s0i.chunks_exact(l))
            .zip(s1r.chunks_exact(l).zip(s1i.chunks_exact(l)))
            .zip(s2r.chunks_exact(l).zip(s2i.chunks_exact(l)))
            .zip(dr.chunks_exact_mut(rl).zip(di.chunks_exact_mut(rl)))
        {
            let (v0r, v0i) = (r0r[p], r0i[p]);
            let (v1r, v1i) = (r1r[p], r1i[p]);
            let (v2r, v2i) = (r2r[p], r2i[p]);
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
            let (Some((d0r, rem_r)), Some((d0i, rem_i))) =
                (dor.split_at_mut_checked(l), doi.split_at_mut_checked(l))
            else {
                continue;
            };
            let (Some((d1r, rem_r)), Some((d1i, rem_i))) =
                (rem_r.split_at_mut_checked(l), rem_i.split_at_mut_checked(l))
            else {
                continue;
            };
            let (Some((d2r, _)), Some((d2i, _))) =
                (rem_r.split_at_mut_checked(l), rem_i.split_at_mut_checked(l))
            else {
                continue;
            };
            d0r[p] = y0r;
            d0i[p] = y0i;
            d1r[p] = y1r;
            d1i[p] = y1i;
            d2r[p] = y2r;
            d2i[p] = y2i;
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
    let (Some((re, _)), Some((im, _)), Some((scr_re, _)), Some((scr_im, _))) = (
        re.split_at_mut_checked(n),
        im.split_at_mut_checked(n),
        scr_re.split_at_mut_checked(n),
        scr_im.split_at_mut_checked(n),
    ) else {
        return (0, 0, true);
    };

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
