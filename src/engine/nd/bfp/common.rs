// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared per-pencil BFP exponent alignment and Q1.15 packing primitives for 2D/3D fixed-point
//! transforms (Drumond et al., NeurIPS 2018, arXiv:1804.01526).

#[cfg(feature = "q15")]
use crate::engine::mixed_radix::bfp::kernel::scan_or_abs;
use crate::error::FftError;
use ::rtcore_dsp::fixed::round::round_shift_even_i32;

#[inline]
pub(in crate::engine::nd) fn check_buf(actual: usize, expected: usize) -> Result<(), FftError> {
    if actual != expected {
        return Err(FftError::BufferLenMismatch { expected, actual });
    }
    Ok(())
}

#[inline]
pub(in crate::engine::nd) fn check_scratch(
    provided: usize,
    required: usize,
) -> Result<(), FftError> {
    if provided < required {
        return Err(FftError::ScratchTooSmall { required, provided });
    }
    Ok(())
}

/// Aligns a gathered pencil `(l_re[0..len], l_im[0..len])` whose element `i` has individual
/// block exponent `elem_exps[i]` onto an optimal shared block exponent `target_exp` with peak
/// magnitude `< 2^27`. Returns `(target_exp, is_zero)`.
#[inline(never)]
pub(in crate::engine::nd) fn align_pencil_to_shared_exp(
    l_re: &mut [i32],
    l_im: &mut [i32],
    elem_exps: &[i32],
) -> (i32, bool) {
    let mut has_nz = false;
    let mut max_eff = i32::MIN;
    for ((&r, &i), &e) in l_re.iter().zip(l_im.iter()).zip(elem_exps.iter()) {
        let m = r.unsigned_abs() | i.unsigned_abs();
        if m != 0 {
            let eff = e + (32 - m.leading_zeros() as i32);
            if !has_nz || eff > max_eff {
                max_eff = eff;
                has_nz = true;
            }
        }
    }
    if !has_nz {
        return (0, true);
    }
    let target_exp = max_eff - 27;
    for ((r, i), &e) in l_re.iter_mut().zip(l_im.iter_mut()).zip(elem_exps.iter()) {
        let diff = target_exp - e;
        if diff > 0 {
            let sh = diff as u32;
            if sh >= 31 {
                *r = 0;
                *i = 0;
            } else {
                *r = round_shift_even_i32(*r, sh);
                *i = round_shift_even_i32(*i, sh);
            }
        } else if diff < 0 {
            let sh = (-diff) as u32;
            if sh < 31 {
                *r <<= sh;
                *i <<= sh;
            }
        }
    }
    (target_exp, false)
}

#[cfg(feature = "q15")]
#[inline]
fn rshift_i32(v: i32, sh: u32) -> i32 {
    if sh == 0 {
        v
    } else {
        round_shift_even_i32(v, sh)
    }
}

/// Computes optimal Q1.15 right shift `sh` and output exponent `exp_q15` for a BFP-32 pencil.
#[cfg(feature = "q15")]
#[inline(never)]
pub(in crate::engine::nd) fn q15_pencil_shift(
    in_re: &[i32],
    in_im: &[i32],
    exp: i32,
) -> Option<(u32, i8)> {
    let peak = scan_or_abs(in_re, in_im);
    if peak == 0 {
        return None;
    }
    let used = 32 - peak.leading_zeros();
    let mut sh = used.saturating_sub(15);
    let mut max_r = 0u32;
    for (&r, &i) in in_re.iter().zip(in_im.iter()) {
        max_r |= rshift_i32(r, sh).unsigned_abs() | rshift_i32(i, sh).unsigned_abs();
    }
    if max_r > i16::MAX as u32 {
        sh += 1;
    }
    let out_exp = (exp + (sh as i32) - 16).clamp(i8::MIN as i32, i8::MAX as i32) as i8;
    Some((sh, out_exp))
}

/// Rounds one BFP-32 value with right shift `sh` to symmetric Q1.15 `[-i16::MAX, +i16::MAX]`.
#[cfg(feature = "q15")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::nd) fn pack_one_q15(v: i32, sh: u32) -> i16 {
    rshift_i32(v, sh).clamp(-i16::MAX as i32, i16::MAX as i32) as i16
}
