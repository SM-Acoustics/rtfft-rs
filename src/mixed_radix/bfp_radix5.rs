// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free BFP-32 Stockham DIT Radix-4 and Radix-5 stages shared by `q31` and `q15`.
//!
//! Marked `#[inline(never)]` so each radix stage maintains an independent compact stack frame
//! (`<= 256 B` on 32-bit embedded targets). Uses iterator/slice splitting to avoid bounds panics
//! inside inner loops.

use crate::fixed_round::round_shift_even_i64;
use crate::mixed_radix::bfp_core::{cmul_q31_to_i64, mul_q31_i64};
use crate::mixed_radix::trig_fixed::{K51_Q31, S51_Q31, S52_Q31, twiddle_q31_rational};

#[inline(never)]
pub(super) fn stage_radix4_bfp32(
    src_re: &[i32],
    src_im: &[i32],
    dst_re: &mut [i32],
    dst_im: &mut [i32],
    l: usize,
    m: usize,
    inverse: bool,
) -> u32 {
    let ml = m * l;
    let total = 4 * ml;
    if l == 0
        || m == 0
        || src_re.len() < total
        || src_im.len() < total
        || dst_re.len() < total
        || dst_im.len() < total
    {
        return 0;
    }
    let den = (4 * l) as u64;
    let mut or_abs = 0u32;
    let (s0r, rest) = src_re[..total].split_at(ml);
    let (s1r, rest) = rest.split_at(ml);
    let (s2r, s3r) = rest.split_at(ml);
    let (s0i, rest) = src_im[..total].split_at(ml);
    let (s1i, rest) = rest.split_at(ml);
    let (s2i, s3i) = rest.split_at(ml);

    for p in 0..l {
        let (w1r, w1i_raw) = twiddle_q31_rational(p as u64, den);
        let (w2r, w2i_raw) = twiddle_q31_rational((2 * p) as u64, den);
        let (w3r, w3i_raw) = twiddle_q31_rational((3 * p) as u64, den);
        let w1i = if inverse { -w1i_raw } else { w1i_raw };
        let w2i = if inverse { -w2i_raw } else { w2i_raw };
        let w3i = if inverse { -w3i_raw } else { w3i_raw };

        for j in 0..m {
            let idx = j * l + p;
            let (Some(&v0r), Some(&v0i)) = (s0r.get(idx), s0i.get(idx)) else {
                continue;
            };
            let (Some(&v1r), Some(&v1i)) = (s1r.get(idx), s1i.get(idx)) else {
                continue;
            };
            let (Some(&v2r), Some(&v2i)) = (s2r.get(idx), s2i.get(idx)) else {
                continue;
            };
            let (Some(&v3r), Some(&v3i)) = (s3r.get(idx), s3i.get(idx)) else {
                continue;
            };

            let x0r = v0r as i64;
            let x0i = v0i as i64;
            let (x1r, x1i, x2r, x2i, x3r, x3i) = if p == 0 {
                (
                    v1r as i64, v1i as i64, v2r as i64, v2i as i64, v3r as i64, v3i as i64,
                )
            } else {
                let (a, b) = cmul_q31_to_i64(v1r, v1i, w1r, w1i);
                let (c, d) = cmul_q31_to_i64(v2r, v2i, w2r, w2i);
                let (e, f) = cmul_q31_to_i64(v3r, v3i, w3r, w3i);
                (a, b, c, d, e, f)
            };

            let a0r = x0r + x2r;
            let a0i = x0i + x2i;
            let a1r = x0r - x2r;
            let a1i = x0i - x2i;
            let b0r = x1r + x3r;
            let b0i = x1i + x3i;
            let b1r = x1r - x3r;
            let b1i = x1i - x3i;

            let y0r = (a0r + b0r) as i32;
            let y0i = (a0i + b0i) as i32;
            let y2r = (a0r - b0r) as i32;
            let y2i = (a0i - b0i) as i32;
            let (y1r, y1i, y3r, y3i) = if inverse {
                (
                    (a1r - b1i) as i32,
                    (a1i + b1r) as i32,
                    (a1r + b1i) as i32,
                    (a1i - b1r) as i32,
                )
            } else {
                (
                    (a1r + b1i) as i32,
                    (a1i - b1r) as i32,
                    (a1r - b1i) as i32,
                    (a1i + b1r) as i32,
                )
            };

            let o0 = j * (4 * l) + p;
            if let Some(slot) = dst_re.get_mut(o0) {
                *slot = y0r;
            }
            if let Some(slot) = dst_im.get_mut(o0) {
                *slot = y0i;
            }
            if let Some(slot) = dst_re.get_mut(o0 + l) {
                *slot = y1r;
            }
            if let Some(slot) = dst_im.get_mut(o0 + l) {
                *slot = y1i;
            }
            if let Some(slot) = dst_re.get_mut(o0 + 2 * l) {
                *slot = y2r;
            }
            if let Some(slot) = dst_im.get_mut(o0 + 2 * l) {
                *slot = y2i;
            }
            if let Some(slot) = dst_re.get_mut(o0 + 3 * l) {
                *slot = y3r;
            }
            if let Some(slot) = dst_im.get_mut(o0 + 3 * l) {
                *slot = y3i;
            }
            or_abs |= y0r.unsigned_abs()
                | y0i.unsigned_abs()
                | y1r.unsigned_abs()
                | y1i.unsigned_abs()
                | y2r.unsigned_abs()
                | y2i.unsigned_abs()
                | y3r.unsigned_abs()
                | y3i.unsigned_abs();
        }
    }
    or_abs
}

#[inline(never)]
pub(super) fn stage_radix5_bfp32(
    src_re: &[i32],
    src_im: &[i32],
    dst_re: &mut [i32],
    dst_im: &mut [i32],
    l: usize,
    m: usize,
    inverse: bool,
) -> u32 {
    let ml = m * l;
    let total = 5 * ml;
    if l == 0
        || m == 0
        || src_re.len() < total
        || src_im.len() < total
        || dst_re.len() < total
        || dst_im.len() < total
    {
        return 0;
    }
    let den = (5 * l) as u64;
    let s51 = if inverse { -S51_Q31 } else { S51_Q31 };
    let s52 = if inverse { -S52_Q31 } else { S52_Q31 };
    let mut or_abs = 0u32;

    for p in 0..l {
        let (w1r, w1i_raw) = twiddle_q31_rational(p as u64, den);
        let (w2r, w2i_raw) = twiddle_q31_rational((2 * p) as u64, den);
        let (w3r, w3i_raw) = twiddle_q31_rational((3 * p) as u64, den);
        let (w4r, w4i_raw) = twiddle_q31_rational((4 * p) as u64, den);
        let w1i = if inverse { -w1i_raw } else { w1i_raw };
        let w2i = if inverse { -w2i_raw } else { w2i_raw };
        let w3i = if inverse { -w3i_raw } else { w3i_raw };
        let w4i = if inverse { -w4i_raw } else { w4i_raw };

        for j in 0..m {
            let idx = j * l + p;
            let (Some(&v0r), Some(&v0i)) = (src_re.get(idx), src_im.get(idx)) else {
                continue;
            };
            let (Some(&v1r), Some(&v1i)) = (src_re.get(ml + idx), src_im.get(ml + idx)) else {
                continue;
            };
            let (Some(&v2r), Some(&v2i)) = (src_re.get(2 * ml + idx), src_im.get(2 * ml + idx))
            else {
                continue;
            };
            let (Some(&v3r), Some(&v3i)) = (src_re.get(3 * ml + idx), src_im.get(3 * ml + idx))
            else {
                continue;
            };
            let (Some(&v4r), Some(&v4i)) = (src_re.get(4 * ml + idx), src_im.get(4 * ml + idx))
            else {
                continue;
            };

            let (t1r, t1i, t3r, t3i) = {
                let (x1r, x1i, x4r, x4i) = if p == 0 {
                    (v1r as i64, v1i as i64, v4r as i64, v4i as i64)
                } else {
                    let (a, b) = cmul_q31_to_i64(v1r, v1i, w1r, w1i);
                    let (g, h) = cmul_q31_to_i64(v4r, v4i, w4r, w4i);
                    (a, b, g, h)
                };
                (x1r + x4r, x1i + x4i, x1r - x4r, x1i - x4i)
            };
            let (t2r, t2i, t4r, t4i) = {
                let (x2r, x2i, x3r, x3i) = if p == 0 {
                    (v2r as i64, v2i as i64, v3r as i64, v3i as i64)
                } else {
                    let (c, d) = cmul_q31_to_i64(v2r, v2i, w2r, w2i);
                    let (e, f) = cmul_q31_to_i64(v3r, v3i, w3r, w3i);
                    (c, d, e, f)
                };
                (x2r + x3r, x2i + x3i, x2r - x3r, x2i - x3i)
            };

            let x0r = v0r as i64;
            let x0i = v0i as i64;
            let (t5r, t5i) = (t1r + t2r, t1i + t2i);

            let y0r = (x0r + t5r) as i32;
            let y0i = (x0i + t5i) as i32;
            let m0r = x0r - round_shift_even_i64(t5r, 2);
            let m0i = x0i - round_shift_even_i64(t5i, 2);
            let m1r = mul_q31_i64(t1r - t2r, K51_Q31);
            let m1i = mul_q31_i64(t1i - t2i, K51_Q31);
            let (r1r, r1i) = (m0r + m1r, m0i + m1i);
            let (r2r, r2i) = (m0r - m1r, m0i - m1i);
            let q1r = mul_q31_i64(t3r, s51) + mul_q31_i64(t4r, s52);
            let q1i = mul_q31_i64(t3i, s51) + mul_q31_i64(t4i, s52);
            let q2r = mul_q31_i64(t3r, s52) - mul_q31_i64(t4r, s51);
            let q2i = mul_q31_i64(t3i, s52) - mul_q31_i64(t4i, s51);

            let y1r = (r1r + q1i) as i32;
            let y1i = (r1i - q1r) as i32;
            let y4r = (r1r - q1i) as i32;
            let y4i = (r1i + q1r) as i32;
            let y2r = (r2r + q2i) as i32;
            let y2i = (r2i - q2r) as i32;
            let y3r = (r2r - q2i) as i32;
            let y3i = (r2i + q2r) as i32;

            let o0 = j * (5 * l) + p;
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
            if let Some(s) = dst_re.get_mut(o0 + 3 * l) {
                *s = y3r;
            }
            if let Some(s) = dst_im.get_mut(o0 + 3 * l) {
                *s = y3i;
            }
            if let Some(s) = dst_re.get_mut(o0 + 4 * l) {
                *s = y4r;
            }
            if let Some(s) = dst_im.get_mut(o0 + 4 * l) {
                *s = y4i;
            }
            or_abs |= y0r.unsigned_abs()
                | y0i.unsigned_abs()
                | y1r.unsigned_abs()
                | y1i.unsigned_abs()
                | y2r.unsigned_abs()
                | y2i.unsigned_abs()
                | y3r.unsigned_abs()
                | y3i.unsigned_abs()
                | y4r.unsigned_abs()
                | y4i.unsigned_abs();
        }
    }
    or_abs
}
