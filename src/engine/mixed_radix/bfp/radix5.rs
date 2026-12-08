// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free BFP-32 Stockham DIT Radix-4 and Radix-5 stages shared by `q31` and `q15`.
//!
//! Marked `#[inline(never)]` so each radix stage maintains an independent compact stack frame
//! (`<= 320 B` on `riscv32imac` / `<= 448 B` on `thumbv6m`). Uses `split_at_checked` +
//! `chunks_exact(l)` + `split_at_mut(l)` for compile-time bounds-check elision (zero `.get()`
//! branches, zero panic edges) and reuses `TWIDDLE_COS_Q31_2048` whenever `den` divides `2048`.

use crate::engine::mixed_radix::bfp::kernel::{cmul_q31_to_i64, mul_q31_i64};
use crate::engine::mixed_radix::trig::fixed::{K51_Q31, S51_Q31, S52_Q31, twiddle_q31_fast};
use ::rtcore_dsp::fixed::round::round_shift_even_i64;

#[inline(never)]
pub(in crate::engine::mixed_radix) fn stage_radix4_bfp32(
    src_re: &[i32],
    src_im: &[i32],
    dst_re: &mut [i32],
    dst_im: &mut [i32],
    l: usize,
    m: usize,
    inverse: bool,
) -> u32 {
    let Some(rl) = 4usize.checked_mul(l) else {
        return 0;
    };
    let Some(ml) = m.checked_mul(l) else {
        return 0;
    };
    let Some(total) = 4usize.checked_mul(ml) else {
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
    let Some((s0r, rest)) = sr.split_at_checked(ml) else {
        return 0;
    };
    let Some((s1r, rest)) = rest.split_at_checked(ml) else {
        return 0;
    };
    let Some((s2r, s3r)) = rest.split_at_checked(ml) else {
        return 0;
    };
    let Some((s0i, rest)) = si.split_at_checked(ml) else {
        return 0;
    };
    let Some((s1i, rest)) = rest.split_at_checked(ml) else {
        return 0;
    };
    let Some((s2i, s3i)) = rest.split_at_checked(ml) else {
        return 0;
    };
    let den = rl as u64;
    let mut or_abs = 0u32;

    for p in 0..l {
        let (w1r, w1i_raw) = twiddle_q31_fast(p as u64, den);
        let (w2r, w2i_raw) = twiddle_q31_fast((2 * p) as u64, den);
        let (w3r, w3i_raw) = twiddle_q31_fast((3 * p) as u64, den);
        let w1i = if inverse { -w1i_raw } else { w1i_raw };
        let w2i = if inverse { -w2i_raw } else { w2i_raw };
        let w3i = if inverse { -w3i_raw } else { w3i_raw };

        for ((((r0r, r0i), (r1r, r1i)), ((r2r, r2i), (r3r, r3i))), (dor, doi)) in s0r
            .chunks_exact(l)
            .zip(s0i.chunks_exact(l))
            .zip(s1r.chunks_exact(l).zip(s1i.chunks_exact(l)))
            .zip(
                s2r.chunks_exact(l)
                    .zip(s2i.chunks_exact(l))
                    .zip(s3r.chunks_exact(l).zip(s3i.chunks_exact(l))),
            )
            .zip(dr.chunks_exact_mut(rl).zip(di.chunks_exact_mut(rl)))
        {
            let (v0r, v0i) = (r0r[p], r0i[p]);
            let (v1r, v1i) = (r1r[p], r1i[p]);
            let (v2r, v2i) = (r2r[p], r2i[p]);
            let (v3r, v3i) = (r3r[p], r3i[p]);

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
            let (Some((d2r, rem_r)), Some((d2i, rem_i))) =
                (rem_r.split_at_mut_checked(l), rem_i.split_at_mut_checked(l))
            else {
                continue;
            };
            let (Some((d3r, _)), Some((d3i, _))) =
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
            d3r[p] = y3r;
            d3i[p] = y3i;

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
pub(in crate::engine::mixed_radix) fn stage_radix5_bfp32(
    src_re: &[i32],
    src_im: &[i32],
    dst_re: &mut [i32],
    dst_im: &mut [i32],
    l: usize,
    m: usize,
    inverse: bool,
) -> u32 {
    let Some(rl) = 5usize.checked_mul(l) else {
        return 0;
    };
    let Some(ml) = m.checked_mul(l) else {
        return 0;
    };
    let Some(total) = 5usize.checked_mul(ml) else {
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
    let Some((s1r, rem)) = rem.split_at_checked(ml) else {
        return 0;
    };
    let Some((s2r, rem)) = rem.split_at_checked(ml) else {
        return 0;
    };
    let Some((s3r, s4r)) = rem.split_at_checked(ml) else {
        return 0;
    };
    let Some((s0i, rem)) = si.split_at_checked(ml) else {
        return 0;
    };
    let Some((s1i, rem)) = rem.split_at_checked(ml) else {
        return 0;
    };
    let Some((s2i, rem)) = rem.split_at_checked(ml) else {
        return 0;
    };
    let Some((s3i, s4i)) = rem.split_at_checked(ml) else {
        return 0;
    };
    let den = rl as u64;
    let s51 = if inverse { -S51_Q31 } else { S51_Q31 };
    let s52 = if inverse { -S52_Q31 } else { S52_Q31 };
    let mut or_abs = 0u32;

    for p in 0..l {
        let (w1r, w1i_raw) = twiddle_q31_fast(p as u64, den);
        let (w2r, w2i_raw) = twiddle_q31_fast((2 * p) as u64, den);
        let (w3r, w3i_raw) = twiddle_q31_fast((3 * p) as u64, den);
        let (w4r, w4i_raw) = twiddle_q31_fast((4 * p) as u64, den);
        let w1i = if inverse { -w1i_raw } else { w1i_raw };
        let w2i = if inverse { -w2i_raw } else { w2i_raw };
        let w3i = if inverse { -w3i_raw } else { w3i_raw };
        let w4i = if inverse { -w4i_raw } else { w4i_raw };

        for (((((r0r, r0i), (r1r, r1i)), ((r2r, r2i), (r3r, r3i))), (r4r, r4i)), (dor, doi)) in s0r
            .chunks_exact(l)
            .zip(s0i.chunks_exact(l))
            .zip(s1r.chunks_exact(l).zip(s1i.chunks_exact(l)))
            .zip(
                s2r.chunks_exact(l)
                    .zip(s2i.chunks_exact(l))
                    .zip(s3r.chunks_exact(l).zip(s3i.chunks_exact(l))),
            )
            .zip(s4r.chunks_exact(l).zip(s4i.chunks_exact(l)))
            .zip(dr.chunks_exact_mut(rl).zip(di.chunks_exact_mut(rl)))
        {
            let (v0r, v0i) = (r0r[p], r0i[p]);
            let (v1r, v1i) = (r1r[p], r1i[p]);
            let (v2r, v2i) = (r2r[p], r2i[p]);
            let (v3r, v3i) = (r3r[p], r3i[p]);
            let (v4r, v4i) = (r4r[p], r4i[p]);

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
            let (Some((d2r, rem_r)), Some((d2i, rem_i))) =
                (rem_r.split_at_mut_checked(l), rem_i.split_at_mut_checked(l))
            else {
                continue;
            };
            let (Some((d3r, rem_r)), Some((d3i, rem_i))) =
                (rem_r.split_at_mut_checked(l), rem_i.split_at_mut_checked(l))
            else {
                continue;
            };
            let (Some((d4r, _)), Some((d4i, _))) =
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
            d3r[p] = y3r;
            d3i[p] = y3i;
            d4r[p] = y4r;
            d4i[p] = y4i;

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
