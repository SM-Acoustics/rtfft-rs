// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Radix-4 DIT in-place BFP-32 complex FFT stages (`0 B` extra ROM over `TWIDDLE_COS_Q31_2048`).
//!
//! Under standard bit-reversed input ordering (`bit_reverse(k, log2(M))`), the four quarters
//! `[base + k, base + q + k, base + 2q + k, base + 3q + k]` of a length-`4q` group correspond to
//! index residues `(4m + 0, 4m + 2, 4m + 1, 4m + 3)`. Therefore:
//! - `X0 = A` (residue `0`, twiddle `1`)
//! - `X2 = W_{4q}^{2k} * B` (residue `2`)
//! - `X1 = W_{4q}^{k}  * C` (residue `1`)
//! - `X3 = W_{4q}^{3k} * D` (residue `3`)
//!
//! With pre-shift `s` chosen so `max_abs >> s <= 409_600_000`, every rotated input satisfies
//! `|v / 2^s| <= 409_600_000` and the worst-case output component magnitude is
//! `(1 + 3*sqrt(2)) * 409_600_000 + 3 < 2_147_385_631 < i32::MAX`, guaranteeing zero signed
//! overflow while fusing the BFP shift `s` directly into the `i64` complex-multiply rounding
//! (`>> (31 + s)`) for single-rounding accuracy and 6 fewer pre-shifts per butterfly.

use super::bfp::{Words32, div_pow2, round_shift_even_i64, shr_rne};
use super::stages::count;
use super::tables::{MAX_Q31_FFT_SIZE, Q31_TW_QUARTER, TWIDDLE_COS_Q31_2048};

/// Full-circle Q1.31 `(cos, sin)` lookup of `2*pi*idx / 2048` for `0 <= idx < 2048` using only
/// the 513-entry quarter-wave ROM `TWIDDLE_COS_Q31_2048` (`2,052 B`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn twiddle_i32_full(idx: usize) -> (i32, i32) {
    const Q: usize = Q31_TW_QUARTER;
    const Q2: usize = 2 * Q;
    const Q3: usize = 3 * Q;
    let idx = idx & (MAX_Q31_FFT_SIZE - 1);
    if idx < Q {
        (TWIDDLE_COS_Q31_2048[idx], TWIDDLE_COS_Q31_2048[Q - idx])
    } else if idx < Q2 {
        let rem = idx - Q;
        (-TWIDDLE_COS_Q31_2048[Q - rem], TWIDDLE_COS_Q31_2048[rem])
    } else if idx < Q3 {
        let rem = idx - Q2;
        (-TWIDDLE_COS_Q31_2048[rem], -TWIDDLE_COS_Q31_2048[Q - rem])
    } else {
        let rem = idx - Q3;
        (TWIDDLE_COS_Q31_2048[Q - rem], -TWIDDLE_COS_Q31_2048[rem])
    }
}

/// Core 4-point butterfly combine (`X0, X1, X2, X3` -> `Y0, Y1, Y2, Y3`) writing in place and
/// updating the running maximum output magnitude `max_abs`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn store_r4_butterfly<B: Words32 + ?Sized>(
    buf: &mut B,
    re0: usize,
    im0: usize,
    i0: usize,
    q: usize,
    x0: (i32, i32),
    x1: (i32, i32),
    x2: (i32, i32),
    x3: (i32, i32),
    inverse: bool,
    max_abs: &mut u32,
) {
    let i1 = i0 + q;
    let i2 = i1 + q;
    let i3 = i2 + q;

    let (t0r, t0i) = (x0.0 + x2.0, x0.1 + x2.1);
    let (t1r, t1i) = (x0.0 - x2.0, x0.1 - x2.1);
    let (t2r, t2i) = (x1.0 + x3.0, x1.1 + x3.1);
    let (t3r, t3i) = (x1.0 - x3.0, x1.1 - x3.1);

    let (y0r, y0i) = (t0r + t2r, t0i + t2i);
    let (y2r, y2i) = (t0r - t2r, t0i - t2i);
    let (y1r, y1i, y3r, y3i) = if inverse {
        (t1r - t3i, t1i + t3r, t1r + t3i, t1i - t3r)
    } else {
        (t1r + t3i, t1i - t3r, t1r - t3i, t1i + t3r)
    };

    buf.st(re0 + i0, y0r);
    buf.st(im0 + i0, y0i);
    buf.st(re0 + i1, y1r);
    buf.st(im0 + i1, y1i);
    buf.st(re0 + i2, y2r);
    buf.st(im0 + i2, y2i);
    buf.st(re0 + i3, y3r);
    buf.st(im0 + i3, y3i);

    let m0 = y0r.unsigned_abs().max(y0i.unsigned_abs());
    let m1 = y1r.unsigned_abs().max(y1i.unsigned_abs());
    let m2 = y2r.unsigned_abs().max(y2i.unsigned_abs());
    let m3 = y3r.unsigned_abs().max(y3i.unsigned_abs());
    let m = m0.max(m1).max(m2.max(m3));
    if m > *max_abs {
        *max_abs = m;
    }
}

/// Fused Q1.31 complex multiply + BFP shift `RNE((w * b - v * c) / 2^(31 + s))`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn rot_q31_fused(wr: i32, wi: i32, br: i32, bi: i32, sh: u32) -> (i32, i32) {
    let re = round_shift_even_i64(wr as i64 * br as i64 - wi as i64 * bi as i64, sh) as i32;
    let im = round_shift_even_i64(wr as i64 * bi as i64 + wi as i64 * br as i64, sh) as i32;
    (re, im)
}

/// One radix-4 decimation-in-time BFP-32 stage on the `m`-point complex sequence at
/// `re0..re0+m` / `im0..im0+m` with quarter-span `q` (`step = 4 * q <= m`) and pre-shift `s`.
///
/// Exact unit twiddles (`k == 0`: `W = 1`, `0` multiplies; `k == q / 2`: `W^{2k} = ∓j` exact and
/// `W^k, W^{3k}` via `cos(pi/4)` with 2 real multiplies each) bypass general complex multiplies.
/// Returns the exact maximum output magnitude `max_abs`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn cfft_stage_r4<B: Words32 + ?Sized>(
    buf: &mut B,
    re0: usize,
    im0: usize,
    m: usize,
    q: usize,
    inverse: bool,
    s: u32,
) -> u32 {
    let step = q << 2;
    let groups = div_pow2(m, step) as u64;
    let mut max_abs = 0u32;

    // `k = 0`: W^0 = 1 for all three branches (0 multiplications).
    // When `q == 1`, this is the entire stage (`i0 = 0, 4, 8, ...`).
    let mut i0 = 0usize;
    while i0 < m {
        let i1 = i0 + q;
        let i2 = i1 + q;
        let i3 = i2 + q;
        let a = (shr_rne(buf.ld(re0 + i0), s), shr_rne(buf.ld(im0 + i0), s));
        let b = (shr_rne(buf.ld(re0 + i1), s), shr_rne(buf.ld(im0 + i1), s));
        let c = (shr_rne(buf.ld(re0 + i2), s), shr_rne(buf.ld(im0 + i2), s));
        let d = (shr_rne(buf.ld(re0 + i3), s), shr_rne(buf.ld(im0 + i3), s));
        store_r4_butterfly(buf, re0, im0, i0, q, a, c, b, d, inverse, &mut max_abs);
        i0 += step;
    }

    if q == 1 {
        count(4 * groups, 0);
        return max_abs;
    }

    let sh = 31 + s;

    // `k = q / 2`: W^{2k} = ∓j (exact), W^k = c*(1 ∓ j), W^{3k} = c*(-1 ∓ j) with c = cos(pi/4).
    let half_q = q >> 1;
    let c45 = TWIDDLE_COS_Q31_2048[Q31_TW_QUARTER / 2] as i64;
    let mut i0 = half_q;
    while i0 < m {
        let i1 = i0 + q;
        let i2 = i1 + q;
        let i3 = i2 + q;
        let a = (shr_rne(buf.ld(re0 + i0), s), shr_rne(buf.ld(im0 + i0), s));
        let b = (shr_rne(buf.ld(re0 + i1), s), shr_rne(buf.ld(im0 + i1), s));
        let (cr, ci) = (buf.ld(re0 + i2) as i64, buf.ld(im0 + i2) as i64);
        let (dr, di) = (buf.ld(re0 + i3) as i64, buf.ld(im0 + i3) as i64);
        let (x2, x1, x3) = if inverse {
            let x2 = (-b.1, b.0);
            let x1 = (
                round_shift_even_i64(c45 * (cr - ci), sh) as i32,
                round_shift_even_i64(c45 * (cr + ci), sh) as i32,
            );
            let x3 = (
                round_shift_even_i64(c45 * (-dr - di), sh) as i32,
                round_shift_even_i64(c45 * (dr - di), sh) as i32,
            );
            (x2, x1, x3)
        } else {
            let x2 = (b.1, -b.0);
            let x1 = (
                round_shift_even_i64(c45 * (cr + ci), sh) as i32,
                round_shift_even_i64(c45 * (ci - cr), sh) as i32,
            );
            let x3 = (
                round_shift_even_i64(c45 * (di - dr), sh) as i32,
                round_shift_even_i64(c45 * (-dr - di), sh) as i32,
            );
            (x2, x1, x3)
        };
        store_r4_butterfly(buf, re0, im0, i0, q, a, x1, x2, x3, inverse, &mut max_abs);
        i0 += step;
    }

    let tw_stride = div_pow2(MAX_Q31_FFT_SIZE, step);
    for k in 1..q {
        if k == half_q {
            continue;
        }
        let idx1 = k * tw_stride;
        let (wr1, ws1) = twiddle_i32_full(idx1);
        let (wr2, ws2) = twiddle_i32_full(idx1 << 1);
        let (wr3, ws3) = twiddle_i32_full(idx1 * 3);
        let (wi1, wi2, wi3) = if inverse {
            (ws1, ws2, ws3)
        } else {
            (-ws1, -ws2, -ws3)
        };

        let mut i0 = k;
        while i0 < m {
            let i1 = i0 + q;
            let i2 = i1 + q;
            let i3 = i2 + q;
            let a = (shr_rne(buf.ld(re0 + i0), s), shr_rne(buf.ld(im0 + i0), s));
            let x2 = rot_q31_fused(wr2, wi2, buf.ld(re0 + i1), buf.ld(im0 + i1), sh);
            let x1 = rot_q31_fused(wr1, wi1, buf.ld(re0 + i2), buf.ld(im0 + i2), sh);
            let x3 = rot_q31_fused(wr3, wi3, buf.ld(re0 + i3), buf.ld(im0 + i3), sh);
            store_r4_butterfly(buf, re0, im0, i0, q, a, x1, x2, x3, inverse, &mut max_abs);
            i0 += step;
        }
    }

    let cmuls = (3 * (q as u64 - 2) + 1) * groups;
    count(4 * (q as u64) * groups, cmuls);
    max_abs
}
