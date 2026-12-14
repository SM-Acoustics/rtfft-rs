// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Mixed Radix-4 / initial Radix-2 BFP-32 complex stages and Sorensen real-input packing.

use super::bfp::{
    Words32, bit_reverse, bitlen, div_pow2, entry_shift_safe, headroom_shift, headroom_shift_safe,
    rne31, scale_to_fit, shr_rne,
};
use super::radix4::cfft_stage_r4;
use super::tables::{MAX_Q31_FFT_SIZE, Q31_TW_QUARTER, TWIDDLE_COS_Q31_2048};
use super::{
    PAIR_LIMIT_BITS, Q31StepState, RADIX4_Q1_SAFE_PEAK, RADIX4_SAFE_PEAK, STAGE_LIMIT_BITS,
    ZERO_SPECTRUM_EXP, q31_fft_steps, q31_fft_supports, q31_rfft_words,
};

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn count(_pairs: u64, _cmuls: u64) {
    #[cfg(test)]
    opcount::note(_pairs, _cmuls);
}

/// Twiddle `(cos, sin)` of `2*pi*idx/2048` as Q1.31 `i32` for `0 < idx < 1024`, `idx != 512`
/// (the unit twiddles are applied exactly by the callers).
#[cfg_attr(not(debug_assertions), inline(always))]
fn twiddle_i32(idx: usize) -> (i32, i32) {
    const Q: usize = Q31_TW_QUARTER;
    let idx = idx & (2 * Q - 1);
    if idx < Q {
        (TWIDDLE_COS_Q31_2048[idx], TWIDDLE_COS_Q31_2048[Q - idx])
    } else {
        let rem = idx - Q;
        (-TWIDDLE_COS_Q31_2048[Q - rem], TWIDDLE_COS_Q31_2048[rem])
    }
}

/// `RNE((w * b - v * c) / 2^31)` with `i32 * i32 -> i64` products (`mul` + `mulh` on RV32IM).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn cmul_part(w: i32, b: i32, v: i32, c: i32) -> i32 {
    rne31(w as i64 * b as i64 - v as i64 * c as i64)
}

/// Multiplication-free initial radix-2 DIT stage (`half == 1`, `W^0 = 1`) for odd `log2(M)`
/// (`N = 64, 256, 1024`). Returns the maximum output magnitude.
#[inline(never)]
pub(super) fn cfft_stage_r2_half1<B: Words32 + ?Sized>(
    buf: &mut B,
    re0: usize,
    im0: usize,
    m: usize,
    s: u32,
) -> u32 {
    let mut max_abs = 0u32;
    let mut i0 = 0usize;
    while i0 < m {
        let i1 = i0 + 1;
        let ar = shr_rne(buf.ld(re0 + i0), s);
        let ai = shr_rne(buf.ld(im0 + i0), s);
        let br = shr_rne(buf.ld(re0 + i1), s);
        let bi = shr_rne(buf.ld(im0 + i1), s);
        let (r0, j0, r1, j1) = (ar + br, ai + bi, ar - br, ai - bi);
        buf.st(re0 + i0, r0);
        buf.st(im0 + i0, j0);
        buf.st(re0 + i1, r1);
        buf.st(im0 + i1, j1);
        let pk = r0
            .unsigned_abs()
            .max(j0.unsigned_abs())
            .max(r1.unsigned_abs().max(j1.unsigned_abs()));
        if pk > max_abs {
            max_abs = pk;
        }
        i0 += 2;
    }
    count((m / 2) as u64, 0);
    max_abs
}

/// Reference general radix-2 DIT stage retained under `#[cfg(test)]` for exact baseline
/// operation-count verification against Radix-4.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn cfft_stage<B: Words32 + ?Sized>(
    buf: &mut B,
    re0: usize,
    im0: usize,
    m: usize,
    half: usize,
    inverse: bool,
    s: u32,
) -> u32 {
    let step = half << 1;
    let tw_stride = div_pow2(MAX_Q31_FFT_SIZE, step);
    let quarter = half / 2;
    let mut or_abs = 0u32;
    for k in 0..half {
        let (wr, ws) = if k == 0 || k == quarter {
            (0, 0)
        } else {
            twiddle_i32(k * tw_stride)
        };
        let wi = if inverse { ws } else { -ws };
        let mut i0 = k;
        while i0 < m {
            let i1 = i0 + half;
            let ar = shr_rne(buf.ld(re0 + i0), s);
            let ai = shr_rne(buf.ld(im0 + i0), s);
            let br = shr_rne(buf.ld(re0 + i1), s);
            let bi = shr_rne(buf.ld(im0 + i1), s);
            let (tr, ti) = if k == 0 {
                (br, bi)
            } else if k == quarter {
                if inverse { (-bi, br) } else { (bi, -br) }
            } else {
                (cmul_part(wr, br, wi, bi), cmul_part(wr, bi, -wi, br))
            };
            let (r0, j0, r1, j1) = (ar + tr, ai + ti, ar - tr, ai - ti);
            buf.st(re0 + i0, r0);
            buf.st(im0 + i0, j0);
            buf.st(re0 + i1, r1);
            buf.st(im0 + i1, j1);
            or_abs |= r0.unsigned_abs() | j0.unsigned_abs() | r1.unsigned_abs() | j1.unsigned_abs();
            i0 += step;
        }
    }
    let groups = div_pow2(m, step) as u64;
    let exact = if half >= 2 { 2 } else { 1 };
    count(half as u64 * groups, (half as u64 - exact) * groups);
    or_abs
}

/// One step of the staged forward real FFT (`step in 0..q31_fft_steps(n)`).
///
/// `x(i)` (`i in 0..n`) is the real input as `i32` with value `x(i) * 2^e_in`; it is read only
/// at step `0`. After the last step, `buf` holds `X(k)` for `k = 0..=n/2` (`re` at word `k`,
/// `im` at word `n/2 + 1 + k`) and the function returns `Some(e)` with `X(k) = mant * 2^e`
/// (`ZERO_SPECTRUM_EXP` for an all-zero input, whose mantissas are zero).
///
/// Steps: `0` = normalize + bit-reversed packing + multiplication-free initial stage (`r2` for
/// odd `log2(M)`, `r4` for even `log2(M)`), `1..last` = Radix-4 stages, `last` = untangling.
///
/// Callers must ensure `n` is a power of two in `64..=2048`, `step < q31_fft_steps(n)`, and
/// `buf` holds at least `q31_rfft_words(n)` `i32` words.
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn q31_rfft_step<B: Words32 + ?Sized, F: Fn(usize) -> i32>(
    n: usize,
    step: usize,
    x: F,
    e_in: i32,
    buf: &mut B,
    st: &mut Q31StepState,
) -> Option<i32> {
    debug_assert!(q31_fft_supports(n) && step < q31_fft_steps(n));
    let m = n / 2;
    let lm = m.trailing_zeros();
    let odd = (lm & 1) as usize;
    let im0 = m + 1;
    let last = q31_fft_steps(n) - 1;

    if step == 0 {
        let mut max_abs = 0u32;
        for i in 0..n {
            let a = x(i).unsigned_abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0 {
            st.zero = true;
            st.exp = ZERO_SPECTRUM_EXP;
        } else {
            st.zero = false;
            let sh = if odd != 0 {
                STAGE_LIMIT_BITS as i32 - bitlen(max_abs) as i32
            } else {
                entry_shift_safe(max_abs, RADIX4_Q1_SAFE_PEAK)
            };
            for k in 0..m {
                let src = bit_reverse(k, lm);
                buf.st(k, scale_to_fit(x(2 * src), sh));
                buf.st(im0 + k, scale_to_fit(x(2 * src + 1), sh));
            }
            st.exp = e_in - sh;
            st.or_abs = if odd != 0 {
                cfft_stage_r2_half1(buf, 0, im0, m, 0)
            } else {
                cfft_stage_r4(buf, 0, im0, m, 1, false, 0)
            };
        }
    } else if step < last {
        if !st.zero {
            let s = headroom_shift_safe(st.or_abs, RADIX4_SAFE_PEAK);
            st.exp += s as i32;
            let q = 1usize << (2 * step - odd);
            st.or_abs = cfft_stage_r4(buf, 0, im0, m, q, false, s);
        }
    } else if !st.zero {
        untangle(buf, m, st);
    }

    if step == last {
        if st.zero {
            for i in 0..q31_rfft_words(n) {
                buf.st(i, 0);
            }
        }
        Some(st.exp)
    } else {
        None
    }
}

/// Sorensen et al. (1987) Eq. (8)–(9) in place, with doubled outputs `2 * X(k)` (exponent - 1)
/// so no halving is rounded.
#[inline(never)]
fn untangle<B: Words32 + ?Sized>(buf: &mut B, m: usize, st: &mut Q31StepState) {
    let im0 = m + 1;
    let s = headroom_shift(st.or_abs, PAIR_LIMIT_BITS);
    let mut or_abs = 0u32;

    let a0 = shr_rne(buf.ld(0), s);
    let b0 = shr_rne(buf.ld(im0), s);
    let (dc, ny) = (2 * (a0 + b0), 2 * (a0 - b0));
    buf.st(0, dc);
    buf.st(im0, 0);
    buf.st(m, ny);
    buf.st(im0 + m, 0);
    or_abs |= dc.unsigned_abs() | ny.unsigned_abs();

    let h = m / 2;
    let hr = 2 * shr_rne(buf.ld(h), s);
    let hi = -2 * shr_rne(buf.ld(im0 + h), s);
    buf.st(h, hr);
    buf.st(im0 + h, hi);
    or_abs |= hr.unsigned_abs() | hi.unsigned_abs();

    let stride = div_pow2(MAX_Q31_FFT_SIZE, 2 * m);
    for k in 1..h {
        let mk = m - k;
        let a = shr_rne(buf.ld(k), s);
        let b = shr_rne(buf.ld(im0 + k), s);
        let c = shr_rne(buf.ld(mk), s);
        let d = shr_rne(buf.ld(im0 + mk), s);
        let (er, ei) = (a + c, b - d);
        let (or, oi) = (b + d, c - a);
        let (wc, ws) = twiddle_i32(k * stride);
        let wbr = cmul_part(wc, or, -ws, oi);
        let wbi = cmul_part(wc, oi, ws, or);
        let (xr, xi, yr, yi) = (er + wbr, ei + wbi, er - wbr, -ei + wbi);
        buf.st(k, xr);
        buf.st(im0 + k, xi);
        buf.st(mk, yr);
        buf.st(im0 + mk, yi);
        or_abs |= xr.unsigned_abs() | xi.unsigned_abs() | yr.unsigned_abs() | yi.unsigned_abs();
    }
    count(h as u64, h.saturating_sub(1) as u64);
    st.exp += s as i32 - 1;
    st.or_abs = or_abs;
}

/// One step of the staged inverse real FFT (`step in 0..q31_fft_steps(n)`).
///
/// Before step `0`, `buf` holds `X(k)`, `k = 0..=n/2`, in the forward layout with value
/// `mant * 2^e_x` (`e_x` is read at step `0` only); any magnitude below `2^31` is accepted
/// (`2^28` avoids any rounding at entry). After the last step the time samples are available
/// through [`q31_irfft_sample`] with value `sample * 2^e` for the returned `Some(e)`; `1/N` is
/// included.
///
/// Steps: `0` = normalize + tangling into bit-reversed order, `1..=last` = inverse stages
/// (initial `r2` when `log2(M)` is odd, Radix-4 otherwise).
///
/// Callers must ensure `n` is a power of two in `64..=2048`, `step < q31_fft_steps(n)`, and
/// `buf` holds at least `q31_irfft_words(n)` `i32` words.
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn q31_irfft_step<B: Words32 + ?Sized>(
    n: usize,
    step: usize,
    e_x: i32,
    buf: &mut B,
    st: &mut Q31StepState,
) -> Option<i32> {
    debug_assert!(q31_fft_supports(n) && step < q31_fft_steps(n));
    let m = n / 2;
    let lm = m.trailing_zeros();
    let odd = (lm & 1) as usize;
    let last = q31_fft_steps(n) - 1;
    let zr0 = n + 2;
    let zi0 = zr0 + m;

    if step == 0 {
        let im0 = m + 1;
        let mut or_abs = 0u32;
        for k in 0..=m {
            or_abs |= buf.ld(k).unsigned_abs() | buf.ld(im0 + k).unsigned_abs();
        }
        if or_abs == 0 {
            st.zero = true;
            st.exp = ZERO_SPECTRUM_EXP;
        } else {
            st.zero = false;
            let sh = PAIR_LIMIT_BITS as i32 - bitlen(or_abs) as i32;
            st.or_abs = tangle(buf, m, sh);
            st.exp = e_x.saturating_sub(sh);
        }
    } else if !st.zero {
        let stage_idx = step - 1;
        if stage_idx == 0 && odd != 0 {
            let s = headroom_shift(st.or_abs, STAGE_LIMIT_BITS);
            st.exp = st.exp.saturating_add(s as i32);
            st.or_abs = cfft_stage_r2_half1(buf, zr0, zi0, m, s);
        } else {
            let q = 1usize << (2 * stage_idx - odd);
            let max_safe = if q == 1 {
                RADIX4_Q1_SAFE_PEAK
            } else {
                RADIX4_SAFE_PEAK
            };
            let s = headroom_shift_safe(st.or_abs, max_safe);
            st.exp = st.exp.saturating_add(s as i32);
            st.or_abs = cfft_stage_r4(buf, zr0, zi0, m, q, true, s);
        }
    }

    if step == last {
        if st.zero {
            for i in 0..n {
                buf.st(zr0 + i, 0);
            }
            Some(ZERO_SPECTRUM_EXP)
        } else {
            Some(st.exp.saturating_sub(n.trailing_zeros() as i32))
        }
    } else {
        None
    }
}

/// Inverse of [`untangle`] (`Z(k) = 2E(k) + j*2O(k)`, so `x = IDFT_M(Z)/N`), written in
/// bit-reversed order to the packed-time area. Returns the maximum written magnitude.
#[inline(never)]
fn tangle<B: Words32 + ?Sized>(buf: &mut B, m: usize, sh: i32) -> u32 {
    let im0 = m + 1;
    let n = 2 * m;
    let zr0 = n + 2;
    let zi0 = zr0 + m;
    let lm = m.trailing_zeros();
    let mut max_abs = 0u32;

    let x0 = scale_to_fit(buf.ld(0), sh);
    let xm = scale_to_fit(buf.ld(m), sh);
    let (r, i) = (x0 + xm, x0 - xm);
    buf.st(zr0, r);
    buf.st(zi0, i);
    max_abs = max_abs.max(r.unsigned_abs()).max(i.unsigned_abs());

    let h = m / 2;
    let br_h = bit_reverse(h, lm);
    let (r, i) = (
        2 * scale_to_fit(buf.ld(h), sh),
        -2 * scale_to_fit(buf.ld(im0 + h), sh),
    );
    buf.st(zr0 + br_h, r);
    buf.st(zi0 + br_h, i);
    max_abs = max_abs.max(r.unsigned_abs()).max(i.unsigned_abs());

    let stride = div_pow2(MAX_Q31_FFT_SIZE, n);
    for k in 1..h {
        let mk = m - k;
        let xr1 = scale_to_fit(buf.ld(k), sh);
        let xi1 = scale_to_fit(buf.ld(im0 + k), sh);
        let xr2 = scale_to_fit(buf.ld(mk), sh);
        let xi2 = scale_to_fit(buf.ld(im0 + mk), sh);
        let (er, ei) = (xr1 + xr2, xi1 - xi2);
        let (dr, di) = (xr1 - xr2, xi1 + xi2);
        let (wc, ws) = twiddle_i32(k * stride);
        let or = cmul_part(wc, dr, ws, di);
        let oi = cmul_part(wc, di, -ws, dr);
        let (ar, ai, cr, ci) = (er - oi, ei + or, er + oi, -ei + or);
        let (bk, bmk) = (bit_reverse(k, lm), bit_reverse(mk, lm));
        buf.st(zr0 + bk, ar);
        buf.st(zi0 + bk, ai);
        buf.st(zr0 + bmk, cr);
        buf.st(zi0 + bmk, ci);
        let pk = ar
            .unsigned_abs()
            .max(ai.unsigned_abs())
            .max(cr.unsigned_abs().max(ci.unsigned_abs()));
        if pk > max_abs {
            max_abs = pk;
        }
    }
    count(h as u64, h.saturating_sub(1) as u64);
    max_abs
}

/// Time sample `i` (`0..n`) of a finished inverse transform (`x(2m) = Re z(m)`,
/// `x(2m+1) = Im z(m)`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn q31_irfft_sample<B: Words32 + ?Sized>(buf: &B, n: usize, i: usize) -> i32 {
    let zr0 = n + 2;
    if i & 1 == 0 {
        buf.ld(zr0 + i / 2)
    } else {
        buf.ld(zr0 + n / 2 + i / 2)
    }
}

/// Deterministic operation counter for the unit tests (butterfly passes and complex products).
#[cfg(test)]
pub(super) mod opcount {
    extern crate std;
    use core::cell::Cell;
    std::thread_local! {
        static PAIRS: Cell<u64> = const { Cell::new(0) };
        static CMULS: Cell<u64> = const { Cell::new(0) };
    }
    pub(super) fn note(pairs: u64, cmuls: u64) {
        PAIRS.with(|c| c.set(c.get() + pairs));
        CMULS.with(|c| c.set(c.get() + cmuls));
    }
    /// Returns `(butterfly-equivalent pair operations, complex multiplications)` and resets.
    pub(in super::super) fn take() -> (u64, u64) {
        (PAIRS.with(|c| c.replace(0)), CMULS.with(|c| c.replace(0)))
    }
}
