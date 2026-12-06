// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Zero-extra-scratch Stockham auto-sort Radix-4 / Radix-8 complex FFT passes
//! for `SimdFft` (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! References:
//! - Takahashi (2019), *Fast Fourier Transform Algorithms for Parallel Computers* (auto-sort
//!   Stockham Radix-4/Radix-8 formulation, FMA-friendly split-complex butterflies).
//! - Frigo & Johnson (2005), *Proc. IEEE* (high-radix pass reduction and cache locality).

#[cfg(feature = "compact-fft-rom")]
use crate::simd_fft_tables::load_w1_vec;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::simd_fft_tables::tw_w1_slices;
use crate::simd_fft_tables::{FRAC_1_SQRT_2_F32, load_w1_f32x4, load_w1_f32x8, twiddle_w1_scalar};
use fearless_simd::{Simd, f32x4, f32x8, prelude::*};

// ------------------------------------------------------------------------------------------
// Scalar Stockham passes (used on `SimdBackend::scalar()`, `Fallback`, and RISC-V / MCU)
// ------------------------------------------------------------------------------------------

/// Pass 0 forward Stockham Radix-4 reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r4_pass0_time_scalar(
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 4;
    let q2 = 2 * q;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);

    for (((((c0, c1), c2), c3), dr), di) in t0
        .as_chunks::<2>()
        .0
        .iter()
        .zip(t1.as_chunks::<2>().0.iter())
        .zip(t2.as_chunks::<2>().0.iter())
        .zip(t3.as_chunks::<2>().0.iter())
        .zip(dst_re[..m].as_chunks_mut::<4>().0.iter_mut())
        .zip(dst_im[..m].as_chunks_mut::<4>().0.iter_mut())
    {
        let (r0, i0) = (c0[0], c0[1]);
        let (r1, i1) = (c1[0], c1[1]);
        let (r2, i2) = (c2[0], c2[1]);
        let (r3, i3) = (c3[0], c3[1]);

        let (a0r, a0i) = (r0 + r2, i0 + i2);
        let (a1r, a1i) = (r0 - r2, i0 - i2);
        let (a2r, a2i) = (r1 + r3, i1 + i3);
        let (a3r, a3i) = (r1 - r3, i1 - i3);

        dr[0] = a0r + a2r;
        di[0] = a0i + a2i;
        dr[1] = a1r + a3i;
        di[1] = a1i - a3r;
        dr[2] = a0r - a2r;
        di[2] = a0i - a2i;
        dr[3] = a1r - a3i;
        di[3] = a1i + a3r;
    }
}

/// Pass 0 inverse Stockham Radix-4 reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(crate) fn stockham_r4_pass0_split_inv_scalar(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 4;
    let (sr0, rest) = src_re[..m].split_at(q);
    let (sr1, rest) = rest.split_at(q);
    let (sr2, sr3) = rest.split_at(q);
    let (si0, rest) = src_im[..m].split_at(q);
    let (si1, rest) = rest.split_at(q);
    let (si2, si3) = rest.split_at(q);

    for k in 0..q {
        let (r0, i0) = (sr0[k], si0[k]);
        let (r1, i1) = (sr1[k], si1[k]);
        let (r2, i2) = (sr2[k], si2[k]);
        let (r3, i3) = (sr3[k], si3[k]);

        let (a0r, a0i) = (r0 + r2, i0 + i2);
        let (a1r, a1i) = (r0 - r2, i0 - i2);
        let (a2r, a2i) = (r1 + r3, i1 + i3);
        let (a3r, a3i) = (r1 - r3, i1 - i3);

        let o = 4 * k;
        dst_re[o] = a0r + a2r;
        dst_im[o] = a0i + a2i;
        dst_re[o + 1] = a1r - a3i;
        dst_im[o + 1] = a1i + a3r;
        dst_re[o + 2] = a0r - a2r;
        dst_im[o + 2] = a0i - a2i;
        dst_re[o + 3] = a1r + a3i;
        dst_im[o + 3] = a1i - a3r;
    }
}

/// Pass 0 forward Stockham Radix-8 reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r8_pass0_time_scalar(
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let c = FRAC_1_SQRT_2_F32;
    for k in 0..q {
        let idx = |r: usize| 2 * (k + r * q);
        let (r0, i0) = (time_in[idx(0)], time_in[idx(0) + 1]);
        let (r1, i1) = (time_in[idx(1)], time_in[idx(1) + 1]);
        let (r2, i2) = (time_in[idx(2)], time_in[idx(2) + 1]);
        let (r3, i3) = (time_in[idx(3)], time_in[idx(3) + 1]);
        let (r4, i4) = (time_in[idx(4)], time_in[idx(4) + 1]);
        let (r5, i5) = (time_in[idx(5)], time_in[idx(5) + 1]);
        let (r6, i6) = (time_in[idx(6)], time_in[idx(6) + 1]);
        let (r7, i7) = (time_in[idx(7)], time_in[idx(7) + 1]);

        let (a0r, a0i) = (r0 + r4, i0 + i4);
        let (a1r, a1i) = (r0 - r4, i0 - i4);
        let (a2r, a2i) = (r2 + r6, i2 + i6);
        let (a3r, a3i) = (r2 - r6, i2 - i6);
        let (e0r, e0i) = (a0r + a2r, a0i + a2i);
        let (e2r, e2i) = (a0r - a2r, a0i - a2i);
        let (e1r, e1i) = (a1r + a3i, a1i - a3r);
        let (e3r, e3i) = (a1r - a3i, a1i + a3r);

        let (b0r, b0i) = (r1 + r5, i1 + i5);
        let (b1r, b1i) = (r1 - r5, i1 - i5);
        let (b2r, b2i) = (r3 + r7, i3 + i7);
        let (b3r, b3i) = (r3 - r7, i3 - i7);
        let (o0r, o0i) = (b0r + b2r, b0i + b2i);
        let (o2r, o2i) = (b0r - b2r, b0i - b2i);
        let (o1r, o1i) = (b1r + b3i, b1i - b3r);
        let (o3r, o3i) = (b1r - b3i, b1i + b3r);

        let (t1r, t1i) = ((o1r + o1i) * c, (o1i - o1r) * c);
        let (t2r, t2i) = (o2i, -o2r);
        let (t3r, t3i) = ((o3i - o3r) * c, -(o3r + o3i) * c);

        let o = 8 * k;
        dst_re[o] = e0r + o0r;
        dst_im[o] = e0i + o0i;
        dst_re[o + 4] = e0r - o0r;
        dst_im[o + 4] = e0i - o0i;
        dst_re[o + 1] = e1r + t1r;
        dst_im[o + 1] = e1i + t1i;
        dst_re[o + 5] = e1r - t1r;
        dst_im[o + 5] = e1i - t1i;
        dst_re[o + 2] = e2r + t2r;
        dst_im[o + 2] = e2i + t2i;
        dst_re[o + 6] = e2r - t2r;
        dst_im[o + 6] = e2i - t2i;
        dst_re[o + 3] = e3r + t3r;
        dst_im[o + 3] = e3i + t3i;
        dst_re[o + 7] = e3r - t3r;
        dst_im[o + 7] = e3i - t3i;
    }
}

/// Pass 0 inverse Stockham Radix-8 reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(crate) fn stockham_r8_pass0_split_inv_scalar(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let c = FRAC_1_SQRT_2_F32;
    for k in 0..q {
        let (r0, i0) = (src_re[k], src_im[k]);
        let (r1, i1) = (src_re[k + q], src_im[k + q]);
        let (r2, i2) = (src_re[k + 2 * q], src_im[k + 2 * q]);
        let (r3, i3) = (src_re[k + 3 * q], src_im[k + 3 * q]);
        let (r4, i4) = (src_re[k + 4 * q], src_im[k + 4 * q]);
        let (r5, i5) = (src_re[k + 5 * q], src_im[k + 5 * q]);
        let (r6, i6) = (src_re[k + 6 * q], src_im[k + 6 * q]);
        let (r7, i7) = (src_re[k + 7 * q], src_im[k + 7 * q]);

        let (a0r, a0i) = (r0 + r4, i0 + i4);
        let (a1r, a1i) = (r0 - r4, i0 - i4);
        let (a2r, a2i) = (r2 + r6, i2 + i6);
        let (a3r, a3i) = (r2 - r6, i2 - i6);
        let (e0r, e0i) = (a0r + a2r, a0i + a2i);
        let (e2r, e2i) = (a0r - a2r, a0i - a2i);
        let (e1r, e1i) = (a1r - a3i, a1i + a3r);
        let (e3r, e3i) = (a1r + a3i, a1i - a3r);

        let (b0r, b0i) = (r1 + r5, i1 + i5);
        let (b1r, b1i) = (r1 - r5, i1 - i5);
        let (b2r, b2i) = (r3 + r7, i3 + i7);
        let (b3r, b3i) = (r3 - r7, i3 - i7);
        let (o0r, o0i) = (b0r + b2r, b0i + b2i);
        let (o2r, o2i) = (b0r - b2r, b0i - b2i);
        let (o1r, o1i) = (b1r - b3i, b1i + b3r);
        let (o3r, o3i) = (b1r + b3i, b1i - b3r);

        let (t1r, t1i) = ((o1r - o1i) * c, (o1r + o1i) * c);
        let (t2r, t2i) = (-o2i, o2r);
        let (t3r, t3i) = (-(o3r + o3i) * c, (o3r - o3i) * c);

        let o = 8 * k;
        dst_re[o] = e0r + o0r;
        dst_im[o] = e0i + o0i;
        dst_re[o + 4] = e0r - o0r;
        dst_im[o + 4] = e0i - o0i;
        dst_re[o + 1] = e1r + t1r;
        dst_im[o + 1] = e1i + t1i;
        dst_re[o + 5] = e1r - t1r;
        dst_im[o + 5] = e1i - t1i;
        dst_re[o + 2] = e2r + t2r;
        dst_im[o + 2] = e2i + t2i;
        dst_re[o + 6] = e2r - t2r;
        dst_im[o + 6] = e2i - t2i;
        dst_re[o + 3] = e3r + t3r;
        dst_im[o + 3] = e3i + t3i;
        dst_re[o + 7] = e3r - t3r;
        dst_im[o + 7] = e3i - t3i;
    }
}

/// `(W^j, W^2j, W^3j)` of a Radix-4 stage of span `s` (`W = W_{4s}`) as `(c1, s1, c2, s2, c3, s3)`.
#[inline(always)]
fn r4_twiddles_scalar(s: usize, j: usize) -> [f32; 6] {
    let h = s / 2;
    let (c1, s1) = twiddle_w1_scalar(s, j);
    let (c2, s2) = if s == 4 {
        match j {
            0 => (1.0f32, 0.0f32),
            1 => (FRAC_1_SQRT_2_F32, FRAC_1_SQRT_2_F32),
            2 => (0.0f32, 1.0f32),
            _ => (-FRAC_1_SQRT_2_F32, FRAC_1_SQRT_2_F32),
        }
    } else if j < h {
        twiddle_w1_scalar(h, j)
    } else {
        let (cb, sb) = twiddle_w1_scalar(h, j - h);
        (-sb, cb)
    };
    [c1, s1, c2, s2, c1 * c2 - s1 * s2, c1 * s2 + s1 * c2]
}

/// One scalar Radix-4 butterfly: inputs `x[r] = (re, im)` of the 4 quarters, twiddles from
/// [`r4_twiddles_scalar`]; returns `[d0r, d0i, d1r, d1i, d2r, d2i, d3r, d3i]`.
#[inline(always)]
fn r4_butterfly_scalar(x: [(f32, f32); 4], tw: [f32; 6], inverse: bool) -> [f32; 8] {
    let [c1, s1, c2, s2, c3, s3] = tw;
    let [(a0r, a0i), (x1r, x1i), (x2r, x2i), (x3r, x3i)] = x;
    let (a1r, a1i, a2r, a2i, a3r, a3i) = if !inverse {
        (
            x1r * c1 + x1i * s1,
            x1i * c1 - x1r * s1,
            x2r * c2 + x2i * s2,
            x2i * c2 - x2r * s2,
            x3r * c3 + x3i * s3,
            x3i * c3 - x3r * s3,
        )
    } else {
        (
            x1r * c1 - x1i * s1,
            x1r * s1 + x1i * c1,
            x2r * c2 - x2i * s2,
            x2r * s2 + x2i * c2,
            x3r * c3 - x3i * s3,
            x3r * s3 + x3i * c3,
        )
    };

    let (t0r, t0i) = (a0r + a2r, a0i + a2i);
    let (t1r, t1i) = (a0r - a2r, a0i - a2i);
    let (t2r, t2i) = (a1r + a3r, a1i + a3i);
    let (t3r, t3i) = (a1r - a3r, a1i - a3i);
    if !inverse {
        [
            t0r + t2r,
            t0i + t2i,
            t1r + t3i,
            t1i - t3r,
            t0r - t2r,
            t0i - t2i,
            t1r - t3i,
            t1i + t3r,
        ]
    } else {
        [
            t0r + t2r,
            t0i + t2i,
            t1r - t3i,
            t1i + t3r,
            t0r - t2r,
            t0i - t2i,
            t1r + t3i,
            t1i - t3r,
        ]
    }
}

/// Butterflies per twiddle evaluation in [`stockham_r4_stage_scalar`]: `kt = TILE / s` blocks
/// share each `W^j`, and a tile (`16 * TILE` bytes of source + destination) stays in L1.
const R4_SCALAR_TILE: usize = 256;

/// Scalar Stockham Radix-4 stage (`s >= 4`) writing split-complex `(dst_re, dst_im)`.
///
/// Source `x_r[k*s + j]` (quarter `r`) -> destination `[k*4s + r*s + j]`. When a tile of
/// `kt = min(256 / s, m / 4s) >= 2` blocks exists, the `j` loop runs outside the `k` loop of the
/// tile, so each twiddle triple (two ROM lookups, a complex product and the `s == 4` / `j < h`
/// selects) serves `kt` butterflies instead of one. The per-butterfly arithmetic (and so the
/// rounding) is unchanged.
#[inline(always)]
pub(crate) fn stockham_r4_stage_scalar(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
    s: usize,
    inverse: bool,
) {
    let qs = m / 4;
    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);
    let kt = (R4_SCALAR_TILE / s).min(qs / s);
    if kt <= 1 {
        // `s > 128` or a single block: one twiddle evaluation per butterfly, `j` innermost.
        for ((((r0, r1), (r2, r3)), ((i0, i1), (i2, i3))), (dr, di)) in sr0
            .chunks_exact(s)
            .zip(sr1.chunks_exact(s))
            .zip(sr2.chunks_exact(s).zip(sr3.chunks_exact(s)))
            .zip(
                si0.chunks_exact(s)
                    .zip(si1.chunks_exact(s))
                    .zip(si2.chunks_exact(s).zip(si3.chunks_exact(s))),
            )
            .zip(
                dst_re[..m]
                    .chunks_exact_mut(4 * s)
                    .zip(dst_im[..m].chunks_exact_mut(4 * s)),
            )
        {
            for j in 0..s {
                r4_butterfly_store_scalar(
                    [
                        (r0[j], i0[j]),
                        (r1[j], i1[j]),
                        (r2[j], i2[j]),
                        (r3[j], i3[j]),
                    ],
                    r4_twiddles_scalar(s, j),
                    inverse,
                    dr,
                    di,
                    s,
                    j,
                );
            }
        }
        return;
    }
    let ts = kt * s;

    for ((((r0_t, r1_t), (r2_t, r3_t)), ((i0_t, i1_t), (i2_t, i3_t))), (dr_t, di_t)) in sr0
        .chunks_exact(ts)
        .zip(sr1.chunks_exact(ts))
        .zip(sr2.chunks_exact(ts).zip(sr3.chunks_exact(ts)))
        .zip(
            si0.chunks_exact(ts)
                .zip(si1.chunks_exact(ts))
                .zip(si2.chunks_exact(ts).zip(si3.chunks_exact(ts))),
        )
        .zip(
            dst_re[..m]
                .chunks_exact_mut(4 * ts)
                .zip(dst_im[..m].chunks_exact_mut(4 * ts)),
        )
    {
        for j in 0..s {
            let tw = r4_twiddles_scalar(s, j);
            for ((((r0, r1), (r2, r3)), ((i0, i1), (i2, i3))), (dr, di)) in r0_t
                .chunks_exact(s)
                .zip(r1_t.chunks_exact(s))
                .zip(r2_t.chunks_exact(s).zip(r3_t.chunks_exact(s)))
                .zip(
                    i0_t.chunks_exact(s)
                        .zip(i1_t.chunks_exact(s))
                        .zip(i2_t.chunks_exact(s).zip(i3_t.chunks_exact(s))),
                )
                .zip(
                    dr_t.chunks_exact_mut(4 * s)
                        .zip(di_t.chunks_exact_mut(4 * s)),
                )
            {
                r4_butterfly_store_scalar(
                    [
                        (r0[j], i0[j]),
                        (r1[j], i1[j]),
                        (r2[j], i2[j]),
                        (r3[j], i3[j]),
                    ],
                    tw,
                    inverse,
                    dr,
                    di,
                    s,
                    j,
                );
            }
        }
    }
}

/// Runs [`r4_butterfly_scalar`] and stores output `r` at `[r*s + j]` of the `4s`-long rows.
#[inline(always)]
fn r4_butterfly_store_scalar(
    x: [(f32, f32); 4],
    tw: [f32; 6],
    inverse: bool,
    dr: &mut [f32],
    di: &mut [f32],
    s: usize,
    j: usize,
) {
    let d = r4_butterfly_scalar(x, tw, inverse);
    let (dr0, rest) = dr.split_at_mut(s);
    let (dr1, rest) = rest.split_at_mut(s);
    let (dr2, dr3) = rest.split_at_mut(s);
    let (di0, rest) = di.split_at_mut(s);
    let (di1, rest) = rest.split_at_mut(s);
    let (di2, di3) = rest.split_at_mut(s);
    (dr0[j], di0[j], dr1[j], di1[j]) = (d[0], d[1], d[2], d[3]);
    (dr2[j], di2[j], dr3[j], di3[j]) = (d[4], d[5], d[6], d[7]);
}

/// Final scalar inverse Stockham Radix-4 stage (`q == 1`, `s == m / 4`), fusing output
/// interleaving directly into `time_out[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r4_final_inv_interleave_scalar(
    src_re: &[f32],
    src_im: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let h = s / 2;
    let (sr0, rest) = src_re[..m].split_at(s);
    let (sr1, rest) = rest.split_at(s);
    let (sr2, sr3) = rest.split_at(s);
    let (si0, rest) = src_im[..m].split_at(s);
    let (si1, rest) = rest.split_at(s);
    let (si2, si3) = rest.split_at(s);

    let s2_out = 2 * s;
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2_out);
    let (o1, rest) = rest.split_at_mut(s2_out);
    let (o2, o3) = rest.split_at_mut(s2_out);

    for j in 0..s {
        let (c1, s1) = twiddle_w1_scalar(s, j);
        let (c2, s2) = if j < h {
            twiddle_w1_scalar(h, j)
        } else {
            let (cb, sb) = twiddle_w1_scalar(h, j - h);
            (-sb, cb)
        };
        let c3 = c1 * c2 - s1 * s2;
        let s3 = c1 * s2 + s1 * c2;

        let (a0r, a0i) = (sr0[j], si0[j]);
        let (x1r, x1i) = (sr1[j], si1[j]);
        let (x2r, x2i) = (sr2[j], si2[j]);
        let (x3r, x3i) = (sr3[j], si3[j]);

        let (a1r, a1i) = (x1r * c1 - x1i * s1, x1r * s1 + x1i * c1);
        let (a2r, a2i) = (x2r * c2 - x2i * s2, x2r * s2 + x2i * c2);
        let (a3r, a3i) = (x3r * c3 - x3i * s3, x3r * s3 + x3i * c3);

        let (t0r, t0i) = (a0r + a2r, a0i + a2i);
        let (t1r, t1i) = (a0r - a2r, a0i - a2i);
        let (t2r, t2i) = (a1r + a3r, a1i + a3i);
        let (t3r, t3i) = (a1r - a3r, a1i - a3i);

        let k2 = 2 * j;
        o0[k2] = t0r + t2r;
        o0[k2 + 1] = t0i + t2i;
        o1[k2] = t1r - t3i;
        o1[k2 + 1] = t1i + t3r;
        o2[k2] = t0r - t2r;
        o2[k2 + 1] = t0i - t2i;
        o3[k2] = t1r + t3i;
        o3[k2 + 1] = t1i - t3r;
    }
}

// ------------------------------------------------------------------------------------------
// SIMD Stockham passes (`fearless_simd 1.3.0`, 100% safe Rust)
// ------------------------------------------------------------------------------------------

/// Computes `W^3 = W^1 * W^2` without `mul_sub`:
/// `c3 = c1*c2 - s1*s2 = (-s1).mul_add(s2, c1*c2)` lowers to `fmul + fmls` on NEON
/// (avoiding `fneg` on the accumulator) and `vmulps + vfnmadd231ps` on AVX2+FMA.
macro_rules! compute_w3_vec {
    ($c1:expr, $s1:expr, $c2:expr, $s2:expr) => {{
        let c3 = (-$s1).mul_add($s2, $c1 * $c2);
        let s3 = $c1.mul_add($s2, $s1 * $c2);
        (c3, s3)
    }};
}

/// Transposes 8 `f32x4` vectors `[y0..y7]` (4 groups x 8 outputs) and writes 32 contiguous floats
/// `[y0[0]..y7[0], y0[1]..y7[1], y0[2]..y7[2], y0[3]..y7[3]]` without bounds checks.
#[inline(always)]
fn store_eight_interleaved_f32x4<S: Simd>(y: [f32x4<S>; 8], dst: &mut [f32; 32]) {
    let a0 = y[0].zip_low(y[2]);
    let a1 = y[0].zip_high(y[2]);
    let b0 = y[1].zip_low(y[3]);
    let b1 = y[1].zip_high(y[3]);
    let l0 = a0.zip_low(b0);
    let l1 = a0.zip_high(b0);
    let l2 = a1.zip_low(b1);
    let l3 = a1.zip_high(b1);

    let c0 = y[4].zip_low(y[6]);
    let c1 = y[4].zip_high(y[6]);
    let d0 = y[5].zip_low(y[7]);
    let d1 = y[5].zip_high(y[7]);
    let h0 = c0.zip_low(d0);
    let h1 = c0.zip_high(d0);
    let h2 = c1.zip_low(d1);
    let h3 = c1.zip_high(d1);

    l0.store_slice(&mut dst[0..4]);
    h0.store_slice(&mut dst[4..8]);
    l1.store_slice(&mut dst[8..12]);
    h1.store_slice(&mut dst[12..16]);
    l2.store_slice(&mut dst[16..20]);
    h2.store_slice(&mut dst[20..24]);
    l3.store_slice(&mut dst[24..28]);
    h3.store_slice(&mut dst[28..32]);
}

/// Pass 0 forward Stockham Radix-4 SIMD reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r4_pass0_time_simd<S: Simd>(
    simd: S,
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q2 = m / 2; // 2 * (m / 4)
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);

    for (((((c0, c1), c2), c3), dr), di) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0.iter())
        .zip(t2.as_chunks::<8>().0.iter())
        .zip(t3.as_chunks::<8>().0.iter())
        .zip(dst_re[..m].as_chunks_mut::<16>().0.iter_mut())
        .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut())
    {
        let (r0, i0) =
            f32x4::from_slice(simd, &c0[..4]).deinterleave(f32x4::from_slice(simd, &c0[4..8]));
        let (r1, i1) =
            f32x4::from_slice(simd, &c1[..4]).deinterleave(f32x4::from_slice(simd, &c1[4..8]));
        let (r2, i2) =
            f32x4::from_slice(simd, &c2[..4]).deinterleave(f32x4::from_slice(simd, &c2[4..8]));
        let (r3, i3) =
            f32x4::from_slice(simd, &c3[..4]).deinterleave(f32x4::from_slice(simd, &c3[4..8]));

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        f32x4::store_four_interleaved([a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i], dr);
        f32x4::store_four_interleaved([a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r], di);
    }
}

/// Pass 0 inverse Stockham Radix-4 SIMD reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(crate) fn stockham_r4_pass0_split_inv_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 4;
    let (sr0, rest) = src_re[..m].split_at(q);
    let (sr1, rest) = rest.split_at(q);
    let (sr2, sr3) = rest.split_at(q);
    let (si0, rest) = src_im[..m].split_at(q);
    let (si1, rest) = rest.split_at(q);
    let (si2, si3) = rest.split_at(q);

    for ((((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))), (dr, di)) in sr0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sr1.as_chunks::<4>().0.iter())
        .zip(
            sr2.as_chunks::<4>()
                .0
                .iter()
                .zip(sr3.as_chunks::<4>().0.iter()),
        )
        .zip(
            si0.as_chunks::<4>()
                .0
                .iter()
                .zip(si1.as_chunks::<4>().0.iter())
                .zip(
                    si2.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(si3.as_chunks::<4>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut()),
        )
    {
        let r0 = f32x4::from_slice(simd, r0_s);
        let r1 = f32x4::from_slice(simd, r1_s);
        let r2 = f32x4::from_slice(simd, r2_s);
        let r3 = f32x4::from_slice(simd, r3_s);
        let i0 = f32x4::from_slice(simd, i0_s);
        let i1 = f32x4::from_slice(simd, i1_s);
        let i2 = f32x4::from_slice(simd, i2_s);
        let i3 = f32x4::from_slice(simd, i3_s);

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        f32x4::store_four_interleaved([a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i], dr);
        f32x4::store_four_interleaved([a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r], di);
    }
}

/// Pass 0 forward Stockham Radix-8 SIMD reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r8_pass0_time_simd<S: Simd>(
    simd: S,
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q2 = m / 4; // 2 * (m / 8)
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, rest) = rest.split_at(q2);
    let (t3, rest) = rest.split_at(q2);
    let (t4, rest) = rest.split_at(q2);
    let (t5, rest) = rest.split_at(q2);
    let (t6, t7) = rest.split_at(q2);

    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    for (((((c0, c1), (c2, c3)), ((c4, c5), (c6, c7))), (dr, di)),) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0.iter())
        .zip(
            t2.as_chunks::<8>()
                .0
                .iter()
                .zip(t3.as_chunks::<8>().0.iter()),
        )
        .zip(
            t4.as_chunks::<8>()
                .0
                .iter()
                .zip(t5.as_chunks::<8>().0.iter())
                .zip(
                    t6.as_chunks::<8>()
                        .0
                        .iter()
                        .zip(t7.as_chunks::<8>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
        )
        .map(|x| (x,))
    {
        let (r0, i0) =
            f32x4::from_slice(simd, &c0[..4]).deinterleave(f32x4::from_slice(simd, &c0[4..8]));
        let (r1, i1) =
            f32x4::from_slice(simd, &c1[..4]).deinterleave(f32x4::from_slice(simd, &c1[4..8]));
        let (r2, i2) =
            f32x4::from_slice(simd, &c2[..4]).deinterleave(f32x4::from_slice(simd, &c2[4..8]));
        let (r3, i3) =
            f32x4::from_slice(simd, &c3[..4]).deinterleave(f32x4::from_slice(simd, &c3[4..8]));
        let (r4, i4) =
            f32x4::from_slice(simd, &c4[..4]).deinterleave(f32x4::from_slice(simd, &c4[4..8]));
        let (r5, i5) =
            f32x4::from_slice(simd, &c5[..4]).deinterleave(f32x4::from_slice(simd, &c5[4..8]));
        let (r6, i6) =
            f32x4::from_slice(simd, &c6[..4]).deinterleave(f32x4::from_slice(simd, &c6[4..8]));
        let (r7, i7) =
            f32x4::from_slice(simd, &c7[..4]).deinterleave(f32x4::from_slice(simd, &c7[4..8]));

        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
        let a2r = r2 + r6;
        let a2i = i2 + i6;
        let a3r = r2 - r6;
        let a3i = i2 - i6;
        let e0r = a0r + a2r;
        let e0i = a0i + a2i;
        let e2r = a0r - a2r;
        let e2i = a0i - a2i;
        let e1r = a1r + a3i;
        let e1i = a1i - a3r;
        let e3r = a1r - a3i;
        let e3i = a1i + a3r;

        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
        let b2r = r3 + r7;
        let b2i = i3 + i7;
        let b3r = r3 - r7;
        let b3i = i3 - i7;
        let o0r = b0r + b2r;
        let o0i = b0i + b2i;
        let o2r = b0r - b2r;
        let o2i = b0i - b2i;
        let o1r = b1r + b3i;
        let o1i = b1i - b3r;
        let o3r = b1r - b3i;
        let o3i = b1i + b3r;

        let t1r = (o1r + o1i) * c;
        let t1i = (o1i - o1r) * c;
        let t2r = o2i;
        let t2i = -o2r;
        let t3r = (o3i - o3r) * c;
        let t3i = -(o3r + o3i) * c;

        store_eight_interleaved_f32x4(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + t2r,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - t2r,
                e3r - t3r,
            ],
            dr,
        );
        store_eight_interleaved_f32x4(
            [
                e0i + o0i,
                e1i + t1i,
                e2i + t2i,
                e3i + t3i,
                e0i - o0i,
                e1i - t1i,
                e2i - t2i,
                e3i - t3i,
            ],
            di,
        );
    }
}

/// Pass 0 inverse Stockham Radix-8 SIMD reading from split-complex `(src_re, src_im)`
/// using `as_chunks` for bounds-check elision.
#[inline(always)]
pub(crate) fn stockham_r8_pass0_split_inv_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let (sr0, rest) = src_re[..m].split_at(q);
    let (sr1, rest) = rest.split_at(q);
    let (sr2, rest) = rest.split_at(q);
    let (sr3, rest) = rest.split_at(q);
    let (sr4, rest) = rest.split_at(q);
    let (sr5, rest) = rest.split_at(q);
    let (sr6, sr7) = rest.split_at(q);

    let (si0, rest) = src_im[..m].split_at(q);
    let (si1, rest) = rest.split_at(q);
    let (si2, rest) = rest.split_at(q);
    let (si3, rest) = rest.split_at(q);
    let (si4, rest) = rest.split_at(q);
    let (si5, rest) = rest.split_at(q);
    let (si6, si7) = rest.split_at(q);

    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    let r_iter = sr0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sr1.as_chunks::<4>().0.iter())
        .zip(
            sr2.as_chunks::<4>()
                .0
                .iter()
                .zip(sr3.as_chunks::<4>().0.iter()),
        )
        .zip(
            sr4.as_chunks::<4>()
                .0
                .iter()
                .zip(sr5.as_chunks::<4>().0.iter())
                .zip(
                    sr6.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(sr7.as_chunks::<4>().0.iter()),
                ),
        );
    let i_iter = si0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(si1.as_chunks::<4>().0.iter())
        .zip(
            si2.as_chunks::<4>()
                .0
                .iter()
                .zip(si3.as_chunks::<4>().0.iter()),
        )
        .zip(
            si4.as_chunks::<4>()
                .0
                .iter()
                .zip(si5.as_chunks::<4>().0.iter())
                .zip(
                    si6.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(si7.as_chunks::<4>().0.iter()),
                ),
        );
    let d_iter = dst_re[..m]
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut());

    for (
        (
            (((r0_s, r1_s), (r2_s, r3_s)), ((r4_s, r5_s), (r6_s, r7_s))),
            (((i0_s, i1_s), (i2_s, i3_s)), ((i4_s, i5_s), (i6_s, i7_s))),
        ),
        (dr, di),
    ) in r_iter.zip(i_iter).zip(d_iter)
    {
        let r0 = f32x4::from_slice(simd, r0_s);
        let r1 = f32x4::from_slice(simd, r1_s);
        let r2 = f32x4::from_slice(simd, r2_s);
        let r3 = f32x4::from_slice(simd, r3_s);
        let r4 = f32x4::from_slice(simd, r4_s);
        let r5 = f32x4::from_slice(simd, r5_s);
        let r6 = f32x4::from_slice(simd, r6_s);
        let r7 = f32x4::from_slice(simd, r7_s);

        let i0 = f32x4::from_slice(simd, i0_s);
        let i1 = f32x4::from_slice(simd, i1_s);
        let i2 = f32x4::from_slice(simd, i2_s);
        let i3 = f32x4::from_slice(simd, i3_s);
        let i4 = f32x4::from_slice(simd, i4_s);
        let i5 = f32x4::from_slice(simd, i5_s);
        let i6 = f32x4::from_slice(simd, i6_s);
        let i7 = f32x4::from_slice(simd, i7_s);

        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
        let a2r = r2 + r6;
        let a2i = i2 + i6;
        let a3r = r2 - r6;
        let a3i = i2 - i6;
        let e0r = a0r + a2r;
        let e0i = a0i + a2i;
        let e2r = a0r - a2r;
        let e2i = a0i - a2i;
        let e1r = a1r - a3i;
        let e1i = a1i + a3r;
        let e3r = a1r + a3i;
        let e3i = a1i - a3r;

        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
        let b2r = r3 + r7;
        let b2i = i3 + i7;
        let b3r = r3 - r7;
        let b3i = i3 - i7;
        let o0r = b0r + b2r;
        let o0i = b0i + b2i;
        let o2r = b0r - b2r;
        let o2i = b0i - b2i;
        let o1r = b1r - b3i;
        let o1i = b1i + b3r;
        let o3r = b1r + b3i;
        let o3i = b1i - b3r;

        let t1r = (o1r - o1i) * c;
        let t1i = (o1r + o1i) * c;
        let t2r = -o2i;
        let t2i = o2r;
        let t3r = -(o3r + o3i) * c;
        let t3i = (o3r - o3i) * c;

        store_eight_interleaved_f32x4(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + t2r,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - t2r,
                e3r - t3r,
            ],
            dr,
        );
        store_eight_interleaved_f32x4(
            [
                e0i + o0i,
                e1i + t1i,
                e2i + t2i,
                e3i + t3i,
                e0i - o0i,
                e1i - t1i,
                e2i - t2i,
                e3i - t3i,
            ],
            di,
        );
    }
}

/// Helper: executes one SIMD Radix-4 butterfly on `(x0..x3)` with precomputed `(c1,s1,c2,s2,c3,s3)`.
///
/// Uses `(-a).mul_add(b, acc)` instead of `mul_sub` so LLVM lowers directly to native
/// `fmls` on AArch64 NEON (4 instructions per complex multiply, zero `fneg`) and
/// `vfnmadd231ps` on x86_64 AVX2+FMA.
macro_rules! radix4_butterfly_vec {
    ($a0r:expr, $a0i:expr, $x1r:expr, $x1i:expr, $x2r:expr, $x2i:expr, $x3r:expr, $x3i:expr,
     $c1:expr, $s1:expr, $c2:expr, $s2:expr, $c3:expr, $s3:expr, $inverse:expr) => {{
        let (a1r, a1i, a2r, a2i, a3r, a3i) = if !$inverse {
            (
                $x1r.mul_add($c1, $x1i * $s1),
                (-$x1r).mul_add($s1, $x1i * $c1),
                $x2r.mul_add($c2, $x2i * $s2),
                (-$x2r).mul_add($s2, $x2i * $c2),
                $x3r.mul_add($c3, $x3i * $s3),
                (-$x3r).mul_add($s3, $x3i * $c3),
            )
        } else {
            (
                (-$x1i).mul_add($s1, $x1r * $c1),
                $x1r.mul_add($s1, $x1i * $c1),
                (-$x2i).mul_add($s2, $x2r * $c2),
                $x2r.mul_add($s2, $x2i * $c2),
                (-$x3i).mul_add($s3, $x3r * $c3),
                $x3r.mul_add($s3, $x3i * $c3),
            )
        };
        let t0r = $a0r + a2r;
        let t0i = $a0i + a2i;
        let t1r = $a0r - a2r;
        let t1i = $a0i - a2i;
        let t2r = a1r + a3r;
        let t2i = a1i + a3i;
        let t3r = a1r - a3r;
        let t3i = a1i - a3i;
        if !$inverse {
            (
                t0r + t2r,
                t0i + t2i,
                t1r + t3i,
                t1i - t3r,
                t0r - t2r,
                t0i - t2i,
                t1r - t3i,
                t1i + t3r,
            )
        } else {
            (
                t0r + t2r,
                t0i + t2i,
                t1r - t3i,
                t1i + t3r,
                t0r - t2r,
                t0i - t2i,
                t1r + t3i,
                t1i - t3r,
            )
        }
    }};
}

/// Register-hoisted Stockham Radix-4 stage for `s == 4` (zero twiddle loads in loop).
#[inline(always)]
fn stockham_r4_s4_simd<S: Simd, const INVERSE: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let qs = m / 4;
    let (c1, s1) = load_w1_f32x4(simd, 4, 0);
    let sq = FRAC_1_SQRT_2_F32;
    let c2 = f32x4::from_slice(simd, &[1.0f32, sq, 0.0, -sq]);
    let s2 = f32x4::from_slice(simd, &[0.0f32, sq, 1.0, sq]);
    let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sr1.as_chunks::<4>().0.iter())
        .zip(
            sr2.as_chunks::<4>()
                .0
                .iter()
                .zip(sr3.as_chunks::<4>().0.iter()),
        )
        .zip(
            si0.as_chunks::<4>()
                .0
                .iter()
                .zip(si1.as_chunks::<4>().0.iter())
                .zip(
                    si2.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(si3.as_chunks::<4>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut()),
        )
    {
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x4::from_slice(simd, r0_k),
            f32x4::from_slice(simd, i0_k),
            f32x4::from_slice(simd, r1_k),
            f32x4::from_slice(simd, i1_k),
            f32x4::from_slice(simd, r2_k),
            f32x4::from_slice(simd, i2_k),
            f32x4::from_slice(simd, r3_k),
            f32x4::from_slice(simd, i3_k),
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
            INVERSE
        );
        y0r.store_slice(&mut dr_k[0..4]);
        y1r.store_slice(&mut dr_k[4..8]);
        y2r.store_slice(&mut dr_k[8..12]);
        y3r.store_slice(&mut dr_k[12..16]);
        y0i.store_slice(&mut di_k[0..4]);
        y1i.store_slice(&mut di_k[4..8]);
        y2i.store_slice(&mut di_k[8..12]);
        y3i.store_slice(&mut di_k[12..16]);
    }
}

/// Register-hoisted Stockham Radix-4 stage for `s == 8`.
///
/// On 8/16-lane targets (AVX2/AVX-512), uses a single `f32x8` butterfly per block.
/// On 4-lane targets (NEON/SSE/WASM), processes tiles of 4 blocks (`lo` half then `hi` half)
/// when `q >= 4` so only 6 twiddle vectors stay live at once, eliminating NEON register spills.
#[inline(always)]
fn stockham_r4_s8_simd<S: Simd, const INVERSE: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let qs = m / 4;
    let (c1_lo, s1_lo) = load_w1_f32x4(simd, 8, 0);
    let (c1_hi, s1_hi) = load_w1_f32x4(simd, 8, 4);
    let (c2_lo, s2_lo) = load_w1_f32x4(simd, 4, 0);
    let c2_hi = -s2_lo;
    let s2_hi = c2_lo;

    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    if S::f32s::LEN >= 8 {
        let c1 = c1_lo.combine(c1_hi);
        let s1 = s1_lo.combine(s1_hi);
        let c2 = c2_lo.combine(c2_hi);
        let s2 = s2_lo.combine(s2_hi);
        let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(sr1.as_chunks::<8>().0.iter())
            .zip(
                sr2.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<8>().0.iter()),
            )
            .zip(
                si0.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<8>().0.iter())
                    .zip(
                        si2.as_chunks::<8>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<8>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                f32x8::from_slice(simd, r0_k),
                f32x8::from_slice(simd, i0_k),
                f32x8::from_slice(simd, r1_k),
                f32x8::from_slice(simd, i1_k),
                f32x8::from_slice(simd, r2_k),
                f32x8::from_slice(simd, i2_k),
                f32x8::from_slice(simd, r3_k),
                f32x8::from_slice(simd, i3_k),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                INVERSE
            );
            y0r.store_slice(&mut dr_k[0..8]);
            y1r.store_slice(&mut dr_k[8..16]);
            y2r.store_slice(&mut dr_k[16..24]);
            y3r.store_slice(&mut dr_k[24..32]);
            y0i.store_slice(&mut di_k[0..8]);
            y1i.store_slice(&mut di_k[8..16]);
            y2i.store_slice(&mut di_k[16..24]);
            y3i.store_slice(&mut di_k[24..32]);
        }
        return;
    }

    // Pass 1 (lanes 0..4): only 6 twiddle vectors live -> zero NEON vector spills.
    {
        let (c3_lo, s3_lo) = compute_w3_vec!(c1_lo, s1_lo, c2_lo, s2_lo);
        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(sr1.as_chunks::<8>().0.iter())
            .zip(
                sr2.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<8>().0.iter()),
            )
            .zip(
                si0.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<8>().0.iter())
                    .zip(
                        si2.as_chunks::<8>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<8>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                f32x4::from_slice(simd, &r0_k[..4]),
                f32x4::from_slice(simd, &i0_k[..4]),
                f32x4::from_slice(simd, &r1_k[..4]),
                f32x4::from_slice(simd, &i1_k[..4]),
                f32x4::from_slice(simd, &r2_k[..4]),
                f32x4::from_slice(simd, &i2_k[..4]),
                f32x4::from_slice(simd, &r3_k[..4]),
                f32x4::from_slice(simd, &i3_k[..4]),
                c1_lo,
                s1_lo,
                c2_lo,
                s2_lo,
                c3_lo,
                s3_lo,
                INVERSE
            );
            y0r.store_slice(&mut dr_k[0..4]);
            y1r.store_slice(&mut dr_k[8..12]);
            y2r.store_slice(&mut dr_k[16..20]);
            y3r.store_slice(&mut dr_k[24..28]);
            y0i.store_slice(&mut di_k[0..4]);
            y1i.store_slice(&mut di_k[8..12]);
            y2i.store_slice(&mut di_k[16..20]);
            y3i.store_slice(&mut di_k[24..28]);
        }
    }

    // Pass 2 (lanes 4..8): separate loop so lo/hi twiddles never compete for NEON registers.
    {
        let (c3_hi, s3_hi) = compute_w3_vec!(c1_hi, s1_hi, c2_hi, s2_hi);
        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(sr1.as_chunks::<8>().0.iter())
            .zip(
                sr2.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<8>().0.iter()),
            )
            .zip(
                si0.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<8>().0.iter())
                    .zip(
                        si2.as_chunks::<8>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<8>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                f32x4::from_slice(simd, &r0_k[4..8]),
                f32x4::from_slice(simd, &i0_k[4..8]),
                f32x4::from_slice(simd, &r1_k[4..8]),
                f32x4::from_slice(simd, &i1_k[4..8]),
                f32x4::from_slice(simd, &r2_k[4..8]),
                f32x4::from_slice(simd, &i2_k[4..8]),
                f32x4::from_slice(simd, &r3_k[4..8]),
                f32x4::from_slice(simd, &i3_k[4..8]),
                c1_hi,
                s1_hi,
                c2_hi,
                s2_hi,
                c3_hi,
                s3_hi,
                INVERSE
            );
            y0r.store_slice(&mut dr_k[4..8]);
            y1r.store_slice(&mut dr_k[12..16]);
            y2r.store_slice(&mut dr_k[20..24]);
            y3r.store_slice(&mut dr_k[28..32]);
            y0i.store_slice(&mut di_k[4..8]);
            y1i.store_slice(&mut di_k[12..16]);
            y2i.store_slice(&mut di_k[20..24]);
            y3i.store_slice(&mut di_k[28..32]);
        }
    }
}

/// L1d-tiled Stockham Radix-4 stage with inverted loop order (`q >= 4`, `S_LEN` in `{16, 32, 64}`).
///
/// Loads twiddles and computes `W^3` once per 4-block tile (`4..16 KiB` working set, resident
/// in L1d on ARMv8/Cortex-A76/A78 and x86 Zen/Core) using fixed-size `as_chunks` arrays for
/// bounds-check elision and minimal GPR pressure.
#[inline(always)]
fn stockham_r4_tiled4_const_simd<S: Simd, const S_LEN: usize, const INVERSE: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let lanes = S::f32s::LEN;
    let h = S_LEN / 2;
    let qs = m / 4;
    let n_vecs = h / lanes;

    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    #[cfg(not(feature = "compact-fft-rom"))]
    let (w1c_all, w1s_all) = tw_w1_slices(S_LEN);
    #[cfg(not(feature = "compact-fft-rom"))]
    let (w2c_all, w2s_all) = tw_w1_slices(h);

    let r0_tiles = sr0.as_chunks::<S_LEN>().0.as_chunks::<4>().0;
    let r1_tiles = sr1.as_chunks::<S_LEN>().0.as_chunks::<4>().0;
    let r2_tiles = sr2.as_chunks::<S_LEN>().0.as_chunks::<4>().0;
    let r3_tiles = sr3.as_chunks::<S_LEN>().0.as_chunks::<4>().0;
    let i0_tiles = si0.as_chunks::<S_LEN>().0.as_chunks::<4>().0;
    let i1_tiles = si1.as_chunks::<S_LEN>().0.as_chunks::<4>().0;
    let i2_tiles = si2.as_chunks::<S_LEN>().0.as_chunks::<4>().0;
    let i3_tiles = si3.as_chunks::<S_LEN>().0.as_chunks::<4>().0;
    let dr_tiles = dst_re[..m]
        .as_chunks_mut::<S_LEN>()
        .0
        .as_chunks_mut::<16>()
        .0;
    let di_tiles = dst_im[..m]
        .as_chunks_mut::<S_LEN>()
        .0
        .as_chunks_mut::<16>()
        .0;

    for ((((r0_t, r1_t), (r2_t, r3_t)), ((i0_t, i1_t), (i2_t, i3_t))), (dr_t, di_t)) in r0_tiles
        .iter()
        .zip(r1_tiles.iter())
        .zip(r2_tiles.iter().zip(r3_tiles.iter()))
        .zip(
            i0_tiles
                .iter()
                .zip(i1_tiles.iter())
                .zip(i2_tiles.iter().zip(i3_tiles.iter())),
        )
        .zip(dr_tiles.iter_mut().zip(di_tiles.iter_mut()))
    {
        for second_half in [false, true] {
            let base = if !second_half { 0 } else { h };
            for v in 0..n_vecs {
                let off = v * lanes;
                let j = base + off;
                let j_end = j + lanes;

                #[cfg(not(feature = "compact-fft-rom"))]
                let (c1, s1, c2_base, s2_base) = (
                    S::f32s::from_slice(simd, &w1c_all[j..j_end]),
                    S::f32s::from_slice(simd, &w1s_all[j..j_end]),
                    S::f32s::from_slice(simd, &w2c_all[off..off + lanes]),
                    S::f32s::from_slice(simd, &w2s_all[off..off + lanes]),
                );
                #[cfg(feature = "compact-fft-rom")]
                let (c1, s1, c2_base, s2_base) = {
                    let (c1, s1) = load_w1_vec(simd, S_LEN, j);
                    let (c2b, s2b) = load_w1_vec(simd, h, off);
                    (c1, s1, c2b, s2b)
                };

                let (c2, s2) = if !second_half {
                    (c2_base, s2_base)
                } else {
                    (-s2_base, c2_base)
                };
                let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

                for b in 0..4 {
                    let out_b = 4 * b;
                    let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                        S::f32s::from_slice(simd, &r0_t[b][j..j_end]),
                        S::f32s::from_slice(simd, &i0_t[b][j..j_end]),
                        S::f32s::from_slice(simd, &r1_t[b][j..j_end]),
                        S::f32s::from_slice(simd, &i1_t[b][j..j_end]),
                        S::f32s::from_slice(simd, &r2_t[b][j..j_end]),
                        S::f32s::from_slice(simd, &i2_t[b][j..j_end]),
                        S::f32s::from_slice(simd, &r3_t[b][j..j_end]),
                        S::f32s::from_slice(simd, &i3_t[b][j..j_end]),
                        c1,
                        s1,
                        c2,
                        s2,
                        c3,
                        s3,
                        INVERSE
                    );
                    y0r.store_slice(&mut dr_t[out_b][j..j_end]);
                    y1r.store_slice(&mut dr_t[out_b + 1][j..j_end]);
                    y2r.store_slice(&mut dr_t[out_b + 2][j..j_end]);
                    y3r.store_slice(&mut dr_t[out_b + 3][j..j_end]);
                    y0i.store_slice(&mut di_t[out_b][j..j_end]);
                    y1i.store_slice(&mut di_t[out_b + 1][j..j_end]);
                    y2i.store_slice(&mut di_t[out_b + 2][j..j_end]);
                    y3i.store_slice(&mut di_t[out_b + 3][j..j_end]);
                }
            }
        }
    }
}

/// Processes one half (`0..h` or `h..s`) of a Stockham Radix-4 block at native SIMD width
/// using `chunks_exact` / `chunks_exact_mut` for bounds-check elision.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stockham_r4_half_native<S: Simd, const SECOND_HALF: bool, const INVERSE: bool>(
    simd: S,
    r0: &[f32],
    r1: &[f32],
    r2: &[f32],
    r3: &[f32],
    i0: &[f32],
    i1: &[f32],
    i2: &[f32],
    i3: &[f32],
    dr0: &mut [f32],
    dr1: &mut [f32],
    dr2: &mut [f32],
    dr3: &mut [f32],
    di0: &mut [f32],
    di1: &mut [f32],
    di2: &mut [f32],
    di3: &mut [f32],
    s: usize,
    h: usize,
) {
    let lanes = S::f32s::LEN;

    let r_iter = r0[..h]
        .chunks_exact(lanes)
        .zip(r1[..h].chunks_exact(lanes))
        .zip(r2[..h].chunks_exact(lanes).zip(r3[..h].chunks_exact(lanes)));
    let i_iter = i0[..h]
        .chunks_exact(lanes)
        .zip(i1[..h].chunks_exact(lanes))
        .zip(i2[..h].chunks_exact(lanes).zip(i3[..h].chunks_exact(lanes)));
    let dr_iter = dr0[..h]
        .chunks_exact_mut(lanes)
        .zip(dr1[..h].chunks_exact_mut(lanes))
        .zip(
            dr2[..h]
                .chunks_exact_mut(lanes)
                .zip(dr3[..h].chunks_exact_mut(lanes)),
        );
    let di_iter = di0[..h]
        .chunks_exact_mut(lanes)
        .zip(di1[..h].chunks_exact_mut(lanes))
        .zip(
            di2[..h]
                .chunks_exact_mut(lanes)
                .zip(di3[..h].chunks_exact_mut(lanes)),
        );

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (w1c_all, w1s_all) = tw_w1_slices(s);
        let (w1c, w1s) = if !SECOND_HALF {
            (&w1c_all[..h], &w1s_all[..h])
        } else {
            (&w1c_all[h..s], &w1s_all[h..s])
        };
        let (w2c, w2s) = tw_w1_slices(h);
        let tw_iter = w1c
            .chunks_exact(lanes)
            .zip(w1s.chunks_exact(lanes))
            .zip(w2c.chunks_exact(lanes).zip(w2s.chunks_exact(lanes)));

        for (
            (
                (((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))),
                (((dr0_s, dr1_s), (dr2_s, dr3_s)), ((di0_s, di1_s), (di2_s, di3_s))),
            ),
            ((w1c_s, w1s_s), (w2c_s, w2s_s)),
        ) in r_iter.zip(i_iter).zip(dr_iter.zip(di_iter)).zip(tw_iter)
        {
            let c1 = S::f32s::from_slice(simd, w1c_s);
            let s1 = S::f32s::from_slice(simd, w1s_s);
            let c2_base = S::f32s::from_slice(simd, w2c_s);
            let s2_base = S::f32s::from_slice(simd, w2s_s);
            let (c2, s2) = if !SECOND_HALF {
                (c2_base, s2_base)
            } else {
                (-s2_base, c2_base)
            };
            let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                S::f32s::from_slice(simd, r0_s),
                S::f32s::from_slice(simd, i0_s),
                S::f32s::from_slice(simd, r1_s),
                S::f32s::from_slice(simd, i1_s),
                S::f32s::from_slice(simd, r2_s),
                S::f32s::from_slice(simd, i2_s),
                S::f32s::from_slice(simd, r3_s),
                S::f32s::from_slice(simd, i3_s),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                INVERSE
            );
            y0r.store_slice(dr0_s);
            y1r.store_slice(dr1_s);
            y2r.store_slice(dr2_s);
            y3r.store_slice(dr3_s);
            y0i.store_slice(di0_s);
            y1i.store_slice(di1_s);
            y2i.store_slice(di2_s);
            y3i.store_slice(di3_s);
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (
            idx,
            (
                (((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))),
                (((dr0_s, dr1_s), (dr2_s, dr3_s)), ((di0_s, di1_s), (di2_s, di3_s))),
            ),
        ) in r_iter.zip(i_iter).zip(dr_iter.zip(di_iter)).enumerate()
        {
            let off = idx * lanes;
            let (c1, s1) = load_w1_vec(simd, s, if !SECOND_HALF { off } else { h + off });
            let (c2_base, s2_base) = load_w1_vec(simd, h, off);
            let (c2, s2) = if !SECOND_HALF {
                (c2_base, s2_base)
            } else {
                (-s2_base, c2_base)
            };
            let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                S::f32s::from_slice(simd, r0_s),
                S::f32s::from_slice(simd, i0_s),
                S::f32s::from_slice(simd, r1_s),
                S::f32s::from_slice(simd, i1_s),
                S::f32s::from_slice(simd, r2_s),
                S::f32s::from_slice(simd, i2_s),
                S::f32s::from_slice(simd, r3_s),
                S::f32s::from_slice(simd, i3_s),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                INVERSE
            );
            y0r.store_slice(dr0_s);
            y1r.store_slice(dr1_s);
            y2r.store_slice(dr2_s);
            y3r.store_slice(dr3_s);
            y0i.store_slice(di0_s);
            y1i.store_slice(di1_s);
            y2i.store_slice(di2_s);
            y3i.store_slice(di3_s);
        }
    }
}

/// General SIMD Stockham Radix-4 stage (`s >= 4`) writing split-complex `(dst_re, dst_im)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn stockham_r4_stage_simd<S: Simd, const INVERSE: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
    s: usize,
) {
    if s == 4 {
        stockham_r4_s4_simd::<S, INVERSE>(simd, src_re, src_im, dst_re, dst_im, m);
        return;
    }
    if s == 8 {
        stockham_r4_s8_simd::<S, INVERSE>(simd, src_re, src_im, dst_re, dst_im, m);
        return;
    }

    let lanes = S::f32s::LEN;
    let h = s / 2;
    let q = m / (4 * s);
    let qs = m / 4;

    if h == 8 && lanes > 8 {
        let (sr0, rest) = src_re[..m].split_at(qs);
        let (sr1, rest) = rest.split_at(qs);
        let (sr2, sr3) = rest.split_at(qs);
        let (si0, rest) = src_im[..m].split_at(qs);
        let (si1, rest) = rest.split_at(qs);
        let (si2, si3) = rest.split_at(qs);

        // Handles `s == 16` on 16-lane (AVX-512) targets via `f32x8` without scalar fallback.
        let (c1_lo, s1_lo) = load_w1_f32x8(simd, 16, 0);
        let (c1_hi, s1_hi) = load_w1_f32x8(simd, 16, 8);
        let (c2_lo, s2_lo) = load_w1_f32x8(simd, 8, 0);
        let (c2_hi, s2_hi) = (-s2_lo, c2_lo);
        let (c3_lo, s3_lo) = compute_w3_vec!(c1_lo, s1_lo, c2_lo, s2_lo);
        let (c3_hi, s3_hi) = compute_w3_vec!(c1_hi, s1_hi, c2_hi, s2_hi);
        for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
            .as_chunks::<16>()
            .0
            .iter()
            .zip(sr1.as_chunks::<16>().0.iter())
            .zip(
                sr2.as_chunks::<16>()
                    .0
                    .iter()
                    .zip(sr3.as_chunks::<16>().0.iter()),
            )
            .zip(
                si0.as_chunks::<16>()
                    .0
                    .iter()
                    .zip(si1.as_chunks::<16>().0.iter())
                    .zip(
                        si2.as_chunks::<16>()
                            .0
                            .iter()
                            .zip(si3.as_chunks::<16>().0.iter()),
                    ),
            )
            .zip(
                dst_re[..m]
                    .as_chunks_mut::<64>()
                    .0
                    .iter_mut()
                    .zip(dst_im[..m].as_chunks_mut::<64>().0.iter_mut()),
            )
        {
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                f32x8::from_slice(simd, &r0_k[..8]),
                f32x8::from_slice(simd, &i0_k[..8]),
                f32x8::from_slice(simd, &r1_k[..8]),
                f32x8::from_slice(simd, &i1_k[..8]),
                f32x8::from_slice(simd, &r2_k[..8]),
                f32x8::from_slice(simd, &i2_k[..8]),
                f32x8::from_slice(simd, &r3_k[..8]),
                f32x8::from_slice(simd, &i3_k[..8]),
                c1_lo,
                s1_lo,
                c2_lo,
                s2_lo,
                c3_lo,
                s3_lo,
                INVERSE
            );
            y0r.store_slice(&mut dr_k[0..8]);
            y1r.store_slice(&mut dr_k[16..24]);
            y2r.store_slice(&mut dr_k[32..40]);
            y3r.store_slice(&mut dr_k[48..56]);
            y0i.store_slice(&mut di_k[0..8]);
            y1i.store_slice(&mut di_k[16..24]);
            y2i.store_slice(&mut di_k[32..40]);
            y3i.store_slice(&mut di_k[48..56]);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                f32x8::from_slice(simd, &r0_k[8..16]),
                f32x8::from_slice(simd, &i0_k[8..16]),
                f32x8::from_slice(simd, &r1_k[8..16]),
                f32x8::from_slice(simd, &i1_k[8..16]),
                f32x8::from_slice(simd, &r2_k[8..16]),
                f32x8::from_slice(simd, &i2_k[8..16]),
                f32x8::from_slice(simd, &r3_k[8..16]),
                f32x8::from_slice(simd, &i3_k[8..16]),
                c1_hi,
                s1_hi,
                c2_hi,
                s2_hi,
                c3_hi,
                s3_hi,
                INVERSE
            );
            y0r.store_slice(&mut dr_k[8..16]);
            y1r.store_slice(&mut dr_k[24..32]);
            y2r.store_slice(&mut dr_k[40..48]);
            y3r.store_slice(&mut dr_k[56..64]);
            y0i.store_slice(&mut di_k[8..16]);
            y1i.store_slice(&mut di_k[24..32]);
            y2i.store_slice(&mut di_k[40..48]);
            y3i.store_slice(&mut di_k[56..64]);
        }
        return;
    }

    if h < lanes || !h.is_multiple_of(lanes) || lanes > 16 {
        stockham_r4_stage_scalar(src_re, src_im, dst_re, dst_im, m, s, INVERSE);
        return;
    }

    // KB = 4 tiling keeps 6 twiddles live across 4 blocks: only on 32-register targets (NEON,
    // AVX-512); 16-register x86-64 (SSE4.2 `xmm0..15`, AVX2 `ymm0..15`) stays at KB = 1.
    let tile_kb4 = !cfg!(any(target_arch = "x86", target_arch = "x86_64")) || lanes >= 16;
    if q >= 4 && tile_kb4 {
        match s {
            16 => {
                stockham_r4_tiled4_const_simd::<S, 16, INVERSE>(
                    simd, src_re, src_im, dst_re, dst_im, m,
                );
                return;
            }
            32 => {
                stockham_r4_tiled4_const_simd::<S, 32, INVERSE>(
                    simd, src_re, src_im, dst_re, dst_im, m,
                );
                return;
            }
            64 => {
                stockham_r4_tiled4_const_simd::<S, 64, INVERSE>(
                    simd, src_re, src_im, dst_re, dst_im, m,
                );
                return;
            }
            _ => {}
        }
    }

    let (sr0, rest) = src_re[..m].split_at(qs);
    let (sr1, rest) = rest.split_at(qs);
    let (sr2, sr3) = rest.split_at(qs);
    let (si0, rest) = src_im[..m].split_at(qs);
    let (si1, rest) = rest.split_at(qs);
    let (si2, si3) = rest.split_at(qs);

    for ((((r0_k, r1_k), (r2_k, r3_k)), ((i0_k, i1_k), (i2_k, i3_k))), (dr_k, di_k)) in sr0
        .chunks_exact(s)
        .zip(sr1.chunks_exact(s))
        .zip(sr2.chunks_exact(s).zip(sr3.chunks_exact(s)))
        .zip(
            si0.chunks_exact(s)
                .zip(si1.chunks_exact(s))
                .zip(si2.chunks_exact(s).zip(si3.chunks_exact(s))),
        )
        .zip(
            dst_re[..m]
                .chunks_exact_mut(4 * s)
                .zip(dst_im[..m].chunks_exact_mut(4 * s)),
        )
    {
        let (dr0, rest) = dr_k.split_at_mut(s);
        let (dr1, rest) = rest.split_at_mut(s);
        let (dr2, dr3) = rest.split_at_mut(s);
        let (di0, rest) = di_k.split_at_mut(s);
        let (di1, rest) = rest.split_at_mut(s);
        let (di2, di3) = rest.split_at_mut(s);

        stockham_r4_half_native::<S, false, INVERSE>(
            simd,
            &r0_k[..h],
            &r1_k[..h],
            &r2_k[..h],
            &r3_k[..h],
            &i0_k[..h],
            &i1_k[..h],
            &i2_k[..h],
            &i3_k[..h],
            &mut dr0[..h],
            &mut dr1[..h],
            &mut dr2[..h],
            &mut dr3[..h],
            &mut di0[..h],
            &mut di1[..h],
            &mut di2[..h],
            &mut di3[..h],
            s,
            h,
        );
        stockham_r4_half_native::<S, true, INVERSE>(
            simd,
            &r0_k[h..s],
            &r1_k[h..s],
            &r2_k[h..s],
            &r3_k[h..s],
            &i0_k[h..s],
            &i1_k[h..s],
            &i2_k[h..s],
            &i3_k[h..s],
            &mut dr0[h..s],
            &mut dr1[h..s],
            &mut dr2[h..s],
            &mut dr3[h..s],
            &mut di0[h..s],
            &mut di1[h..s],
            &mut di2[h..s],
            &mut di3[h..s],
            s,
            h,
        );
    }
}

/// Processes one half (`0..h` or `h..s`) of the final inverse Stockham Radix-4 stage with fused
/// split-complex -> interleaved real output using `chunks_exact` for bounds-check elision.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stockham_r4_final_inv_half_simd<S: Simd, const SECOND_HALF: bool>(
    simd: S,
    sr0: &[f32],
    sr1: &[f32],
    sr2: &[f32],
    sr3: &[f32],
    si0: &[f32],
    si1: &[f32],
    si2: &[f32],
    si3: &[f32],
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    s: usize,
    h: usize,
) {
    let lanes = S::f32s::LEN;
    let out_chunk = 2 * lanes;

    let r_iter = sr0[..h]
        .chunks_exact(lanes)
        .zip(sr1[..h].chunks_exact(lanes))
        .zip(
            sr2[..h]
                .chunks_exact(lanes)
                .zip(sr3[..h].chunks_exact(lanes)),
        );
    let i_iter = si0[..h]
        .chunks_exact(lanes)
        .zip(si1[..h].chunks_exact(lanes))
        .zip(
            si2[..h]
                .chunks_exact(lanes)
                .zip(si3[..h].chunks_exact(lanes)),
        );
    let o_iter = o0[..2 * h]
        .chunks_exact_mut(out_chunk)
        .zip(o1[..2 * h].chunks_exact_mut(out_chunk))
        .zip(
            o2[..2 * h]
                .chunks_exact_mut(out_chunk)
                .zip(o3[..2 * h].chunks_exact_mut(out_chunk)),
        );

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (w1c_all, w1s_all) = tw_w1_slices(s);
        let (w1c, w1s) = if !SECOND_HALF {
            (&w1c_all[..h], &w1s_all[..h])
        } else {
            (&w1c_all[h..s], &w1s_all[h..s])
        };
        let (w2c, w2s) = tw_w1_slices(h);
        let tw_iter = w1c
            .chunks_exact(lanes)
            .zip(w1s.chunks_exact(lanes))
            .zip(w2c.chunks_exact(lanes).zip(w2s.chunks_exact(lanes)));

        for (
            (
                (((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))),
                ((o0_s, o1_s), (o2_s, o3_s)),
            ),
            ((w1c_s, w1s_s), (w2c_s, w2s_s)),
        ) in r_iter.zip(i_iter).zip(o_iter).zip(tw_iter)
        {
            let c1 = S::f32s::from_slice(simd, w1c_s);
            let s1 = S::f32s::from_slice(simd, w1s_s);
            let c2_base = S::f32s::from_slice(simd, w2c_s);
            let s2_base = S::f32s::from_slice(simd, w2s_s);
            let (c2, s2) = if !SECOND_HALF {
                (c2_base, s2_base)
            } else {
                (-s2_base, c2_base)
            };
            let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                S::f32s::from_slice(simd, r0_s),
                S::f32s::from_slice(simd, i0_s),
                S::f32s::from_slice(simd, r1_s),
                S::f32s::from_slice(simd, i1_s),
                S::f32s::from_slice(simd, r2_s),
                S::f32s::from_slice(simd, i2_s),
                S::f32s::from_slice(simd, r3_s),
                S::f32s::from_slice(simd, i3_s),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                true
            );
            let (l0, h0) = y0r.interleave(y0i);
            let (l1, h1) = y1r.interleave(y1i);
            let (l2, h2) = y2r.interleave(y2i);
            let (l3, h3) = y3r.interleave(y3i);
            let (o0_lo, o0_hi) = o0_s.split_at_mut(lanes);
            let (o1_lo, o1_hi) = o1_s.split_at_mut(lanes);
            let (o2_lo, o2_hi) = o2_s.split_at_mut(lanes);
            let (o3_lo, o3_hi) = o3_s.split_at_mut(lanes);
            l0.store_slice(o0_lo);
            h0.store_slice(o0_hi);
            l1.store_slice(o1_lo);
            h1.store_slice(o1_hi);
            l2.store_slice(o2_lo);
            h2.store_slice(o2_hi);
            l3.store_slice(o3_lo);
            h3.store_slice(o3_hi);
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (
            idx,
            (
                (((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))),
                ((o0_s, o1_s), (o2_s, o3_s)),
            ),
        ) in r_iter.zip(i_iter).zip(o_iter).enumerate()
        {
            let off = idx * lanes;
            let (c1, s1) = load_w1_vec(simd, s, if !SECOND_HALF { off } else { h + off });
            let (c2_base, s2_base) = load_w1_vec(simd, h, off);
            let (c2, s2) = if !SECOND_HALF {
                (c2_base, s2_base)
            } else {
                (-s2_base, c2_base)
            };
            let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
                S::f32s::from_slice(simd, r0_s),
                S::f32s::from_slice(simd, i0_s),
                S::f32s::from_slice(simd, r1_s),
                S::f32s::from_slice(simd, i1_s),
                S::f32s::from_slice(simd, r2_s),
                S::f32s::from_slice(simd, i2_s),
                S::f32s::from_slice(simd, r3_s),
                S::f32s::from_slice(simd, i3_s),
                c1,
                s1,
                c2,
                s2,
                c3,
                s3,
                true
            );
            let (l0, h0) = y0r.interleave(y0i);
            let (l1, h1) = y1r.interleave(y1i);
            let (l2, h2) = y2r.interleave(y2i);
            let (l3, h3) = y3r.interleave(y3i);
            let (o0_lo, o0_hi) = o0_s.split_at_mut(lanes);
            let (o1_lo, o1_hi) = o1_s.split_at_mut(lanes);
            let (o2_lo, o2_hi) = o2_s.split_at_mut(lanes);
            let (o3_lo, o3_hi) = o3_s.split_at_mut(lanes);
            l0.store_slice(o0_lo);
            h0.store_slice(o0_hi);
            l1.store_slice(o1_lo);
            h1.store_slice(o1_hi);
            l2.store_slice(o2_lo);
            h2.store_slice(o2_hi);
            l3.store_slice(o3_lo);
            h3.store_slice(o3_hi);
        }
    }
}

/// Final SIMD inverse Stockham Radix-4 stage (`q == 1`, `s == m / 4 >= 8`), fusing
/// split-complex -> interleaved real output directly into `time_out[..2*m]`.
#[inline(always)]
pub(crate) fn stockham_r4_final_inv_interleave_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let h = s / 2;
    let lanes = S::f32s::LEN;

    let (sr0, rest) = src_re[..m].split_at(s);
    let (sr1, rest) = rest.split_at(s);
    let (sr2, sr3) = rest.split_at(s);
    let (si0, rest) = src_im[..m].split_at(s);
    let (si1, rest) = rest.split_at(s);
    let (si2, si3) = rest.split_at(s);

    let s2_out = 2 * s;
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2_out);
    let (o1, rest) = rest.split_at_mut(s2_out);
    let (o2, o3) = rest.split_at_mut(s2_out);

    if s == 8 && lanes >= 8 {
        let (c1_lo, s1_lo) = load_w1_f32x4(simd, 8, 0);
        let (c1_hi, s1_hi) = load_w1_f32x4(simd, 8, 4);
        let (c2_lo, s2_lo) = load_w1_f32x4(simd, 4, 0);
        let c1 = c1_lo.combine(c1_hi);
        let s1 = s1_lo.combine(s1_hi);
        let c2 = c2_lo.combine(-s2_lo);
        let s2 = s2_lo.combine(c2_lo);
        let (c3, s3) = compute_w3_vec!(c1, s1, c2, s2);

        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, sr0),
            f32x8::from_slice(simd, si0),
            f32x8::from_slice(simd, sr1),
            f32x8::from_slice(simd, si1),
            f32x8::from_slice(simd, sr2),
            f32x8::from_slice(simd, si2),
            f32x8::from_slice(simd, sr3),
            f32x8::from_slice(simd, si3),
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[..8]);
        h0.store_slice(&mut o0[8..16]);
        l1.store_slice(&mut o1[..8]);
        h1.store_slice(&mut o1[8..16]);
        l2.store_slice(&mut o2[..8]);
        h2.store_slice(&mut o2[8..16]);
        l3.store_slice(&mut o3[..8]);
        h3.store_slice(&mut o3[8..16]);
        return;
    }

    if h == 8 && lanes > 8 {
        let (c1_lo, s1_lo) = load_w1_f32x8(simd, 16, 0);
        let (c1_hi, s1_hi) = load_w1_f32x8(simd, 16, 8);
        let (c2_lo, s2_lo) = load_w1_f32x8(simd, 8, 0);
        let (c2_hi, s2_hi) = (-s2_lo, c2_lo);
        let (c3_lo, s3_lo) = compute_w3_vec!(c1_lo, s1_lo, c2_lo, s2_lo);
        let (c3_hi, s3_hi) = compute_w3_vec!(c1_hi, s1_hi, c2_hi, s2_hi);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, &sr0[..8]),
            f32x8::from_slice(simd, &si0[..8]),
            f32x8::from_slice(simd, &sr1[..8]),
            f32x8::from_slice(simd, &si1[..8]),
            f32x8::from_slice(simd, &sr2[..8]),
            f32x8::from_slice(simd, &si2[..8]),
            f32x8::from_slice(simd, &sr3[..8]),
            f32x8::from_slice(simd, &si3[..8]),
            c1_lo,
            s1_lo,
            c2_lo,
            s2_lo,
            c3_lo,
            s3_lo,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[0..8]);
        h0.store_slice(&mut o0[8..16]);
        l1.store_slice(&mut o1[0..8]);
        h1.store_slice(&mut o1[8..16]);
        l2.store_slice(&mut o2[0..8]);
        h2.store_slice(&mut o2[8..16]);
        l3.store_slice(&mut o3[0..8]);
        h3.store_slice(&mut o3[8..16]);

        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_butterfly_vec!(
            f32x8::from_slice(simd, &sr0[8..16]),
            f32x8::from_slice(simd, &si0[8..16]),
            f32x8::from_slice(simd, &sr1[8..16]),
            f32x8::from_slice(simd, &si1[8..16]),
            f32x8::from_slice(simd, &sr2[8..16]),
            f32x8::from_slice(simd, &si2[8..16]),
            f32x8::from_slice(simd, &sr3[8..16]),
            f32x8::from_slice(simd, &si3[8..16]),
            c1_hi,
            s1_hi,
            c2_hi,
            s2_hi,
            c3_hi,
            s3_hi,
            true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut o0[16..24]);
        h0.store_slice(&mut o0[24..32]);
        l1.store_slice(&mut o1[16..24]);
        h1.store_slice(&mut o1[24..32]);
        l2.store_slice(&mut o2[16..24]);
        h2.store_slice(&mut o2[24..32]);
        l3.store_slice(&mut o3[16..24]);
        h3.store_slice(&mut o3[24..32]);
        return;
    }

    if h < lanes || !h.is_multiple_of(lanes) || lanes > 16 {
        stockham_r4_final_inv_interleave_scalar(src_re, src_im, time_out, m);
        return;
    }

    let (o0_a, o0_b) = o0.split_at_mut(2 * h);
    let (o1_a, o1_b) = o1.split_at_mut(2 * h);
    let (o2_a, o2_b) = o2.split_at_mut(2 * h);
    let (o3_a, o3_b) = o3.split_at_mut(2 * h);

    stockham_r4_final_inv_half_simd::<S, false>(
        simd,
        &sr0[..h],
        &sr1[..h],
        &sr2[..h],
        &sr3[..h],
        &si0[..h],
        &si1[..h],
        &si2[..h],
        &si3[..h],
        o0_a,
        o1_a,
        o2_a,
        o3_a,
        s,
        h,
    );
    stockham_r4_final_inv_half_simd::<S, true>(
        simd,
        &sr0[h..s],
        &sr1[h..s],
        &sr2[h..s],
        &sr3[h..s],
        &si0[h..s],
        &si1[h..s],
        &si2[h..s],
        &si3[h..s],
        o0_b,
        o1_b,
        o2_b,
        o3_b,
        s,
        h,
    );
}
