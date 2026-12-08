// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar k-tiled Stockham Radix-4 stage and fused final inverse interleaving stage.

use crate::dsp::tables::{FRAC_1_SQRT_2_F32, twiddle_w1_scalar};

/// `(W^j, W^2j, W^3j)` of a Radix-4 stage of span `s` (`W = W_{4s}`) as `(c1, s1, c2, s2, c3, s3)`.
#[cfg_attr(not(debug_assertions), inline(always))]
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
#[cfg_attr(not(debug_assertions), inline(always))]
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
#[cfg_attr(not(debug_assertions), inline(always))]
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
#[cfg_attr(not(debug_assertions), inline(always))]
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
#[cfg_attr(not(debug_assertions), inline(always))]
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
