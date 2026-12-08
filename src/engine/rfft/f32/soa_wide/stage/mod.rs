// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Wide SoA Stockham Radix-4 stage dispatch, shared butterfly macros, and final inverse stage.

mod final_inv;
mod general;
mod small;

pub(super) use crate::engine::rfft::f32::soa_wide::stage::final_inv::stockham_r4_final_inv_interleave_simd;

use crate::dsp::arch_policy::soa_tile_kb4;
use crate::dsp::tables::load_w1_f32x8;
use crate::engine::rfft::f32::scalar::stockham_r4_stage_scalar;
use crate::engine::rfft::f32::soa_wide::stage::general::{
    stockham_r4_half_native, stockham_r4_tiled4_const_simd,
};
use crate::engine::rfft::f32::soa_wide::stage::small::{stockham_r4_s4_simd, stockham_r4_s8_simd};
use fearless_simd::{Simd, f32x8, prelude::*};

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

pub(super) use compute_w3_vec;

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

pub(super) use radix4_butterfly_vec;

/// General SIMD Stockham Radix-4 stage (`s >= 4`) writing split-complex `(dst_re, dst_im)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stockham_r4_stage_simd<S: Simd, const INVERSE: bool>(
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

    let tile_kb4 = soa_tile_kb4(lanes);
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
