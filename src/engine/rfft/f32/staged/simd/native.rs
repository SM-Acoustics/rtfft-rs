// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Native-width SIMD DIT in-place stage (`half >= 16`) for staged execution.

use super::super::scalar::stage_scalar;
use crate::dsp::tables::load_w1_f32x8;
#[cfg(feature = "compact-fft-rom")]
use crate::dsp::tables::load_w1_vec;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::dsp::tables::tw_w1_slices;
use fearless_simd::{Simd, f32x8, prelude::*};

/// Cache-friendly native-width SIMD butterfly stage for any `half >= 16`.
/// Keeps `base` as the outer loop (L1d spatial locality), loads contiguous twiddles directly
/// (unit-stride in default ROM mode), uses `chunks_exact_mut` + `split_at_mut` for bounds-check
/// elision, and handles `half == 16` on 16-lane (AVX-512) targets via `f32x8` without scalar fallback.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stage_native_simd<S: Simd>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
    half: usize,
    inverse: bool,
) {
    let lanes = S::f32s::LEN;
    let q_half = half / 2;
    let step = half * 2;

    if q_half == 8 && lanes > 8 {
        // Handles `half == 16` on 16-lane (AVX-512) targets without falling back to scalar.
        let (wr1, wi1) = load_w1_f32x8(simd, 8, 0);
        let wr2 = -wi1;
        let wi2 = wr1;
        for (br, bi) in re[..m]
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<32>().0.iter_mut())
        {
            let (ur, vr) = br.split_at_mut(16);
            let (ui, vi) = bi.split_at_mut(16);
            let (ur1_s, ur2_s) = ur.split_at_mut(8);
            let (vr1_s, vr2_s) = vr.split_at_mut(8);
            let (ui1_s, ui2_s) = ui.split_at_mut(8);
            let (vi1_s, vi2_s) = vi.split_at_mut(8);
            let (u1r, u1i) = (
                f32x8::from_slice(simd, ur1_s),
                f32x8::from_slice(simd, ui1_s),
            );
            let (v1r, v1i) = (
                f32x8::from_slice(simd, vr1_s),
                f32x8::from_slice(simd, vi1_s),
            );
            let (u2r, u2i) = (
                f32x8::from_slice(simd, ur2_s),
                f32x8::from_slice(simd, ui2_s),
            );
            let (v2r, v2i) = (
                f32x8::from_slice(simd, vr2_s),
                f32x8::from_slice(simd, vi2_s),
            );
            let (t1r, t1i, t2r, t2i) = if !inverse {
                (
                    v1r.mul_add(wr1, v1i * wi1),
                    (-v1r).mul_add(wi1, v1i * wr1),
                    v2r.mul_add(wr2, v2i * wi2),
                    (-v2r).mul_add(wi2, v2i * wr2),
                )
            } else {
                (
                    (-v1i).mul_add(wi1, v1r * wr1),
                    v1r.mul_add(wi1, v1i * wr1),
                    (-v2i).mul_add(wi2, v2r * wr2),
                    v2r.mul_add(wi2, v2i * wr2),
                )
            };
            (u1r + t1r).store_slice(ur1_s);
            (u1i + t1i).store_slice(ui1_s);
            (u1r - t1r).store_slice(vr1_s);
            (u1i - t1i).store_slice(vi1_s);
            (u2r + t2r).store_slice(ur2_s);
            (u2i + t2i).store_slice(ui2_s);
            (u2r - t2r).store_slice(vr2_s);
            (u2i - t2i).store_slice(vi2_s);
        }
        return;
    }

    if q_half < lanes || !q_half.is_multiple_of(lanes) || lanes > 16 {
        stage_scalar(re, im, m, half, inverse);
        return;
    }

    #[cfg(not(feature = "compact-fft-rom"))]
    let (tw_c, tw_s) = tw_w1_slices(q_half);

    if !inverse {
        for (br, bi) in re[..m]
            .chunks_exact_mut(step)
            .zip(im[..m].chunks_exact_mut(step))
        {
            let (ur, vr) = br.split_at_mut(half);
            let (ui, vi) = bi.split_at_mut(half);
            let (ur1, ur2) = ur.split_at_mut(q_half);
            let (vr1, vr2) = vr.split_at_mut(q_half);
            let (ui1, ui2) = ui.split_at_mut(q_half);
            let (vi1, vi2) = vi.split_at_mut(q_half);

            #[cfg(not(feature = "compact-fft-rom"))]
            for ((
                (((((u1r_s, u1i_s), (v1r_s, v1i_s)), (u2r_s, u2i_s)), (v2r_s, v2i_s)), wc_s),
                ws_s,
            ),) in ur1
                .chunks_exact_mut(lanes)
                .zip(ui1.chunks_exact_mut(lanes))
                .zip(vr1.chunks_exact_mut(lanes).zip(vi1.chunks_exact_mut(lanes)))
                .zip(ur2.chunks_exact_mut(lanes).zip(ui2.chunks_exact_mut(lanes)))
                .zip(vr2.chunks_exact_mut(lanes).zip(vi2.chunks_exact_mut(lanes)))
                .zip(tw_c.chunks_exact(lanes))
                .zip(tw_s.chunks_exact(lanes))
                .map(|x| (x,))
            {
                let wr = S::f32s::from_slice(simd, wc_s);
                let wi = S::f32s::from_slice(simd, ws_s);

                // Quadrant 1: W = (wr, wi)
                let u1r = S::f32s::from_slice(simd, u1r_s);
                let u1i = S::f32s::from_slice(simd, u1i_s);
                let v1r = S::f32s::from_slice(simd, v1r_s);
                let v1i = S::f32s::from_slice(simd, v1i_s);
                let t1r = v1r.mul_add(wr, v1i * wi);
                let t1i = (-v1r).mul_add(wi, v1i * wr);
                (u1r + t1r).store_slice(u1r_s);
                (u1i + t1i).store_slice(u1i_s);
                (u1r - t1r).store_slice(v1r_s);
                (u1i - t1i).store_slice(v1i_s);

                // Quadrant 2: W = (-wi, wr)
                let u2r = S::f32s::from_slice(simd, u2r_s);
                let u2i = S::f32s::from_slice(simd, u2i_s);
                let v2r = S::f32s::from_slice(simd, v2r_s);
                let v2i = S::f32s::from_slice(simd, v2i_s);
                let t2r = (-v2r).mul_add(wi, v2i * wr);
                let t2i = -(v2r.mul_add(wr, v2i * wi));
                (u2r + t2r).store_slice(u2r_s);
                (u2i + t2i).store_slice(u2i_s);
                (u2r - t2r).store_slice(v2r_s);
                (u2i - t2i).store_slice(v2i_s);
            }

            #[cfg(feature = "compact-fft-rom")]
            for (idx, ((((u1r_s, u1i_s), (v1r_s, v1i_s)), (u2r_s, u2i_s)), (v2r_s, v2i_s))) in ur1
                .chunks_exact_mut(lanes)
                .zip(ui1.chunks_exact_mut(lanes))
                .zip(vr1.chunks_exact_mut(lanes).zip(vi1.chunks_exact_mut(lanes)))
                .zip(ur2.chunks_exact_mut(lanes).zip(ui2.chunks_exact_mut(lanes)))
                .zip(vr2.chunks_exact_mut(lanes).zip(vi2.chunks_exact_mut(lanes)))
                .enumerate()
            {
                let (wr, wi) = load_w1_vec(simd, q_half, idx * lanes);

                let u1r = S::f32s::from_slice(simd, u1r_s);
                let u1i = S::f32s::from_slice(simd, u1i_s);
                let v1r = S::f32s::from_slice(simd, v1r_s);
                let v1i = S::f32s::from_slice(simd, v1i_s);
                let t1r = v1r.mul_add(wr, v1i * wi);
                let t1i = (-v1r).mul_add(wi, v1i * wr);
                (u1r + t1r).store_slice(u1r_s);
                (u1i + t1i).store_slice(u1i_s);
                (u1r - t1r).store_slice(v1r_s);
                (u1i - t1i).store_slice(v1i_s);

                let u2r = S::f32s::from_slice(simd, u2r_s);
                let u2i = S::f32s::from_slice(simd, u2i_s);
                let v2r = S::f32s::from_slice(simd, v2r_s);
                let v2i = S::f32s::from_slice(simd, v2i_s);
                let t2r = (-v2r).mul_add(wi, v2i * wr);
                let t2i = -(v2r.mul_add(wr, v2i * wi));
                (u2r + t2r).store_slice(u2r_s);
                (u2i + t2i).store_slice(u2i_s);
                (u2r - t2r).store_slice(v2r_s);
                (u2i - t2i).store_slice(v2i_s);
            }
        }
    } else {
        for (br, bi) in re[..m]
            .chunks_exact_mut(step)
            .zip(im[..m].chunks_exact_mut(step))
        {
            let (ur, vr) = br.split_at_mut(half);
            let (ui, vi) = bi.split_at_mut(half);
            let (ur1, ur2) = ur.split_at_mut(q_half);
            let (vr1, vr2) = vr.split_at_mut(q_half);
            let (ui1, ui2) = ui.split_at_mut(q_half);
            let (vi1, vi2) = vi.split_at_mut(q_half);

            #[cfg(not(feature = "compact-fft-rom"))]
            for ((
                (((((u1r_s, u1i_s), (v1r_s, v1i_s)), (u2r_s, u2i_s)), (v2r_s, v2i_s)), wc_s),
                ws_s,
            ),) in ur1
                .chunks_exact_mut(lanes)
                .zip(ui1.chunks_exact_mut(lanes))
                .zip(vr1.chunks_exact_mut(lanes).zip(vi1.chunks_exact_mut(lanes)))
                .zip(ur2.chunks_exact_mut(lanes).zip(ui2.chunks_exact_mut(lanes)))
                .zip(vr2.chunks_exact_mut(lanes).zip(vi2.chunks_exact_mut(lanes)))
                .zip(tw_c.chunks_exact(lanes))
                .zip(tw_s.chunks_exact(lanes))
                .map(|x| (x,))
            {
                let wr = S::f32s::from_slice(simd, wc_s);
                let wi = S::f32s::from_slice(simd, ws_s);

                // Inverse Q1: conj(W) = wr + j*wi
                let u1r = S::f32s::from_slice(simd, u1r_s);
                let u1i = S::f32s::from_slice(simd, u1i_s);
                let v1r = S::f32s::from_slice(simd, v1r_s);
                let v1i = S::f32s::from_slice(simd, v1i_s);
                let t1r = (-v1i).mul_add(wi, v1r * wr);
                let t1i = v1r.mul_add(wi, v1i * wr);
                (u1r + t1r).store_slice(u1r_s);
                (u1i + t1i).store_slice(u1i_s);
                (u1r - t1r).store_slice(v1r_s);
                (u1i - t1i).store_slice(v1i_s);

                // Inverse Q2: conj(W2) = -wi + j*wr
                let u2r = S::f32s::from_slice(simd, u2r_s);
                let u2i = S::f32s::from_slice(simd, u2i_s);
                let v2r = S::f32s::from_slice(simd, v2r_s);
                let v2i = S::f32s::from_slice(simd, v2i_s);
                let t2r = -(v2r.mul_add(wi, v2i * wr));
                let t2i = (-v2i).mul_add(wi, v2r * wr);
                (u2r + t2r).store_slice(u2r_s);
                (u2i + t2i).store_slice(u2i_s);
                (u2r - t2r).store_slice(v2r_s);
                (u2i - t2i).store_slice(v2i_s);
            }

            #[cfg(feature = "compact-fft-rom")]
            for (idx, ((((u1r_s, u1i_s), (v1r_s, v1i_s)), (u2r_s, u2i_s)), (v2r_s, v2i_s))) in ur1
                .chunks_exact_mut(lanes)
                .zip(ui1.chunks_exact_mut(lanes))
                .zip(vr1.chunks_exact_mut(lanes).zip(vi1.chunks_exact_mut(lanes)))
                .zip(ur2.chunks_exact_mut(lanes).zip(ui2.chunks_exact_mut(lanes)))
                .zip(vr2.chunks_exact_mut(lanes).zip(vi2.chunks_exact_mut(lanes)))
                .enumerate()
            {
                let (wr, wi) = load_w1_vec(simd, q_half, idx * lanes);

                let u1r = S::f32s::from_slice(simd, u1r_s);
                let u1i = S::f32s::from_slice(simd, u1i_s);
                let v1r = S::f32s::from_slice(simd, v1r_s);
                let v1i = S::f32s::from_slice(simd, v1i_s);
                let t1r = (-v1i).mul_add(wi, v1r * wr);
                let t1i = v1r.mul_add(wi, v1i * wr);
                (u1r + t1r).store_slice(u1r_s);
                (u1i + t1i).store_slice(u1i_s);
                (u1r - t1r).store_slice(v1r_s);
                (u1i - t1i).store_slice(v1i_s);

                let u2r = S::f32s::from_slice(simd, u2r_s);
                let u2i = S::f32s::from_slice(simd, u2i_s);
                let v2r = S::f32s::from_slice(simd, v2r_s);
                let v2i = S::f32s::from_slice(simd, v2i_s);
                let t2r = -(v2r.mul_add(wi, v2i * wr));
                let t2i = (-v2i).mul_add(wi, v2r * wr);
                (u2r + t2r).store_slice(u2r_s);
                (u2i + t2i).store_slice(u2i_s);
                (u2r - t2r).store_slice(v2r_s);
                (u2i - t2i).store_slice(v2i_s);
            }
        }
    }
}
