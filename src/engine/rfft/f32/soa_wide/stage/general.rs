// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Wide SoA Stockham Radix-4 tiled (`KB = 4`) and native-width half-block kernels (`s >= 16`).

use super::{compute_w3_vec, radix4_butterfly_vec};
#[cfg(feature = "compact-fft-rom")]
use crate::dsp::tables::load_w1_vec;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::dsp::tables::tw_w1_slices;
use fearless_simd::{Simd, prelude::*};

/// L1d-tiled Stockham Radix-4 stage with inverted loop order (`q >= 4`, `S_LEN` in `{16, 32, 64}`).
///
/// Loads twiddles and computes `W^3` once per 4-block tile (`4..16 KiB` working set, resident
/// in L1d on ARMv8/Cortex-A76/A78 and x86 Zen/Core) using fixed-size `as_chunks` arrays for
/// bounds-check elision and minimal GPR pressure.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stockham_r4_tiled4_const_simd<S: Simd, const S_LEN: usize, const INVERSE: bool>(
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
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stockham_r4_half_native<S: Simd, const SECOND_HALF: bool, const INVERSE: bool>(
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
