// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Cache-blocked, interleaved (`[[f32; 2]; M]`) DIT Radix-4 / Radix-8 in-place scalar FFT engine.
//!
//! - Uses `0 B` extra ROM (reuses `TW_R4_PKT` / `TW_W1_*` under default ROM, or `TW_COS_Q` under
//!   `compact-fft-rom`).
//! - Cuts working set in half (`4 * N` B vs `8 * N` B in out-of-place Stockham) and reduces memory
//!   streams from 16 split planes to 4 interleaved complex quarters, avoiding L1d 4K/16K aliasing.
//! - Forward fuses input permutation (`digit_rev4`) with Pass-0 Radix-4/8 directly into `scratch`
//!   tile-by-tile (`M_tile <= 512 / 1024`, `4–8 KiB` L1d-resident), runs inner Radix-4 stages
//!   while hot in L1d, finishes the outer Radix-4 stages, and untangles into `spec_re`/`spec_im`.
//! - Inverse writes C2R-preprocessed `Z[k]` (with `1 / N` fused) in permuted order directly into
//!   `time_out` and executes the in-place DIT Radix-4/8 kernel directly in `time_out` (zero
//!   `scratch` traffic and zero final interleaving copy).

#[cfg(not(feature = "compact-fft-rom"))]
use super::butterflies::r4_butterfly_pkt4;
use super::butterflies::{dft4, dft8, r4_butterfly_inplace, r4_tw_q4};
use super::real::{c2r_preprocess_permuted, digit_rev4, r2c_untangle_interleaved};
#[cfg(feature = "compact-fft-rom")]
use crate::dsp::tables::{FRAC_1_SQRT_2_F32, twiddle_w1_scalar};
use crate::plan::fft::FftSize;

/// Executes one in-place DIT Radix-4 stage of quarter-span `q` (`q >= 4`, `step = 4 * q`) over
/// `buf` (`buf.len()` is a multiple of `4 * q`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn dit_r4_stage_inplace<const INV: bool>(buf: &mut [[f32; 2]], q: usize) {
    let step = q << 2;
    if q == 4 {
        let tw1 = r4_tw_q4(1);
        let tw2 = r4_tw_q4(2);
        let tw3 = r4_tw_q4(3);
        for grp in buf.as_chunks_mut::<16>().0 {
            let (g0, rest) = grp.split_at_mut(4);
            let (g1, rest) = rest.split_at_mut(4);
            let (g2, g3) = rest.split_at_mut(4);
            // k = 0: W = 1 (0 muls)
            let y0 = dft4::<INV>(g0[0], g1[0], g2[0], g3[0]);
            (g0[0], g1[0], g2[0], g3[0]) = (y0[0], y0[1], y0[2], y0[3]);
            r4_butterfly_inplace::<INV>(&mut g0[1], &mut g1[1], &mut g2[1], &mut g3[1], tw1);
            r4_butterfly_inplace::<INV>(&mut g0[2], &mut g1[2], &mut g2[2], &mut g3[2], tw2);
            r4_butterfly_inplace::<INV>(&mut g0[3], &mut g1[3], &mut g2[3], &mut g3[3], tw3);
        }
        return;
    }

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        // `TW_R4_PKT` holds pre-packed `[c1(4), s1(4), c2(4), s2(4), c3(4), s3(4)]` for every
        // stage `q = 8, 16, ..., 2048` (`0` `W^3` synthesis, `0` quadrant branches).
        let pkts = crate::dsp::tables::tw_r4_pkts(q);
        for grp in buf.chunks_exact_mut(step) {
            let (g0, rest) = grp.split_at_mut(q);
            let (g1, rest) = rest.split_at_mut(q);
            let (g2, g3) = rest.split_at_mut(q);
            for ((((c0, c1), c2), c3), pkt) in g0
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(g1.as_chunks_mut::<4>().0.iter_mut())
                .zip(g2.as_chunks_mut::<4>().0.iter_mut())
                .zip(g3.as_chunks_mut::<4>().0.iter_mut())
                .zip(pkts.iter())
            {
                r4_butterfly_pkt4::<INV>(c0, c1, c2, c3, pkt);
            }
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        let h = q >> 1;
        for grp in buf.chunks_exact_mut(step) {
            let (g0, rest) = grp.split_at_mut(q);
            let (g1, rest) = rest.split_at_mut(q);
            let (g2, g3) = rest.split_at_mut(q);
            let y0 = dft4::<INV>(g0[0], g1[0], g2[0], g3[0]);
            (g0[0], g1[0], g2[0], g3[0]) = (y0[0], y0[1], y0[2], y0[3]);
            for k in 1..h {
                let (c1, s1) = twiddle_w1_scalar(q, k);
                let (c2, s2) = twiddle_w1_scalar(h, k);
                let (c3, s3) = (c1 * c2 - s1 * s2, c1 * s2 + s1 * c2);
                r4_butterfly_inplace::<INV>(
                    &mut g0[k],
                    &mut g1[k],
                    &mut g2[k],
                    &mut g3[k],
                    [c1, s1, c2, s2, c3, s3],
                );
            }
            r4_butterfly_inplace::<INV>(
                &mut g0[h],
                &mut g1[h],
                &mut g2[h],
                &mut g3[h],
                [
                    FRAC_1_SQRT_2_F32,
                    FRAC_1_SQRT_2_F32,
                    0.0,
                    1.0,
                    -FRAC_1_SQRT_2_F32,
                    FRAC_1_SQRT_2_F32,
                ],
            );
            for k in (h + 1)..q {
                let (c1, s1) = twiddle_w1_scalar(q, k);
                let (cb, sb) = twiddle_w1_scalar(h, k - h);
                let (c2, s2) = (-sb, cb);
                let (c3, s3) = (c1 * c2 - s1 * s2, c1 * s2 + s1 * c2);
                r4_butterfly_inplace::<INV>(
                    &mut g0[k],
                    &mut g1[k],
                    &mut g2[k],
                    &mut g3[k],
                    [c1, s1, c2, s2, c3, s3],
                );
            }
        }
    }
}

/// Runs in-place DIT Radix-4 stages from `q_start` up to `buf.len() / 4` inside `buf`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn dit_r4_stages_range<const INV: bool>(buf: &mut [[f32; 2]], q_start: usize) {
    let len = buf.len();
    let mut q = q_start;
    while q < len {
        dit_r4_stage_inplace::<INV>(buf, q);
        q <<= 2;
    }
}

/// Cache-blocked L1d tile size: `512` complex (`4 KiB`) for odd `log2(M)`, `1024` complex (`8 KiB`)
/// for even `log2(M)` so every sub-FFT runs completely inside L1d (`32–64 KiB`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn tile_len_for(m: usize, first_is_r8: bool) -> usize {
    if first_is_r8 { m.min(512) } else { m.min(1024) }
}

/// Runs Pass-0 + L1d-resident inner stages for one tile of `tile_m` complex elements (`first_is_r8`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn forward_tile_r8(
    src: &[[f32; 2]],
    tile: &mut [[f32; 2]],
    g_base: usize,
    rev_bits: u32,
    q8: usize,
) {
    let (s0, rest) = src.split_at(q8);
    let (s1, rest) = rest.split_at(q8);
    let (s2, rest) = rest.split_at(q8);
    let (s3, rest) = rest.split_at(q8);
    let (s4, rest) = rest.split_at(q8);
    let (s5, rest) = rest.split_at(q8);
    let (s6, s7) = rest.split_at(q8);
    let mask = q8 - 1;
    for (local_g, dst8) in tile.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let s = digit_rev4(g_base + local_g, rev_bits) & mask;
        *dst8 = dft8::<false>([s0[s], s1[s], s2[s], s3[s], s4[s], s5[s], s6[s], s7[s]]);
    }
    dit_r4_stages_range::<false>(tile, 8);
}

/// Forward fused Pass-0 (Radix-4 or Radix-8) + L1d cache-blocked DIT Radix-4 on `scratch`,
/// followed by interleaved R2C untangling into `(spec_re, spec_im)`.
#[inline(never)]
pub(crate) fn rfft_forward_inplace_scalar(
    size: FftSize,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    let lm = m.trailing_zeros();
    let first_is_r8 = (lm & 1) == 1;
    let src = time_in[..2 * m].as_chunks::<2>().0;
    let buf = scratch[..2 * m].as_chunks_mut::<2>().0;
    let tile_m = tile_len_for(m, first_is_r8);

    if first_is_r8 {
        let rev_bits = lm - 3;
        let q8 = m >> 3;
        let groups_per_tile = tile_m >> 3;
        for (tile_idx, tile) in buf.chunks_exact_mut(tile_m).enumerate() {
            forward_tile_r8(src, tile, tile_idx * groups_per_tile, rev_bits, q8);
        }
    } else {
        let rev_bits = lm - 2;
        let q4 = m >> 2;
        let (s0, rest) = src.split_at(q4);
        let (s1, rest) = rest.split_at(q4);
        let (s2, s3) = rest.split_at(q4);
        let mask = q4 - 1;
        let groups_per_tile = tile_m >> 2;
        for (tile_idx, tile) in buf.chunks_exact_mut(tile_m).enumerate() {
            let g_base = tile_idx * groups_per_tile;
            for (local_g, dst4) in tile.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let s = digit_rev4(g_base + local_g, rev_bits) & mask;
                *dst4 = dft4::<false>(s0[s], s1[s], s2[s], s3[s]);
            }
            dit_r4_stages_range::<false>(tile, 4);
        }
    }

    if tile_m < m {
        dit_r4_stages_range::<false>(buf, tile_m);
    }

    r2c_untangle_interleaved(buf, spec_re, spec_im, m);
}

/// Zero-copy inverse scalar FFT: writes C2R-preprocessed `Z[k]` (with `1 / N` fused) in permuted
/// order directly into `time_out` (`[[f32; 2]; M]`) and executes cache-blocked DIT Radix-4/8
/// in-place directly in `time_out` (zero `scratch` reads/writes, zero final interleave copy).
#[inline(never)]
pub(crate) fn rfft_inverse_inplace_scalar(
    size: FftSize,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
) {
    let m = size.half_len();
    let lm = m.trailing_zeros();
    let first_is_r8 = (lm & 1) == 1;
    let buf = time_out[..2 * m].as_chunks_mut::<2>().0;

    c2r_preprocess_permuted(spec_re, spec_im, buf, m, lm, first_is_r8);

    let tile_m = tile_len_for(m, first_is_r8);
    if first_is_r8 {
        for tile in buf.chunks_exact_mut(tile_m) {
            for blk8 in tile.as_chunks_mut::<8>().0.iter_mut() {
                *blk8 = dft8::<true>(*blk8);
            }
            dit_r4_stages_range::<true>(tile, 8);
        }
    } else {
        for tile in buf.chunks_exact_mut(tile_m) {
            for blk4 in tile.as_chunks_mut::<4>().0.iter_mut() {
                *blk4 = dft4::<true>(blk4[0], blk4[1], blk4[2], blk4[3]);
            }
            dit_r4_stages_range::<true>(tile, 4);
        }
    }

    if tile_m < m {
        dit_r4_stages_range::<true>(buf, tile_m);
    }
}
