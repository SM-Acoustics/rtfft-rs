// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Interleaved R2C untangling and permuted C2R preprocessing for the scalar in-place engine.

#[cfg(feature = "compact-fft-rom")]
use crate::dsp::tables::twiddle_w1_scalar;

/// Base-4 digit reversal of `x` over `bits` (`bits` must be even, `0 <= bits <= 14`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) const fn digit_rev4(x: usize, bits: u32) -> usize {
    if bits == 0 {
        return 0;
    }
    let r = x.reverse_bits() >> (usize::BITS - bits);
    ((r & 0x5555_5555) << 1) | ((r >> 1) & 0x5555_5555)
}

/// Permutes index `k in 0..M` to its pre-Pass-0 DIT slot (`digit_rev4` for even `lm`,
/// mixed Radix-8/Radix-4 digit reversal for odd `lm`).
#[cfg_attr(not(debug_assertions), inline(always))]
const fn perm_idx(k: usize, lm: u32, first_is_r8: bool) -> usize {
    if first_is_r8 {
        let rev_bits = lm - 3;
        let mask = (1usize << rev_bits) - 1;
        (digit_rev4(k & mask, rev_bits) << 3) | (k >> rev_bits)
    } else {
        digit_rev4(k, lm)
    }
}

/// R2C untangling reading interleaved `z: &[[f32; 2]]` -> split `(spec_re, spec_im)`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r2c_untangle_interleaved(
    z: &[[f32; 2]],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    spec_re[0] = z[0][0] + z[0][1];
    spec_im[0] = 0.0;
    spec_re[m] = z[0][0] - z[0][1];
    spec_im[m] = 0.0;

    let half_m = m >> 1;
    spec_re[half_m] = z[half_m][0];
    spec_im[half_m] = -z[half_m][1];

    let (z_lo, z_hi) = z[..m].split_at(half_m);
    let (sr_lo, sr_hi) = spec_re[..m].split_at_mut(half_m);
    let (si_lo, si_hi) = spec_im[..m].split_at_mut(half_m);

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (tw_c, tw_s) = crate::dsp::tables::tw_w1_slices(half_m);
        for (((((&[a, b], &[c, d]), (sr_k, sr_mk)), (si_k, si_mk)), &wc), &ws) in z_lo[1..half_m]
            .iter()
            .zip(z_hi[1..half_m].iter().rev())
            .zip(
                sr_lo[1..half_m]
                    .iter_mut()
                    .zip(sr_hi[1..half_m].iter_mut().rev()),
            )
            .zip(
                si_lo[1..half_m]
                    .iter_mut()
                    .zip(si_hi[1..half_m].iter_mut().rev()),
            )
            .zip(tw_c[1..half_m].iter())
            .zip(tw_s[1..half_m].iter())
        {
            let a_re = 0.5 * (a + c);
            let a_im = 0.5 * (b - d);
            let b_re = 0.5 * (b + d);
            let b_im = 0.5 * (c - a);

            let wb_re = wc * b_re + ws * b_im;
            let wb_im = wc * b_im - ws * b_re;

            *sr_k = a_re + wb_re;
            *si_k = a_im + wb_im;
            *sr_mk = a_re - wb_re;
            *si_mk = -a_im + wb_im;
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (idx, (((&[a, b], &[c, d]), (sr_k, sr_mk)), (si_k, si_mk))) in z_lo[1..half_m]
            .iter()
            .zip(z_hi[1..half_m].iter().rev())
            .zip(
                sr_lo[1..half_m]
                    .iter_mut()
                    .zip(sr_hi[1..half_m].iter_mut().rev()),
            )
            .zip(
                si_lo[1..half_m]
                    .iter_mut()
                    .zip(si_hi[1..half_m].iter_mut().rev()),
            )
            .enumerate()
        {
            let k = idx + 1;
            let a_re = 0.5 * (a + c);
            let a_im = 0.5 * (b - d);
            let b_re = 0.5 * (b + d);
            let b_im = 0.5 * (c - a);

            let (wc, ws) = twiddle_w1_scalar(half_m, k);
            let wb_re = wc * b_re + ws * b_im;
            let wb_im = wc * b_im - ws * b_re;

            *sr_k = a_re + wb_re;
            *si_k = a_im + wb_im;
            *sr_mk = a_re - wb_re;
            *si_mk = -a_im + wb_im;
        }
    }
}

/// C2R preprocessing with `1 / N` fused, writing directly into permuted interleaved `buf`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn c2r_preprocess_permuted(
    spec_re: &[f32],
    spec_im: &[f32],
    buf: &mut [[f32; 2]],
    m: usize,
    lm: u32,
    first_is_r8: bool,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);
    let mask = m - 1;

    buf[0] = [
        inv_n * (spec_re[0] + spec_re[m]),
        inv_n * (spec_re[0] - spec_re[m]),
    ];

    let half_m = m >> 1;
    buf[perm_idx(half_m, lm, first_is_r8) & mask] =
        [inv_m * spec_re[half_m], -inv_m * spec_im[half_m]];

    let (sr_lo, sr_hi) = spec_re[..m].split_at(half_m);
    let (si_lo, si_hi) = spec_im[..m].split_at(half_m);

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (tw_c, tw_s) = crate::dsp::tables::tw_w1_slices(half_m);
        for (idx, ((((&xr1, &xr2), (&xi1, &xi2)), &wc), &ws)) in sr_lo[1..half_m]
            .iter()
            .zip(sr_hi[1..half_m].iter().rev())
            .zip(si_lo[1..half_m].iter().zip(si_hi[1..half_m].iter().rev()))
            .zip(tw_c[1..half_m].iter())
            .zip(tw_s[1..half_m].iter())
            .enumerate()
        {
            let k = idx + 1;
            let mk = m - k;
            let e_re = inv_n * (xr1 + xr2);
            let e_im = inv_n * (xi1 - xi2);
            let d_re = inv_n * (xr1 - xr2);
            let d_im = inv_n * (xi1 + xi2);

            let o_re = wc * d_re - ws * d_im;
            let o_im = wc * d_im + ws * d_re;

            buf[perm_idx(k, lm, first_is_r8) & mask] = [e_re - o_im, e_im + o_re];
            buf[perm_idx(mk, lm, first_is_r8) & mask] = [e_re + o_im, o_re - e_im];
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (idx, ((&xr1, &xr2), (&xi1, &xi2))) in sr_lo[1..half_m]
            .iter()
            .zip(sr_hi[1..half_m].iter().rev())
            .zip(si_lo[1..half_m].iter().zip(si_hi[1..half_m].iter().rev()))
            .enumerate()
        {
            let k = idx + 1;
            let mk = m - k;
            let e_re = inv_n * (xr1 + xr2);
            let e_im = inv_n * (xi1 - xi2);
            let d_re = inv_n * (xr1 - xr2);
            let d_im = inv_n * (xi1 + xi2);

            let (wc, ws) = twiddle_w1_scalar(half_m, k);
            let o_re = wc * d_re - ws * d_im;
            let o_im = wc * d_im + ws * d_re;

            buf[perm_idx(k, lm, first_is_r8) & mask] = [e_re - o_im, e_im + o_re];
            buf[perm_idx(mk, lm, first_is_r8) & mask] = [e_re + o_im, o_re - e_im];
        }
    }
}
