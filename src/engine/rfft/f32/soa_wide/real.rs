// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Wide SoA out-of-place R2C untangling and natural-order C2R preprocessing.

#[cfg(feature = "compact-fft-rom")]
use crate::dsp::tables::load_w1_f32x4;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::dsp::tables::tw_w1_slices;
use crate::dsp::tables::twiddle_w1_scalar;
use crate::engine::rfft::f32::reverse_f32x4;
use fearless_simd::{Simd, f32x4, prelude::*};

/// Vectorized out-of-place R2C untangling (`f32x4` + 3-bin scalar tail) using
/// `chunks_exact(4)` + `rchunks_exact(4)` for bounds-check elision and `fmls`-friendly FMA.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r2c_untangle_simd<S: Simd>(
    simd: S,
    z_re: &[f32],
    z_im: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    spec_re[0] = z_re[0] + z_im[0];
    spec_im[0] = 0.0;
    spec_re[m] = z_re[0] - z_im[0];
    spec_im[m] = 0.0;

    let half_m = m / 2;
    spec_re[half_m] = z_re[half_m];
    spec_im[half_m] = -z_im[half_m];

    let half_v4 = f32x4::splat(simd, 0.5);
    let (sp_re_lo, sp_re_hi) = spec_re[..m].split_at_mut(half_m);
    let (sp_im_lo, sp_im_hi) = spec_im[..m].split_at_mut(half_m);
    let z_re_lo = &z_re[1..half_m];
    let z_im_lo = &z_im[1..half_m];
    let z_re_hi = &z_re[half_m + 1..m];
    let z_im_hi = &z_im[half_m + 1..m];
    let out_re_lo = &mut sp_re_lo[1..];
    let out_im_lo = &mut sp_im_lo[1..];
    let out_re_hi = &mut sp_re_hi[1..];
    let out_im_hi = &mut sp_im_hi[1..];

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (tw_c, tw_s) = tw_w1_slices(half_m);
        for (((((a_s, b_s), (c_s, d_s)), ((or_lo, oi_lo), (or_hi, oi_hi))), (wc_s, ws_s)),) in
            z_re_lo
                .as_chunks::<4>()
                .0
                .iter()
                .zip(z_im_lo.as_chunks::<4>().0.iter())
                .zip(
                    z_re_hi
                        .as_rchunks::<4>()
                        .1
                        .iter()
                        .rev()
                        .zip(z_im_hi.as_rchunks::<4>().1.iter().rev()),
                )
                .zip(
                    out_re_lo
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(out_im_lo.as_chunks_mut::<4>().0.iter_mut())
                        .zip(
                            out_re_hi
                                .as_rchunks_mut::<4>()
                                .1
                                .iter_mut()
                                .rev()
                                .zip(out_im_hi.as_rchunks_mut::<4>().1.iter_mut().rev()),
                        ),
                )
                .zip(
                    tw_c[1..]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(tw_s[1..].as_chunks::<4>().0.iter()),
                )
                .map(|x| (x,))
        {
            let a = f32x4::from_slice(simd, a_s);
            let b = f32x4::from_slice(simd, b_s);
            let c = reverse_f32x4(simd, f32x4::from_slice(simd, c_s));
            let d = reverse_f32x4(simd, f32x4::from_slice(simd, d_s));

            let a_re = half_v4 * (a + c);
            let a_im = half_v4 * (b - d);
            let b_re = half_v4 * (b + d);
            let b_im = half_v4 * (c - a);

            let wc = f32x4::from_slice(simd, wc_s);
            let ws = f32x4::from_slice(simd, ws_s);
            let wb_re = wc.mul_add(b_re, ws * b_im);
            let wb_im = (-ws).mul_add(b_re, wc * b_im);

            (a_re + wb_re).store_slice(or_lo);
            (a_im + wb_im).store_slice(oi_lo);
            reverse_f32x4(simd, a_re - wb_re).store_slice(or_hi);
            reverse_f32x4(simd, wb_im - a_im).store_slice(oi_hi);
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (idx, (((a_s, b_s), (c_s, d_s)), ((or_lo, oi_lo), (or_hi, oi_hi)))) in z_re_lo
            .as_chunks::<4>()
            .0
            .iter()
            .zip(z_im_lo.as_chunks::<4>().0.iter())
            .zip(
                z_re_hi
                    .as_rchunks::<4>()
                    .1
                    .iter()
                    .rev()
                    .zip(z_im_hi.as_rchunks::<4>().1.iter().rev()),
            )
            .zip(
                out_re_lo
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(out_im_lo.as_chunks_mut::<4>().0.iter_mut())
                    .zip(
                        out_re_hi
                            .as_rchunks_mut::<4>()
                            .1
                            .iter_mut()
                            .rev()
                            .zip(out_im_hi.as_rchunks_mut::<4>().1.iter_mut().rev()),
                    ),
            )
            .enumerate()
        {
            let k = 1 + idx * 4;
            let a = f32x4::from_slice(simd, a_s);
            let b = f32x4::from_slice(simd, b_s);
            let c = reverse_f32x4(simd, f32x4::from_slice(simd, c_s));
            let d = reverse_f32x4(simd, f32x4::from_slice(simd, d_s));

            let a_re = half_v4 * (a + c);
            let a_im = half_v4 * (b - d);
            let b_re = half_v4 * (b + d);
            let b_im = half_v4 * (c - a);

            let (wc, ws) = load_w1_f32x4(simd, half_m, k);
            let wb_re = wc.mul_add(b_re, ws * b_im);
            let wb_im = (-ws).mul_add(b_re, wc * b_im);

            (a_re + wb_re).store_slice(or_lo);
            (a_im + wb_im).store_slice(oi_lo);
            reverse_f32x4(simd, a_re - wb_re).store_slice(or_hi);
            reverse_f32x4(simd, wb_im - a_im).store_slice(oi_hi);
        }
    }

    let mut k = 1 + ((half_m - 1) & !3);
    while k < half_m {
        let mk = m - k;
        let (a, b, c, d) = (z_re[k], z_im[k], z_re[mk], z_im[mk]);
        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;
        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = wb_im - a_im;
        k += 1;
    }
}

/// Vectorized natural-order C2R preprocess (no bit-reversal; feeds Stockham inverse FFT)
/// using `chunks_exact(4)` + `rchunks_exact(4)` for bounds-check elision and `fmls`-friendly FMA.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn c2r_preprocess_natural_simd<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);

    re[0] = inv_n * (spec_re[0] + spec_re[m]);
    im[0] = inv_n * (spec_re[0] - spec_re[m]);

    let half_m = m / 2;
    re[half_m] = inv_m * spec_re[half_m];
    im[half_m] = -inv_m * spec_im[half_m];

    let inv_n_v4 = f32x4::splat(simd, inv_n);
    let (re_lo_all, re_hi_all) = re[..m].split_at_mut(half_m);
    let (im_lo_all, im_hi_all) = im[..m].split_at_mut(half_m);
    let sr_lo = &spec_re[1..half_m];
    let si_lo = &spec_im[1..half_m];
    let sr_hi = &spec_re[half_m + 1..m];
    let si_hi = &spec_im[half_m + 1..m];
    let out_re_lo = &mut re_lo_all[1..];
    let out_im_lo = &mut im_lo_all[1..];
    let out_re_hi = &mut re_hi_all[1..];
    let out_im_hi = &mut im_hi_all[1..];

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (tw_c, tw_s) = tw_w1_slices(half_m);
        for ((
            (((xr1_s, xi1_s), (xr2_s, xi2_s)), ((or_lo, oi_lo), (or_hi, oi_hi))),
            (wc_s, ws_s),
        ),) in sr_lo
            .as_chunks::<4>()
            .0
            .iter()
            .zip(si_lo.as_chunks::<4>().0.iter())
            .zip(
                sr_hi
                    .as_rchunks::<4>()
                    .1
                    .iter()
                    .rev()
                    .zip(si_hi.as_rchunks::<4>().1.iter().rev()),
            )
            .zip(
                out_re_lo
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(out_im_lo.as_chunks_mut::<4>().0.iter_mut())
                    .zip(
                        out_re_hi
                            .as_rchunks_mut::<4>()
                            .1
                            .iter_mut()
                            .rev()
                            .zip(out_im_hi.as_rchunks_mut::<4>().1.iter_mut().rev()),
                    ),
            )
            .zip(
                tw_c[1..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(tw_s[1..].as_chunks::<4>().0.iter()),
            )
            .map(|x| (x,))
        {
            let xr1 = f32x4::from_slice(simd, xr1_s);
            let xi1 = f32x4::from_slice(simd, xi1_s);
            let xr2 = reverse_f32x4(simd, f32x4::from_slice(simd, xr2_s));
            let xi2 = reverse_f32x4(simd, f32x4::from_slice(simd, xi2_s));

            let e_re = inv_n_v4 * (xr1 + xr2);
            let e_im = inv_n_v4 * (xi1 - xi2);
            let d_re = inv_n_v4 * (xr1 - xr2);
            let d_im = inv_n_v4 * (xi1 + xi2);

            let wc = f32x4::from_slice(simd, wc_s);
            let ws = f32x4::from_slice(simd, ws_s);
            let o_re = (-ws).mul_add(d_im, wc * d_re);
            let o_im = wc.mul_add(d_im, ws * d_re);

            (e_re - o_im).store_slice(or_lo);
            (e_im + o_re).store_slice(oi_lo);
            reverse_f32x4(simd, e_re + o_im).store_slice(or_hi);
            reverse_f32x4(simd, o_re - e_im).store_slice(oi_hi);
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (idx, (((xr1_s, xi1_s), (xr2_s, xi2_s)), ((or_lo, oi_lo), (or_hi, oi_hi)))) in sr_lo
            .as_chunks::<4>()
            .0
            .iter()
            .zip(si_lo.as_chunks::<4>().0.iter())
            .zip(
                sr_hi
                    .as_rchunks::<4>()
                    .1
                    .iter()
                    .rev()
                    .zip(si_hi.as_rchunks::<4>().1.iter().rev()),
            )
            .zip(
                out_re_lo
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(out_im_lo.as_chunks_mut::<4>().0.iter_mut())
                    .zip(
                        out_re_hi
                            .as_rchunks_mut::<4>()
                            .1
                            .iter_mut()
                            .rev()
                            .zip(out_im_hi.as_rchunks_mut::<4>().1.iter_mut().rev()),
                    ),
            )
            .enumerate()
        {
            let k = 1 + idx * 4;
            let xr1 = f32x4::from_slice(simd, xr1_s);
            let xi1 = f32x4::from_slice(simd, xi1_s);
            let xr2 = reverse_f32x4(simd, f32x4::from_slice(simd, xr2_s));
            let xi2 = reverse_f32x4(simd, f32x4::from_slice(simd, xi2_s));

            let e_re = inv_n_v4 * (xr1 + xr2);
            let e_im = inv_n_v4 * (xi1 - xi2);
            let d_re = inv_n_v4 * (xr1 - xr2);
            let d_im = inv_n_v4 * (xi1 + xi2);

            let (wc, ws) = load_w1_f32x4(simd, half_m, k);
            let o_re = (-ws).mul_add(d_im, wc * d_re);
            let o_im = wc.mul_add(d_im, ws * d_re);

            (e_re - o_im).store_slice(or_lo);
            (e_im + o_re).store_slice(oi_lo);
            reverse_f32x4(simd, e_re + o_im).store_slice(or_hi);
            reverse_f32x4(simd, o_re - e_im).store_slice(oi_hi);
        }
    }

    let mut k = 1 + ((half_m - 1) & !3);
    while k < half_m {
        let mk = m - k;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;
        re[k] = e_re - o_im;
        im[k] = e_im + o_re;
        re[mk] = e_re + o_im;
        im[mk] = o_re - e_im;
        k += 1;
    }
}
