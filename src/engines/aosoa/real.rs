// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` R2C untangling and C2R preprocessing.

use super::vec::{AosoaVec, rows, rows_mut};
use crate::arch_policy::mul_diff;
use crate::simd::prelude::*;
#[cfg(not(feature = "compact-fft-rom"))]
use crate::tables::tw_w1_slices;
use crate::tables::twiddle_w1_scalar;

/// R2C untangling directly from AoSoA-`W` `(z_lo, z_hi)` into split-complex `(spec_re, spec_im)`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r2c_untangle_aosoa_simd<I: Isa, V: AosoaVec<I, W>, const W: usize>(
    isa: I,
    z_lo: &[f32],
    z_hi: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    let lo_pkts = rows::<W, 2>(&z_lo[..m]);
    let hi_pkts = rows::<W, 2>(&z_hi[..m]);
    let np = lo_pkts.len();
    let half_m = m / 2;

    spec_re[0] = lo_pkts[0][0][0] + lo_pkts[0][1][0];
    spec_im[0] = 0.0;
    spec_re[m] = lo_pkts[0][0][0] - lo_pkts[0][1][0];
    spec_im[m] = 0.0;

    spec_re[half_m] = hi_pkts[0][0][0];
    spec_im[half_m] = -hi_pkts[0][1][0];

    let half_v = V::splat(isa, 0.5);
    let (sp_re_lo, sp_re_hi) = spec_re[..m].split_at_mut(half_m);
    let (sp_im_lo, sp_im_hi) = spec_im[..m].split_at_mut(half_m);

    let (mut cur_re, mut cur_im) = V::ld_pkt(isa, &lo_pkts[0]);

    let pairs = lo_pkts[1..].iter().zip(hi_pkts[1..].iter().rev()).zip(
        sp_re_lo[1..]
            .as_chunks_mut::<W>()
            .0
            .iter_mut()
            .zip(sp_im_lo[1..].as_chunks_mut::<W>().0.iter_mut())
            .zip(
                sp_re_hi[W..]
                    .as_chunks_mut::<W>()
                    .0
                    .iter_mut()
                    .rev()
                    .zip(sp_im_hi[W..].as_chunks_mut::<W>().0.iter_mut().rev()),
            ),
    );

    #[cfg(not(feature = "compact-fft-rom"))]
    let tw_iter = {
        let (tw_c, tw_s) = tw_w1_slices(half_m);
        tw_c[1..]
            .as_chunks::<W>()
            .0
            .iter()
            .zip(tw_s[1..].as_chunks::<W>().0.iter())
    };
    #[cfg(feature = "compact-fft-rom")]
    let tw_iter = 0..;

    for (((nxt_p, hi_p), ((or_lo, oi_lo), (or_hi, oi_hi))), tw) in pairs.zip(tw_iter) {
        let (nxt_re, nxt_im) = V::ld_pkt(isa, nxt_p);
        let a = cur_re.slide_next(nxt_re);
        let b = cur_im.slide_next(nxt_im);
        cur_re = nxt_re;
        cur_im = nxt_im;

        let (c_raw, d_raw) = V::ld_pkt(isa, hi_p);
        let c = c_raw.reverse();
        let d = d_raw.reverse();

        let a_re = half_v * (a + c);
        let a_im = half_v * (b - d);
        let b_re = half_v * (b + d);
        let b_im = half_v * (c - a);

        #[cfg(not(feature = "compact-fft-rom"))]
        let (wc, ws) = (V::from_slice(isa, tw.0), V::from_slice(isa, tw.1));
        #[cfg(feature = "compact-fft-rom")]
        let (wc, ws) = V::ld_w1(isa, half_m, 1 + tw * W);
        let wb_re = wc.mul_add(b_re, ws * b_im);
        let wb_im = mul_diff!(wc, b_im, ws, b_re);

        (a_re + wb_re).store_slice(or_lo);
        (a_im + wb_im).store_slice(oi_lo);
        (a_re - wb_re).reverse().store_slice(or_hi);
        (wb_im - a_im).reverse().store_slice(oi_hi);
    }

    let [lo_re, lo_im] = &lo_pkts[np - 1];
    let [hi_re, hi_im] = &hi_pkts[0];
    let base_k = half_m - W;
    // Lane `l` of the last low packet pairs with lane `W - l` of the first high
    // packet; reversing the high lanes walks that mirror without indexing.
    let lanes = lo_re[1..]
        .iter()
        .zip(&lo_im[1..])
        .zip(hi_re[1..].iter().rev().zip(hi_im[1..].iter().rev()));
    for (lane, ((&a, &b), (&c, &d))) in (1..W).zip(lanes) {
        let k = base_k + lane;
        let mk = m - k;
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
    }
}

/// C2R preprocess from split-complex `(spec_re, spec_im)` directly into AoSoA-`W`
/// `(dst_lo, dst_hi)`.
///
/// Vectorizes the 1-lane carry shift with native `slide` (`ext #12` on NEON) + `stp q`,
/// eliminating scalar lane extraction inside the inner loop.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn c2r_preprocess_aosoa_simd<I: Isa, V: AosoaVec<I, W>, const W: usize>(
    isa: I,
    spec_re: &[f32],
    spec_im: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);
    let half_m = m / 2;

    let lo_pkts = rows_mut::<W, 2>(&mut dst_lo[..m]);
    let hi_pkts = rows_mut::<W, 2>(&mut dst_hi[..m]);
    let np = lo_pkts.len();

    let mut carry = [0.0f32; W];
    carry[W - 1] = inv_n * (spec_re[0] + spec_re[m]);
    let mut prev_re = V::from_slice(isa, &carry);
    carry[W - 1] = inv_n * (spec_re[0] - spec_re[m]);
    let mut prev_im = V::from_slice(isa, &carry);

    let inv_n_v = V::splat(isa, inv_n);
    let sr_lo = &spec_re[1..half_m];
    let si_lo = &spec_im[1..half_m];
    let sr_hi = &spec_re[half_m + 1..m];
    let si_hi = &spec_im[half_m + 1..m];

    let pairs = sr_lo
        .as_chunks::<W>()
        .0
        .iter()
        .zip(si_lo.as_chunks::<W>().0.iter())
        .zip(
            sr_hi
                .as_rchunks::<W>()
                .1
                .iter()
                .rev()
                .zip(si_hi.as_rchunks::<W>().1.iter().rev()),
        )
        .zip(
            lo_pkts[..np - 1]
                .iter_mut()
                .zip(hi_pkts[1..].iter_mut().rev()),
        );

    #[cfg(not(feature = "compact-fft-rom"))]
    let tw_iter = {
        let (tw_c, tw_s) = tw_w1_slices(half_m);
        tw_c[1..]
            .as_chunks::<W>()
            .0
            .iter()
            .zip(tw_s[1..].as_chunks::<W>().0.iter())
    };
    #[cfg(feature = "compact-fft-rom")]
    let tw_iter = 0..;

    for ((((xr1_s, xi1_s), (xr2_s, xi2_s)), (lo_p, hi_p)), tw) in pairs.zip(tw_iter) {
        let xr1 = V::from_slice(isa, xr1_s);
        let xi1 = V::from_slice(isa, xi1_s);
        let xr2 = V::from_slice(isa, xr2_s).reverse();
        let xi2 = V::from_slice(isa, xi2_s).reverse();

        let e_re = inv_n_v * (xr1 + xr2);
        let e_im = inv_n_v * (xi1 - xi2);
        let d_re = inv_n_v * (xr1 - xr2);
        let d_im = inv_n_v * (xi1 + xi2);

        #[cfg(not(feature = "compact-fft-rom"))]
        let (wc, ws) = (V::from_slice(isa, tw.0), V::from_slice(isa, tw.1));
        #[cfg(feature = "compact-fft-rom")]
        let (wc, ws) = V::ld_w1(isa, half_m, 1 + tw * W);
        let o_re = mul_diff!(wc, d_re, ws, d_im);
        let o_im = wc.mul_add(d_im, ws * d_re);

        let cur_re = e_re - o_im;
        let cur_im = e_im + o_re;
        prev_re
            .slide_prev(cur_re)
            .st_pkt(prev_im.slide_prev(cur_im), lo_p);
        prev_re = cur_re;
        prev_im = cur_im;

        (e_re + o_im)
            .reverse()
            .st_pkt((o_re - e_im).reverse(), hi_p);
    }

    let last_lo = &mut lo_pkts[np - 1];
    let first_hi = &mut hi_pkts[0];
    last_lo[0][0] = prev_re.to_array()[W - 1];
    last_lo[1][0] = prev_im.to_array()[W - 1];
    first_hi[0][0] = inv_m * spec_re[half_m];
    first_hi[1][0] = -inv_m * spec_im[half_m];

    let [lo_re, lo_im] = last_lo;
    let [hi_re, hi_im] = first_hi;
    let base_k = half_m - W;
    // Same lane mirror as the R2C tail: lane `l` low, lane `W - l` high.
    let lanes = lo_re[1..]
        .iter_mut()
        .zip(lo_im[1..].iter_mut())
        .zip(hi_re[1..].iter_mut().rev().zip(hi_im[1..].iter_mut().rev()));
    for (lane, ((lr, li), (hr, hi))) in (1..W).zip(lanes) {
        let k = base_k + lane;
        let mk = m - k;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;
        *lr = e_re - o_im;
        *li = e_im + o_re;
        *hr = e_re + o_im;
        *hi = o_re - e_im;
    }
}
