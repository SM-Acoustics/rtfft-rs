// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` (`W = 4` `f32x4`, `W = 8` `f32x8`) split-complex power-of-two CFFT (`16 <= n <= 16384`).

use super::pass0::{stockham_r4_pass0_split_aosoa, stockham_r8_pass0_split_aosoa};
use super::stage::{stockham_r4_final_soa_aosoa, stockham_r4_stage_aosoa};
use super::vec::AosoaVec;
use crate::simd::prelude::*;

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_aosoa_impl<
    I: Isa,
    V: AosoaVec<I, W>,
    const W: usize,
    const INV: bool,
    const HAS_SCALE: bool,
>(
    isa: I,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    sc_lo: &mut [f32],
    sc_hi: &mut [f32],
    n: usize,
    scale: f32,
) {
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;
    let num_passes = (log2_n as usize) >> 1;

    {
        let mut cur_lo: &mut [f32] = sc_lo;
        let mut cur_hi: &mut [f32] = sc_hi;
        let mut nxt_lo: &mut [f32] = out_re;
        let mut nxt_hi: &mut [f32] = out_im;
        if (num_passes & 1) == 1 {
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
        }
        let mut s = if first_is_r8 {
            stockham_r8_pass0_split_aosoa::<I, W, INV, HAS_SCALE>(
                isa, in_re, in_im, cur_lo, cur_hi, n, scale,
            );
            8
        } else {
            stockham_r4_pass0_split_aosoa::<I, W, INV, HAS_SCALE>(
                isa, in_re, in_im, cur_lo, cur_hi, n, scale,
            );
            4
        };
        while (s << 2) < n {
            stockham_r4_stage_aosoa::<I, V, W, INV>(isa, cur_lo, cur_hi, nxt_lo, nxt_hi, n, s);
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
            s <<= 2;
        }
    }
    // Parity swap above ensures the penultimate stage always leaves `sc` active.
    stockham_r4_final_soa_aosoa::<I, V, W, INV>(isa, sc_lo, sc_hi, out_re, out_im, n);
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_aosoa_impl_ip<
    I: Isa,
    V: AosoaVec<I, W>,
    const W: usize,
    const INV: bool,
    const HAS_SCALE: bool,
>(
    isa: I,
    re: &mut [f32],
    im: &mut [f32],
    sc_lo: &mut [f32],
    sc_hi: &mut [f32],
    n: usize,
    scale: f32,
) {
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;
    let num_passes = (log2_n as usize) >> 1;

    // Pass 0 reads `(re, im)` into `(sc_lo, sc_hi)` so input quarters stay intact.
    let mut s = if first_is_r8 {
        stockham_r8_pass0_split_aosoa::<I, W, INV, HAS_SCALE>(isa, re, im, sc_lo, sc_hi, n, scale);
        8
    } else {
        stockham_r4_pass0_split_aosoa::<I, W, INV, HAS_SCALE>(isa, re, im, sc_lo, sc_hi, n, scale);
        4
    };
    let mut in_scratch = true;
    while (s << 2) < n {
        if in_scratch {
            stockham_r4_stage_aosoa::<I, V, W, INV>(isa, sc_lo, sc_hi, re, im, n, s);
        } else {
            stockham_r4_stage_aosoa::<I, V, W, INV>(isa, re, im, sc_lo, sc_hi, n, s);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }
    debug_assert_eq!(in_scratch, (num_passes & 1) == 0);
    if in_scratch {
        stockham_r4_final_soa_aosoa::<I, V, W, INV>(isa, sc_lo, sc_hi, re, im, n);
    } else {
        stockham_r4_final_soa_aosoa::<I, V, W, INV>(isa, re, im, sc_lo, sc_hi, n);
        copy(re, sc_lo);
        copy(im, sc_hi);
    }
}

/// Copies `src` into `dst` element-wise (no length-mismatch panic edge).
#[cfg_attr(not(debug_assertions), inline(always))]
fn copy(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = *s;
    }
}

/// Executes an out-of-place `16 <= n <= 16384` split-complex power-of-two FFT using AoSoA-`W`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_aosoa_f32<I: Isa, const INV: bool, const HAS_SCALE: bool>(
    isa: I,
    use_w8: bool,
    in_re: &[f32],
    in_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    sc_lo: &mut [f32],
    sc_hi: &mut [f32],
    n: usize,
    scale: f32,
) {
    let (Some(in_re), Some(in_im), Some(out_re), Some(out_im), Some(sc_lo), Some(sc_hi)) = (
        in_re.get(..n),
        in_im.get(..n),
        out_re.get_mut(..n),
        out_im.get_mut(..n),
        sc_lo.get_mut(..n),
        sc_hi.get_mut(..n),
    ) else {
        return;
    };
    #[cfg(any(
        test,
        feature = "__internal_bench",
        target_arch = "x86",
        target_arch = "x86_64"
    ))]
    if use_w8 && n >= 64 {
        cfft_aosoa_impl::<I, I::F32x8, 8, INV, HAS_SCALE>(
            isa, in_re, in_im, out_re, out_im, sc_lo, sc_hi, n, scale,
        );
        return;
    }
    let _ = use_w8;
    cfft_aosoa_impl::<I, I::F32x4, 4, INV, HAS_SCALE>(
        isa, in_re, in_im, out_re, out_im, sc_lo, sc_hi, n, scale,
    );
}

/// Executes an in-place `16 <= n <= 16384` split-complex power-of-two FFT using AoSoA-`W`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_aosoa_f32_in_place<I: Isa, const INV: bool, const HAS_SCALE: bool>(
    isa: I,
    use_w8: bool,
    re: &mut [f32],
    im: &mut [f32],
    sc_lo: &mut [f32],
    sc_hi: &mut [f32],
    n: usize,
    scale: f32,
) {
    let (Some(re), Some(im), Some(sc_lo), Some(sc_hi)) = (
        re.get_mut(..n),
        im.get_mut(..n),
        sc_lo.get_mut(..n),
        sc_hi.get_mut(..n),
    ) else {
        return;
    };
    #[cfg(any(
        test,
        feature = "__internal_bench",
        target_arch = "x86",
        target_arch = "x86_64"
    ))]
    if use_w8 && n >= 64 {
        cfft_aosoa_impl_ip::<I, I::F32x8, 8, INV, HAS_SCALE>(isa, re, im, sc_lo, sc_hi, n, scale);
        return;
    }
    let _ = use_w8;
    cfft_aosoa_impl_ip::<I, I::F32x4, 4, INV, HAS_SCALE>(isa, re, im, sc_lo, sc_hi, n, scale);
}
