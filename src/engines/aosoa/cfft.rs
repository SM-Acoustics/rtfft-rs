// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` (`W = 4` `f32x4`, `W = 8` `f32x8`) split-complex power-of-two CFFT (`16 <= n <= 16384`).

use super::pass0::{stockham_r4_pass0_split_aosoa, stockham_r8_pass0_split_aosoa};
use super::stage::{stockham_r4_final_soa_aosoa, stockham_r4_stage_aosoa};
use super::vec::AosoaVec;
#[cfg(any(
    test,
    feature = "__internal_bench",
    target_arch = "x86",
    target_arch = "x86_64"
))]
use fearless_simd::f32x8;
use fearless_simd::{Simd, f32x4};

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_aosoa_impl<
    S: Simd,
    V: AosoaVec<S, W>,
    const W: usize,
    const INV: bool,
    const HAS_SCALE: bool,
>(
    simd: S,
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
        let mut cur_lo: &mut [f32] = &mut sc_lo[..n];
        let mut cur_hi: &mut [f32] = &mut sc_hi[..n];
        let mut nxt_lo: &mut [f32] = &mut out_re[..n];
        let mut nxt_hi: &mut [f32] = &mut out_im[..n];
        if (num_passes & 1) == 1 {
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
        }
        let mut s = if first_is_r8 {
            stockham_r8_pass0_split_aosoa::<S, W, INV, HAS_SCALE>(
                simd, in_re, in_im, cur_lo, cur_hi, n, scale,
            );
            8
        } else {
            stockham_r4_pass0_split_aosoa::<S, W, INV, HAS_SCALE>(
                simd, in_re, in_im, cur_lo, cur_hi, n, scale,
            );
            4
        };
        while (s << 2) < n {
            stockham_r4_stage_aosoa::<S, V, W, INV>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, n, s);
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
            s <<= 2;
        }
    }
    // Parity swap above ensures the penultimate stage always leaves `sc` active.
    stockham_r4_final_soa_aosoa::<S, V, W, INV>(simd, sc_lo, sc_hi, out_re, out_im, n);
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn cfft_aosoa_impl_ip<
    S: Simd,
    V: AosoaVec<S, W>,
    const W: usize,
    const INV: bool,
    const HAS_SCALE: bool,
>(
    simd: S,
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
        stockham_r8_pass0_split_aosoa::<S, W, INV, HAS_SCALE>(simd, re, im, sc_lo, sc_hi, n, scale);
        8
    } else {
        stockham_r4_pass0_split_aosoa::<S, W, INV, HAS_SCALE>(simd, re, im, sc_lo, sc_hi, n, scale);
        4
    };
    let mut in_scratch = true;
    while (s << 2) < n {
        if in_scratch {
            stockham_r4_stage_aosoa::<S, V, W, INV>(
                simd,
                sc_lo,
                sc_hi,
                &mut re[..n],
                &mut im[..n],
                n,
                s,
            );
        } else {
            stockham_r4_stage_aosoa::<S, V, W, INV>(simd, &re[..n], &im[..n], sc_lo, sc_hi, n, s);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }
    debug_assert_eq!(in_scratch, (num_passes & 1) == 0);
    if in_scratch {
        stockham_r4_final_soa_aosoa::<S, V, W, INV>(simd, sc_lo, sc_hi, re, im, n);
    } else {
        stockham_r4_final_soa_aosoa::<S, V, W, INV>(simd, &re[..n], &im[..n], sc_lo, sc_hi, n);
        re[..n].copy_from_slice(&sc_lo[..n]);
        im[..n].copy_from_slice(&sc_hi[..n]);
    }
}

/// Executes an out-of-place `16 <= n <= 16384` split-complex power-of-two FFT using AoSoA-`W`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_aosoa_f32<S: Simd, const INV: bool, const HAS_SCALE: bool>(
    simd: S,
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
    #[cfg(any(
        test,
        feature = "__internal_bench",
        target_arch = "x86",
        target_arch = "x86_64"
    ))]
    if use_w8 && n >= 64 {
        cfft_aosoa_impl::<S, f32x8<S>, 8, INV, HAS_SCALE>(
            simd, in_re, in_im, out_re, out_im, sc_lo, sc_hi, n, scale,
        );
        return;
    }
    let _ = use_w8;
    cfft_aosoa_impl::<S, f32x4<S>, 4, INV, HAS_SCALE>(
        simd, in_re, in_im, out_re, out_im, sc_lo, sc_hi, n, scale,
    );
}

/// Executes an in-place `16 <= n <= 16384` split-complex power-of-two FFT using AoSoA-`W`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn cfft_aosoa_f32_in_place<S: Simd, const INV: bool, const HAS_SCALE: bool>(
    simd: S,
    use_w8: bool,
    re: &mut [f32],
    im: &mut [f32],
    sc_lo: &mut [f32],
    sc_hi: &mut [f32],
    n: usize,
    scale: f32,
) {
    #[cfg(any(
        test,
        feature = "__internal_bench",
        target_arch = "x86",
        target_arch = "x86_64"
    ))]
    if use_w8 && n >= 64 {
        cfft_aosoa_impl_ip::<S, f32x8<S>, 8, INV, HAS_SCALE>(simd, re, im, sc_lo, sc_hi, n, scale);
        return;
    }
    let _ = use_w8;
    cfft_aosoa_impl_ip::<S, f32x4<S>, 4, INV, HAS_SCALE>(simd, re, im, sc_lo, sc_hi, n, scale);
}
