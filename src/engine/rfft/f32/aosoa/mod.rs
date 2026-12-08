// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` (`[re(W), im(W)]` packets of `2 * W` floats) Stockham Radix-4 / Radix-8 real FFT
//! kernel, generic over the packet width:
//! - `W = 4` (`f32x4`, 32 B packets): AArch64 NEON, x86 SSE4.2, x86-64 AVX2+FMA, WASM128.
//! - `W = 8` (`f32x8`, 64 B packets): dispatched on AVX-512 from `N = 4096`
//!   (`arch_policy::AVX512_AOSOA8_MIN_M`), where the wide SoA kernel's 16 plane streams alias in
//!   L1d, and on AVX2 only on request (`avx2_wide`). At the AVX2 level
//!   (`aosoa8_vs_aosoa4_avx2`, `.github/workflows/avx2-aosoa8-ab.yml`) it beats AoSoA-4 + FMA by
//!   `8..26%` at `N >= 256` on full-width cores (EPYC 7763 / 9V74 / 9V45, Xeon 6975P / 8573C) but
//!   loses `9..28%` on Zen 1 (128-bit FP datapaths). Both are `Level::Avx2`, and telling them apart
//!   needs CPUID (`core::arch`), so AVX2 keeps AoSoA-4 + FMA by default.
//!
//! Forced inlining is `#[cfg_attr(not(debug_assertions), inline(always))]`: at `opt-level = 0`
//! `inline(always)` flattens every stage into one frame without stack-slot reuse, which
//! overflowed the 2 MiB test-thread stack. Release codegen is unchanged.
//!
//! ## Zero-Extra-RAM Two-Half Representation
//! Every `M`-point complex buffer (`2 * M` floats = `M / W` packets) is passed as `(lo, hi)` of
//! length `M` floats each (complex `0..M/2` and `M/2..M` for every `W`). Both `scratch[..2*M]`
//! and `(spec_re[..M], spec_im[..M])` share this representation (`scratch_len == N`).
//!
//! ## Packed Radix-4 Twiddle ROM (`TW_R4_PKT`)
//! Under the default ROM profile (`not(feature = "compact-fft-rom")`), `W^1`, `W^2` (including
//! Q2 rotation), and `W^3` are precomputed in `f64` (IEEE 754 RNE) and packed per 4-lane packet
//! `[c1(4), s1(4), c2(4), s2(4), c3(4), s3(4)]` (96 B = 3x `ldp q` from 1 single pointer),
//! reducing active memory streams to **9** (4 in + 4 out + 1 twiddle), eliminating `W^3`
//! synthesis and `fneg` in all Stockham stages `s >= 16` and the final inverse interleave stage.
//! `W = 8` reads the same table as pairs of 4-lane packets (2x 128-bit loads + `vinsertf128` per
//! twiddle vector), so AoSoA-8 adds **0 B** of ROM. Under `compact-fft-rom` both widths
//! synthesize `W^2` / `W^3` from the `16,388 B` quarter-wave table.

mod cfft;
mod lane4;
mod lane8;
mod pass0;
mod real;
mod stage;
#[cfg(test)]
mod tests;
mod vec;

pub(crate) use crate::engine::rfft::f32::aosoa::cfft::{cfft_aosoa_f32, cfft_aosoa_f32_in_place};

use crate::engine::rfft::f32::aosoa::pass0::{
    stockham_r4_pass0_aosoa_inv, stockham_r4_pass0_time_aosoa, stockham_r8_pass0_aosoa_inv,
    stockham_r8_pass0_time_aosoa,
};
use crate::engine::rfft::f32::aosoa::real::{c2r_preprocess_aosoa_simd, r2c_untangle_aosoa_simd};
use crate::engine::rfft::f32::aosoa::stage::{
    stockham_r4_final_inv_interleave_aosoa, stockham_r4_stage_aosoa,
};
use crate::engine::rfft::f32::aosoa::vec::AosoaVec;
#[cfg(any(
    test,
    feature = "__internal_bench",
    target_arch = "x86",
    target_arch = "x86_64"
))]
use fearless_simd::f32x8;
use fearless_simd::{Simd, f32x4};

/// Complete AoSoA-`W` forward real FFT (`time_in[..2*m]` -> split-complex `spec_re`, `spec_im`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn rfft_forward_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_lo, sc_hi) = scratch[..2 * m].split_at_mut(m);
    {
        let (mut cur_lo, mut cur_hi): (&mut [f32], &mut [f32]) = (sc_lo, sc_hi);
        let (mut nxt_lo, mut nxt_hi): (&mut [f32], &mut [f32]) =
            (&mut spec_re[..m], &mut spec_im[..m]);

        if (num_passes & 1) == 0 {
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
        }

        let mut s = if first_is_r8 {
            stockham_r8_pass0_time_aosoa::<S, V, W>(simd, time_in, cur_lo, cur_hi, m);
            8
        } else {
            stockham_r4_pass0_time_aosoa::<S, V, W>(simd, time_in, cur_lo, cur_hi, m);
            4
        };

        while s < m {
            stockham_r4_stage_aosoa::<S, V, W, false>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m, s);
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
            s <<= 2;
        }
    }

    r2c_untangle_aosoa_simd::<S, V, W>(simd, sc_lo, sc_hi, spec_re, spec_im, m);
}

/// Complete AoSoA-`W` normalized inverse real FFT (split-complex `spec_re`, `spec_im` ->
/// `time_out`).
#[cfg_attr(not(debug_assertions), inline(always))]
fn rfft_inverse_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_lo, sc_hi) = scratch[..2 * m].split_at_mut(m);
    {
        let (to_lo, to_hi) = time_out[..2 * m].split_at_mut(m);
        let (mut cur_lo, mut cur_hi): (&mut [f32], &mut [f32]) = (sc_lo, sc_hi);
        let (mut nxt_lo, mut nxt_hi): (&mut [f32], &mut [f32]) = (to_lo, to_hi);

        if (num_passes & 1) == 0 {
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
        }

        c2r_preprocess_aosoa_simd::<S, V, W>(simd, spec_re, spec_im, cur_lo, cur_hi, m);

        let mut s = if first_is_r8 {
            stockham_r8_pass0_aosoa_inv::<S, V, W>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m);
            8
        } else {
            stockham_r4_pass0_aosoa_inv::<S, V, W>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m);
            4
        };
        core::mem::swap(&mut cur_lo, &mut nxt_lo);
        core::mem::swap(&mut cur_hi, &mut nxt_hi);

        while s * 4 < m {
            stockham_r4_stage_aosoa::<S, V, W, true>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m, s);
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
            s <<= 2;
        }
    }

    stockham_r4_final_inv_interleave_aosoa::<S, V, W>(simd, sc_lo, sc_hi, time_out, m);
}

/// AoSoA-4 forward real FFT (`f32x4`, `S::f32s::LEN == 4`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_forward_aosoa4<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_forward_aosoa::<S, f32x4<S>, 4>(simd, time_in, spec_re, spec_im, scratch, m);
}

/// AoSoA-4 normalized inverse real FFT (`f32x4`, `S::f32s::LEN == 4`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_inverse_aosoa4<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_inverse_aosoa::<S, f32x4<S>, 4>(simd, spec_re, spec_im, time_out, scratch, m);
}

/// AoSoA-8 forward real FFT (`f32x8`), enabled on x86/x86-64 (`Backend::avx2_wide` /
/// `Backend::auto_tuned` / feature `avx2-wide`), tests, and internal A/B benchmarks.
#[cfg(any(
    test,
    feature = "__internal_bench",
    target_arch = "x86",
    target_arch = "x86_64"
))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_forward_aosoa8<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    if m < 64 {
        rfft_forward_aosoa4(simd, time_in, spec_re, spec_im, scratch, m);
    } else {
        rfft_forward_aosoa::<S, f32x8<S>, 8>(simd, time_in, spec_re, spec_im, scratch, m);
    }
}

/// AoSoA-8 normalized inverse real FFT (`f32x8`), see [`rfft_forward_aosoa8`].
#[cfg(any(
    test,
    feature = "__internal_bench",
    target_arch = "x86",
    target_arch = "x86_64"
))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn rfft_inverse_aosoa8<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    if m < 64 {
        rfft_inverse_aosoa4(simd, spec_re, spec_im, time_out, scratch, m);
    } else {
        rfft_inverse_aosoa::<S, f32x8<S>, 8>(simd, spec_re, spec_im, time_out, scratch, m);
    }
}
