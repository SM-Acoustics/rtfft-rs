// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Twiddle ROM slice, packet, and quarter-wave lookup helpers.

use super::*;
use crate::simd::prelude::*;

/// Contiguous first-quadrant `(cos, sin)` slices of length `stage_s` for `W_{4*stage_s}^k`
/// (`k = 0..stage_s`, `stage_s` a power of two in `4..=4096`).
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn tw_w1_slices(stage_s: usize) -> (&'static [f32], &'static [f32]) {
    // `stage_s` comes from the plan's power-of-two size; an out-of-table stage yields empty
    // streams (the kernels then walk nothing) rather than a panic edge in the hot path.
    let range = stage_s
        .checked_sub(4)
        .and_then(|off| Some(off..off.checked_add(stage_s)?));
    let pick = |t: &'static [f32]| range.clone().and_then(|r| t.get(r)).unwrap_or(&[]);
    (pick(&TW_W1_COS.0), pick(&TW_W1_SIN.0))
}

/// Contiguous packed AoSoA-4 Radix-4 twiddle packets `[c1(4), s1(4), c2(4), s2(4), c3(4), s3(4)]`
/// for stage `stage_s` (`stage_s` a power of two in `8..=2048`, length `stage_s / 4` packets).
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn tw_r4_pkts(stage_s: usize) -> &'static [[f32; 24]] {
    // A stage outside the ROM yields no packets (the stage loops then walk nothing) instead of
    // a panic edge in the hot path; the plans only build stages the ROM covers.
    let off = stage_s.checked_sub(8).map(|d| d / 4);
    off.and_then(|off| TW_R4_PKT.0.get(off..off.checked_add(stage_s / 4)?))
        .unwrap_or(&[])
}

/// Scalar first-quadrant `(cos, sin)` lookup for `W_{4*stage_s}^k` (`k < stage_s`).
///
/// Reads the per-stage ROM row; a `(stage_s, k)` outside the ROM evaluates the same twiddle with
/// the two-table generator instead of indexing out of bounds.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn twiddle_w1_scalar(stage_s: usize, k: usize) -> (f32, f32) {
    #[cfg(not(feature = "compact-fft-rom"))]
    let rom = stage_s.checked_sub(4).and_then(|off| {
        let idx = off.checked_add(k)?;
        Some((*TW_W1_COS.0.get(idx)?, *TW_W1_SIN.0.get(idx)?))
    });
    #[cfg(feature = "compact-fft-rom")]
    let rom = TW_QUARTER.checked_div(stage_s).and_then(|stride| {
        let idx = k.checked_mul(stride)?;
        Some((
            *TW_COS_Q.get(idx)?,
            *TW_COS_Q.get(TW_QUARTER.checked_sub(idx)?)?,
        ))
    });
    rom.unwrap_or_else(|| crate::two_table::twiddle_pow2_f32(stage_s << 2, k))
}

/// `N` consecutive first-quadrant `(cos, sin)` twiddles `W_{4*stage_s}^{k + l}`, `l < N`.
///
/// Default ROM: one contiguous read of each `W^1` row. Compact ROM, or a `(stage_s, k)` outside
/// the ROM: per-lane [`twiddle_w1_scalar`], whose checked lookups fall back to the two-table
/// generator. Either way the hot loops carry no panic edge.
#[cfg_attr(not(debug_assertions), inline(always))]
fn w1_lanes<const N: usize>(stage_s: usize, k: usize) -> ([f32; N], [f32; N]) {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let row = |t: &'static [f32]| -> Option<[f32; N]> {
            let off = stage_s.checked_sub(4)?.checked_add(k)?;
            t.get(off..)?.first_chunk::<N>().copied()
        };
        if let (Some(c), Some(s)) = (row(&TW_W1_COS.0), row(&TW_W1_SIN.0)) {
            return (c, s);
        }
    }
    let mut c = [0.0f32; N];
    let mut s = [0.0f32; N];
    for (l, (c, s)) in c.iter_mut().zip(s.iter_mut()).enumerate() {
        (*c, *s) = twiddle_w1_scalar(stage_s, k.saturating_add(l));
    }
    (c, s)
}

/// Loads `I::F32::LANES` consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + I::F32::LANES <= stage_s`).
#[cfg(feature = "compact-fft-rom")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn load_w1_vec<I: Isa>(isa: I, stage_s: usize, k: usize) -> (I::F32, I::F32) {
    let (c, s) = w1_lanes::<16>(stage_s, k);
    let lanes = I::F32::LANES;
    (
        I::F32::from_slice(isa, c.get(..lanes).unwrap_or(&c)),
        I::F32::from_slice(isa, s.get(..lanes).unwrap_or(&s)),
    )
}

/// Loads 4 consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + 4 <= stage_s`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn load_w1_f32x4<I: Isa>(isa: I, stage_s: usize, k: usize) -> (I::F32x4, I::F32x4) {
    let (c, s) = w1_lanes::<4>(stage_s, k);
    (I::F32x4::from_slice(isa, &c), I::F32x4::from_slice(isa, &s))
}

/// Loads 8 consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + 8 <= stage_s`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn load_w1_f32x8<I: Isa>(isa: I, stage_s: usize, k: usize) -> (I::F32x8, I::F32x8) {
    let (c, s) = w1_lanes::<8>(stage_s, k);
    (I::F32x8::from_slice(isa, &c), I::F32x8::from_slice(isa, &s))
}
