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
    let off = stage_s - 4;
    (
        &TW_W1_COS.0[off..off + stage_s],
        &TW_W1_SIN.0[off..off + stage_s],
    )
}

/// Contiguous packed AoSoA-4 Radix-4 twiddle packets `[c1(4), s1(4), c2(4), s2(4), c3(4), s3(4)]`
/// for stage `stage_s` (`stage_s` a power of two in `8..=2048`, length `stage_s / 4` packets).
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn tw_r4_pkts(stage_s: usize) -> &'static [[f32; 24]] {
    let off = (stage_s - 8) / 4;
    let len = stage_s / 4;
    &TW_R4_PKT.0[off..off + len]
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

/// Loads `I::F32::LANES` consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + I::F32::LANES <= stage_s`).
#[cfg(feature = "compact-fft-rom")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn load_w1_vec<I: Isa>(isa: I, stage_s: usize, k: usize) -> (I::F32, I::F32) {
    let lanes = I::F32::LANES;
    let stride = TW_QUARTER / stage_s;
    let mut wr_buf = [0.0f32; 16];
    let mut wi_buf = [0.0f32; 16];
    let mut idx = k * stride;
    let mut l = 0;
    while l < lanes {
        wr_buf[l] = TW_COS_Q[idx];
        wi_buf[l] = TW_COS_Q[TW_QUARTER - idx];
        idx += stride;
        l += 1;
    }
    (
        I::F32::from_slice(isa, &wr_buf[..lanes]),
        I::F32::from_slice(isa, &wi_buf[..lanes]),
    )
}

/// Loads 4 consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + 4 <= stage_s`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn load_w1_f32x4<I: Isa>(isa: I, stage_s: usize, k: usize) -> (I::F32x4, I::F32x4) {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let off = (stage_s - 4) + k;
        (
            I::F32x4::from_slice(isa, &TW_W1_COS.0[off..off + 4]),
            I::F32x4::from_slice(isa, &TW_W1_SIN.0[off..off + 4]),
        )
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let stride = TW_QUARTER / stage_s;
        let idx0 = k * stride;
        let idx1 = idx0 + stride;
        let idx2 = idx1 + stride;
        let idx3 = idx2 + stride;
        let wr = [
            TW_COS_Q[idx0],
            TW_COS_Q[idx1],
            TW_COS_Q[idx2],
            TW_COS_Q[idx3],
        ];
        let wi = [
            TW_COS_Q[TW_QUARTER - idx0],
            TW_COS_Q[TW_QUARTER - idx1],
            TW_COS_Q[TW_QUARTER - idx2],
            TW_COS_Q[TW_QUARTER - idx3],
        ];
        (
            I::F32x4::from_slice(isa, &wr),
            I::F32x4::from_slice(isa, &wi),
        )
    }
}

/// Loads 8 consecutive first-quadrant `(cos, sin)` twiddles for `W_{4*stage_s}^k`
/// starting at `k` (`k + 8 <= stage_s`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn load_w1_f32x8<I: Isa>(isa: I, stage_s: usize, k: usize) -> (I::F32x8, I::F32x8) {
    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let off = (stage_s - 4) + k;
        (
            I::F32x8::from_slice(isa, &TW_W1_COS.0[off..off + 8]),
            I::F32x8::from_slice(isa, &TW_W1_SIN.0[off..off + 8]),
        )
    }
    #[cfg(feature = "compact-fft-rom")]
    {
        let (c0, s0) = load_w1_f32x4(isa, stage_s, k);
        let (c1, s1) = load_w1_f32x4(isa, stage_s, k + 4);
        (isa.combine_f32x4(c0, c1), isa.combine_f32x4(s0, s1))
    }
}
