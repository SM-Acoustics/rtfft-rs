// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Centralized architecture-specific kernel dispatch and tuning policies.
//!
//! Re-exports `mul_diff!` and 32-register detection from [`rtcore_dsp`] while keeping
//! FFT-specific AoSoA/SoA dispatch policies localized here.

pub(crate) use rtcore_dsp::mul_diff;

/// Returns `true` when `S::f32s::LEN` should dispatch to the AoSoA-4 (`f32x4`) engine.
#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn use_aosoa4_for_lanes(lanes: usize) -> bool {
    lanes == 4 || lanes == 8
}

/// Returns `true` when `AoSoA-8` (`f32x8`) should handle this transform: AVX2 wide, or AVX-512
/// from [`AVX512_AOSOA8_MIN_M`].
#[cfg(all(feature = "f32", any(target_arch = "x86", target_arch = "x86_64")))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn use_aosoa8_for_lanes(lanes: usize, avx2_wide: bool, m: usize) -> bool {
    (avx2_wide && lanes == 8 && m >= 128) || (lanes == 16 && m >= AVX512_AOSOA8_MIN_M)
}

/// Smallest `M = N / 2` at which AVX-512 (`LEN == 16`) leaves the wide SoA kernel for AoSoA-8.
///
/// Two-plane SoA keeps 8 input + 8 output streams `M / 2` floats apart, so from `N = 4096` they
/// alias in L1d (4 KiB periodicity) and the per-`N log N` cost climbs (CI medians, ns/(N log2 N),
/// SoA at N = 2048 -> 16384: EPYC 9V74 0.091 -> 0.192, Xeon 8573C 0.109 -> 0.234), while AoSoA-8
/// (`re | im` in one 64 B packet, half the streams) stays flat (0.107 -> 0.106 on 9V74). Below
/// `N = 4096` SoA is faster on the same hosts (0.091 vs 0.107 at N = 2048), so it keeps that range.
#[cfg(all(feature = "f32", any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) const AVX512_AOSOA8_MIN_M: usize = 2048;

/// Returns `true` when the wide SoA Stockham stage should use `KB = 4` tiling.
#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn soa_tile_kb4(lanes: usize) -> bool {
    rtcore_dsp::simd::has_32_simd_regs(lanes)
}
