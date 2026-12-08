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

/// Returns `true` when AVX2 wide (`AoSoA-8`, `f32x8`) should handle this transform.
#[cfg(all(feature = "f32", any(target_arch = "x86", target_arch = "x86_64")))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn use_aosoa8_for_lanes(lanes: usize, avx2_wide: bool, m: usize) -> bool {
    avx2_wide && lanes == 8 && m >= 128
}

/// Returns `true` when the wide SoA Stockham stage should use `KB = 4` tiling.
#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) const fn soa_tile_kb4(lanes: usize) -> bool {
    rtcore_dsp::simd::has_32_simd_regs(lanes)
}
