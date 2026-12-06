// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Centralized architecture-specific kernel dispatch and tuning policies.
//!
//! Keeps all `target_arch`-gated microarchitectural choices in one place instead of scattering
//! `cfg!(target_arch = ...)` across FFT kernels.

/// `p * q - a * b` with one product fused: `fmul` + `fmls` on NEON (`(-a).mul_add`). On x86 a
/// 128-bit `neg` is an `xor` on `i64x2` that LLVM never folds into `vfnmadd`/`subps` (one extra
/// `vxorps` per use, also on SSE4.2), so it fuses `p * q` with `mul_sub` instead (`vfmsub`).
macro_rules! mul_diff {
    ($p:expr, $q:expr, $a:expr, $b:expr) => {
        if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            $p.mul_sub($q, $a * $b)
        } else {
            (-$a).mul_add($b, $p * $q)
        }
    };
}

pub(crate) use mul_diff;

/// Returns `true` when `S::f32s::LEN` should dispatch to the AoSoA-4 (`f32x4`) engine.
///
/// AVX2 (`LEN == 8`) runs AoSoA-4 + FMA: AoSoA-8 wins on full-width AVX2 cores (EPYC 7763 /
/// Zen 3+, Xeon) but loses `9..28%` on Zen 1 (split 128-bit FP), and `Level::Avx2` cannot tell
/// them apart without CPUID (`core::arch`, forbidden). AVX-512 (`LEN == 16`) uses SoA Stockham.
#[inline(always)]
pub(crate) const fn use_aosoa4_for_lanes(lanes: usize) -> bool {
    lanes == 4 || lanes == 8
}

/// Returns `true` when the wide SoA Stockham stage should use `KB = 4` tiling (`S_LEN` in
/// `{16, 32, 64}`), keeping 6 twiddle vectors live across 4 blocks.
///
/// Enabled on 32-register targets (AArch64 NEON, AVX-512 `LEN >= 16`); 16-register x86-64
/// (SSE4.2 `xmm0..15`, AVX2 `ymm0..15`) stays at `KB = 1` to avoid register spills.
#[inline(always)]
pub(crate) const fn soa_tile_kb4(lanes: usize) -> bool {
    !cfg!(any(target_arch = "x86", target_arch = "x86_64")) || lanes >= 16
}
