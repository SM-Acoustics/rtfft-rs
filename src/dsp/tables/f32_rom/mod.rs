// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Precomputed `f64`-derived twiddle ROMs for `RtFft`, rounded to `f32` under
//! round-to-nearest-even (IEEE Std 754-1985 §4.1 and §5.3; see `build.rs`).
//!
//! Two ROM profiles are supported:
//! - Default (`not(feature = "compact-fft-rom")`, `163,616 B` total):
//!   - contiguous per-stage first-quadrant cosine and sine tables (`TW_W1_COS` and `TW_W1_SIN`,
//!     `8,188` `f32` values each = `65,504 B`) for stages `s = 4, 8, ..., 4096` (offset `s - 4`,
//!     length `s`, angle `2*pi*k / (4*s)`), enabling unit-stride SIMD loads across Stockham
//!     Radix-4 passes, staged DIT passes, and R2C/C2R untangling;
//!   - packed Radix-4 twiddles (`TW_R4_PKT`, `1,022` packets of `[c1, s1, c2, s2, c3, s3]` x 4
//!     lanes = `98,112 B`) for stages `s = 8 ..= 2048`, shared by the AoSoA-4 and AoSoA-8
//!     kernels (`+0 B` for AoSoA-8).
//! - Compact (`feature = "compact-fft-rom"`): single quarter-wave cosine table (`TW_COS_Q`,
//!   `4,097` `f32` values = `16,388 B` total) shared across `N = 64 ..= 16384` via power-of-two
//!   striding, for Flash-constrained FPU microcontrollers.

mod loaders;

#[cfg(feature = "compact-fft-rom")]
pub(crate) use crate::dsp::tables::f32_rom::loaders::load_w1_vec;
pub(crate) use crate::dsp::tables::f32_rom::loaders::{
    load_w1_f32x4, load_w1_f32x8, twiddle_w1_scalar,
};
#[cfg(not(feature = "compact-fft-rom"))]
pub(crate) use crate::dsp::tables::f32_rom::loaders::{tw_r4_pkts, tw_w1_slices};

/// Cache-line (64 B) alignment for the twiddle ROM: a plain `[f32; N]` static is only 4 B
/// aligned, so its address mod 64 depends on link order and up to 1 in 4 of the 128-bit twiddle
/// loads can split a cache line (build-to-build swings of `~10%` measured on Zen 1).
#[cfg(not(feature = "compact-fft-rom"))]
#[repr(C, align(64))]
pub(crate) struct CacheAligned<T>(pub(crate) T);

include!(concat!(env!("OUT_DIR"), "/simd_fft_tables_gen.rs"));

/// Exact ROM size in bytes of the `SimdFft` twiddle tables (`16,388 B`).
#[cfg(feature = "compact-fft-rom")]
pub(crate) const SIMD_FFT_ROM_BYTES: usize = (TW_QUARTER + 1) * core::mem::size_of::<f32>();
#[cfg(feature = "compact-fft-rom")]
const _: () = assert!(SIMD_FFT_ROM_BYTES == 16_388);

/// Exact ROM size in bytes of the `SimdFft` twiddle tables (`65,504 B` W1 + `98,112 B`
/// `TW_R4_PKT` = `163,616 B`).
#[cfg(not(feature = "compact-fft-rom"))]
pub(crate) const SIMD_FFT_ROM_BYTES: usize =
    (2 * TW_W1_LEN + 24 * TW_R4_PKT_LEN) * core::mem::size_of::<f32>();
#[cfg(not(feature = "compact-fft-rom"))]
const _: () = assert!(SIMD_FFT_ROM_BYTES == 163_616);

/// Returns the active twiddle ROM size in bytes (`163,616 B` default, `16,388 B` compact).
#[inline]
pub(crate) const fn rom_table_bytes() -> usize {
    SIMD_FFT_ROM_BYTES
}

/// Exact `cos(pi/4) = sin(pi/4) = sqrt(2)/2`, IEEE 754 f64->f32 RNE (`0x3f3504f3`).
pub(crate) const FRAC_1_SQRT_2_F32: f32 = f32::from_bits(0x3f35_04f3);
