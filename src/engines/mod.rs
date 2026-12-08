// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Internal FFT execution engines for `RtFft` / `RtFftPlan`:
//! - `aosoa`: AoSoA-`W` Stockham Radix-4/8 engine (NEON, SSE4.2, AVX2+FMA, WASM128).
//! - `scalar`: pure scalar Stockham Radix-4/8 engine (`Backend::scalar()`, `Fallback`, MCU).
//! - `soa_wide`: wide SoA Stockham engine (AVX-512 `LEN == 16` for `N < 4096`, generic `Fallback`).
//! - `staged`: zero-extra-RAM time-distributed DIT in-place engine (`forward_step` / `inverse_step`).

pub(crate) mod aosoa;
pub(crate) mod scalar;
pub(crate) mod soa_wide;
pub(crate) mod staged;

use fearless_simd::{Simd, f32x4, prelude::*};

/// Reverses all 4 lanes of an `f32x4` (`[a, b, c, d] -> [d, c, b, a]`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn reverse_f32x4<S: Simd>(simd: S, v: f32x4<S>) -> f32x4<S> {
    let a = *v;
    f32x4::from_slice(simd, &[a[3], a[2], a[1], a[0]])
}
