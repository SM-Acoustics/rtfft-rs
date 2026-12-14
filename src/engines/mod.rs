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
