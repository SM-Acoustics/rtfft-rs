// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `dsp` layer: SIMD backend selection, microarchitectural policy, twiddle ROMs, two-table
//! twiddle synthesis and tiled transposition. Imports only `error`.

#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod arch_policy;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod backend;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod tables;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod transpose;
#[cfg(any(feature = "f32", feature = "f64"))]
pub(crate) mod two_table;
