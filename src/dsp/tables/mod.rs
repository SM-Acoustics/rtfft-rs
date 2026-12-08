// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Build-time generated twiddle ROMs (`build.rs`): the `f32` ROM of `RtFft` (default `163,616 B`
//! or compact `16,388 B`) and the contiguous per-stage `f64` Radix-4 rows (`TW_R4_F64`).

#[cfg(feature = "f32")]
mod f32_rom;
#[cfg(feature = "f32")]
pub(crate) use f32_rom::*;
#[cfg(all(feature = "f64", not(feature = "compact-fft-rom")))]
pub(crate) mod r4_f64;
