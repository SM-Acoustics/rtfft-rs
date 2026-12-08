// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `f32` power-of-two split-complex CFFT: direct Stockham core, `AoSoA` SIMD body and plan.

pub(crate) mod direct;
mod plan;
mod simd;

pub use plan::CfftF32Plan;
pub(crate) use plan::{cfft_f32_ip_scalar, cfft_f32_ip_simd_body};
