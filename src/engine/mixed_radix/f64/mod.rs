// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `f64` mixed-radix Stockham CFFT/RFFT: Cooley-Tukey 2^a x odd split, Winograd codelets,
//! vertical SIMD stages and plans.

pub(crate) mod ct;
pub(crate) mod ct_odd;
pub(crate) mod ct_odd_stage;
pub(crate) mod ct_small;
pub(crate) mod kernels;
pub(crate) mod plan;
pub(crate) mod rfft;
pub(crate) mod scalar;
pub(crate) mod simd;
