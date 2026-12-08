// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free Bluestein: shared BFP-32 kernel (CORDIC chirps, Gauss 3-mul product) and the
//! `Q31BluesteinPlan` / `Q15BluesteinPlan` plans.

pub(crate) mod kernel;
pub(crate) mod plan;
