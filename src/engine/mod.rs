// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `engine` layer: every transform, organized as ALGORITHM (folder) x NUMERIC DOMAIN
//! (`f32`, `f64`, `q31`, `q15`, shared `bfp`). Imports `plan`, `dsp` and `error`.

pub(crate) mod bluestein;
pub(crate) mod cfft;
pub(crate) mod mixed_radix;
pub(crate) mod nd;
pub(crate) mod rfft;
