// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `plan` layer: transform sizes and the staged engine trait (`FftSize`, `FftEngine`), 2D
//! output layout, 5-smooth factorization and Bluestein sizing. Imports only `dsp` and `error`.

pub(crate) mod factor;
pub(crate) mod fft;
pub(crate) mod layout;
pub(crate) mod sizing;
