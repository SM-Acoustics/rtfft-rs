// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Frequency-domain memory layout of the 2D transforms.

/// Memory layout of the frequency-domain output (and inverse input) of 2D transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OutputLayout {
    /// Standard row-major `(rows, cols)` (or `(rows, cols / 2 + 1)` for `R2C`).
    Normal,
    /// Transposed `(cols, rows)` (or `(cols / 2 + 1, rows)` for `R2C`), skipping the final
    /// global transpose to save 50% of 2D transposition bandwidth in spectral convolutions
    /// (FlashFFTConv, ICLR 2024).
    Transposed,
}
