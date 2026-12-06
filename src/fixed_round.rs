// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Convergent (round-to-nearest-even) arithmetic right-shift primitives shared across fixed-point
//! FFT modules (`q31` and `q15`).

/// Convergent (round-to-nearest-even) arithmetic right shift for `i32` (`1 <= shift <= 30`).
/// Overflow-free even at `i32::MAX` and `i32::MIN`.
#[inline(always)]
pub const fn round_shift_even_i32(v: i32, shift: u32) -> i32 {
    let half = 1i32 << (shift - 1);
    let mask = (1i32 << shift) - 1;
    let q = v >> shift;
    let rem = v & mask;
    if rem > half || (rem == half && (q & 1) != 0) {
        q + 1
    } else {
        q
    }
}

/// Convergent (round-to-nearest-even) arithmetic right shift for `i64` (`1 <= shift <= 62`).
/// Overflow-free even at `i64::MAX` and `i64::MIN`.
#[inline(always)]
pub const fn round_shift_even_i64(v: i64, shift: u32) -> i64 {
    let half = 1i64 << (shift - 1);
    let mask = (1i64 << shift) - 1;
    let q = v >> shift;
    let rem = v & mask;
    if rem > half || (rem == half && (q & 1) != 0) {
        q + 1
    } else {
        q
    }
}
