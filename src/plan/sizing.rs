// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Bluestein buffer sizing: maximum length, power-of-two convolution length `L` and the
//! caller-owned `plan_buf` element counts of the float and fixed-point plans.

/// Maximum supported Bluestein FFT length (`2^19 = 524,288`, giving convolution `L <= 2^20`).
pub const MAX_BLUESTEIN_SIZE: usize = 1 << 19;

/// Returns the power-of-two circular convolution length `L >= 2 * n - 1` (`L >= 4`) for
/// `2 <= n <= MAX_BLUESTEIN_SIZE`, or `None` if unsupported.
#[must_use]
#[inline]
pub const fn bluestein_conv_len(n: usize) -> Option<usize> {
    if n < 2 || n > MAX_BLUESTEIN_SIZE {
        return None;
    }
    let min_l = 2 * n - 1;
    let l = min_l.next_power_of_two();
    if l < 4 { Some(4) } else { Some(l) }
}

/// Required `plan_buf` element count for float Bluestein plans (`2 * (N + L)` elements).
#[must_use]
#[inline]
pub const fn bluestein_float_plan_len(n: usize) -> Option<usize> {
    match bluestein_conv_len(n) {
        Some(l) => Some(2 * (n + l)),
        None => None,
    }
}

/// Required `plan_buf` `i32` count for fixed-point Bluestein plans (`2 * (N + L) + 1`, where
/// the trailing slot stores the precomputed filter spectrum block exponent `b_exp`).
#[must_use]
#[inline]
pub const fn bluestein_fixed_plan_len(n: usize) -> Option<usize> {
    match bluestein_conv_len(n) {
        Some(l) => Some(2 * (n + l) + 1),
        None => None,
    }
}
