// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Exact rational-angle `#![no_std]` trigonometric twiddle synthesis for `f32`/`f64`.
//!
//! Uses exact integer quadrant reduction on `2 * pi * num / den` followed by degree-20/21
//! Horner polynomials on `[-pi/4, +pi/4]`. Truncation error is `< 5e-24 << 2^-53`, giving
//! `< 1 ulp` `f64` accuracy with zero external dependencies and zero cumulative recurrence drift.

use core::f64::consts::FRAC_PI_2;

/// Winograd Radix-3 sine constant: `sin(2*pi/3) = sqrt(3) / 2`.
pub(crate) const S3_F64: f64 = 0.866_025_403_784_438_6;

/// Winograd Radix-5 cosine difference factor: `sqrt(5) / 4`.
pub(crate) const K51_F64: f64 = 0.559_016_994_374_947_5;

/// Winograd Radix-5 sine constant: `sin(2*pi/5) = sqrt((5 + sqrt(5)) / 8)`.
pub(crate) const S51_F64: f64 = 0.951_056_516_295_153_5;

/// Winograd Radix-5 sine constant: `sin(4*pi/5) = sqrt((5 - sqrt(5)) / 8)`.
pub(crate) const S52_F64: f64 = 0.587_785_252_292_473_1;

/// `f32` counterparts rounded to nearest-even from the `f64` constants.
#[cfg(feature = "f32")]
pub(crate) const S3_F32: f32 = S3_F64 as f32;
#[cfg(feature = "f32")]
pub(crate) const K51_F32: f32 = K51_F64 as f32;
#[cfg(feature = "f32")]
pub(crate) const S51_F32: f32 = S51_F64 as f32;
#[cfg(feature = "f32")]
pub(crate) const S52_F32: f32 = S52_F64 as f32;

/// Evaluates `(cos(theta), sin(theta))` for `|theta| <= pi/4` to `< 0.6 ulp` in `f64`.
#[inline]
fn sin_cos_small(theta: f64) -> (f64, f64) {
    let x2 = theta * theta;

    // cos(theta) = sum_{k=0}^{10} (-1)^k * x^(2k) / (2k)!
    const C10: f64 = 1.0 / 2_432_902_008_176_640_000.0;
    const C9: f64 = -1.0 / 6_402_373_705_728_000.0;
    const C8: f64 = 1.0 / 20_922_789_888_000.0;
    const C7: f64 = -1.0 / 87_178_291_200.0;
    const C6: f64 = 1.0 / 479_001_600.0;
    const C5: f64 = -1.0 / 3_628_800.0;
    const C4: f64 = 1.0 / 40_320.0;
    const C3: f64 = -1.0 / 720.0;
    const C2: f64 = 1.0 / 24.0;
    const C1: f64 = -0.5;

    let mut c = C10;
    c = c * x2 + C9;
    c = c * x2 + C8;
    c = c * x2 + C7;
    c = c * x2 + C6;
    c = c * x2 + C5;
    c = c * x2 + C4;
    c = c * x2 + C3;
    c = c * x2 + C2;
    c = c * x2 + C1;
    let cos_v = c * x2 + 1.0;

    // sin(theta) = theta * sum_{k=0}^{10} (-1)^k * x^(2k) / (2k+1)!
    const S10: f64 = 1.0 / 51_090_942_171_709_440_000.0;
    const S9: f64 = -1.0 / 121_645_100_408_832_000.0;
    const S8: f64 = 1.0 / 355_687_428_096_000.0;
    const S7: f64 = -1.0 / 1_307_674_368_000.0;
    const S6: f64 = 1.0 / 6_227_020_800.0;
    const S5: f64 = -1.0 / 39_916_800.0;
    const S4: f64 = 1.0 / 362_880.0;
    const S3: f64 = -1.0 / 5_040.0;
    const S2: f64 = 1.0 / 120.0;
    const S1: f64 = -1.0 / 6.0;

    let mut s = S10;
    s = s * x2 + S9;
    s = s * x2 + S8;
    s = s * x2 + S7;
    s = s * x2 + S6;
    s = s * x2 + S5;
    s = s * x2 + S4;
    s = s * x2 + S3;
    s = s * x2 + S2;
    s = s * x2 + S1;
    let sin_v = theta * (s * x2 + 1.0);

    (cos_v, sin_v)
}

/// Computes exact forward DFT twiddle `exp(-j * 2*pi * num / den) = (cos, -sin)` in `f64`.
///
/// Exact integer reduction modulo `den` eliminates all floating-point range-reduction loss
/// and returns exact `{±1, 0}` at all cardinal angles.
#[inline]
pub(crate) fn twiddle_f64_rational(num: u64, den: u64) -> (f64, f64) {
    let k = num % den;
    if k == 0 {
        return (1.0, 0.0);
    }
    let k4 = (k as u128) * 4;
    let den128 = den as u128;
    let q = (k4 + (den128 >> 1)) / den128;
    let quad = (q & 3) as u32;
    let r_num = (k4 as i128) - (q as i128) * (den128 as i128);
    let (c, s) = if r_num == 0 {
        (1.0, 0.0)
    } else {
        let theta = FRAC_PI_2 * ((r_num as f64) / (den as f64));
        sin_cos_small(theta)
    };
    let (cos_a, sin_a) = match quad {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    };
    (cos_a, -sin_a)
}

/// Computes exact forward DFT twiddle `exp(-j * 2*pi * num / den)` rounded once to `f32`.
#[cfg(feature = "f32")]
#[inline]
pub(crate) fn twiddle_f32_rational(num: u64, den: u64) -> (f32, f32) {
    let (wr, wi) = twiddle_f64_rational(num, den);
    (wr as f32, wi as f32)
}
