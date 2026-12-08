// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Two-table `Theta(sqrt(N))` twiddle synthesis for power-of-two FFT sizes up to `N = 2^20`
//! (`1,048,576`), following Johnson & Frigo (2008, *"Implementing FFTs in Practice"*).
//!
//! Decomposes the first-quadrant angle index `rem in 0..2^18` as `rem = 512 * a + b`
//! (`a in 0..=512`, `b in 0..512`), evaluating `exp(j 2*pi*rem / 2^20)` in at most one complex
//! multiply (`0` multiplies when `b == 0`, i.e., for all `N <= 2048`) with bounded `<= 2 ulp`
//! error independent of `N`.

/// Maximum power-of-two FFT length supported by the two-table synthesizer (`1,048,576`).
pub(crate) const TWO_TABLE_MAX_N: usize = 1 << 20;

const QUARTER: usize = TWO_TABLE_MAX_N / 4; // 262,144
const QUARTER_MASK: usize = QUARTER - 1;
const COARSE_SHIFT: u32 = 9; // 512 = sqrt(QUARTER)
const FINE_MASK: usize = (1 << COARSE_SHIFT) - 1;

#[cfg(feature = "f32")]
mod f32_rom {
    include!(concat!(env!("OUT_DIR"), "/fft_two_table_f32_gen.rs"));
}

#[cfg(feature = "f64")]
mod f64_rom {
    include!(concat!(env!("OUT_DIR"), "/fft_two_table_f64_gen.rs"));
}

/// Exact ROM size in bytes of the `f32` two-table synthesizer (`8,200 B`).
#[cfg(feature = "f32")]
pub(crate) const TWO_TABLE_F32_ROM_BYTES: usize = (513 + 512) * 2 * core::mem::size_of::<f32>();
#[cfg(feature = "f32")]
const _: () = assert!(TWO_TABLE_F32_ROM_BYTES == 8_200);

/// Exact ROM size in bytes of the `f64` two-table synthesizer (`16,400 B`).
#[cfg(feature = "f64")]
pub(crate) const TWO_TABLE_F64_ROM_BYTES: usize = (513 + 512) * 2 * core::mem::size_of::<f64>();
#[cfg(feature = "f64")]
const _: () = assert!(TWO_TABLE_F64_ROM_BYTES == 16_400);

/// Evaluates `(cos(2*pi*k/n), sin(2*pi*k/n))` in `f32` for any power-of-two `2 <= n <= 2^20`.
#[cfg(feature = "f32")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn twiddle_pow2_f32(n: usize, k: usize) -> (f32, f32) {
    let idx = k & (n - 1);
    if idx == 0 {
        return (1.0, 0.0);
    }
    let shift = TWO_TABLE_MAX_N.trailing_zeros() - n.trailing_zeros();
    let p = idx << shift;
    let quad = p >> 18;
    let rem = p & QUARTER_MASK;
    let a = rem >> COARSE_SHIFT;
    let b = rem & FINE_MASK;
    let [ca, sa] = f32_rom::TW2_F32_COARSE[a];
    let (c, s) = if b == 0 {
        (ca, sa)
    } else {
        let [cb, sb] = f32_rom::TW2_F32_FINE[b];
        (ca * cb - sa * sb, sa * cb + ca * sb)
    };
    match quad {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    }
}

/// Evaluates `(cos(2*pi*k/n), sin(2*pi*k/n))` in `f64` for any power-of-two `2 <= n <= 2^20`.
#[cfg(feature = "f64")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn twiddle_pow2_f64(n: usize, k: usize) -> (f64, f64) {
    let idx = k & (n - 1);
    if idx == 0 {
        return (1.0, 0.0);
    }
    let shift = TWO_TABLE_MAX_N.trailing_zeros() - n.trailing_zeros();
    let p = idx << shift;
    let quad = p >> 18;
    let rem = p & QUARTER_MASK;
    let a = rem >> COARSE_SHIFT;
    let b = rem & FINE_MASK;
    let [ca, sa] = f64_rom::TW2_F64_COARSE[a];
    let (c, s) = if b == 0 {
        (ca, sa)
    } else {
        let [cb, sb] = f64_rom::TW2_F64_FINE[b];
        (ca * cb - sa * sb, sa * cb + ca * sb)
    };
    match quad {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    }
}

/// Exact `cos(pi/4) = sin(pi/4) = sqrt(2)/2` in `f64`.
#[cfg(feature = "f64")]
pub(crate) const FRAC_1_SQRT_2_F64: f64 = core::f64::consts::FRAC_1_SQRT_2;
