// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free integer-only twiddle synthesis (40-iteration `i64` Circular CORDIC) and exact
//! non-power-of-two reciprocal scaling for `q31` and `q15` mixed-radix/Bluestein transforms.
//!
//! Zero floating-point instructions, zero `libm`, `320 B` ROM (`CORDIC_ATAN_Q62`).
//! Verified to `<= 1 LSB` error in Q1.31 (`> 186 dB` twiddle SNR).

/// Winograd Radix-3 sine constant in Q1.31: `round(2^31 * sqrt(3) / 2)`.
pub(crate) const S3_Q31: i32 = 1_859_775_393;

/// Winograd Radix-5 cosine difference factor in Q1.31: `round(2^31 * sqrt(5) / 4)`.
pub(crate) const K51_Q31: i32 = 1_200_479_854;

/// Winograd Radix-5 sine constant in Q1.31: `round(2^31 * sin(2*pi/5))`.
pub(crate) const S51_Q31: i32 = 2_042_378_317;

/// Winograd Radix-5 sine constant in Q1.31: `round(2^31 * sin(4*pi/5))`.
pub(crate) const S52_Q31: i32 = 1_262_259_218;

/// 40-iteration Circular CORDIC gain `K_40 = prod_{i=0}^{39} cos(atan(2^-i))` in Q2.60.
const K_40_Q60: i64 = 700_114_967_507_363_238;

/// `atan(2^-i)` in Q0.62 where `2^62 = pi/2` (`40 * 8 = 320 B` ROM, RNE from 55-digit mpmath).
const CORDIC_ATAN_Q62: [i64; 40] = [
    2_305_843_009_213_693_952,
    1_361_218_612_134_873_190,
    719_230_530_580_881_038,
    365_092_647_525_521_947,
    183_254_791_493_294_829,
    91_716_730_292_036_216,
    45_869_556_482_713_130,
    22_936_177_926_750_895,
    11_468_263_948_075_831,
    5_734_153_847_876_408,
    2_867_079_658_191_483,
    1_433_540_170_878_135,
    716_770_128_161_890,
    358_385_069_421_298,
    179_192_535_378_193,
    89_596_267_772_540,
    44_798_133_896_700,
    22_399_066_949_654,
    11_199_533_474_990,
    5_599_766_737_515,
    2_799_883_368_760,
    1_399_941_684_380,
    699_970_842_190,
    349_985_421_095,
    174_992_710_548,
    87_496_355_274,
    43_748_177_637,
    21_874_088_818,
    10_937_044_409,
    5_468_522_205,
    2_734_261_102,
    1_367_130_551,
    683_565_276,
    341_782_638,
    170_891_319,
    85_445_659,
    42_722_830,
    21_361_415,
    10_680_707,
    5_340_354,
];

/// Exact 64-bit unsigned phase `round(2^64 * (num % den) / den)` via shift-subtract division
/// (zero floating-point, zero 128-bit division builtins).
#[inline]
fn phase_u64_rational(num: u64, den: u64) -> u64 {
    let mut rem = (num % den) as u128;
    let d = den as u128;
    let mut q: u64 = 0;
    let mut i = 0;
    while i < 64 {
        rem <<= 1;
        q <<= 1;
        if rem >= d {
            rem -= d;
            q |= 1;
        }
        i += 1;
    }
    let twice = rem << 1;
    if twice > d || (twice == d && (q & 1) == 1) {
        q = q.wrapping_add(1);
    }
    q
}

/// Round-to-nearest-even right shift of signed Q2.60 to Q1.31 (`>> 29`) with symmetric clamp.
#[inline]
fn round_q60_to_q31(v: i64) -> i32 {
    let neg = v < 0;
    let u = v.unsigned_abs();
    let mut q = u >> 29;
    let r = u & ((1u64 << 29) - 1);
    let half = 1u64 << 28;
    if r > half || (r == half && (q & 1) == 1) {
        q += 1;
    }
    let mag = if q >= (1u64 << 31) {
        i32::MAX
    } else {
        q as i32
    };
    if neg { -mag } else { mag }
}

/// Computes exact forward DFT twiddle `exp(-j * 2*pi * num / den)` in Q1.31 `(cos, -sin)`.
///
/// FPU-free integer-only Circular CORDIC accurate to `<= 1 LSB` in Q1.31 (`> 186 dB`).
#[inline(never)]
pub(crate) fn twiddle_q31_rational(num: u64, den: u64) -> (i32, i32) {
    let k = num % den;
    if k == 0 {
        return (i32::MAX, 0);
    }
    let phase = phase_u64_rational(k, den);
    let adj = phase.wrapping_add(1u64 << 61);
    let quad = (adj >> 62) & 3;
    let mut z = phase.wrapping_sub(quad << 62) as i64;

    let (x_q31, y_q31) = if z == 0 {
        (i32::MAX, 0)
    } else {
        let mut x = K_40_Q60;
        let mut y = 0i64;
        let mut i = 0usize;
        while i < 40 {
            let atan_i = CORDIC_ATAN_Q62[i];
            if z >= 0 {
                let xn = x - (y >> i);
                let yn = y + (x >> i);
                x = xn;
                y = yn;
                z -= atan_i;
            } else {
                let xn = x + (y >> i);
                let yn = y - (x >> i);
                x = xn;
                y = yn;
                z += atan_i;
            }
            i += 1;
        }
        (round_q60_to_q31(x), round_q60_to_q31(y))
    };

    let (cos_a, sin_a) = match quad {
        0 => (x_q31, y_q31),
        1 => (-y_q31, x_q31),
        2 => (-x_q31, -y_q31),
        _ => (y_q31, -x_q31),
    };
    (cos_a, -sin_a)
}

/// Fast Q1.31 forward twiddle `exp(-j * 2*pi * num / den) = (cos, -sin)`.
///
/// Reuses the `2,052 B` `TWIDDLE_COS_Q31_2048` ROM whenever `feature = "q31"` is enabled and
/// `den` divides `2048` (power-of-two stages `<= 2048`, zero extra ROM and zero CORDIC calls),
/// falling back to exact 40-iteration integer CORDIC otherwise.
#[inline]
pub(crate) fn twiddle_q31_fast(num: u64, den: u64) -> (i32, i32) {
    #[cfg(feature = "q31")]
    if den > 0 && den <= 2048 && den.is_power_of_two() {
        let shift = 11 - den.trailing_zeros();
        let idx = ((num & (den - 1)) as usize) << shift;
        let (c, s) = crate::engine::cfft::q31::radix4::twiddle_i32_full(idx);
        return (c, -s);
    }
    twiddle_q31_rational(num, den)
}

/// Computes a 63-bit normalized reciprocal `(inv_m, shift)` such that
/// `inv_m / 2^shift ≈ 1 / m_odd` to `< 0.5 * 2^-62` relative error (`> 370 dB`),
/// using only integer shift-subtract division (zero floats, zero 128-bit div builtins).
#[inline(never)]
pub(crate) fn recip_q62(m_odd: usize) -> (u64, u32) {
    if m_odd <= 1 {
        return (1u64 << 62, 62);
    }
    let k = usize::BITS - m_odd.leading_zeros();
    let d = m_odd as u128;
    let mut rem = 1u128 << (k - 1);
    // For odd m_odd > 1, 2^(k-1) < m_odd < 2^k, so rem < d strictly.
    let mut q: u64 = 0;
    let mut i = 0;
    while i < 63 {
        rem <<= 1;
        q <<= 1;
        if rem >= d {
            rem -= d;
            q |= 1;
        }
        i += 1;
    }
    let twice = rem << 1;
    if twice > d || (twice == d && (q & 1) == 1) {
        q = q.wrapping_add(1);
    }
    (q, 62 + k)
}

/// Round-to-nearest-even right shift of `i128` by `shift > 0`.
#[inline]
pub(crate) fn round_shift_even_i128(v: i128, shift: u32) -> i128 {
    if shift == 0 {
        return v;
    }
    if shift >= 127 {
        return 0;
    }
    let neg = v < 0;
    let u = v.unsigned_abs();
    let mut q = u >> shift;
    let mask = (1u128 << shift) - 1;
    let rem = u & mask;
    let half = 1u128 << (shift - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q += 1;
    }
    if neg { -(q as i128) } else { q as i128 }
}

/// Scales a Q1.31 BFP mantissa by `2^exp_minus_a / m_odd` with single RNE rounding and
/// symmetric saturation to `[-i32::MAX, +i32::MAX]`.
#[cfg(feature = "q31")]
#[inline(never)]
pub(crate) fn scale_inv_q31_sym(
    val: i32,
    inv_m: u64,
    recip_shift: u32,
    exp_minus_a: i32,
) -> (i32, bool) {
    if val == 0 {
        return (0, false);
    }
    let prod = (val as i128) * (inv_m as i128);
    let net_shift = (recip_shift as i32) - exp_minus_a;
    let scaled = if net_shift > 0 {
        round_shift_even_i128(prod, net_shift as u32)
    } else if net_shift < -32 {
        if prod >= 0 { i128::MAX } else { i128::MIN }
    } else {
        prod << ((-net_shift) as u32)
    };
    if scaled > i32::MAX as i128 {
        (i32::MAX, true)
    } else if scaled < -i32::MAX as i128 {
        (-i32::MAX, true)
    } else {
        (scaled as i32, false)
    }
}

/// Scales a Q1.31 internal BFP mantissa by `2^exp_minus_a / m_odd` and rounds once (RNE)
/// to Q1.15 with symmetric saturation to `[-i16::MAX, +i16::MAX]`.
#[cfg(feature = "q15")]
#[inline(never)]
pub(crate) fn scale_inv_q15_sym(
    val: i32,
    inv_m: u64,
    recip_shift: u32,
    exp_minus_a: i32,
) -> (i16, bool) {
    if val == 0 {
        return (0, false);
    }
    let prod = (val as i128) * (inv_m as i128);
    // Q1.31 internal -> Q1.15 output adds 16 right-shift bits.
    let net_shift = (recip_shift as i32) + 16 - exp_minus_a;
    let scaled = if net_shift > 0 {
        round_shift_even_i128(prod, net_shift as u32)
    } else if net_shift < -32 {
        if prod >= 0 { i128::MAX } else { i128::MIN }
    } else {
        prod << ((-net_shift) as u32)
    };
    if scaled > i16::MAX as i128 {
        (i16::MAX, true)
    } else if scaled < -i16::MAX as i128 {
        (-i16::MAX, true)
    } else {
        (scaled as i16, false)
    }
}
