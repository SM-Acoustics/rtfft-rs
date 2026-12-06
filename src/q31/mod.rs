// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! 32-bit-mantissa Q1.31 block-floating-point (BFP-32) real FFT/IFFT for `N = 64 ..= 2048`
//! (feature `q31`).
//!
//! Zero heap allocation, `#![forbid(unsafe_code)]`, FPU-free integer arithmetic with a single
//! quarter-wave twiddle ROM (`2,052 B`).
//!
//! ## Block-Floating-Point Contract & Scaling
//! - **Time domain:** signed Q1.31 samples (`i32`) representing `x[n] = sample[n] / 2^31` in
//!   `[-1.0, 1.0)`.
//! - **Frequency domain (`Q31FftPlan::forward`):** non-redundant split-complex bins `k = 0..=N/2`
//!   (`spec_re`, `spec_im` of length `size.bins()`, with `spec_im[0] == 0` and
//!   `spec_im[N / 2] == 0`) paired with a shared block exponent `exp: i32`:
//!
//!   `X[k] = ((spec_re[k] + j * spec_im[k]) / 2^31) * 2^exp`
//!
//!   The forward transform is unnormalized (`X[k] = sum_{n=0}^{N-1} x[n] * exp(-j 2*pi*n*k / N)`).
//!   An all-zero input produces all-zero bins and `exp = 0`.
//! - **Inverse (`Q31FftPlan::inverse`):** applies the `1 / N` factor in the block exponent and
//!   rounds each reconstructed sample once (round-to-nearest-even) back to Q1.31 with symmetric
//!   saturation to `[-i32::MAX, +i32::MAX]` (`±(2^31 - 1)`), returning the saturation count.
//! - **Monolithic vs staged:** [`Q31FftPlan::forward`] and [`Q31FftPlan::inverse`] execute the
//!   exact `log2(N)` steps of [`Q31FftPlan::forward_step`] and [`Q31FftPlan::inverse_step`] back
//!   to back, so burst and time-distributed execution are bit-identical by construction.
//!
//! ## Arithmetic & Real-Input Packing
//! - **Mantissas `i32`, twiddles Q1.31** from `TWIDDLE_COS_Q31_2048` (`513 × 4 = 2,052 B`).
//! - **Per-stage headroom detection** (Kalliojärvi & Astola, IEEE Trans. SP 44(4), 1996).
//! - **Real-input packing** (Sorensen, Jones, Heideman & Burrus, IEEE Trans. ASSP 35(6), 1987).

mod bfp;
pub mod cfft;
mod conv;
mod plan;
mod radix4;
pub mod raw;
mod stages;
mod tables;
#[cfg(test)]
mod tests;

use crate::fft::FftSize;
use tables::{FFT_Q31_ROM_BYTES, MAX_Q31_FFT_SIZE};

pub use cfft::{MAX_CFFT_Q31_SIZE, MIN_CFFT_Q31_SIZE, Q31CfftPlan};
pub use conv::{
    Q31_SCALE_F32, Q31_SCALE_F64, Q31_SHIFT, f32_to_q31, f64_to_q31, q31_to_f32, q31_to_f64,
    round_even_sat_q31_from_i64, sat_q31_sym,
};
pub use plan::Q31FftPlan;
pub(crate) use radix4::twiddle_i32_full;
pub use raw::{
    irfft_q31_bfp_step_with_scratch, irfft_q31_bfp_with_scratch, rfft_q31_bfp_step_with_scratch,
    rfft_q31_bfp_with_scratch,
};

/// Smallest supported real FFT length (`64` samples).
pub const MIN_FFT_Q31_SIZE: usize = 64;

/// Largest supported real FFT length (`2048` samples, ROM-limited).
pub const MAX_FFT_Q31_SIZE: usize = MAX_Q31_FFT_SIZE;

/// Input bound of a radix-2 stage (`|v| <= 2^29`).
const STAGE_LIMIT_BITS: u32 = 29;

/// Exact peak bound for general Radix-4 inputs (`(1 + 3*sqrt(2)) * 409_600_000 + 3 < i32::MAX`).
const RADIX4_SAFE_PEAK: u32 = 409_600_000;

/// Exact peak bound for multiplication-free `q == 1` Radix-4 inputs (`4 * 536_870_911 < i32::MAX`).
const RADIX4_Q1_SAFE_PEAK: u32 = 536_870_911;

/// Input bound of the doubled (un)tangling pass (`|v| <= 2^28`).
const PAIR_LIMIT_BITS: u32 = 28;

/// Block exponent marking an all-zero spectrum (never the maximum of a product exponent set).
pub const ZERO_SPECTRUM_EXP: i32 = i16::MIN as i32;

/// Returns `true` if `size` is supported by the Q1.31 BFP-32 real FFT (`N64` through `N2048`).
#[inline]
pub const fn fft_q31_supports_size(size: FftSize) -> bool {
    let n = size.len();
    n >= MIN_FFT_Q31_SIZE && n <= MAX_FFT_Q31_SIZE
}

/// Exact read-only quarter-wave twiddle table size in bytes for the Q1.31 FFT (`2,052 B`).
#[inline]
pub const fn fft_q31_rom_bytes() -> usize {
    FFT_Q31_ROM_BYTES
}

/// Number of bounded-cost steps for one staged forward or inverse Q1.31 real FFT
/// (`floor(log2(N) / 2) + 1`).
#[inline]
pub const fn fft_q31_staged_steps(size: FftSize) -> usize {
    q31_fft_steps(size.len())
}

/// Required `&mut [i32]` scratch length for forward Q1.31 real FFT (`N + 2` `i32` words).
#[inline]
pub const fn rfft_q31_scratch_len_i32(size: FftSize) -> usize {
    q31_rfft_words(size.len())
}

/// Required `&mut [i32]` scratch length for inverse Q1.31 real FFT (`2 * N + 2` `i32` words).
///
/// A single scratch buffer of this length also suffices for forward transforms of the same size.
#[inline]
pub const fn irfft_q31_scratch_len_i32(size: FftSize) -> usize {
    q31_irfft_words(size.len())
}

/// `true` if `n` is a supported real FFT length (power of two in `64..=2048`).
#[inline]
pub const fn q31_fft_supports(n: usize) -> bool {
    n.is_power_of_two() && n >= MIN_FFT_Q31_SIZE && n <= MAX_FFT_Q31_SIZE
}

/// Number of bounded steps of one forward or inverse transform (`floor(log2(N) / 2) + 1`).
#[inline]
pub const fn q31_fft_steps(n: usize) -> usize {
    (n.trailing_zeros() as usize / 2) + 1
}

/// `i32` words of the forward buffer: `re[0..=M]`, `im[0..=M]` (`N + 2`).
#[inline]
pub const fn q31_rfft_words(n: usize) -> usize {
    n + 2
}

/// `i32` words of the inverse buffer: spectrum (`N + 2`) followed by the packed time sequence (`N`).
#[inline]
pub const fn q31_irfft_words(n: usize) -> usize {
    2 * n + 2
}

/// Compact per-transform state carried across progressive [`Q31FftPlan::forward_step`] /
/// [`Q31FftPlan::inverse_step`] calls (`#![no_std]`, zero heap, 12 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q31StepState {
    pub(super) exp: i32,
    pub(super) or_abs: u32,
    pub(super) zero: bool,
}

impl Q31StepState {
    /// Creates a clean initial staged Q1.31 BFP transform state.
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            exp: 0,
            or_abs: 0,
            zero: false,
        }
    }
}

/// Alias for [`Q31StepState`] matching `rtconv-simd`'s staged FFT state name.
pub type Q31StagedFftState = Q31StepState;

/// Alias for [`Q31StepState`] matching `rtconv-simd`'s raw internal FFT state name.
pub type Q31FftState = Q31StepState;
