// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Hidden benchmark hooks for `crates/rtfft-bench` (AoSoA-4 / AoSoA-8 / wide SoA A/B only),
//! re-exported as `rtfft::__internal_bench`.

use crate::engine::rfft::f32::aosoa::{
    rfft_forward_aosoa4, rfft_forward_aosoa8, rfft_inverse_aosoa4, rfft_inverse_aosoa8,
};
use crate::engine::rfft::f32::soa_wide::{rfft_forward_soa_wide, rfft_inverse_soa_wide};
use fearless_simd::Simd;

/// Benchmarks the wide SoA forward kernel (AVX-512 `N < 4096`) under an active SIMD context.
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn soa_wide_forward<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_forward_soa_wide(simd, time_in, spec_re, spec_im, scratch, m);
}

/// Benchmarks the wide SoA inverse kernel under an active SIMD context.
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn soa_wide_inverse<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_inverse_soa_wide(simd, spec_re, spec_im, time_out, scratch, m);
}

/// Benchmarks internal AoSoA-4 forward kernel directly under an active SIMD context.
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn aosoa4_forward<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_forward_aosoa4(simd, time_in, spec_re, spec_im, scratch, m);
}

/// Benchmarks internal AoSoA-4 inverse kernel directly under an active SIMD context.
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn aosoa4_inverse<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_inverse_aosoa4(simd, spec_re, spec_im, time_out, scratch, m);
}

/// Benchmarks internal AoSoA-8 forward kernel directly under an active SIMD context.
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn aosoa8_forward<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_forward_aosoa8(simd, time_in, spec_re, spec_im, scratch, m);
}

/// Benchmarks internal AoSoA-8 inverse kernel directly under an active SIMD context.
#[cfg_attr(not(debug_assertions), inline(always))]
pub fn aosoa8_inverse<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    rfft_inverse_aosoa8(simd, spec_re, spec_im, time_out, scratch, m);
}
