// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Wide SoA Stockham Radix-4 and Radix-8 Pass-0 kernels.

mod r4;
mod r8;

use fearless_simd::{Simd, f32x4, prelude::*};

pub(super) use crate::engine::rfft::f32::soa_wide::pass0::r4::{
    stockham_r4_pass0_split_inv_simd, stockham_r4_pass0_time_simd,
};
pub(super) use crate::engine::rfft::f32::soa_wide::pass0::r8::{
    stockham_r8_pass0_split_inv_simd, stockham_r8_pass0_time_simd,
};

/// Transposes 8 `f32x4` vectors `[y0..y7]` (4 groups x 8 outputs) and writes 32 contiguous floats
/// `[y0[0]..y7[0], y0[1]..y7[1], y0[2]..y7[2], y0[3]..y7[3]]` without bounds checks.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn store_eight_interleaved_f32x4<S: Simd>(y: [f32x4<S>; 8], dst: &mut [f32; 32]) {
    let a0 = y[0].zip_low(y[2]);
    let a1 = y[0].zip_high(y[2]);
    let b0 = y[1].zip_low(y[3]);
    let b1 = y[1].zip_high(y[3]);
    let l0 = a0.zip_low(b0);
    let l1 = a0.zip_high(b0);
    let l2 = a1.zip_low(b1);
    let l3 = a1.zip_high(b1);

    let c0 = y[4].zip_low(y[6]);
    let c1 = y[4].zip_high(y[6]);
    let d0 = y[5].zip_low(y[7]);
    let d1 = y[5].zip_high(y[7]);
    let h0 = c0.zip_low(d0);
    let h1 = c0.zip_high(d0);
    let h2 = c1.zip_low(d1);
    let h3 = c1.zip_high(d1);

    l0.store_slice(&mut dst[0..4]);
    h0.store_slice(&mut dst[4..8]);
    l1.store_slice(&mut dst[8..12]);
    h1.store_slice(&mut dst[12..16]);
    l2.store_slice(&mut dst[16..20]);
    h2.store_slice(&mut dst[20..24]);
    l3.store_slice(&mut dst[24..28]);
    h3.store_slice(&mut dst[28..32]);
}
