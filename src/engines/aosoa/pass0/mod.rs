// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` Pass-0 Radix-4 / Radix-8 packet store helpers and forward/inverse drivers.

mod fwd;
mod inv;
mod split;

pub(super) use fwd::{stockham_r4_pass0_time_aosoa, stockham_r8_pass0_time_aosoa};
pub(super) use inv::{stockham_r4_pass0_aosoa_inv, stockham_r8_pass0_aosoa_inv};
pub(super) use split::{stockham_r4_pass0_split_aosoa, stockham_r8_pass0_split_aosoa};

use super::lane4::transpose_4x4;
use crate::simd::prelude::*;

/// Stores the outputs of a 4-lane pass-0 butterfly (`j = j0..j0+4`, indices `4j + r`) as
/// AoSoA-`W` packets: `W = 4` -> 4x `[tr_j | ti_j]`; `W = 8` -> 2x `[tr_j, tr_j+1 | ti_j, ti_j+1]`.
/// Straight-line stores: an array `into_iter()` here is not unrolled on x86 (stack round-trip).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn st_4pkts<I: Isa, const W: usize>(
    r: [I::F32x4; 4],
    i: [I::F32x4; 4],
    dst: &mut [[f32; 4]; 8],
) {
    let [t0, t1, t2, t3] = transpose_4x4::<I>(r);
    let [u0, u1, u2, u3] = transpose_4x4::<I>(i);
    let (x1, x2, x5, x6) = if W == 4 {
        (u0, t1, u2, t3)
    } else {
        (t1, u0, t3, u2)
    };
    let [d0, d1, d2, d3, d4, d5, d6, d7] = dst;
    t0.store_slice(d0);
    x1.store_slice(d1);
    x2.store_slice(d2);
    u1.store_slice(d3);
    t2.store_slice(d4);
    x5.store_slice(d5);
    x6.store_slice(d6);
    u3.store_slice(d7);
}

/// Stores the outputs of a 4-lane Radix-8 pass-0 butterfly (indices `8j + r`) as AoSoA-`W`
/// packets: `W = 4` -> per `j` `[r0..3 | i0..3]`, `[r4..7 | i4..7]`; `W = 8` -> `[r0..7 | i0..7]`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn st_8pkts<I: Isa, const W: usize>(
    r: [I::F32x4; 8],
    i: [I::F32x4; 8],
    dst: &mut [[f32; 4]; 16],
) {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
    let [i0, i1, i2, i3, i4, i5, i6, i7] = i;
    let [
        o0,
        o1,
        o2,
        o3,
        o4,
        o5,
        o6,
        o7,
        o8,
        o9,
        o10,
        o11,
        o12,
        o13,
        o14,
        o15,
    ] = dst;
    // `r0..3 | i0..3` are transposed and stored before `r4..7 | i4..7` are touched, so only
    // 8 outputs (not 16) are in flight during the shuffles (16 vector registers on x86).
    let (lo, hi) = if W == 4 {
        // Per `j`: `[r0..3 | i0..3]`, `[r4..7 | i4..7]`.
        (
            [o0, o1, o4, o5, o8, o9, o12, o13],
            [o2, o3, o6, o7, o10, o11, o14, o15],
        )
    } else {
        // Per `j`: `[r0..7 | i0..7]`.
        (
            [o0, o2, o4, o6, o8, o10, o12, o14],
            [o1, o3, o5, o7, o9, o11, o13, o15],
        )
    };
    let [a0, a1, a2, a3] = transpose_4x4::<I>([r0, r1, r2, r3]);
    let [b0, b1, b2, b3] = transpose_4x4::<I>([i0, i1, i2, i3]);
    st_8pkts_half::<I>(a0, b0, a1, b1, a2, b2, a3, b3, lo);
    let [c0, c1, c2, c3] = transpose_4x4::<I>([r4, r5, r6, r7]);
    let [d0, d1, d2, d3] = transpose_4x4::<I>([i4, i5, i6, i7]);
    st_8pkts_half::<I>(c0, d0, c1, d1, c2, d2, c3, d3, hi);
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn st_8pkts_half<I: Isa>(
    v0: I::F32x4,
    v1: I::F32x4,
    v2: I::F32x4,
    v3: I::F32x4,
    v4: I::F32x4,
    v5: I::F32x4,
    v6: I::F32x4,
    v7: I::F32x4,
    dst: [&mut [f32; 4]; 8],
) {
    let [d0, d1, d2, d3, d4, d5, d6, d7] = dst;
    v0.store_slice(d0);
    v1.store_slice(d1);
    v2.store_slice(d2);
    v3.store_slice(d3);
    v4.store_slice(d4);
    v5.store_slice(d5);
    v6.store_slice(d6);
    v7.store_slice(d7);
}
