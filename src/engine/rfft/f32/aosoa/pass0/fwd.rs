// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` forward Pass-0 Stockham Radix-4 and Radix-8 kernels (from interleaved time input).

use super::{st_4pkts, st_8pkts};
use crate::dsp::tables::FRAC_1_SQRT_2_F32;
use crate::engine::rfft::f32::aosoa::vec::{AosoaVec, ld_deinterleave, rows_mut};
use fearless_simd::{Simd, f32x4, prelude::*};

/// Pass 0 forward Stockham Radix-4 from interleaved time samples into AoSoA-`W` packets.
///
/// Pass 0 always runs on 4-lane vectors: AVX2 `W = 8` would need `vinsertf128`/`vextractf128`
/// around every load/store and spills 16 YMM (Zen 1 splits 256-bit ops into 2x 128-bit anyway).
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r4_time_half<S: Simd, const W: usize>(
    simd: S,
    t0: &[f32],
    t1: &[f32],
    t2: &[f32],
    t3: &[f32],
    dst: &mut [f32],
) {
    for (((c0, c1), (c2, c3)), out) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0)
        .zip(t2.as_chunks::<8>().0.iter().zip(t3.as_chunks::<8>().0))
        .zip(rows_mut::<4, 8>(dst))
    {
        let (r0, i0) = ld_deinterleave(simd, c0);
        let (r1, i1) = ld_deinterleave(simd, c1);
        let (r2, i2) = ld_deinterleave(simd, c2);
        let (r3, i3) = ld_deinterleave(simd, c3);

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        st_4pkts::<S, W>(
            [a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i],
            [a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r],
            out,
        );
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_pass0_time_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    time_in: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 2;
    let hq2 = q2 / 2;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);
    let (t0_a, t0_b) = t0.split_at(hq2);
    let (t1_a, t1_b) = t1.split_at(hq2);
    let (t2_a, t2_b) = t2.split_at(hq2);
    let (t3_a, t3_b) = t3.split_at(hq2);

    pass0_r4_time_half::<S, W>(simd, t0_a, t1_a, t2_a, t3_a, &mut dst_lo[..m]);
    pass0_r4_time_half::<S, W>(simd, t0_b, t1_b, t2_b, t3_b, &mut dst_hi[..m]);
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn ch8(t: &[f32]) -> &[[f32; 8]] {
    t.as_chunks::<8>().0
}

/// Pass 0 forward Stockham Radix-8 from interleaved time samples into AoSoA-`W` packets
/// (4-lane, see [`pass0_r4_time_half`]).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r8_time_half<S: Simd, const W: usize>(
    simd: S,
    t0: &[f32],
    t1: &[f32],
    t2: &[f32],
    t3: &[f32],
    t4: &[f32],
    t5: &[f32],
    t6: &[f32],
    t7: &[f32],
    dst: &mut [f32],
) {
    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    for ((((c0, c1), (c2, c3)), ((c4, c5), (c6, c7))), out) in ch8(t0)
        .iter()
        .zip(ch8(t1))
        .zip(ch8(t2).iter().zip(ch8(t3)))
        .zip(ch8(t4).iter().zip(ch8(t5)).zip(ch8(t6).iter().zip(ch8(t7))))
        .zip(rows_mut::<4, 16>(dst))
    {
        // Even DFT-4 completes before the odd inputs are loaded: x86 has 16 vector registers.
        let (r0, i0) = ld_deinterleave(simd, c0);
        let (r4, i4) = ld_deinterleave(simd, c4);
        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
        let (r2, i2) = ld_deinterleave(simd, c2);
        let (r6, i6) = ld_deinterleave(simd, c6);
        let a2r = r2 + r6;
        let a2i = i2 + i6;
        let a3r = r2 - r6;
        let a3i = i2 - i6;
        let e0r = a0r + a2r;
        let e0i = a0i + a2i;
        let e2r = a0r - a2r;
        let e2i = a0i - a2i;
        let e1r = a1r + a3i;
        let e1i = a1i - a3r;
        let e3r = a1r - a3i;
        let e3i = a1i + a3r;

        let (r1, i1) = ld_deinterleave(simd, c1);
        let (r5, i5) = ld_deinterleave(simd, c5);
        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
        let (r3, i3) = ld_deinterleave(simd, c3);
        let (r7, i7) = ld_deinterleave(simd, c7);
        let b2r = r3 + r7;
        let b2i = i3 + i7;
        let b3r = r3 - r7;
        let b3i = i3 - i7;
        let o0r = b0r + b2r;
        let o0i = b0i + b2i;
        let o2r = b0r - b2r;
        let o2i = b0i - b2i;
        let o1r = b1r + b3i;
        let o1i = b1i - b3r;
        let o3r = b1r - b3i;
        let o3i = b1i + b3r;

        let t1r = (o1r + o1i) * c;
        let t1i = (o1i - o1r) * c;
        // `t2 = -j * o2` and `t3i = -(o3r + o3i) * c` folded into the output signs (exact).
        let t3r = (o3i - o3r) * c;
        let t3i = (o3r + o3i) * c;

        st_8pkts::<S, W>(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + o2i,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - o2i,
                e3r - t3r,
            ],
            [
                e0i + o0i,
                e1i + t1i,
                e2i - o2r,
                e3i - t3i,
                e0i - o0i,
                e1i - t1i,
                e2i + o2r,
                e3i + t3i,
            ],
            out,
        );
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r8_pass0_time_aosoa<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    time_in: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 4;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, rest) = rest.split_at(q2);
    let (t3, rest) = rest.split_at(q2);
    let (t4, rest) = rest.split_at(q2);
    let (t5, rest) = rest.split_at(q2);
    let (t6, t7) = rest.split_at(q2);

    if m == 32 {
        let mut tmp = [0.0f32; 64];
        pass0_r8_time_half::<S, W>(simd, t0, t1, t2, t3, t4, t5, t6, t7, &mut tmp);
        dst_lo[..32].copy_from_slice(&tmp[..32]);
        dst_hi[..32].copy_from_slice(&tmp[32..64]);
        return;
    }

    let hq2 = q2 / 2;
    let (t0_a, t0_b) = t0.split_at(hq2);
    let (t1_a, t1_b) = t1.split_at(hq2);
    let (t2_a, t2_b) = t2.split_at(hq2);
    let (t3_a, t3_b) = t3.split_at(hq2);
    let (t4_a, t4_b) = t4.split_at(hq2);
    let (t5_a, t5_b) = t5.split_at(hq2);
    let (t6_a, t6_b) = t6.split_at(hq2);
    let (t7_a, t7_b) = t7.split_at(hq2);

    pass0_r8_time_half::<S, W>(
        simd,
        t0_a,
        t1_a,
        t2_a,
        t3_a,
        t4_a,
        t5_a,
        t6_a,
        t7_a,
        &mut dst_lo[..m],
    );
    pass0_r8_time_half::<S, W>(
        simd,
        t0_b,
        t1_b,
        t2_b,
        t3_b,
        t4_b,
        t5_b,
        t6_b,
        t7_b,
        &mut dst_hi[..m],
    );
}
