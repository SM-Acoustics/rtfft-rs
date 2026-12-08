// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` inverse Pass-0 Stockham Radix-4 and Radix-8 kernels (from AoSoA-`W` input).

use super::{st_4pkts, st_8pkts};
use crate::dsp::tables::FRAC_1_SQRT_2_F32;
use crate::engine::rfft::f32::aosoa::vec::{AosoaVec, ld_pkt4, rows, rows_mut};
use fearless_simd::{Simd, f32x4, prelude::*};

/// Pass 0 inverse Stockham Radix-4 on AoSoA-`W` `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r4_aosoa_inv_half<S: Simd, const W: usize>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
) {
    for (((p0, p1), (p2, p3)), out) in rows::<W, 2>(q0)
        .iter()
        .zip(rows::<W, 2>(q1).iter())
        .zip(rows::<W, 2>(q2).iter().zip(rows::<W, 2>(q3).iter()))
        .zip(rows_mut::<W, 8>(dst).iter_mut())
    {
        for (h, out) in rows_mut::<4, 8>(out.as_flattened_mut())
            .iter_mut()
            .enumerate()
        {
            let (r0, i0) = ld_pkt4(simd, p0, h);
            let (r1, i1) = ld_pkt4(simd, p1, h);
            let (r2, i2) = ld_pkt4(simd, p2, h);
            let (r3, i3) = ld_pkt4(simd, p3, h);

            let a0r = r0 + r2;
            let a0i = i0 + i2;
            let a1r = r0 - r2;
            let a1i = i0 - i2;
            let a2r = r1 + r3;
            let a2i = i1 + i3;
            let a3r = r1 - r3;
            let a3i = i1 - i3;

            st_4pkts::<S, W>(
                [a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i],
                [a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r],
                out,
            );
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_pass0_aosoa_inv<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 2;
    let hq2 = q2 / 2;
    let (q0, q1) = src_lo[..m].split_at(q2);
    let (q2s, q3) = src_hi[..m].split_at(q2);
    let (q0_a, q0_b) = q0.split_at(hq2);
    let (q1_a, q1_b) = q1.split_at(hq2);
    let (q2_a, q2_b) = q2s.split_at(hq2);
    let (q3_a, q3_b) = q3.split_at(hq2);

    pass0_r4_aosoa_inv_half::<S, W>(simd, q0_a, q1_a, q2_a, q3_a, &mut dst_lo[..m]);
    pass0_r4_aosoa_inv_half::<S, W>(simd, q0_b, q1_b, q2_b, q3_b, &mut dst_hi[..m]);
}

/// Pass 0 inverse Stockham Radix-8 on AoSoA-`W` `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn pass0_r8_aosoa_inv_half<S: Simd, const W: usize>(
    simd: S,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    s4: &[f32],
    s5: &[f32],
    s6: &[f32],
    s7: &[f32],
    dst: &mut [f32],
) {
    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    for ((((p0, p1), (p2, p3)), ((p4, p5), (p6, p7))), out) in rows::<W, 2>(s0)
        .iter()
        .zip(rows::<W, 2>(s1).iter())
        .zip(rows::<W, 2>(s2).iter().zip(rows::<W, 2>(s3).iter()))
        .zip(
            rows::<W, 2>(s4)
                .iter()
                .zip(rows::<W, 2>(s5).iter())
                .zip(rows::<W, 2>(s6).iter().zip(rows::<W, 2>(s7).iter())),
        )
        .zip(rows_mut::<W, 16>(dst).iter_mut())
    {
        for (h, out) in rows_mut::<4, 16>(out.as_flattened_mut())
            .iter_mut()
            .enumerate()
        {
            // Even DFT-4 completes before the odd inputs are loaded (see `pass0_r8_time_half`).
            let (r0, i0) = ld_pkt4(simd, p0, h);
            let (r4, i4) = ld_pkt4(simd, p4, h);
            let a0r = r0 + r4;
            let a0i = i0 + i4;
            let a1r = r0 - r4;
            let a1i = i0 - i4;
            let (r2, i2) = ld_pkt4(simd, p2, h);
            let (r6, i6) = ld_pkt4(simd, p6, h);
            let a2r = r2 + r6;
            let a2i = i2 + i6;
            let a3r = r2 - r6;
            let a3i = i2 - i6;
            let e0r = a0r + a2r;
            let e0i = a0i + a2i;
            let e2r = a0r - a2r;
            let e2i = a0i - a2i;
            let e1r = a1r - a3i;
            let e1i = a1i + a3r;
            let e3r = a1r + a3i;
            let e3i = a1i - a3r;

            let (r1, i1) = ld_pkt4(simd, p1, h);
            let (r5, i5) = ld_pkt4(simd, p5, h);
            let b0r = r1 + r5;
            let b0i = i1 + i5;
            let b1r = r1 - r5;
            let b1i = i1 - i5;
            let (r3, i3) = ld_pkt4(simd, p3, h);
            let (r7, i7) = ld_pkt4(simd, p7, h);
            let b2r = r3 + r7;
            let b2i = i3 + i7;
            let b3r = r3 - r7;
            let b3i = i3 - i7;
            let o0r = b0r + b2r;
            let o0i = b0i + b2i;
            let o2r = b0r - b2r;
            let o2i = b0i - b2i;
            let o1r = b1r - b3i;
            let o1i = b1i + b3r;
            let o3r = b1r + b3i;
            let o3i = b1i - b3r;

            let t1r = (o1r - o1i) * c;
            let t1i = (o1r + o1i) * c;
            // `t2 = j * o2` and `t3r = -(o3r + o3i) * c` folded into the output signs (exact).
            let t3r = (o3r + o3i) * c;
            let t3i = (o3r - o3i) * c;

            st_8pkts::<S, W>(
                [
                    e0r + o0r,
                    e1r + t1r,
                    e2r - o2i,
                    e3r - t3r,
                    e0r - o0r,
                    e1r - t1r,
                    e2r + o2i,
                    e3r + t3r,
                ],
                [
                    e0i + o0i,
                    e1i + t1i,
                    e2i + o2r,
                    e3i + t3i,
                    e0i - o0i,
                    e1i - t1i,
                    e2i - o2r,
                    e3i - t3i,
                ],
                out,
            );
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r8_pass0_aosoa_inv<S: Simd, V: AosoaVec<S, W>, const W: usize>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 4;
    let (s0, rest) = src_lo[..m].split_at(q2);
    let (s1, rest) = rest.split_at(q2);
    let (s2, s3) = rest.split_at(q2);
    let (s4, rest) = src_hi[..m].split_at(q2);
    let (s5, rest) = rest.split_at(q2);
    let (s6, s7) = rest.split_at(q2);

    if m == 32 {
        let mut tmp = [0.0f32; 64];
        pass0_r8_aosoa_inv_half::<S, W>(simd, s0, s1, s2, s3, s4, s5, s6, s7, &mut tmp);
        dst_lo[..32].copy_from_slice(&tmp[..32]);
        dst_hi[..32].copy_from_slice(&tmp[32..64]);
        return;
    }

    let hq2 = q2 / 2;
    let (s0_a, s0_b) = s0.split_at(hq2);
    let (s1_a, s1_b) = s1.split_at(hq2);
    let (s2_a, s2_b) = s2.split_at(hq2);
    let (s3_a, s3_b) = s3.split_at(hq2);
    let (s4_a, s4_b) = s4.split_at(hq2);
    let (s5_a, s5_b) = s5.split_at(hq2);
    let (s6_a, s6_b) = s6.split_at(hq2);
    let (s7_a, s7_b) = s7.split_at(hq2);

    pass0_r8_aosoa_inv_half::<S, W>(
        simd,
        s0_a,
        s1_a,
        s2_a,
        s3_a,
        s4_a,
        s5_a,
        s6_a,
        s7_a,
        &mut dst_lo[..m],
    );
    pass0_r8_aosoa_inv_half::<S, W>(
        simd,
        s0_b,
        s1_b,
        s2_b,
        s3_b,
        s4_b,
        s5_b,
        s6_b,
        s7_b,
        &mut dst_hi[..m],
    );
}
