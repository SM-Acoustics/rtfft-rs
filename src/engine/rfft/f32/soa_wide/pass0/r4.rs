// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Wide SoA Stockham Radix-4 Pass-0 kernels (forward from time, inverse from split).

use fearless_simd::{Simd, f32x4, prelude::*};

/// Pass 0 forward Stockham Radix-4 SIMD reading directly from interleaved `time_in[..2*m]`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_pass0_time_simd<S: Simd>(
    simd: S,
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q2 = m / 2; // 2 * (m / 4)
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);

    for (((((c0, c1), c2), c3), dr), di) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0.iter())
        .zip(t2.as_chunks::<8>().0.iter())
        .zip(t3.as_chunks::<8>().0.iter())
        .zip(dst_re[..m].as_chunks_mut::<16>().0.iter_mut())
        .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut())
    {
        let (r0, i0) =
            f32x4::from_slice(simd, &c0[..4]).deinterleave(f32x4::from_slice(simd, &c0[4..8]));
        let (r1, i1) =
            f32x4::from_slice(simd, &c1[..4]).deinterleave(f32x4::from_slice(simd, &c1[4..8]));
        let (r2, i2) =
            f32x4::from_slice(simd, &c2[..4]).deinterleave(f32x4::from_slice(simd, &c2[4..8]));
        let (r3, i3) =
            f32x4::from_slice(simd, &c3[..4]).deinterleave(f32x4::from_slice(simd, &c3[4..8]));

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        f32x4::store_four_interleaved([a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i], dr);
        f32x4::store_four_interleaved([a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r], di);
    }
}

/// Pass 0 inverse Stockham Radix-4 SIMD reading from split-complex `(src_re, src_im)`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r4_pass0_split_inv_simd<S: Simd>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 4;
    let (sr0, rest) = src_re[..m].split_at(q);
    let (sr1, rest) = rest.split_at(q);
    let (sr2, sr3) = rest.split_at(q);
    let (si0, rest) = src_im[..m].split_at(q);
    let (si1, rest) = rest.split_at(q);
    let (si2, si3) = rest.split_at(q);

    for ((((r0_s, r1_s), (r2_s, r3_s)), ((i0_s, i1_s), (i2_s, i3_s))), (dr, di)) in sr0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sr1.as_chunks::<4>().0.iter())
        .zip(
            sr2.as_chunks::<4>()
                .0
                .iter()
                .zip(sr3.as_chunks::<4>().0.iter()),
        )
        .zip(
            si0.as_chunks::<4>()
                .0
                .iter()
                .zip(si1.as_chunks::<4>().0.iter())
                .zip(
                    si2.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(si3.as_chunks::<4>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<16>().0.iter_mut()),
        )
    {
        let r0 = f32x4::from_slice(simd, r0_s);
        let r1 = f32x4::from_slice(simd, r1_s);
        let r2 = f32x4::from_slice(simd, r2_s);
        let r3 = f32x4::from_slice(simd, r3_s);
        let i0 = f32x4::from_slice(simd, i0_s);
        let i1 = f32x4::from_slice(simd, i1_s);
        let i2 = f32x4::from_slice(simd, i2_s);
        let i3 = f32x4::from_slice(simd, i3_s);

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        f32x4::store_four_interleaved([a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i], dr);
        f32x4::store_four_interleaved([a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r], di);
    }
}
