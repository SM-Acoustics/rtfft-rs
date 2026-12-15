// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Wide SoA Stockham Radix-8 Pass-0 kernels (forward from time, inverse from split).

use super::store_eight_interleaved_f32x4;
use crate::simd::prelude::*;
use crate::tables::FRAC_1_SQRT_2_F32;

/// Pass 0 forward Stockham Radix-8 SIMD reading directly from interleaved `time_in[..2*m]`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r8_pass0_time_simd<I: Isa>(
    isa: I,
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q2 = m / 4; // 2 * (m / 8)
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, rest) = rest.split_at(q2);
    let (t3, rest) = rest.split_at(q2);
    let (t4, rest) = rest.split_at(q2);
    let (t5, rest) = rest.split_at(q2);
    let (t6, t7) = rest.split_at(q2);

    let c = I::F32x4::splat(isa, FRAC_1_SQRT_2_F32);
    for (((((c0, c1), (c2, c3)), ((c4, c5), (c6, c7))), (dr, di)),) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0.iter())
        .zip(
            t2.as_chunks::<8>()
                .0
                .iter()
                .zip(t3.as_chunks::<8>().0.iter()),
        )
        .zip(
            t4.as_chunks::<8>()
                .0
                .iter()
                .zip(t5.as_chunks::<8>().0.iter())
                .zip(
                    t6.as_chunks::<8>()
                        .0
                        .iter()
                        .zip(t7.as_chunks::<8>().0.iter()),
                ),
        )
        .zip(
            dst_re[..m]
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut()),
        )
        .map(|x| (x,))
    {
        let (r0, i0) =
            I::F32x4::from_slice(isa, &c0[..4]).deinterleave(I::F32x4::from_slice(isa, &c0[4..8]));
        let (r1, i1) =
            I::F32x4::from_slice(isa, &c1[..4]).deinterleave(I::F32x4::from_slice(isa, &c1[4..8]));
        let (r2, i2) =
            I::F32x4::from_slice(isa, &c2[..4]).deinterleave(I::F32x4::from_slice(isa, &c2[4..8]));
        let (r3, i3) =
            I::F32x4::from_slice(isa, &c3[..4]).deinterleave(I::F32x4::from_slice(isa, &c3[4..8]));
        let (r4, i4) =
            I::F32x4::from_slice(isa, &c4[..4]).deinterleave(I::F32x4::from_slice(isa, &c4[4..8]));
        let (r5, i5) =
            I::F32x4::from_slice(isa, &c5[..4]).deinterleave(I::F32x4::from_slice(isa, &c5[4..8]));
        let (r6, i6) =
            I::F32x4::from_slice(isa, &c6[..4]).deinterleave(I::F32x4::from_slice(isa, &c6[4..8]));
        let (r7, i7) =
            I::F32x4::from_slice(isa, &c7[..4]).deinterleave(I::F32x4::from_slice(isa, &c7[4..8]));

        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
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

        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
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
        let t2r = o2i;
        let t2i = -o2r;
        let t3r = (o3i - o3r) * c;
        let t3i = -(o3r + o3i) * c;

        store_eight_interleaved_f32x4::<I>(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + t2r,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - t2r,
                e3r - t3r,
            ],
            dr,
        );
        store_eight_interleaved_f32x4::<I>(
            [
                e0i + o0i,
                e1i + t1i,
                e2i + t2i,
                e3i + t3i,
                e0i - o0i,
                e1i - t1i,
                e2i - t2i,
                e3i - t3i,
            ],
            di,
        );
    }
}

/// Pass 0 inverse Stockham Radix-8 SIMD reading from split-complex `(src_re, src_im)`
/// using `as_chunks` for bounds-check elision.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn stockham_r8_pass0_split_inv_simd<I: Isa>(
    isa: I,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let (sr0, rest) = src_re[..m].split_at(q);
    let (sr1, rest) = rest.split_at(q);
    let (sr2, rest) = rest.split_at(q);
    let (sr3, rest) = rest.split_at(q);
    let (sr4, rest) = rest.split_at(q);
    let (sr5, rest) = rest.split_at(q);
    let (sr6, sr7) = rest.split_at(q);

    let (si0, rest) = src_im[..m].split_at(q);
    let (si1, rest) = rest.split_at(q);
    let (si2, rest) = rest.split_at(q);
    let (si3, rest) = rest.split_at(q);
    let (si4, rest) = rest.split_at(q);
    let (si5, rest) = rest.split_at(q);
    let (si6, si7) = rest.split_at(q);

    let c = I::F32x4::splat(isa, FRAC_1_SQRT_2_F32);
    let r_iter = sr0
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
            sr4.as_chunks::<4>()
                .0
                .iter()
                .zip(sr5.as_chunks::<4>().0.iter())
                .zip(
                    sr6.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(sr7.as_chunks::<4>().0.iter()),
                ),
        );
    let i_iter = si0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(si1.as_chunks::<4>().0.iter())
        .zip(
            si2.as_chunks::<4>()
                .0
                .iter()
                .zip(si3.as_chunks::<4>().0.iter()),
        )
        .zip(
            si4.as_chunks::<4>()
                .0
                .iter()
                .zip(si5.as_chunks::<4>().0.iter())
                .zip(
                    si6.as_chunks::<4>()
                        .0
                        .iter()
                        .zip(si7.as_chunks::<4>().0.iter()),
                ),
        );
    let d_iter = dst_re[..m]
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(dst_im[..m].as_chunks_mut::<32>().0.iter_mut());

    for (
        (
            (((r0_s, r1_s), (r2_s, r3_s)), ((r4_s, r5_s), (r6_s, r7_s))),
            (((i0_s, i1_s), (i2_s, i3_s)), ((i4_s, i5_s), (i6_s, i7_s))),
        ),
        (dr, di),
    ) in r_iter.zip(i_iter).zip(d_iter)
    {
        let r0 = I::F32x4::from_slice(isa, r0_s);
        let r1 = I::F32x4::from_slice(isa, r1_s);
        let r2 = I::F32x4::from_slice(isa, r2_s);
        let r3 = I::F32x4::from_slice(isa, r3_s);
        let r4 = I::F32x4::from_slice(isa, r4_s);
        let r5 = I::F32x4::from_slice(isa, r5_s);
        let r6 = I::F32x4::from_slice(isa, r6_s);
        let r7 = I::F32x4::from_slice(isa, r7_s);

        let i0 = I::F32x4::from_slice(isa, i0_s);
        let i1 = I::F32x4::from_slice(isa, i1_s);
        let i2 = I::F32x4::from_slice(isa, i2_s);
        let i3 = I::F32x4::from_slice(isa, i3_s);
        let i4 = I::F32x4::from_slice(isa, i4_s);
        let i5 = I::F32x4::from_slice(isa, i5_s);
        let i6 = I::F32x4::from_slice(isa, i6_s);
        let i7 = I::F32x4::from_slice(isa, i7_s);

        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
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

        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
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
        let t2r = -o2i;
        let t2i = o2r;
        let t3r = -(o3r + o3i) * c;
        let t3i = (o3r - o3i) * c;

        store_eight_interleaved_f32x4::<I>(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + t2r,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - t2r,
                e3r - t3r,
            ],
            dr,
        );
        store_eight_interleaved_f32x4::<I>(
            [
                e0i + o0i,
                e1i + t1i,
                e2i + t2i,
                e3i + t3i,
                e0i - o0i,
                e1i - t1i,
                e2i - t2i,
                e3i - t3i,
            ],
            di,
        );
    }
}
