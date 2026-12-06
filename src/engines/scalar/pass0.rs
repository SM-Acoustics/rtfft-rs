// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Scalar Stockham Radix-4 and Radix-8 Pass-0 kernels (forward from time, inverse from split).

use crate::tables::FRAC_1_SQRT_2_F32;

/// Pass 0 forward Stockham Radix-4 reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(super) fn stockham_r4_pass0_time_scalar(
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 4;
    let q2 = 2 * q;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);

    for (((((c0, c1), c2), c3), dr), di) in t0
        .as_chunks::<2>()
        .0
        .iter()
        .zip(t1.as_chunks::<2>().0.iter())
        .zip(t2.as_chunks::<2>().0.iter())
        .zip(t3.as_chunks::<2>().0.iter())
        .zip(dst_re[..m].as_chunks_mut::<4>().0.iter_mut())
        .zip(dst_im[..m].as_chunks_mut::<4>().0.iter_mut())
    {
        let (r0, i0) = (c0[0], c0[1]);
        let (r1, i1) = (c1[0], c1[1]);
        let (r2, i2) = (c2[0], c2[1]);
        let (r3, i3) = (c3[0], c3[1]);

        let (a0r, a0i) = (r0 + r2, i0 + i2);
        let (a1r, a1i) = (r0 - r2, i0 - i2);
        let (a2r, a2i) = (r1 + r3, i1 + i3);
        let (a3r, a3i) = (r1 - r3, i1 - i3);

        dr[0] = a0r + a2r;
        di[0] = a0i + a2i;
        dr[1] = a1r + a3i;
        di[1] = a1i - a3r;
        dr[2] = a0r - a2r;
        di[2] = a0i - a2i;
        dr[3] = a1r - a3i;
        di[3] = a1i + a3r;
    }
}

/// Pass 0 inverse Stockham Radix-4 reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(super) fn stockham_r4_pass0_split_inv_scalar(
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

    for k in 0..q {
        let (r0, i0) = (sr0[k], si0[k]);
        let (r1, i1) = (sr1[k], si1[k]);
        let (r2, i2) = (sr2[k], si2[k]);
        let (r3, i3) = (sr3[k], si3[k]);

        let (a0r, a0i) = (r0 + r2, i0 + i2);
        let (a1r, a1i) = (r0 - r2, i0 - i2);
        let (a2r, a2i) = (r1 + r3, i1 + i3);
        let (a3r, a3i) = (r1 - r3, i1 - i3);

        let o = 4 * k;
        dst_re[o] = a0r + a2r;
        dst_im[o] = a0i + a2i;
        dst_re[o + 1] = a1r - a3i;
        dst_im[o + 1] = a1i + a3r;
        dst_re[o + 2] = a0r - a2r;
        dst_im[o + 2] = a0i - a2i;
        dst_re[o + 3] = a1r + a3i;
        dst_im[o + 3] = a1i - a3r;
    }
}

/// Pass 0 forward Stockham Radix-8 reading directly from interleaved `time_in[..2*m]`.
#[inline(always)]
pub(super) fn stockham_r8_pass0_time_scalar(
    time_in: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let c = FRAC_1_SQRT_2_F32;
    for k in 0..q {
        let idx = |r: usize| 2 * (k + r * q);
        let (r0, i0) = (time_in[idx(0)], time_in[idx(0) + 1]);
        let (r1, i1) = (time_in[idx(1)], time_in[idx(1) + 1]);
        let (r2, i2) = (time_in[idx(2)], time_in[idx(2) + 1]);
        let (r3, i3) = (time_in[idx(3)], time_in[idx(3) + 1]);
        let (r4, i4) = (time_in[idx(4)], time_in[idx(4) + 1]);
        let (r5, i5) = (time_in[idx(5)], time_in[idx(5) + 1]);
        let (r6, i6) = (time_in[idx(6)], time_in[idx(6) + 1]);
        let (r7, i7) = (time_in[idx(7)], time_in[idx(7) + 1]);

        let (a0r, a0i) = (r0 + r4, i0 + i4);
        let (a1r, a1i) = (r0 - r4, i0 - i4);
        let (a2r, a2i) = (r2 + r6, i2 + i6);
        let (a3r, a3i) = (r2 - r6, i2 - i6);
        let (e0r, e0i) = (a0r + a2r, a0i + a2i);
        let (e2r, e2i) = (a0r - a2r, a0i - a2i);
        let (e1r, e1i) = (a1r + a3i, a1i - a3r);
        let (e3r, e3i) = (a1r - a3i, a1i + a3r);

        let (b0r, b0i) = (r1 + r5, i1 + i5);
        let (b1r, b1i) = (r1 - r5, i1 - i5);
        let (b2r, b2i) = (r3 + r7, i3 + i7);
        let (b3r, b3i) = (r3 - r7, i3 - i7);
        let (o0r, o0i) = (b0r + b2r, b0i + b2i);
        let (o2r, o2i) = (b0r - b2r, b0i - b2i);
        let (o1r, o1i) = (b1r + b3i, b1i - b3r);
        let (o3r, o3i) = (b1r - b3i, b1i + b3r);

        let (t1r, t1i) = ((o1r + o1i) * c, (o1i - o1r) * c);
        let (t2r, t2i) = (o2i, -o2r);
        let (t3r, t3i) = ((o3i - o3r) * c, -(o3r + o3i) * c);

        let o = 8 * k;
        dst_re[o] = e0r + o0r;
        dst_im[o] = e0i + o0i;
        dst_re[o + 4] = e0r - o0r;
        dst_im[o + 4] = e0i - o0i;
        dst_re[o + 1] = e1r + t1r;
        dst_im[o + 1] = e1i + t1i;
        dst_re[o + 5] = e1r - t1r;
        dst_im[o + 5] = e1i - t1i;
        dst_re[o + 2] = e2r + t2r;
        dst_im[o + 2] = e2i + t2i;
        dst_re[o + 6] = e2r - t2r;
        dst_im[o + 6] = e2i - t2i;
        dst_re[o + 3] = e3r + t3r;
        dst_im[o + 3] = e3i + t3i;
        dst_re[o + 7] = e3r - t3r;
        dst_im[o + 7] = e3i - t3i;
    }
}

/// Pass 0 inverse Stockham Radix-8 reading from split-complex `(src_re, src_im)`.
#[inline(always)]
pub(super) fn stockham_r8_pass0_split_inv_scalar(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    m: usize,
) {
    let q = m / 8;
    let c = FRAC_1_SQRT_2_F32;
    for k in 0..q {
        let (r0, i0) = (src_re[k], src_im[k]);
        let (r1, i1) = (src_re[k + q], src_im[k + q]);
        let (r2, i2) = (src_re[k + 2 * q], src_im[k + 2 * q]);
        let (r3, i3) = (src_re[k + 3 * q], src_im[k + 3 * q]);
        let (r4, i4) = (src_re[k + 4 * q], src_im[k + 4 * q]);
        let (r5, i5) = (src_re[k + 5 * q], src_im[k + 5 * q]);
        let (r6, i6) = (src_re[k + 6 * q], src_im[k + 6 * q]);
        let (r7, i7) = (src_re[k + 7 * q], src_im[k + 7 * q]);

        let (a0r, a0i) = (r0 + r4, i0 + i4);
        let (a1r, a1i) = (r0 - r4, i0 - i4);
        let (a2r, a2i) = (r2 + r6, i2 + i6);
        let (a3r, a3i) = (r2 - r6, i2 - i6);
        let (e0r, e0i) = (a0r + a2r, a0i + a2i);
        let (e2r, e2i) = (a0r - a2r, a0i - a2i);
        let (e1r, e1i) = (a1r - a3i, a1i + a3r);
        let (e3r, e3i) = (a1r + a3i, a1i - a3r);

        let (b0r, b0i) = (r1 + r5, i1 + i5);
        let (b1r, b1i) = (r1 - r5, i1 - i5);
        let (b2r, b2i) = (r3 + r7, i3 + i7);
        let (b3r, b3i) = (r3 - r7, i3 - i7);
        let (o0r, o0i) = (b0r + b2r, b0i + b2i);
        let (o2r, o2i) = (b0r - b2r, b0i - b2i);
        let (o1r, o1i) = (b1r - b3i, b1i + b3r);
        let (o3r, o3i) = (b1r + b3i, b1i - b3r);

        let (t1r, t1i) = ((o1r - o1i) * c, (o1r + o1i) * c);
        let (t2r, t2i) = (-o2i, o2r);
        let (t3r, t3i) = (-(o3r + o3i) * c, (o3r - o3i) * c);

        let o = 8 * k;
        dst_re[o] = e0r + o0r;
        dst_im[o] = e0i + o0i;
        dst_re[o + 4] = e0r - o0r;
        dst_im[o + 4] = e0i - o0i;
        dst_re[o + 1] = e1r + t1r;
        dst_im[o + 1] = e1i + t1i;
        dst_re[o + 5] = e1r - t1r;
        dst_im[o + 5] = e1i - t1i;
        dst_re[o + 2] = e2r + t2r;
        dst_im[o + 2] = e2i + t2i;
        dst_re[o + 6] = e2r - t2r;
        dst_im[o + 6] = e2i - t2i;
        dst_re[o + 3] = e3r + t3r;
        dst_im[o + 3] = e3i + t3i;
        dst_re[o + 7] = e3r - t3r;
        dst_im[o + 7] = e3i - t3i;
    }
}
