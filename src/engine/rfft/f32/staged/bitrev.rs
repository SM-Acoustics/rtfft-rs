// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Bit-reversal permutation and split-complex <-> interleaved time-domain pack/unpack helpers.

use fearless_simd::{Simd, prelude::*};

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn pack_time_bitrev(time_in: &[f32], re: &mut [f32], im: &mut [f32], m: usize) {
    let bitrev_shift = usize::BITS - m.trailing_zeros();
    let mut k = 0;
    while k < m {
        let br = k.reverse_bits() >> bitrev_shift;
        re[k] = time_in[2 * br];
        im[k] = time_in[2 * br + 1];
        k += 1;
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn bitrev_in_place(re: &mut [f32], im: &mut [f32], m: usize) {
    let bitrev_shift = usize::BITS - m.trailing_zeros();
    let mut i = 0;
    while i < m {
        let br = i.reverse_bits() >> bitrev_shift;
        if i < br {
            re.swap(i, br);
            im.swap(i, br);
        }
        i += 1;
    }
}

/// Vectorized split-complex -> interleaved real output unpacking (`time_out[2k] = re[k]`,
/// `time_out[2k+1] = im[k]`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn unpack_time_simd<S: Simd>(
    simd: S,
    re: &[f32],
    im: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let lanes = S::f32s::LEN;
    for ((r_s, i_s), out_s) in re[..m]
        .chunks_exact(lanes)
        .zip(im[..m].chunks_exact(lanes))
        .zip(time_out[..2 * m].chunks_exact_mut(2 * lanes))
    {
        let r = S::f32s::from_slice(simd, r_s);
        let i = S::f32s::from_slice(simd, i_s);
        let (lo, hi) = r.interleave(i);
        let (o0, o1) = out_s.split_at_mut(lanes);
        lo.store_slice(o0);
        hi.store_slice(o1);
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn unpack_time_scalar(re: &[f32], im: &[f32], time_out: &mut [f32], m: usize) {
    for ((&r, &i), dst) in re[..m]
        .iter()
        .zip(im[..m].iter())
        .zip(time_out[..2 * m].as_chunks_mut::<2>().0.iter_mut())
    {
        dst[0] = r;
        dst[1] = i;
    }
}
