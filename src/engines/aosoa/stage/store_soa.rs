// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Split-complex Radix-4 store (`store_r4_soa`) and the `s in {4, 8}` final AoSoA-4 stage
//! shared by the final Stockham `(out_re, out_im)` kernels.

use super::super::lane4::{tw_s4, tw_s8};
use super::super::vec::{AosoaVec, Pkt, r4_bfly, rows};
use fearless_simd::{Simd, f32x4};

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn store_r4_soa<S: Simd, V: AosoaVec<S, W>, const W: usize, const INV: bool>(
    simd: S,
    p0: &Pkt<W>,
    p1: &Pkt<W>,
    p2: &Pkt<W>,
    p3: &Pkt<W>,
    or0: &mut [f32; W],
    or1: &mut [f32; W],
    or2: &mut [f32; W],
    or3: &mut [f32; W],
    oi0: &mut [f32; W],
    oi1: &mut [f32; W],
    oi2: &mut [f32; W],
    oi3: &mut [f32; W],
    tw: [V; 6],
) {
    let [c1, s1, c2, s2v, c3, s3] = tw;
    let (x0r, x0i) = V::ld_pkt(simd, p0);
    let (x1r, x1i) = V::ld_pkt(simd, p1);
    let (x2r, x2i) = V::ld_pkt(simd, p2);
    let (x3r, x3i) = V::ld_pkt(simd, p3);
    let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly!(
        x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, c1, s1, c2, s2v, c3, s3, INV
    );
    y0r.store_slice(or0);
    y1r.store_slice(or1);
    y2r.store_slice(or2);
    y3r.store_slice(or3);
    y0i.store_slice(oi0);
    y1i.store_slice(oi1);
    y2i.store_slice(oi2);
    y3i.store_slice(oi3);
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn final_soa_small<S: Simd, const INV: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    r0: &mut [f32],
    r1: &mut [f32],
    r2: &mut [f32],
    r3: &mut [f32],
    i0: &mut [f32],
    i1: &mut [f32],
    i2: &mut [f32],
    i3: &mut [f32],
    s: usize,
) {
    if s == 4 {
        store_r4_soa::<S, f32x4<S>, 4, INV>(
            simd,
            &rows::<4, 2>(q0)[0],
            &rows::<4, 2>(q1)[0],
            &rows::<4, 2>(q2)[0],
            &rows::<4, 2>(q3)[0],
            &mut r0.as_chunks_mut::<4>().0[0],
            &mut r1.as_chunks_mut::<4>().0[0],
            &mut r2.as_chunks_mut::<4>().0[0],
            &mut r3.as_chunks_mut::<4>().0[0],
            &mut i0.as_chunks_mut::<4>().0[0],
            &mut i1.as_chunks_mut::<4>().0[0],
            &mut i2.as_chunks_mut::<4>().0[0],
            &mut i3.as_chunks_mut::<4>().0[0],
            tw_s4(simd),
        );
        return;
    }

    for (idx, tw) in tw_s8(simd).into_iter().enumerate() {
        store_r4_soa::<S, f32x4<S>, 4, INV>(
            simd,
            &rows::<4, 2>(q0)[idx],
            &rows::<4, 2>(q1)[idx],
            &rows::<4, 2>(q2)[idx],
            &rows::<4, 2>(q3)[idx],
            &mut r0.as_chunks_mut::<4>().0[idx],
            &mut r1.as_chunks_mut::<4>().0[idx],
            &mut r2.as_chunks_mut::<4>().0[idx],
            &mut r3.as_chunks_mut::<4>().0[idx],
            &mut i0.as_chunks_mut::<4>().0[idx],
            &mut i1.as_chunks_mut::<4>().0[idx],
            &mut i2.as_chunks_mut::<4>().0[idx],
            &mut i3.as_chunks_mut::<4>().0[idx],
            tw,
        );
    }
}
