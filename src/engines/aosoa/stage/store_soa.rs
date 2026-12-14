// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Split-complex Radix-4 store (`store_r4_soa`) and the `s in {4, 8}` final AoSoA-4 stage
//! shared by the final Stockham `(out_re, out_im)` kernels.

use super::super::lane4::{tw_s4, tw_s8};
use super::super::vec::{AosoaVec, Pkt, r4_bfly, rows};
use crate::simd::prelude::*;
use crate::split::lockstep4;

/// AoSoA-`W` cells of one final-stage butterfly: four input packets and the four `re` / `im`
/// output lanes.
pub(super) type Cell<'a, const W: usize> = (
    [&'a Pkt<W>; 4],
    [&'a mut [f32; W]; 4],
    [&'a mut [f32; W]; 4],
);

/// Walks the four input streams `q` and the output quarters `r` / `i` cell by cell; the shortest
/// stream ends the walk.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn cells<'a, const W: usize>(
    q: [&'a [f32]; 4],
    r: [&'a mut [f32]; 4],
    i: [&'a mut [f32]; 4],
) -> impl Iterator<Item = Cell<'a, W>> {
    lockstep4(q.map(|x| rows::<W, 2>(x).iter()))
        .zip(lockstep4(r.map(|x| x.as_chunks_mut::<W>().0.iter_mut())))
        .zip(lockstep4(i.map(|x| x.as_chunks_mut::<W>().0.iter_mut())))
        .map(|((q, r), i)| (q, r, i))
}

/// Radix-4 butterfly of one [`Cell`] with twiddles `[c1, s1, c2, s2, c3, s3]`, stored split-complex.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn store_r4_soa<I: Isa, V: AosoaVec<I, W>, const W: usize, const INV: bool>(
    isa: I,
    ([p0, p1, p2, p3], [or0, or1, or2, or3], [oi0, oi1, oi2, oi3]): Cell<'_, W>,
    tw: [V; 6],
) {
    let [c1, s1, c2, s2v, c3, s3] = tw;
    let (x0r, x0i) = V::ld_pkt(isa, p0);
    let (x1r, x1i) = V::ld_pkt(isa, p1);
    let (x2r, x2i) = V::ld_pkt(isa, p2);
    let (x3r, x3i) = V::ld_pkt(isa, p3);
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

/// Final AoSoA-4 stage for `s in {4, 8}`: one cell per twiddle packet.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn final_soa_small<I: Isa, const INV: bool>(
    isa: I,
    q: [&[f32]; 4],
    r: [&mut [f32]; 4],
    i: [&mut [f32]; 4],
    s: usize,
) {
    if s == 4 {
        store_cells::<I, INV>(isa, q, r, i, [tw_s4(isa)]);
    } else {
        store_cells::<I, INV>(isa, q, r, i, tw_s8(isa));
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn store_cells<I: Isa, const INV: bool>(
    isa: I,
    q: [&[f32]; 4],
    r: [&mut [f32]; 4],
    i: [&mut [f32]; 4],
    tws: impl IntoIterator<Item = [I::F32x4; 6]>,
) {
    for (tw, cell) in tws.into_iter().zip(cells::<4>(q, r, i)) {
        store_r4_soa::<I, I::F32x4, 4, INV>(isa, cell, tw);
    }
}
