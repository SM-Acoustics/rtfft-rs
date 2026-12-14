// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! L1d-tiled matrix transposition with in-register SIMD `W x W` micro-transposes
//! (`zip_low`/`zip_high`, Franchetti & Püschel, CC 2008).

#[cfg(feature = "f32")]
mod f32_impl;
#[cfg(feature = "f64")]
mod f64_impl;

use crate::simd::prelude::*;

/// Loads one vector from `src[off..]`; `None` when fewer than `V::LANES` elements remain.
#[cfg_attr(not(debug_assertions), inline(always))]
fn ld<I: Isa, V: FloatVec<I>>(isa: I, src: &[V::Elem], off: usize) -> Option<V> {
    Some(V::split_load(isa, src.get(off..)?)?.0)
}

/// Stores one vector into `dst[off..]`; `None` when fewer than `V::LANES` elements remain.
#[cfg_attr(not(debug_assertions), inline(always))]
fn st<I: Isa, V: FloatVec<I>>(v: V, dst: &mut [V::Elem], off: usize) -> Option<()> {
    v.split_store(dst.get_mut(off..)?).ok().map(|_| ())
}

/// Moves element `(r, c)` of the `rows x cols` matrix `src` to `(c, r)` of `dst`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn mv<T: Copy>(
    src: &[T],
    dst: &mut [T],
    (rows, cols): (usize, usize),
    r: usize,
    c: usize,
) -> Option<()> {
    *dst.get_mut(c * rows + r)? = *src.get(r * cols + c)?;
    Some(())
}

/// Scalar tiled transpose shared by both precisions (`TILE x TILE` blocks, row-major walk).
#[cfg_attr(not(debug_assertions), inline(always))]
fn tiled_scalar<T: Copy, const TILE: usize>(
    src: &[T],
    dst: &mut [T],
    rows: usize,
    cols: usize,
) -> Option<()> {
    for r0 in (0..rows).step_by(TILE) {
        for c0 in (0..cols).step_by(TILE) {
            for r in r0..(r0 + TILE).min(rows) {
                for c in c0..(c0 + TILE).min(cols) {
                    mv(src, dst, (rows, cols), r, c)?;
                }
            }
        }
    }
    Some(())
}

/// Walks `[r_start, r_end) x [c_start, c_end)` in `TILE x TILE` tiles of `B x B` blocks.
#[cfg_attr(not(debug_assertions), inline(always))]
fn tiles<const TILE: usize, const B: usize>(
    (r_start, r_end): (usize, usize),
    (c_start, c_end): (usize, usize),
    mut block: impl FnMut(usize, usize) -> Option<()>,
) -> Option<()> {
    for r0 in (r_start..r_end).step_by(TILE) {
        for c0 in (c_start..c_end).step_by(TILE) {
            for r in (r0..(r0 + TILE).min(r_end)).step_by(B) {
                for c in (c0..(c0 + TILE).min(c_end)).step_by(B) {
                    block(r, c)?;
                }
            }
        }
    }
    Some(())
}

/// `B x B` in-register micro-transpose of the block at `(r, c)` with vector type `V`.
#[cfg_attr(not(debug_assertions), inline(always))]
fn block<I: Isa, V: FloatVec<I, Elem = T>, T: Copy + Default, const B: usize>(
    isa: I,
    src: &[T],
    dst: &mut [T],
    (rows, cols): (usize, usize),
    (r, c): (usize, usize),
    transpose: impl FnOnce([V; B]) -> [V; B],
) -> Option<()> {
    let mut blk = [V::splat(isa, T::default()); B];
    for (i, v) in blk.iter_mut().enumerate() {
        *v = ld::<I, V>(isa, src, (r + i) * cols + c)?;
    }
    for (j, col) in transpose(blk).into_iter().enumerate() {
        st::<I, V>(col, dst, (c + j) * rows + r)?;
    }
    Some(())
}

/// `rows == 1` (or `cols == 1`): the transpose is a copy of the first `len` elements.
#[cfg_attr(not(debug_assertions), inline(always))]
fn copy_prefix<T: Copy>(src: &[T], dst: &mut [T], len: usize) {
    for (d, s) in dst.iter_mut().zip(src).take(len) {
        *d = *s;
    }
}

#[cfg(feature = "f32")]
pub(crate) use f32_impl::{transpose_tiled_f32, transpose_tiled_f32_scalar};
#[cfg(feature = "f64")]
pub(crate) use f64_impl::{transpose_2x2_f64, transpose_tiled_f64, transpose_tiled_f64_scalar};

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;

    #[test]
    fn transpose_tiled_matches_scalar_all_edge_shapes() {
        crate::simd::for_each_isa!(|isa| {
            for rows in 1usize..=19 {
                for cols in 1usize..=35 {
                    let n = rows * cols;
                    #[cfg(feature = "f32")]
                    {
                        let src: std::vec::Vec<f32> =
                            (0..n).map(|i| (i as f32) * 0.25 - 3.0).collect();
                        let mut exp = vec![f32::NAN; n];
                        let mut got = vec![f32::NAN; n];
                        transpose_tiled_f32_scalar(&src, &mut exp, rows, cols);
                        transpose_tiled_f32(isa, &src, &mut got, rows, cols);
                        assert_eq!(got, exp, "f32 transpose mismatch at {rows}x{cols}");
                    }
                    #[cfg(feature = "f64")]
                    {
                        let src: std::vec::Vec<f64> =
                            (0..n).map(|i| (i as f64) * 0.25 - 3.0).collect();
                        let mut exp = vec![f64::NAN; n];
                        let mut got = vec![f64::NAN; n];
                        transpose_tiled_f64_scalar(&src, &mut exp, rows, cols);
                        transpose_tiled_f64(isa, &src, &mut got, rows, cols);
                        assert_eq!(got, exp, "f64 transpose mismatch at {rows}x{cols}");
                    }
                }
            }
        });
    }
}
