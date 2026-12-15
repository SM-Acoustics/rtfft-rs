// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Panic-free views for the strided kernels (Stockham passes, AoSoA stages, Four-Step columns).
//!
//! A radix-`K` pass reads `x[p], x[p + q], .., x[p + (K-1) q]`. Indexing that pattern leaves a
//! bounds check (and a panic edge) per load. These helpers cut the buffer once into `K` parts of
//! `q` elements and walk them in lockstep, so the hot loops carry no index at all. A buffer
//! shorter than `K * q` yields `None`; the public plans reject such buffers before any kernel
//! runs, so callers treat `None` as "nothing to do".

use core::iter::{Skip, StepBy};
use core::num::NonZero;
use core::slice::{Iter, IterMut};

/// `x[..K * len]` as `K` consecutive parts of `len` elements, or `None` when `x` is shorter or
/// `len == 0`.
#[inline(always)]
pub(crate) fn parts<T, const K: usize>(x: &[T], len: usize) -> Option<[&[T]; K]> {
    if len == 0 {
        return None;
    }
    let mut it = x.get(..len.checked_mul(K)?)?.chunks_exact(len);
    Some(core::array::from_fn(|_| it.next().unwrap_or_default()))
}

/// Mutable counterpart of [`parts`].
#[inline(always)]
pub(crate) fn parts_mut<T, const K: usize>(x: &mut [T], len: usize) -> Option<[&mut [T]; K]> {
    if len == 0 {
        return None;
    }
    let mut it = x.get_mut(..len.checked_mul(K)?)?.chunks_exact_mut(len);
    Some(core::array::from_fn(|_| it.next().unwrap_or_default()))
}

/// `x` in consecutive blocks of `len` elements; a short tail is dropped. Unlike
/// `chunks_exact`, there is no zero-size assertion to keep: `len` is non-zero by type.
#[inline(always)]
pub(crate) fn blocks<T>(mut x: &[T], len: NonZero<usize>) -> impl Iterator<Item = &[T]> {
    core::iter::from_fn(move || {
        let (head, tail) = x.split_at_checked(len.get())?;
        x = tail;
        Some(head)
    })
}

/// Mutable counterpart of [`blocks`].
#[inline(always)]
pub(crate) fn blocks_mut<T>(
    mut x: &mut [T],
    len: NonZero<usize>,
) -> impl Iterator<Item = &mut [T]> {
    core::iter::from_fn(move || {
        let (head, tail) = core::mem::take(&mut x).split_at_mut_checked(len.get())?;
        x = tail;
        Some(head)
    })
}

/// Lockstep walk over four parts: yields `[a[i], b[i], c[i], d[i]]`.
#[inline(always)]
pub(crate) fn zip4<'a, T: Copy>([a, b, c, d]: [&'a [T]; 4]) -> impl Iterator<Item = [T; 4]> + 'a {
    lockstep4([a, b, c, d].map(|x| x.iter().copied()))
}

/// Lockstep walk over four mutable parts: yields `[&mut a[i], &mut b[i], ..]`.
#[inline(always)]
pub(crate) fn zip4_mut<'a, T>(
    [a, b, c, d]: [&'a mut [T]; 4],
) -> impl Iterator<Item = [&'a mut T; 4]> + 'a {
    lockstep4([a, b, c, d].map(|x| x.iter_mut()))
}

/// Column `b` of a row-major matrix with `stride` cells per row: `x[b], x[b + stride], ..`.
#[inline(always)]
pub(crate) fn column<T>(x: &[T], b: usize, stride: NonZero<usize>) -> StepBy<Skip<Iter<'_, T>>> {
    x.iter().skip(b).step_by(stride.get())
}

/// Mutable counterpart of [`column`].
#[inline(always)]
pub(crate) fn column_mut<T>(
    x: &mut [T],
    b: usize,
    stride: NonZero<usize>,
) -> StepBy<Skip<IterMut<'_, T>>> {
    x.iter_mut().skip(b).step_by(stride.get())
}

/// Lockstep walk over four iterators of one type: yields `[a_i, b_i, c_i, d_i]`.
#[inline(always)]
pub(crate) fn lockstep4<It: Iterator>(
    [a, b, c, d]: [It; 4],
) -> impl Iterator<Item = [It::Item; 4]> {
    a.zip(b).zip(c).zip(d).map(|(((a, b), c), d)| [a, b, c, d])
}

/// Lockstep walk over eight iterators of one type.
#[inline(always)]
pub(crate) fn lockstep8<It: Iterator>(
    [x0, x1, x2, x3, x4, x5, x6, x7]: [It; 8],
) -> impl Iterator<Item = [It::Item; 8]> {
    lockstep4([x0, x1, x2, x3])
        .zip(lockstep4([x4, x5, x6, x7]))
        .map(|([a, b, c, d], [e, f, g, h])| [a, b, c, d, e, f, g, h])
}

/// Consecutive items of `it` four at a time; a short tail is dropped.
#[inline(always)]
pub(crate) fn group4<It: Iterator>(mut it: It) -> impl Iterator<Item = [It::Item; 4]> {
    core::iter::from_fn(move || Some([it.next()?, it.next()?, it.next()?, it.next()?]))
}

/// `(heads, tails)` of a [`split4`] / [`split4_mut`].
#[cfg(feature = "f32")]
pub(crate) type Halves<X> = (X, X);

/// `x[..K * len]` cut into `K` parts of `len` elements, each split in two halves of `len / 2`:
/// `(first halves, second halves)`. `None` when `x` is shorter or `len < 2`.
#[cfg(feature = "f32")]
#[inline(always)]
pub(crate) fn halved_parts<T, const K: usize>(x: &[T], len: usize) -> Option<Halves<[&[T]; K]>> {
    let half = len / 2;
    if half == 0 {
        return None;
    }
    let mut lo: [&[T]; K] = [&[]; K];
    let mut hi: [&[T]; K] = [&[]; K];
    for ((l, h), part) in lo.iter_mut().zip(hi.iter_mut()).zip(parts::<T, K>(x, len)?) {
        (*l, *h) = part.split_at_checked(half)?;
    }
    Some((lo, hi))
}

/// Splits each of four slices at `at`: `(heads, tails)`, or `None` when any is shorter.
#[cfg(feature = "f32")]
#[inline(always)]
pub(crate) fn split4<T>(x: [&[T]; 4], at: usize) -> Option<Halves<[&[T]; 4]>> {
    let [a, b, c, d] = x.map(|v| v.split_at_checked(at));
    let ((a0, a1), (b0, b1), (c0, c1), (d0, d1)) = (a?, b?, c?, d?);
    Some(([a0, b0, c0, d0], [a1, b1, c1, d1]))
}

/// Mutable counterpart of [`split4`].
#[cfg(feature = "f32")]
#[inline(always)]
pub(crate) fn split4_mut<T>(x: [&mut [T]; 4], at: usize) -> Option<Halves<[&mut [T]; 4]>> {
    let [a, b, c, d] = x.map(|v| v.split_at_mut_checked(at));
    let ((a0, a1), (b0, b1), (c0, c1), (d0, d1)) = (a?, b?, c?, d?);
    Some(([a0, b0, c0, d0], [a1, b1, c1, d1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_cut_exact_prefixes_and_reject_short_buffers() {
        let x = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(
            parts::<_, 4>(&x, 2),
            Some([&x[0..2], &x[2..4], &x[4..6], &x[6..8]])
        );
        assert_eq!(parts::<_, 4>(&x, 3), None);
        assert_eq!(parts::<_, 4>(&x, 0), None);
        assert_eq!(parts::<_, 2>(&x, usize::MAX), None);
    }

    #[test]
    fn zips_walk_in_lockstep() {
        let x: [u32; 16] = core::array::from_fn(|i| i as u32);
        let p = parts::<_, 4>(&x, 4).unwrap();
        let rows: [[u32; 4]; 4] = {
            let mut it = zip4(p);
            core::array::from_fn(|_| it.next().unwrap())
        };
        assert_eq!(rows[1], [1, 5, 9, 13]);
        let e = parts::<_, 8>(&x, 2).unwrap();
        assert_eq!(
            lockstep8(e.map(|p| p.iter().copied())).nth(1),
            Some([1, 3, 5, 7, 9, 11, 13, 15])
        );
        let mut y = [0u32; 8];
        for (i, [a, b, c, d]) in zip4_mut(parts_mut::<_, 4>(&mut y, 2).unwrap()).enumerate() {
            (*a, *b, *c, *d) = (i as u32, 10, 20, 30);
        }
        assert_eq!(y, [0, 1, 10, 10, 20, 20, 30, 30]);
    }

    #[test]
    fn columns_and_groups() {
        let x: [u32; 12] = core::array::from_fn(|i| i as u32);
        let three = NonZero::new(3).unwrap();
        let col: [u32; 4] = {
            let mut it = column(&x, 1, three).copied();
            core::array::from_fn(|_| it.next().unwrap())
        };
        assert_eq!(col, [1, 4, 7, 10]);
        assert_eq!(column(&x, 3, three).count(), 3);
        let g: [[u32; 4]; 3] = {
            let mut it = group4(x.iter().copied());
            core::array::from_fn(|_| it.next().unwrap())
        };
        assert_eq!(g[2], [8, 9, 10, 11]);
        assert_eq!(group4(x[..7].iter()).count(), 1);
        let mut y = [0u32; 6];
        for (i, v) in column_mut(&mut y, 1, NonZero::new(2).unwrap()).enumerate() {
            *v = i as u32 + 1;
        }
        assert_eq!(y, [0, 1, 0, 2, 0, 3]);
        let q = parts::<_, 4>(&x, 3).unwrap();
        assert_eq!(
            lockstep4(q.map(|p| p.iter().copied())).nth(2),
            Some([2, 5, 8, 11])
        );
    }

    #[test]
    fn blocks_drop_the_short_tail() {
        let x: [u32; 11] = core::array::from_fn(|i| i as u32);
        let four = NonZero::new(4).unwrap();
        let b: [&[u32]; 2] = {
            let mut it = blocks(&x, four);
            core::array::from_fn(|_| it.next().unwrap())
        };
        assert_eq!(b, [&[0, 1, 2, 3][..], &[4, 5, 6, 7][..]]);
        assert_eq!(blocks(&x, four).count(), 2);
        let mut y = [0u32; 9];
        for (i, blk) in blocks_mut(&mut y, four).enumerate() {
            blk.fill(i as u32 + 1);
        }
        assert_eq!(y, [1, 1, 1, 1, 2, 2, 2, 2, 0]);
    }
}
