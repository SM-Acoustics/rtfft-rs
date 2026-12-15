// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! In-register `2x2` (`f64x2`), `4x4` (`f64x4`), and `8x8` (`f64x8`) SIMD micro-transposes and
//! L1d-tiled matrix transposition in `f64`.

use super::{block, copy_prefix, mv, tiled_scalar, tiles};
use crate::simd::prelude::*;

const TILE_F64: usize = 16;

/// In-register `2 x 2` transpose via 2 `zip_low`/`zip_high` ops (Franchetti & Püschel, CC 2008).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn transpose_2x2_f64<I: Isa>(r: [I::F64x2; 2]) -> [I::F64x2; 2] {
    [r[0].zip_low(r[1]), r[0].zip_high(r[1])]
}

/// In-register `4 x 4` transpose via 8 `zip_low`/`zip_high` ops (Franchetti & Püschel, CC 2008).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn transpose_4x4_f64<I: Isa>(r: [I::F64x4; 4]) -> [I::F64x4; 4] {
    let u0 = r[0].zip_low(r[2]);
    let u1 = r[0].zip_high(r[2]);
    let u2 = r[1].zip_low(r[3]);
    let u3 = r[1].zip_high(r[3]);
    [
        u0.zip_low(u2),
        u0.zip_high(u2),
        u1.zip_low(u3),
        u1.zip_high(u3),
    ]
}

/// In-register `8 x 8` transpose via 24 `zip_low`/`zip_high` ops (Franchetti & Püschel, CC 2008).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn transpose_8x8_f64<I: Isa>(r: [I::F64x8; 8]) -> [I::F64x8; 8] {
    let a0 = r[0].zip_low(r[4]);
    let a1 = r[0].zip_high(r[4]);
    let a2 = r[1].zip_low(r[5]);
    let a3 = r[1].zip_high(r[5]);
    let a4 = r[2].zip_low(r[6]);
    let a5 = r[2].zip_high(r[6]);
    let a6 = r[3].zip_low(r[7]);
    let a7 = r[3].zip_high(r[7]);

    let b0 = a0.zip_low(a4);
    let b1 = a0.zip_high(a4);
    let b2 = a1.zip_low(a5);
    let b3 = a1.zip_high(a5);
    let b4 = a2.zip_low(a6);
    let b5 = a2.zip_high(a6);
    let b6 = a3.zip_low(a7);
    let b7 = a3.zip_high(a7);

    [
        b0.zip_low(b4),
        b0.zip_high(b4),
        b1.zip_low(b5),
        b1.zip_high(b5),
        b2.zip_low(b6),
        b2.zip_high(b6),
        b3.zip_low(b7),
        b3.zip_high(b7),
    ]
}

/// Scalar L1d-tiled transpose of an `rows x cols` matrix into `cols x rows`.
///
/// Both buffers must hold `rows * cols` elements; shorter buffers are left untouched.
pub(crate) fn transpose_tiled_f64_scalar(src: &[f64], dst: &mut [f64], rows: usize, cols: usize) {
    if let Some(n) = rows.checked_mul(cols)
        && let (Some(src), Some(dst)) = (src.get(..n), dst.get_mut(..n))
    {
        let _ = tiled_scalar::<f64, TILE_F64>(src, dst, rows, cols);
    }
}

/// SIMD L1d-tiled transpose of an `rows x cols` matrix into `cols x rows` using `8x8` / `4x4` /
/// `2x2` in-register micro-transposes so at most one remainder row hits scalar code.
///
/// Both buffers must hold `rows * cols` elements; shorter buffers are left untouched.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn transpose_tiled_f64<I: Isa>(
    isa: I,
    src: &[f64],
    dst: &mut [f64],
    rows: usize,
    cols: usize,
) {
    if let Some(n) = rows.checked_mul(cols)
        && let (Some(src), Some(dst)) = (src.get(..n), dst.get_mut(..n))
    {
        let _ = tiled::<I>(isa, src, dst, rows, cols);
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn tiled<I: Isa>(isa: I, src: &[f64], dst: &mut [f64], rows: usize, cols: usize) -> Option<()> {
    if rows == 1 {
        copy_prefix(src, dst, cols);
        return Some(());
    }
    let dims = (rows, cols);
    let lanes = I::F64::LANES;
    let c2 = cols & !1;
    let r2 = if cols >= 2 { rows & !1 } else { 0 };
    let (r4, c4) = if lanes >= 4 && rows >= 4 && cols >= 4 {
        (rows & !3, cols & !3)
    } else {
        (0, 0)
    };
    let b8 = |dst: &mut [f64], r, c| {
        block::<I, I::F64x8, f64, 8>(isa, src, dst, dims, (r, c), transpose_8x8_f64::<I>)
    };
    let b4 = |dst: &mut [f64], r, c| {
        block::<I, I::F64x4, f64, 4>(isa, src, dst, dims, (r, c), transpose_4x4_f64::<I>)
    };
    let b2 = |dst: &mut [f64], r, c| {
        block::<I, I::F64x2, f64, 2>(isa, src, dst, dims, (r, c), transpose_2x2_f64::<I>)
    };

    if lanes >= 8 && rows >= 8 && cols >= 8 {
        let (r8, c8) = (rows & !7, cols & !7);
        tiles::<TILE_F64, 8>((0, r8), (0, c8), |r, c| b8(dst, r, c))?;
        tiles::<TILE_F64, 4>((0, r8), (c8, c4), |r, c| b4(dst, r, c))?;
        tiles::<TILE_F64, 4>((r8, r4), (0, c4), |r, c| b4(dst, r, c))?;
    } else if r4 >= 4 {
        tiles::<TILE_F64, 4>((0, r4), (0, c4), |r, c| b4(dst, r, c))?;
    }
    tiles::<TILE_F64, 2>((0, r4), (c4, c2), |r, c| b2(dst, r, c))?;
    tiles::<TILE_F64, 2>((r4, r2), (0, c2), |r, c| b2(dst, r, c))?;

    for r in 0..r2 {
        for c in c2..cols {
            mv(src, dst, dims, r, c)?;
        }
    }
    for r in r2..rows {
        for c in 0..cols {
            mv(src, dst, dims, r, c)?;
        }
    }
    Some(())
}
