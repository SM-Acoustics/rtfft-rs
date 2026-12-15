// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! In-register `4x4` (`f32x4`) and `8x8` (`f32x8`) SIMD micro-transposes and L1d-tiled matrix
//! transposition in `f32`.

use super::{block, copy_prefix, ld, mv, st, tiled_scalar, tiles};
use crate::simd::prelude::*;

const TILE_F32: usize = 32;

/// In-register `4 x 4` transpose via 8 `zip_low`/`zip_high` ops (Franchetti & Püschel, CC 2008).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn transpose_4x4_f32<I: Isa>(r: [I::F32x4; 4]) -> [I::F32x4; 4] {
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
pub(crate) fn transpose_8x8_f32<I: Isa>(r: [I::F32x8; 8]) -> [I::F32x8; 8] {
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
pub(crate) fn transpose_tiled_f32_scalar(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    if let Some(n) = rows.checked_mul(cols)
        && let (Some(src), Some(dst)) = (src.get(..n), dst.get_mut(..n))
    {
        let _ = tiled_scalar::<f32, TILE_F32>(src, dst, rows, cols);
    }
}

/// Rows `r4..rows` (fewer than four): `3 x 4` / `2 x 4` vector paths, then scalar columns.
#[cfg_attr(not(debug_assertions), inline(always))]
fn rem_rows<I: Isa>(
    isa: I,
    src: &[f32],
    dst: &mut [f32],
    (rows, cols): (usize, usize),
    r4: usize,
    c4: usize,
) -> Option<()> {
    let rem = rows - r4;
    if rem == 0 {
        return Some(());
    }
    if (rem == 3 || rem == 2) && c4 >= 4 {
        for c in (0..c4).step_by(4) {
            let ld = |i: usize| ld::<I, I::F32x4>(isa, src, (r4 + i) * cols + c);
            if rem == 3 {
                let x2 = ld(2)?;
                let t = transpose_4x4_f32::<I>([ld(0)?, ld(1)?, x2, x2]);
                if rows == 3 {
                    let off = c * 3;
                    let [t0, t1, t2, t3] = t;
                    st::<I, _>(t0, dst, off)?;
                    st::<I, _>(t1, dst, off + 3)?;
                    st::<I, _>(t2, dst, off + 6)?;
                    if c + 4 < c4 || c4 < cols {
                        st::<I, _>(t3, dst, off + 9)?;
                    } else {
                        let [a, b, d, _] = t3.to_array();
                        *dst.get_mut(off + 9..)?.first_chunk_mut::<3>()? = [a, b, d];
                    }
                } else {
                    for (j, col) in t.into_iter().enumerate() {
                        let [a, b, d, _] = col.to_array();
                        *dst.get_mut((c + j) * rows + r4..)?.first_chunk_mut::<3>()? = [a, b, d];
                    }
                }
            } else {
                let (x0, x1) = (ld(0)?, ld(1)?);
                let (u0, u1) = (x0.zip_low(x1), x0.zip_high(x1));
                if rows == 2 {
                    st::<I, _>(u0, dst, 2 * c)?;
                    st::<I, _>(u1, dst, 2 * c + 4)?;
                } else {
                    let [a0, a1, a2, a3] = u0.to_array();
                    let [b0, b1, b2, b3] = u1.to_array();
                    let pairs = [[a0, a1], [a2, a3], [b0, b1], [b2, b3]];
                    for (j, pair) in pairs.into_iter().enumerate() {
                        *dst.get_mut((c + j) * rows + r4..)?.first_chunk_mut::<2>()? = pair;
                    }
                }
            }
        }
        for r in r4..rows {
            for cc in c4..cols {
                mv(src, dst, (rows, cols), r, cc)?;
            }
        }
        return Some(());
    }
    for r in r4..rows {
        for c in 0..cols {
            mv(src, dst, (rows, cols), r, c)?;
        }
    }
    Some(())
}

/// SIMD L1d-tiled transpose of an `rows x cols` matrix into `cols x rows` using `8x8` / `4x4`
/// in-register micro-transposes plus vectorized `3 x 4` / `2 x 4` small-row handling.
///
/// Both buffers must hold `rows * cols` elements; shorter buffers are left untouched.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn transpose_tiled_f32<I: Isa>(
    isa: I,
    src: &[f32],
    dst: &mut [f32],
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
fn tiled<I: Isa>(isa: I, src: &[f32], dst: &mut [f32], rows: usize, cols: usize) -> Option<()> {
    if rows == 1 {
        copy_prefix(src, dst, cols);
        return Some(());
    }
    let dims = (rows, cols);
    let c4 = cols & !3;
    let r4 = if cols >= 4 { rows & !3 } else { 0 };
    let b8 = |dst: &mut [f32], r, c| {
        block::<I, I::F32x8, f32, 8>(isa, src, dst, dims, (r, c), transpose_8x8_f32::<I>)
    };
    let b4 = |dst: &mut [f32], r, c| {
        block::<I, I::F32x4, f32, 4>(isa, src, dst, dims, (r, c), transpose_4x4_f32::<I>)
    };
    if I::F32::LANES >= 8 && rows >= 8 && cols >= 8 {
        let (r8, c8) = (rows & !7, cols & !7);
        tiles::<TILE_F32, 8>((0, r8), (0, c8), |r, c| b8(dst, r, c))?;
        tiles::<TILE_F32, 4>((0, r8), (c8, c4), |r, c| b4(dst, r, c))?;
        tiles::<TILE_F32, 4>((r8, r4), (0, c4), |r, c| b4(dst, r, c))?;
    } else if r4 >= 4 {
        tiles::<TILE_F32, 4>((0, r4), (0, c4), |r, c| b4(dst, r, c))?;
    }
    for r in 0..r4 {
        for c in c4..cols {
            mv(src, dst, dims, r, c)?;
        }
    }
    rem_rows::<I>(isa, src, dst, dims, r4, c4)
}
