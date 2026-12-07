// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! In-register `2x2` (`f64x2`), `4x4` (`f64x4`), and `8x8` (`f64x8`) SIMD micro-transposes and
//! fused Bailey Four-Step twiddle + transpose kernels in `f64`.

use crate::arch_policy::mul_diff;
use crate::two_table::twiddle_pow2_f64;
use fearless_simd::{Simd, f64x2, f64x4, f64x8, prelude::*};

const TILE_F64: usize = 16;

/// In-register `2 x 2` transpose via 2 `zip_low`/`zip_high` ops (Franchetti & Püschel, CC 2008).
#[inline(always)]
pub(crate) fn transpose_2x2_f64<S: Simd>(r: [f64x2<S>; 2]) -> [f64x2<S>; 2] {
    [r[0].zip_low(r[1]), r[0].zip_high(r[1])]
}

/// In-register `4 x 4` transpose via 8 `zip_low`/`zip_high` ops (Franchetti & Püschel, CC 2008).
#[inline(always)]
pub(crate) fn transpose_4x4_f64<S: Simd>(r: [f64x4<S>; 4]) -> [f64x4<S>; 4] {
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
#[inline(always)]
pub(crate) fn transpose_8x8_f64<S: Simd>(r: [f64x8<S>; 8]) -> [f64x8<S>; 8] {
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
pub(crate) fn transpose_tiled_f64_scalar(src: &[f64], dst: &mut [f64], rows: usize, cols: usize) {
    let mut r0 = 0;
    while r0 < rows {
        let r_end = (r0 + TILE_F64).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c_end = (c0 + TILE_F64).min(cols);
            for r in r0..r_end {
                let row = &src[r * cols..];
                for c in c0..c_end {
                    dst[c * rows + r] = row[c];
                }
            }
            c0 += TILE_F64;
        }
        r0 += TILE_F64;
    }
}

#[inline(always)]
fn transpose_4x4_strips_f64<S: Simd>(
    simd: S,
    src: &[f64],
    dst: &mut [f64],
    dims: (usize, usize),
    r_bounds: (usize, usize),
    c_bounds: (usize, usize),
) {
    let (rows, cols) = dims;
    let (r_start, r_end_lim) = r_bounds;
    let (c_start, c_end_lim) = c_bounds;
    let mut r0 = r_start;
    while r0 < r_end_lim {
        let r_end = (r0 + TILE_F64).min(r_end_lim);
        let mut c0 = c_start;
        while c0 < c_end_lim {
            let c_end = (c0 + TILE_F64).min(c_end_lim);
            let mut r = r0;
            while r < r_end {
                let mut c = c0;
                while c < c_end {
                    let b0 = f64x4::from_slice(simd, &src[r * cols + c..r * cols + c + 4]);
                    let b1 =
                        f64x4::from_slice(simd, &src[(r + 1) * cols + c..(r + 1) * cols + c + 4]);
                    let b2 =
                        f64x4::from_slice(simd, &src[(r + 2) * cols + c..(r + 2) * cols + c + 4]);
                    let b3 =
                        f64x4::from_slice(simd, &src[(r + 3) * cols + c..(r + 3) * cols + c + 4]);
                    let [t0, t1, t2, t3] = transpose_4x4_f64([b0, b1, b2, b3]);
                    t0.store_slice(&mut dst[c * rows + r..c * rows + r + 4]);
                    t1.store_slice(&mut dst[(c + 1) * rows + r..(c + 1) * rows + r + 4]);
                    t2.store_slice(&mut dst[(c + 2) * rows + r..(c + 2) * rows + r + 4]);
                    t3.store_slice(&mut dst[(c + 3) * rows + r..(c + 3) * rows + r + 4]);
                    c += 4;
                }
                r += 4;
            }
            c0 += TILE_F64;
        }
        r0 += TILE_F64;
    }
}

#[inline(always)]
fn transpose_2x2_strips_f64<S: Simd>(
    simd: S,
    src: &[f64],
    dst: &mut [f64],
    dims: (usize, usize),
    r_bounds: (usize, usize),
    c_bounds: (usize, usize),
) {
    let (rows, cols) = dims;
    let (r_start, r_end_lim) = r_bounds;
    let (c_start, c_end_lim) = c_bounds;
    let mut r0 = r_start;
    while r0 < r_end_lim {
        let r_end = (r0 + TILE_F64).min(r_end_lim);
        let mut c0 = c_start;
        while c0 < c_end_lim {
            let c_end = (c0 + TILE_F64).min(c_end_lim);
            let mut r = r0;
            while r < r_end {
                let mut c = c0;
                while c < c_end {
                    let b0 = f64x2::from_slice(simd, &src[r * cols + c..r * cols + c + 2]);
                    let b1 =
                        f64x2::from_slice(simd, &src[(r + 1) * cols + c..(r + 1) * cols + c + 2]);
                    let [t0, t1] = transpose_2x2_f64([b0, b1]);
                    t0.store_slice(&mut dst[c * rows + r..c * rows + r + 2]);
                    t1.store_slice(&mut dst[(c + 1) * rows + r..(c + 1) * rows + r + 2]);
                    c += 2;
                }
                r += 2;
            }
            c0 += TILE_F64;
        }
        r0 += TILE_F64;
    }
}

/// SIMD L1d-tiled transpose of an `rows x cols` matrix into `cols x rows` using `8x8` / `4x4` /
/// `2x2` in-register micro-transposes so at most one remainder row hits scalar code.
#[inline(always)]
pub(crate) fn transpose_tiled_f64<S: Simd>(
    simd: S,
    src: &[f64],
    dst: &mut [f64],
    rows: usize,
    cols: usize,
) {
    if rows == 1 {
        dst[..cols].copy_from_slice(&src[..cols]);
        return;
    }
    let lanes = S::f64s::LEN;
    let c2 = cols & !1;
    let r2 = if cols >= 2 { rows & !1 } else { 0 };
    let (r4, c4) = if lanes >= 4 && rows >= 4 && cols >= 4 {
        (rows & !3, cols & !3)
    } else {
        (0, 0)
    };

    if lanes >= 8 && rows >= 8 && cols >= 8 {
        let r8 = rows & !7;
        let c8 = cols & !7;
        let mut r0 = 0;
        while r0 < r8 {
            let r_end = (r0 + TILE_F64).min(r8);
            let mut c0 = 0;
            while c0 < c8 {
                let c_end = (c0 + TILE_F64).min(c8);
                let mut r = r0;
                while r < r_end {
                    let mut c = c0;
                    while c < c_end {
                        let blk = core::array::from_fn(|i| {
                            let off = (r + i) * cols + c;
                            f64x8::from_slice(simd, &src[off..off + 8])
                        });
                        let tr = transpose_8x8_f64(blk);
                        for (j, col) in tr.iter().enumerate() {
                            let off = (c + j) * rows + r;
                            col.store_slice(&mut dst[off..off + 8]);
                        }
                        c += 8;
                    }
                    r += 8;
                }
                c0 += TILE_F64;
            }
            r0 += TILE_F64;
        }
        transpose_4x4_strips_f64(simd, src, dst, (rows, cols), (0, r8), (c8, c4));
        transpose_4x4_strips_f64(simd, src, dst, (rows, cols), (r8, r4), (0, c4));
    } else if r4 >= 4 {
        transpose_4x4_strips_f64(simd, src, dst, (rows, cols), (0, r4), (0, c4));
    }

    transpose_2x2_strips_f64(simd, src, dst, (rows, cols), (0, r4), (c4, c2));
    transpose_2x2_strips_f64(simd, src, dst, (rows, cols), (r4, r2), (0, c2));

    for r in 0..r2 {
        for c in c2..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    for r in r2..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

/// Scalar fused Bailey Four-Step twiddle multiply `W_N^{± r*c}` + transpose (`rows x cols` ->
/// `cols x rows`) in L1d tiles.
pub(crate) fn transpose_twiddle_f64_scalar<const INV: bool>(
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    rows: usize,
    cols: usize,
) {
    let n = rows * cols;
    let mut r0 = 0;
    while r0 < rows {
        let r_end = (r0 + TILE_F64).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c_end = (c0 + TILE_F64).min(cols);
            for r in r0..r_end {
                let roff = r * cols;
                for c in c0..c_end {
                    let xr = src_re[roff + c];
                    let xi = src_im[roff + c];
                    let (wc, ws) = twiddle_pow2_f64(n, r * c);
                    let (yr, yi) = if INV {
                        (xr * wc - xi * ws, xr * ws + xi * wc)
                    } else {
                        (xr * wc + xi * ws, xi * wc - xr * ws)
                    };
                    dst_re[c * rows + r] = yr;
                    dst_im[c * rows + r] = yi;
                }
            }
            c0 += TILE_F64;
        }
        r0 += TILE_F64;
    }
}

macro_rules! twiddle_micro_f64 {
    ($simd:expr, $vec:ty, $w:expr, $tr_fn:ident, $inv:expr, $src_re:expr, $src_im:expr, $dst_re:expr, $dst_im:expr, $r:expr, $c:expr, $rows:expr, $cols:expr, $n:expr) => {{
        let mut br = [<$vec>::splat($simd, 0.0); $w];
        let mut bi = [<$vec>::splat($simd, 0.0); $w];
        for i in 0..$w {
            let row_idx = $r + i;
            let off = row_idx * $cols + $c;
            let xr = <$vec>::from_slice($simd, &$src_re[off..off + $w]);
            let xi = <$vec>::from_slice($simd, &$src_im[off..off + $w]);
            let mut wc_a = [0.0f64; $w];
            let mut ws_a = [0.0f64; $w];
            for j in 0..$w {
                let (wc, ws) = twiddle_pow2_f64($n, row_idx * ($c + j));
                wc_a[j] = wc;
                ws_a[j] = ws;
            }
            let wc = <$vec>::from_slice($simd, &wc_a);
            let ws = <$vec>::from_slice($simd, &ws_a);
            if $inv {
                br[i] = mul_diff!(xr, wc, xi, ws);
                bi[i] = xr.mul_add(ws, xi * wc);
            } else {
                br[i] = xr.mul_add(wc, xi * ws);
                bi[i] = mul_diff!(xi, wc, xr, ws);
            }
        }
        let tr = $tr_fn(br);
        let ti = $tr_fn(bi);
        for j in 0..$w {
            let off = ($c + j) * $rows + $r;
            tr[j].store_slice(&mut $dst_re[off..off + $w]);
            ti[j].store_slice(&mut $dst_im[off..off + $w]);
        }
    }};
}

/// SIMD fused Bailey Four-Step twiddle multiply `W_N^{± r*c}` + in-register `W x W` transpose
/// (`rows x cols` -> `cols x rows`, power-of-two `rows >= 8, cols >= 8`).
#[inline(always)]
pub(crate) fn transpose_twiddle_f64<S: Simd, const INV: bool>(
    simd: S,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    rows: usize,
    cols: usize,
) {
    let n = rows * cols;
    let lanes = S::f64s::LEN;
    let w = if lanes >= 8 && rows >= 8 && cols >= 8 {
        8
    } else if lanes >= 4 && rows >= 4 && cols >= 4 {
        4
    } else {
        2
    };
    let mut r0 = 0;
    while r0 < rows {
        let r_end = (r0 + TILE_F64).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c_end = (c0 + TILE_F64).min(cols);
            let mut r = r0;
            while r < r_end {
                let mut c = c0;
                while c < c_end {
                    match w {
                        8 => twiddle_micro_f64!(
                            simd,
                            f64x8<S>,
                            8,
                            transpose_8x8_f64,
                            INV,
                            src_re,
                            src_im,
                            dst_re,
                            dst_im,
                            r,
                            c,
                            rows,
                            cols,
                            n
                        ),
                        4 => twiddle_micro_f64!(
                            simd,
                            f64x4<S>,
                            4,
                            transpose_4x4_f64,
                            INV,
                            src_re,
                            src_im,
                            dst_re,
                            dst_im,
                            r,
                            c,
                            rows,
                            cols,
                            n
                        ),
                        _ => twiddle_micro_f64!(
                            simd,
                            f64x2<S>,
                            2,
                            transpose_2x2_f64,
                            INV,
                            src_re,
                            src_im,
                            dst_re,
                            dst_im,
                            r,
                            c,
                            rows,
                            cols,
                            n
                        ),
                    }
                    c += w;
                }
                r += w;
            }
            c0 += TILE_F64;
        }
        r0 += TILE_F64;
    }
}
