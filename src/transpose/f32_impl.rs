// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! In-register `4x4` (`f32x4`) and `8x8` (`f32x8`) SIMD micro-transposes and fused
//! Bailey Four-Step twiddle + transpose kernels in `f32`.

use crate::arch_policy::mul_diff;
use crate::two_table::twiddle_pow2_f32;
use fearless_simd::{Simd, f32x4, f32x8, prelude::*};

const TILE_F32: usize = 32;

/// In-register `4 x 4` transpose via 8 `zip_low`/`zip_high` ops (Franchetti & Püschel, CC 2008).
#[inline(always)]
pub(crate) fn transpose_4x4_f32<S: Simd>(r: [f32x4<S>; 4]) -> [f32x4<S>; 4] {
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
pub(crate) fn transpose_8x8_f32<S: Simd>(r: [f32x8<S>; 8]) -> [f32x8<S>; 8] {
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
pub(crate) fn transpose_tiled_f32_scalar(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    let mut r0 = 0;
    while r0 < rows {
        let r_end = (r0 + TILE_F32).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c_end = (c0 + TILE_F32).min(cols);
            for r in r0..r_end {
                let row = &src[r * cols..];
                for c in c0..c_end {
                    dst[c * rows + r] = row[c];
                }
            }
            c0 += TILE_F32;
        }
        r0 += TILE_F32;
    }
}

#[inline(always)]
fn transpose_4x4_strips_f32<S: Simd>(
    simd: S,
    src: &[f32],
    dst: &mut [f32],
    dims: (usize, usize),
    r_bounds: (usize, usize),
    c_bounds: (usize, usize),
) {
    let (rows, cols) = dims;
    let (r_start, r_end_lim) = r_bounds;
    let (c_start, c_end_lim) = c_bounds;
    let mut r0 = r_start;
    while r0 < r_end_lim {
        let r_end = (r0 + TILE_F32).min(r_end_lim);
        let mut c0 = c_start;
        while c0 < c_end_lim {
            let c_end = (c0 + TILE_F32).min(c_end_lim);
            let mut r = r0;
            while r < r_end {
                let mut c = c0;
                while c < c_end {
                    let b0 = f32x4::from_slice(simd, &src[r * cols + c..r * cols + c + 4]);
                    let b1 =
                        f32x4::from_slice(simd, &src[(r + 1) * cols + c..(r + 1) * cols + c + 4]);
                    let b2 =
                        f32x4::from_slice(simd, &src[(r + 2) * cols + c..(r + 2) * cols + c + 4]);
                    let b3 =
                        f32x4::from_slice(simd, &src[(r + 3) * cols + c..(r + 3) * cols + c + 4]);
                    let [t0, t1, t2, t3] = transpose_4x4_f32([b0, b1, b2, b3]);
                    t0.store_slice(&mut dst[c * rows + r..c * rows + r + 4]);
                    t1.store_slice(&mut dst[(c + 1) * rows + r..(c + 1) * rows + r + 4]);
                    t2.store_slice(&mut dst[(c + 2) * rows + r..(c + 2) * rows + r + 4]);
                    t3.store_slice(&mut dst[(c + 3) * rows + r..(c + 3) * rows + r + 4]);
                    c += 4;
                }
                r += 4;
            }
            c0 += TILE_F32;
        }
        r0 += TILE_F32;
    }
}

#[inline(always)]
fn transpose_rem_rows_f32<S: Simd>(
    simd: S,
    src: &[f32],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
    r4: usize,
    c4: usize,
) {
    let rem = rows - r4;
    if rem == 0 {
        return;
    }
    if rem == 3 && c4 >= 4 {
        let s0 = &src[r4 * cols..];
        let s1 = &src[(r4 + 1) * cols..];
        let s2 = &src[(r4 + 2) * cols..];
        let mut c = 0;
        while c < c4 {
            let x0 = f32x4::from_slice(simd, &s0[c..c + 4]);
            let x1 = f32x4::from_slice(simd, &s1[c..c + 4]);
            let x2 = f32x4::from_slice(simd, &s2[c..c + 4]);
            let [t0, t1, t2, t3] = transpose_4x4_f32([x0, x1, x2, x2]);
            if rows == 3 {
                let off = c * 3;
                t0.store_slice(&mut dst[off..off + 4]);
                t1.store_slice(&mut dst[off + 3..off + 7]);
                t2.store_slice(&mut dst[off + 6..off + 10]);
                if c + 4 < c4 || c4 < cols {
                    t3.store_slice(&mut dst[off + 9..off + 13]);
                } else {
                    let mut a3 = [0.0f32; 4];
                    t3.store_slice(&mut a3);
                    dst[off + 9..off + 12].copy_from_slice(&a3[..3]);
                }
            } else {
                let mut a0 = [0.0f32; 4];
                let mut a1 = [0.0f32; 4];
                let mut a2 = [0.0f32; 4];
                let mut a3 = [0.0f32; 4];
                t0.store_slice(&mut a0);
                t1.store_slice(&mut a1);
                t2.store_slice(&mut a2);
                t3.store_slice(&mut a3);
                dst[c * rows + r4..c * rows + r4 + 3].copy_from_slice(&a0[..3]);
                dst[(c + 1) * rows + r4..(c + 1) * rows + r4 + 3].copy_from_slice(&a1[..3]);
                dst[(c + 2) * rows + r4..(c + 2) * rows + r4 + 3].copy_from_slice(&a2[..3]);
                dst[(c + 3) * rows + r4..(c + 3) * rows + r4 + 3].copy_from_slice(&a3[..3]);
            }
            c += 4;
        }
        for r in r4..rows {
            for cc in c4..cols {
                dst[cc * rows + r] = src[r * cols + cc];
            }
        }
        return;
    }
    if rem == 2 && c4 >= 4 {
        let s0 = &src[r4 * cols..];
        let s1 = &src[(r4 + 1) * cols..];
        let mut c = 0;
        while c < c4 {
            let x0 = f32x4::from_slice(simd, &s0[c..c + 4]);
            let x1 = f32x4::from_slice(simd, &s1[c..c + 4]);
            let u0 = x0.zip_low(x1);
            let u1 = x0.zip_high(x1);
            if rows == 2 {
                u0.store_slice(&mut dst[2 * c..2 * c + 4]);
                u1.store_slice(&mut dst[2 * c + 4..2 * c + 8]);
            } else {
                let mut a0 = [0.0f32; 4];
                let mut a1 = [0.0f32; 4];
                u0.store_slice(&mut a0);
                u1.store_slice(&mut a1);
                dst[c * rows + r4..c * rows + r4 + 2].copy_from_slice(&a0[0..2]);
                dst[(c + 1) * rows + r4..(c + 1) * rows + r4 + 2].copy_from_slice(&a0[2..4]);
                dst[(c + 2) * rows + r4..(c + 2) * rows + r4 + 2].copy_from_slice(&a1[0..2]);
                dst[(c + 3) * rows + r4..(c + 3) * rows + r4 + 2].copy_from_slice(&a1[2..4]);
            }
            c += 4;
        }
        for r in r4..rows {
            for cc in c4..cols {
                dst[cc * rows + r] = src[r * cols + cc];
            }
        }
        return;
    }
    for r in r4..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

/// SIMD L1d-tiled transpose of an `rows x cols` matrix into `cols x rows` using `8x8` / `4x4`
/// in-register micro-transposes plus vectorized `3 x 4` / `2 x 4` small-row handling.
#[inline(always)]
pub(crate) fn transpose_tiled_f32<S: Simd>(
    simd: S,
    src: &[f32],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    if rows == 1 {
        dst[..cols].copy_from_slice(&src[..cols]);
        return;
    }
    let c4 = cols & !3;
    let r4 = if cols >= 4 { rows & !3 } else { 0 };
    if S::f32s::LEN >= 8 && rows >= 8 && cols >= 8 {
        let r8 = rows & !7;
        let c8 = cols & !7;
        let mut r0 = 0;
        while r0 < r8 {
            let r_end = (r0 + TILE_F32).min(r8);
            let mut c0 = 0;
            while c0 < c8 {
                let c_end = (c0 + TILE_F32).min(c8);
                let mut r = r0;
                while r < r_end {
                    let mut c = c0;
                    while c < c_end {
                        let block = core::array::from_fn(|i| {
                            let off = (r + i) * cols + c;
                            f32x8::from_slice(simd, &src[off..off + 8])
                        });
                        let tr = transpose_8x8_f32(block);
                        for (j, col) in tr.iter().enumerate() {
                            let off = (c + j) * rows + r;
                            col.store_slice(&mut dst[off..off + 8]);
                        }
                        c += 8;
                    }
                    r += 8;
                }
                c0 += TILE_F32;
            }
            r0 += TILE_F32;
        }
        transpose_4x4_strips_f32(simd, src, dst, (rows, cols), (0, r8), (c8, c4));
        transpose_4x4_strips_f32(simd, src, dst, (rows, cols), (r8, r4), (0, c4));
    } else if r4 >= 4 {
        transpose_4x4_strips_f32(simd, src, dst, (rows, cols), (0, r4), (0, c4));
    }

    for r in 0..r4 {
        for c in c4..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    transpose_rem_rows_f32(simd, src, dst, rows, cols, r4, c4);
}

/// Scalar fused Bailey Four-Step twiddle multiply `W_N^{± r*c}` + transpose (`rows x cols` ->
/// `cols x rows`) in L1d tiles.
pub(crate) fn transpose_twiddle_f32_scalar<const INV: bool>(
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let n = rows * cols;
    let mut r0 = 0;
    while r0 < rows {
        let r_end = (r0 + TILE_F32).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c_end = (c0 + TILE_F32).min(cols);
            for r in r0..r_end {
                let roff = r * cols;
                for c in c0..c_end {
                    let xr = src_re[roff + c];
                    let xi = src_im[roff + c];
                    let (wc, ws) = twiddle_pow2_f32(n, r * c);
                    let (yr, yi) = if INV {
                        (xr * wc - xi * ws, xr * ws + xi * wc)
                    } else {
                        (xr * wc + xi * ws, xi * wc - xr * ws)
                    };
                    dst_re[c * rows + r] = yr;
                    dst_im[c * rows + r] = yi;
                }
            }
            c0 += TILE_F32;
        }
        r0 += TILE_F32;
    }
}

/// SIMD fused Bailey Four-Step twiddle multiply `W_N^{± r*c}` + in-register `4x4`/`8x8` transpose
/// (`rows x cols` -> `cols x rows`, power-of-two `rows >= 8, cols >= 8`).
#[inline(always)]
pub(crate) fn transpose_twiddle_f32<S: Simd, const INV: bool>(
    simd: S,
    src_re: &[f32],
    src_im: &[f32],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let n = rows * cols;
    let use_8 = S::f32s::LEN >= 8 && rows >= 8 && cols >= 8;
    let w = if use_8 { 8 } else { 4 };
    let mut r0 = 0;
    while r0 < rows {
        let r_end = (r0 + TILE_F32).min(rows);
        let mut c0 = 0;
        while c0 < cols {
            let c_end = (c0 + TILE_F32).min(cols);
            let mut r = r0;
            while r < r_end {
                let mut c = c0;
                while c < c_end {
                    if use_8 {
                        let mut br = [f32x8::splat(simd, 0.0); 8];
                        let mut bi = [f32x8::splat(simd, 0.0); 8];
                        for i in 0..8 {
                            let row_idx = r + i;
                            let off = row_idx * cols + c;
                            let xr = f32x8::from_slice(simd, &src_re[off..off + 8]);
                            let xi = f32x8::from_slice(simd, &src_im[off..off + 8]);
                            let mut wc_a = [0.0f32; 8];
                            let mut ws_a = [0.0f32; 8];
                            for j in 0..8 {
                                let (wc, ws) = twiddle_pow2_f32(n, row_idx * (c + j));
                                wc_a[j] = wc;
                                ws_a[j] = ws;
                            }
                            let wc = f32x8::from_slice(simd, &wc_a);
                            let ws = f32x8::from_slice(simd, &ws_a);
                            if INV {
                                br[i] = mul_diff!(xr, wc, xi, ws);
                                bi[i] = xr.mul_add(ws, xi * wc);
                            } else {
                                br[i] = xr.mul_add(wc, xi * ws);
                                bi[i] = mul_diff!(xi, wc, xr, ws);
                            }
                        }
                        let tr = transpose_8x8_f32(br);
                        let ti = transpose_8x8_f32(bi);
                        for j in 0..8 {
                            let off = (c + j) * rows + r;
                            tr[j].store_slice(&mut dst_re[off..off + 8]);
                            ti[j].store_slice(&mut dst_im[off..off + 8]);
                        }
                    } else {
                        let mut br = [f32x4::splat(simd, 0.0); 4];
                        let mut bi = [f32x4::splat(simd, 0.0); 4];
                        for i in 0..4 {
                            let row_idx = r + i;
                            let off = row_idx * cols + c;
                            let xr = f32x4::from_slice(simd, &src_re[off..off + 4]);
                            let xi = f32x4::from_slice(simd, &src_im[off..off + 4]);
                            let mut wc_a = [0.0f32; 4];
                            let mut ws_a = [0.0f32; 4];
                            for j in 0..4 {
                                let (wc, ws) = twiddle_pow2_f32(n, row_idx * (c + j));
                                wc_a[j] = wc;
                                ws_a[j] = ws;
                            }
                            let wc = f32x4::from_slice(simd, &wc_a);
                            let ws = f32x4::from_slice(simd, &ws_a);
                            if INV {
                                br[i] = mul_diff!(xr, wc, xi, ws);
                                bi[i] = xr.mul_add(ws, xi * wc);
                            } else {
                                br[i] = xr.mul_add(wc, xi * ws);
                                bi[i] = mul_diff!(xi, wc, xr, ws);
                            }
                        }
                        let tr = transpose_4x4_f32(br);
                        let ti = transpose_4x4_f32(bi);
                        for j in 0..4 {
                            let off = (c + j) * rows + r;
                            tr[j].store_slice(&mut dst_re[off..off + 4]);
                            ti[j].store_slice(&mut dst_im[off..off + 4]);
                        }
                    }
                    c += w;
                }
                r += w;
            }
            c0 += TILE_F32;
        }
        r0 += TILE_F32;
    }
}
