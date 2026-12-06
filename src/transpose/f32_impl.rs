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

/// SIMD L1d-tiled transpose of an `rows x cols` matrix into `cols x rows` using `4x4` or `8x8`
/// in-register micro-transposes with scalar edge handling.
#[inline(always)]
pub(crate) fn transpose_tiled_f32<S: Simd>(
    simd: S,
    src: &[f32],
    dst: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let use_8 = S::f32s::LEN >= 8 && rows >= 8 && cols >= 8;
    let w = if use_8 { 8 } else { 4 };
    let r_vec = rows & !(w - 1);
    let c_vec = cols & !(w - 1);

    let mut r0 = 0;
    while r0 < r_vec {
        let r_end = (r0 + TILE_F32).min(r_vec);
        let mut c0 = 0;
        while c0 < c_vec {
            let c_end = (c0 + TILE_F32).min(c_vec);
            let mut r = r0;
            while r < r_end {
                let mut c = c0;
                while c < c_end {
                    if use_8 {
                        let block = core::array::from_fn(|i| {
                            let off = (r + i) * cols + c;
                            f32x8::from_slice(simd, &src[off..off + 8])
                        });
                        let tr = transpose_8x8_f32(block);
                        for (j, col) in tr.iter().enumerate() {
                            let off = (c + j) * rows + r;
                            col.store_slice(&mut dst[off..off + 8]);
                        }
                    } else {
                        let block = core::array::from_fn(|i| {
                            let off = (r + i) * cols + c;
                            f32x4::from_slice(simd, &src[off..off + 4])
                        });
                        let tr = transpose_4x4_f32(block);
                        for (j, col) in tr.iter().enumerate() {
                            let off = (c + j) * rows + r;
                            col.store_slice(&mut dst[off..off + 4]);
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

    // Remainder edges (when `rows` or `cols` is not a multiple of `w`).
    for r in 0..r_vec {
        for c in c_vec..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    for r in r_vec..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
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
