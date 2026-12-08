// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` (`f64x2` / `f64x4` / `f64x8`) vector abstraction, Radix-4 butterfly, twiddle loader,
//! and fused `pass0 -> AoSoA-W` kernels for `f64_fft`.

use crate::dsp::two_table::FRAC_1_SQRT_2_F64;
#[cfg(feature = "compact-fft-rom")]
use crate::dsp::two_table::twiddle_pow2_f64;
use fearless_simd::{Simd, f64x2, f64x4, f64x8, prelude::*};

/// AoSoA-`W` vector operations in `f64` (`W in {2, 4, 8}`).
pub(super) trait F64Vec<S: Simd, const W: usize>:
    Copy
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Neg<Output = Self>
{
    fn ld(simd: S, src: &[f64]) -> Self;
    fn st(self, dst: &mut [f64]);
    fn fmadd(self, a: Self, b: Self) -> Self;
    fn fmsub(self, a: Self, b: Self) -> Self;
    fn ld_pkt(simd: S, pkt: &[f64]) -> (Self, Self) {
        (Self::ld(simd, &pkt[..W]), Self::ld(simd, &pkt[W..2 * W]))
    }
    fn st_pkt(re: Self, im: Self, pkt: &mut [f64]) {
        re.st(&mut pkt[..W]);
        im.st(&mut pkt[W..2 * W]);
    }
}

macro_rules! impl_f64_vec {
    ($ty:ident, $w:expr) => {
        impl<S: Simd> F64Vec<S, $w> for $ty<S> {
            #[cfg_attr(not(debug_assertions), inline(always))]
            fn ld(simd: S, src: &[f64]) -> Self {
                Self::from_slice(simd, &src[..$w])
            }
            #[cfg_attr(not(debug_assertions), inline(always))]
            fn st(self, dst: &mut [f64]) {
                self.store_slice(&mut dst[..$w]);
            }
            #[cfg_attr(not(debug_assertions), inline(always))]
            fn fmadd(self, a: Self, b: Self) -> Self {
                self.mul_add(a, b)
            }
            #[cfg_attr(not(debug_assertions), inline(always))]
            fn fmsub(self, a: Self, b: Self) -> Self {
                self.mul_sub(a, b)
            }
        }
    };
}

impl_f64_vec!(f64x2, 2);
impl_f64_vec!(f64x4, 4);
impl_f64_vec!(f64x8, 8);

#[cfg_attr(not(debug_assertions), inline(always))]
fn dft4_f64<const INV: bool>(
    xr: [f64; 4],
    xi: [f64; 4],
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let (a0r, a0i) = (xr[0] + xr[2], xi[0] + xi[2]);
    let (a1r, a1i) = (xr[0] - xr[2], xi[0] - xi[2]);
    let (a2r, a2i) = (xr[1] + xr[3], xi[1] + xi[3]);
    let (a3r, a3i) = (xr[1] - xr[3], xi[1] - xi[3]);
    if INV {
        (
            a0r + a2r,
            a0i + a2i,
            a1r - a3i,
            a1i + a3r,
            a0r - a2r,
            a0i - a2i,
            a1r + a3i,
            a1i - a3r,
        )
    } else {
        (
            a0r + a2r,
            a0i + a2i,
            a1r + a3i,
            a1i - a3r,
            a0r - a2r,
            a0i - a2i,
            a1r - a3i,
            a1i + a3r,
        )
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn write_r4_aosoa<const W: usize>(dst: &mut [f64; 8], yr: [f64; 4], yi: [f64; 4]) {
    if W == 4 {
        dst[0..4].copy_from_slice(&yr);
        dst[4..8].copy_from_slice(&yi);
    } else {
        dst[0] = yr[0];
        dst[1] = yr[1];
        dst[2] = yi[0];
        dst[3] = yi[1];
        dst[4] = yr[2];
        dst[5] = yr[3];
        dst[6] = yi[2];
        dst[7] = yi[3];
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn write_r8_aosoa<const W: usize>(dst: &mut [f64; 16], yr: [f64; 8], yi: [f64; 8]) {
    if W == 8 {
        dst[0..8].copy_from_slice(&yr);
        dst[8..16].copy_from_slice(&yi);
    } else if W == 4 {
        dst[0..4].copy_from_slice(&yr[0..4]);
        dst[4..8].copy_from_slice(&yi[0..4]);
        dst[8..12].copy_from_slice(&yr[4..8]);
        dst[12..16].copy_from_slice(&yi[4..8]);
    } else {
        for g in 0..4 {
            let o = g * 4;
            dst[o] = yr[2 * g];
            dst[o + 1] = yr[2 * g + 1];
            dst[o + 2] = yi[2 * g];
            dst[o + 3] = yi[2 * g + 1];
        }
    }
}

/// Fused Radix-4 pass-0 directly from SoA `(in_re, in_im)` into two-half `AoSoA<W>` (`W in {2, 4}`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn pass0_r4_to_aosoa_f64<const W: usize, const INV: bool>(
    in_re: &[f64],
    in_im: &[f64],
    dst_lo: &mut [f64],
    dst_hi: &mut [f64],
    n: usize,
    scale: f64,
) {
    let q = n >> 2;
    let half_q = q >> 1;
    let (r0, rest) = in_re[..n].split_at(q);
    let (r1, rest) = rest.split_at(q);
    let (r2, r3) = rest.split_at(q);
    let (i0, rest) = in_im[..n].split_at(q);
    let (i1, rest) = rest.split_at(q);
    let (i2, i3) = rest.split_at(q);

    for half in 0..2 {
        let off = half * half_q;
        let dst = if half == 0 {
            &mut dst_lo[..n]
        } else {
            &mut dst_hi[..n]
        };
        let (chunks, _) = dst.as_chunks_mut::<8>();
        for (p_rel, out) in chunks.iter_mut().take(half_q).enumerate() {
            let p = off + p_rel;
            let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = dft4_f64::<INV>(
                [r0[p] * scale, r1[p] * scale, r2[p] * scale, r3[p] * scale],
                [i0[p] * scale, i1[p] * scale, i2[p] * scale, i3[p] * scale],
            );
            write_r4_aosoa::<W>(out, [y0r, y1r, y2r, y3r], [y0i, y1i, y2i, y3i]);
        }
    }
}

/// Fused Radix-8 pass-0 directly from SoA `(in_re, in_im)` into two-half `AoSoA<W>` (`W in {2, 4, 8}`).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn pass0_r8_to_aosoa_f64<const W: usize, const INV: bool>(
    in_re: &[f64],
    in_im: &[f64],
    dst_lo: &mut [f64],
    dst_hi: &mut [f64],
    n: usize,
    scale: f64,
) {
    let q = n >> 3;
    let half_q = q >> 1;
    let c = FRAC_1_SQRT_2_F64;
    let (r0, rest) = in_re[..n].split_at(q);
    let (r1, rest) = rest.split_at(q);
    let (r2, rest) = rest.split_at(q);
    let (r3, rest) = rest.split_at(q);
    let (r4, rest) = rest.split_at(q);
    let (r5, rest) = rest.split_at(q);
    let (r6, r7) = rest.split_at(q);
    let (i0, rest) = in_im[..n].split_at(q);
    let (i1, rest) = rest.split_at(q);
    let (i2, rest) = rest.split_at(q);
    let (i3, rest) = rest.split_at(q);
    let (i4, rest) = rest.split_at(q);
    let (i5, rest) = rest.split_at(q);
    let (i6, i7) = rest.split_at(q);

    for half in 0..2 {
        let off = half * half_q;
        let dst = if half == 0 {
            &mut dst_lo[..n]
        } else {
            &mut dst_hi[..n]
        };
        let (chunks, _) = dst.as_chunks_mut::<16>();
        for (p_rel, out) in chunks.iter_mut().take(half_q).enumerate() {
            let p = off + p_rel;
            let (e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i) = dft4_f64::<INV>(
                [r0[p] * scale, r2[p] * scale, r4[p] * scale, r6[p] * scale],
                [i0[p] * scale, i2[p] * scale, i4[p] * scale, i6[p] * scale],
            );
            let (o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i) = dft4_f64::<INV>(
                [r1[p] * scale, r3[p] * scale, r5[p] * scale, r7[p] * scale],
                [i1[p] * scale, i3[p] * scale, i5[p] * scale, i7[p] * scale],
            );
            let (t1r, t1i, t2r, t2i, t3r, t3i) = if INV {
                (
                    (o1r - o1i) * c,
                    (o1r + o1i) * c,
                    -o2i,
                    o2r,
                    -(o3r + o3i) * c,
                    (o3r - o3i) * c,
                )
            } else {
                (
                    (o1r + o1i) * c,
                    (o1i - o1r) * c,
                    o2i,
                    -o2r,
                    (o3i - o3r) * c,
                    -(o3r + o3i) * c,
                )
            };
            write_r8_aosoa::<W>(
                out,
                [
                    e0r + o0r,
                    e1r + t1r,
                    e2r + t2r,
                    e3r + t3r,
                    e0r - o0r,
                    e1r - t1r,
                    e2r - t2r,
                    e3r - t3r,
                ],
                [
                    e0i + o0i,
                    e1i + t1i,
                    e2i + t2i,
                    e3i + t3i,
                    e0i - o0i,
                    e1i - t1i,
                    e2i - t2i,
                    e3i - t3i,
                ],
            );
        }
    }
}

/// Radix-4 twiddles `[c1, s1, c2, s2, c3, s3]` of stage `span = 4 s` for `k = 0, W, 2 W, ..`
/// (`s >= W`): contiguous per-stage ROM rows (default), or two-table products (`compact-fft-rom`).
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r4_tw_iter<S: Simd, V: F64Vec<S, W>, const W: usize>(
    simd: S,
    span: usize,
) -> impl Iterator<Item = [V; 6]> {
    let [c1, s1, c2, s2, c3, s3] = crate::dsp::tables::r4_f64::stage_rows(span >> 2);
    let ch = |row: &'static [f64]| row.as_chunks::<W>().0.iter();
    ch(c1)
        .zip(ch(s1))
        .zip(ch(c2).zip(ch(s2)))
        .zip(ch(c3).zip(ch(s3)))
        .map(move |(((c1, s1), (c2, s2)), (c3, s3))| {
            [
                V::ld(simd, c1),
                V::ld(simd, s1),
                V::ld(simd, c2),
                V::ld(simd, s2),
                V::ld(simd, c3),
                V::ld(simd, s3),
            ]
        })
}

/// Compact-ROM [`r4_tw_iter`]: two-table products per lane.
#[cfg(feature = "compact-fft-rom")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r4_tw_iter<S: Simd, V: F64Vec<S, W>, const W: usize>(
    simd: S,
    span: usize,
) -> impl Iterator<Item = [V; 6]> {
    (0..span >> 2)
        .step_by(W)
        .map(move |k| load_r4_tw_f64::<S, V, W>(simd, span, k))
}

#[cfg(feature = "compact-fft-rom")]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn load_r4_tw_f64<S: Simd, V: F64Vec<S, W>, const W: usize>(
    simd: S,
    span: usize,
    k: usize,
) -> [V; 6] {
    let mut c1a = [0.0f64; 8];
    let mut s1a = [0.0f64; 8];
    let mut c2a = [0.0f64; 8];
    let mut s2a = [0.0f64; 8];
    let mut c3a = [0.0f64; 8];
    let mut s3a = [0.0f64; 8];
    for l in 0..W {
        let kl = k + l;
        let (c1, s1) = twiddle_pow2_f64(span, kl);
        let (c2, s2) = twiddle_pow2_f64(span, 2 * kl);
        let (c3, s3) = twiddle_pow2_f64(span, 3 * kl);
        c1a[l] = c1;
        s1a[l] = s1;
        c2a[l] = c2;
        s2a[l] = s2;
        c3a[l] = c3;
        s3a[l] = s3;
    }
    [
        V::ld(simd, &c1a[..W]),
        V::ld(simd, &s1a[..W]),
        V::ld(simd, &c2a[..W]),
        V::ld(simd, &s2a[..W]),
        V::ld(simd, &c3a[..W]),
        V::ld(simd, &s3a[..W]),
    ]
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r4_bfly_f64<S: Simd, V: F64Vec<S, W>, const W: usize, const INV: bool>(
    x: [V; 8],
    tw: [V; 6],
) -> [V; 8] {
    let [a0r, a0i, x1r, x1i, x2r, x2i, x3r, x3i] = x;
    let [c1, s1, c2, s2, c3, s3] = tw;
    let (a1r, a1i, a2r, a2i, a3r, a3i) = if INV {
        (
            if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                x1r.fmsub(c1, x1i * s1)
            } else {
                (-x1i).fmadd(s1, x1r * c1)
            },
            x1r.fmadd(s1, x1i * c1),
            if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                x2r.fmsub(c2, x2i * s2)
            } else {
                (-x2i).fmadd(s2, x2r * c2)
            },
            x2r.fmadd(s2, x2i * c2),
            if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                x3r.fmsub(c3, x3i * s3)
            } else {
                (-x3i).fmadd(s3, x3r * c3)
            },
            x3r.fmadd(s3, x3i * c3),
        )
    } else {
        (
            x1r.fmadd(c1, x1i * s1),
            if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                x1i.fmsub(c1, x1r * s1)
            } else {
                (-x1r).fmadd(s1, x1i * c1)
            },
            x2r.fmadd(c2, x2i * s2),
            if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                x2i.fmsub(c2, x2r * s2)
            } else {
                (-x2r).fmadd(s2, x2i * c2)
            },
            x3r.fmadd(c3, x3i * s3),
            if cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
                x3i.fmsub(c3, x3r * s3)
            } else {
                (-x3r).fmadd(s3, x3i * c3)
            },
        )
    };

    let (t0r, t0i) = (a0r + a2r, a0i + a2i);
    let (t1r, t1i) = (a0r - a2r, a0i - a2i);
    let (t2r, t2i) = (a1r + a3r, a1i + a3i);
    let (t3r, t3i) = (a1r - a3r, a1i - a3i);

    if INV {
        [
            t0r + t2r,
            t0i + t2i,
            t1r - t3i,
            t1i + t3r,
            t0r - t2r,
            t0i - t2i,
            t1r + t3i,
            t1i - t3r,
        ]
    } else {
        [
            t0r + t2r,
            t0i + t2i,
            t1r + t3i,
            t1i - t3r,
            t0r - t2r,
            t0i - t2i,
            t1r - t3i,
            t1i + t3r,
        ]
    }
}
