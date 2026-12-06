// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` (`f64x2` / `f64x4` / `f64x8`) vector abstraction, Radix-4 butterfly, twiddle loader,
//! and SoA <-> AoSoA packet conversion helpers for `f64_fft`.

use crate::two_table::twiddle_pow2_f64;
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
            #[inline(always)]
            fn ld(simd: S, src: &[f64]) -> Self {
                Self::from_slice(simd, &src[..$w])
            }
            #[inline(always)]
            fn st(self, dst: &mut [f64]) {
                self.store_slice(&mut dst[..$w]);
            }
            #[inline(always)]
            fn fmadd(self, a: Self, b: Self) -> Self {
                self.mul_add(a, b)
            }
            #[inline(always)]
            fn fmsub(self, a: Self, b: Self) -> Self {
                self.mul_sub(a, b)
            }
        }
    };
}

impl_f64_vec!(f64x2, 2);
impl_f64_vec!(f64x4, 4);
impl_f64_vec!(f64x8, 8);

#[inline(always)]
pub(super) fn pack_soa_to_aosoa<const W: usize>(
    re: &[f64],
    im: &[f64],
    dst_lo: &mut [f64],
    dst_hi: &mut [f64],
    n: usize,
) {
    let half = n >> 1;
    let pkts_half = half / W;
    for p in 0..pkts_half {
        let s = p * W;
        let d = p * (2 * W);
        dst_lo[d..d + W].copy_from_slice(&re[s..s + W]);
        dst_lo[d + W..d + 2 * W].copy_from_slice(&im[s..s + W]);
        dst_hi[d..d + W].copy_from_slice(&re[half + s..half + s + W]);
        dst_hi[d + W..d + 2 * W].copy_from_slice(&im[half + s..half + s + W]);
    }
}

#[inline(always)]
pub(super) fn unpack_aosoa_to_soa<const W: usize>(
    src_lo: &[f64],
    src_hi: &[f64],
    re: &mut [f64],
    im: &mut [f64],
    n: usize,
) {
    let half = n >> 1;
    let pkts_half = half / W;
    for p in 0..pkts_half {
        let s = p * (2 * W);
        let d = p * W;
        re[d..d + W].copy_from_slice(&src_lo[s..s + W]);
        im[d..d + W].copy_from_slice(&src_lo[s + W..s + 2 * W]);
        re[half + d..half + d + W].copy_from_slice(&src_hi[s..s + W]);
        im[half + d..half + d + W].copy_from_slice(&src_hi[s + W..s + 2 * W]);
    }
}

#[inline(always)]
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

#[inline(always)]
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
