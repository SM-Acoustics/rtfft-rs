// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-`W` (`f64x2` / `f64x4` / `f64x8`) SIMD Stockham Radix-4 / Radix-8 `f64` CFFT engine.
//!
//! Uses `W = S::f64s::LEN` (`2` on NEON/SSE/WASM128, `4` on AVX2 with `KB = 1` / `<= 14 ymm`
//! registers, `8` on AVX-512), storing AoSoA-`W` packets `[re(W), im(W)]` across intermediate
//! stages and unpacking directly to split-complex `(out_re, out_im)` on the final stage.

use crate::f64_fft::scalar::{
    cfft_direct_f64_in_place_scalar, cfft_direct_f64_scalar, pass0_r4_f64_scalar,
    pass0_r8_f64_scalar, stage_r4_f64_scalar,
};
use crate::two_table::twiddle_pow2_f64;
use fearless_simd::{Simd, f64x2, f64x4, f64x8, prelude::*};

/// AoSoA-`W` vector operations in `f64` (`W in {2, 4, 8}`).
trait F64Vec<S: Simd, const W: usize>:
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

/// Executes a direct split-complex `f64` power-of-two CFFT (`2 <= n <= 16384`) using AoSoA-`W`
/// (`f64x2`, `f64x4`, or `f64x8`) SIMD.
#[inline(always)]
pub(crate) fn cfft_direct_f64_simd<S: Simd, const INV: bool>(
    simd: S,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n < 16 {
        cfft_direct_f64_scalar::<INV>(in_re, in_im, out_re, out_im, scratch, n);
        return;
    }
    match S::f64s::LEN {
        8 if n >= 64 => {
            cfft_aosoa_f64::<S, f64x8<S>, 8, INV>(simd, in_re, in_im, out_re, out_im, scratch, n)
        }
        4 | 8 => {
            cfft_aosoa_f64::<S, f64x4<S>, 4, INV>(simd, in_re, in_im, out_re, out_im, scratch, n)
        }
        _ => cfft_aosoa_f64::<S, f64x2<S>, 2, INV>(simd, in_re, in_im, out_re, out_im, scratch, n),
    }
}

/// Executes an in-place direct split-complex `f64` power-of-two CFFT (`2 <= n <= 16384`) using
/// AoSoA-`W` SIMD.
#[inline(always)]
pub(crate) fn cfft_direct_f64_in_place_simd<S: Simd, const INV: bool>(
    simd: S,
    re: &mut [f64],
    im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    if n < 16 {
        cfft_direct_f64_in_place_scalar::<INV>(re, im, scratch, n);
        return;
    }
    let scale = if INV { 1.0f64 / (n as f64) } else { 1.0f64 };
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;
    let (sc_re, sc_im) = scratch[..2 * n].split_at_mut(n);

    let mut s = if first_is_r8 {
        pass0_r8_f64_scalar::<INV>(&re[..n], &im[..n], sc_re, sc_im, n, scale);
        8
    } else {
        pass0_r4_f64_scalar::<INV>(&re[..n], &im[..n], sc_re, sc_im, n, scale);
        4
    };
    let mut in_scratch = true;
    while s < n {
        if in_scratch {
            stage_soa_dispatch::<S, INV>(simd, sc_re, sc_im, &mut re[..n], &mut im[..n], n, s);
        } else {
            stage_soa_dispatch::<S, INV>(simd, &re[..n], &im[..n], sc_re, sc_im, n, s);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }
    if in_scratch {
        re[..n].copy_from_slice(sc_re);
        im[..n].copy_from_slice(sc_im);
    }
}

#[inline(always)]
fn stage_soa_dispatch<S: Simd, const INV: bool>(
    simd: S,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    s: usize,
) {
    match S::f64s::LEN {
        8 if s >= 8 => {
            stage_r4_soa_f64::<S, f64x8<S>, 8, INV>(simd, src_re, src_im, dst_re, dst_im, n, s)
        }
        4 | 8 if s >= 4 => {
            stage_r4_soa_f64::<S, f64x4<S>, 4, INV>(simd, src_re, src_im, dst_re, dst_im, n, s)
        }
        _ if s >= 2 => {
            stage_r4_soa_f64::<S, f64x2<S>, 2, INV>(simd, src_re, src_im, dst_re, dst_im, n, s)
        }
        _ => stage_r4_f64_scalar::<INV>(src_re, src_im, dst_re, dst_im, n, s),
    }
}

/// Complete AoSoA-`W` out-of-place `f64` CFFT (`in_re, in_im` -> `out_re, out_im`).
#[inline(always)]
fn cfft_aosoa_f64<S: Simd, V: F64Vec<S, W>, const W: usize, const INV: bool>(
    simd: S,
    in_re: &[f64],
    in_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    scratch: &mut [f64],
    n: usize,
) {
    let scale = if INV { 1.0f64 / (n as f64) } else { 1.0f64 };
    let log2_n = n.trailing_zeros();
    let first_is_r8 = (log2_n & 1) == 1;

    // Pack Pass-0 output into AoSoA-W buffer in `scratch[..2*n]` (two halves of `n` floats
    // matching `out_re[..n]` + `out_im[..n]`). For `W == 8` with `first_is_r4`, use SoA path
    // for `s == 4` and enter AoSoA-8 at `s == 16`.
    let (sc_lo, sc_hi) = scratch[..2 * n].split_at_mut(n);
    let mut s = if first_is_r8 {
        pass0_r8_f64_scalar::<INV>(in_re, in_im, out_re, out_im, n, scale);
        pack_soa_to_aosoa::<W>(out_re, out_im, sc_lo, sc_hi, n);
        8
    } else if W <= 4 {
        pass0_r4_f64_scalar::<INV>(in_re, in_im, out_re, out_im, n, scale);
        pack_soa_to_aosoa::<W>(out_re, out_im, sc_lo, sc_hi, n);
        4
    } else {
        // W == 8, first_is_r4 (N >= 64): do Pass-0 + s=4 in SoA, then pack into AoSoA-8.
        pass0_r4_f64_scalar::<INV>(in_re, in_im, sc_lo, sc_hi, n, scale);
        stage_r4_soa_f64::<S, f64x4<S>, 4, INV>(simd, sc_lo, sc_hi, out_re, out_im, n, 4);
        if n == 16 {
            return;
        }
        pack_soa_to_aosoa::<W>(out_re, out_im, sc_lo, sc_hi, n);
        16
    };

    if s >= n {
        unpack_aosoa_to_soa::<W>(sc_lo, sc_hi, out_re, out_im, n);
        return;
    }

    let mut cur_in_scratch = true;
    while (s << 2) < n {
        if cur_in_scratch {
            stage_r4_aosoa_f64::<S, V, W, INV>(
                simd,
                sc_lo,
                sc_hi,
                &mut out_re[..n],
                &mut out_im[..n],
                n,
                s,
            );
        } else {
            stage_r4_aosoa_f64::<S, V, W, INV>(
                simd,
                &out_re[..n],
                &out_im[..n],
                sc_lo,
                sc_hi,
                n,
                s,
            );
        }
        cur_in_scratch = !cur_in_scratch;
        s <<= 2;
    }

    // Final stage (`4 * s == n`): read AoSoA-W, write split-complex `(out_re, out_im)` directly.
    if cur_in_scratch {
        stage_r4_aosoa_final_to_soa::<S, V, W, INV>(simd, sc_lo, sc_hi, out_re, out_im, n, s);
    } else {
        // Copy `out` AoSoA halves to `scratch` so final unpack writes cleanly to `out_re/out_im`.
        sc_lo.copy_from_slice(&out_re[..n]);
        sc_hi.copy_from_slice(&out_im[..n]);
        stage_r4_aosoa_final_to_soa::<S, V, W, INV>(simd, sc_lo, sc_hi, out_re, out_im, n, s);
    }
}

#[inline(always)]
fn pack_soa_to_aosoa<const W: usize>(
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
fn unpack_aosoa_to_soa<const W: usize>(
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
fn load_r4_tw_f64<S: Simd, V: F64Vec<S, W>, const W: usize>(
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
fn r4_bfly_f64<S: Simd, V: F64Vec<S, W>, const W: usize, const INV: bool>(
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

#[inline(always)]
fn stage_r4_aosoa_f64<S: Simd, V: F64Vec<S, W>, const W: usize, const INV: bool>(
    simd: S,
    src_lo: &[f64],
    src_hi: &[f64],
    dst_lo: &mut [f64],
    dst_hi: &mut [f64],
    n: usize,
    s: usize,
) {
    let q = n >> 2;
    let blocks = q / s;
    let half_blocks = blocks >> 1;
    let span = s << 2;
    let q_f = q << 1; // floats per quarter in AoSoA-W (`2 * q`)
    let s_f = s << 1; // floats per sub-block of length `s`
    let step_f = span << 1;

    let mut k = 0;
    while k < s {
        let tw = load_r4_tw_f64::<S, V, W>(simd, span, k);
        let kf = k << 1;
        for p in 0..blocks {
            let i_lo = p * s_f + kf;
            let (a0r, a0i) = V::ld_pkt(simd, &src_lo[i_lo..]);
            let (x1r, x1i) = V::ld_pkt(simd, &src_lo[q_f + i_lo..]);
            let (x2r, x2i) = V::ld_pkt(simd, &src_hi[i_lo..]);
            let (x3r, x3i) = V::ld_pkt(simd, &src_hi[q_f + i_lo..]);
            let [y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i] =
                r4_bfly_f64::<S, V, W, INV>([a0r, a0i, x1r, x1i, x2r, x2i, x3r, x3i], tw);
            if p < half_blocks {
                let o = p * step_f + kf;
                V::st_pkt(y0r, y0i, &mut dst_lo[o..]);
                V::st_pkt(y1r, y1i, &mut dst_lo[o + s_f..]);
                V::st_pkt(y2r, y2i, &mut dst_lo[o + 2 * s_f..]);
                V::st_pkt(y3r, y3i, &mut dst_lo[o + 3 * s_f..]);
            } else {
                let o = (p - half_blocks) * step_f + kf;
                V::st_pkt(y0r, y0i, &mut dst_hi[o..]);
                V::st_pkt(y1r, y1i, &mut dst_hi[o + s_f..]);
                V::st_pkt(y2r, y2i, &mut dst_hi[o + 2 * s_f..]);
                V::st_pkt(y3r, y3i, &mut dst_hi[o + 3 * s_f..]);
            }
        }
        k += W;
    }
}

#[inline(always)]
fn stage_r4_aosoa_final_to_soa<S: Simd, V: F64Vec<S, W>, const W: usize, const INV: bool>(
    simd: S,
    src_lo: &[f64],
    src_hi: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    s: usize,
) {
    let q = n >> 2;
    let span = s << 2;
    let q_f = q << 1;
    let mut k = 0;
    while k < s {
        let tw = load_r4_tw_f64::<S, V, W>(simd, span, k);
        let kf = k << 1;
        let (a0r, a0i) = V::ld_pkt(simd, &src_lo[kf..]);
        let (x1r, x1i) = V::ld_pkt(simd, &src_lo[q_f + kf..]);
        let (x2r, x2i) = V::ld_pkt(simd, &src_hi[kf..]);
        let (x3r, x3i) = V::ld_pkt(simd, &src_hi[q_f + kf..]);
        let [y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i] =
            r4_bfly_f64::<S, V, W, INV>([a0r, a0i, x1r, x1i, x2r, x2i, x3r, x3i], tw);
        y0r.st(&mut dst_re[k..]);
        y0i.st(&mut dst_im[k..]);
        y1r.st(&mut dst_re[k + s..]);
        y1i.st(&mut dst_im[k + s..]);
        y2r.st(&mut dst_re[k + 2 * s..]);
        y2i.st(&mut dst_im[k + 2 * s..]);
        y3r.st(&mut dst_re[k + 3 * s..]);
        y3i.st(&mut dst_im[k + 3 * s..]);
        k += W;
    }
}

#[inline(always)]
fn stage_r4_soa_f64<S: Simd, V: F64Vec<S, W>, const W: usize, const INV: bool>(
    simd: S,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    n: usize,
    s: usize,
) {
    let q = n >> 2;
    let blocks = q / s;
    let span = s << 2;
    let mut k = 0;
    while k < s {
        let tw = load_r4_tw_f64::<S, V, W>(simd, span, k);
        for p in 0..blocks {
            let i0 = p * s + k;
            let o0 = p * span + k;
            let (a0r, a0i) = (V::ld(simd, &src_re[i0..]), V::ld(simd, &src_im[i0..]));
            let (x1r, x1i) = (
                V::ld(simd, &src_re[i0 + q..]),
                V::ld(simd, &src_im[i0 + q..]),
            );
            let (x2r, x2i) = (
                V::ld(simd, &src_re[i0 + 2 * q..]),
                V::ld(simd, &src_im[i0 + 2 * q..]),
            );
            let (x3r, x3i) = (
                V::ld(simd, &src_re[i0 + 3 * q..]),
                V::ld(simd, &src_im[i0 + 3 * q..]),
            );
            let [y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i] =
                r4_bfly_f64::<S, V, W, INV>([a0r, a0i, x1r, x1i, x2r, x2i, x3r, x3i], tw);
            y0r.st(&mut dst_re[o0..]);
            y0i.st(&mut dst_im[o0..]);
            y1r.st(&mut dst_re[o0 + s..]);
            y1i.st(&mut dst_im[o0 + s..]);
            y2r.st(&mut dst_re[o0 + 2 * s..]);
            y2i.st(&mut dst_im[o0 + 2 * s..]);
            y3r.st(&mut dst_re[o0 + 3 * s..]);
            y3i.st(&mut dst_im[o0 + 3 * s..]);
        }
        k += W;
    }
}
