// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Generic vectorized Bluestein chirp modulation and spectral-product kernels (`f32`/`f64`).
//!
//! Eliminates all scalar hot loops, fuses `INV` conjugation + `1 / N` scaling into the
//! pre/post-chirp passes, and uses [`crate::dsp::arch_policy::mul_diff`] (`0 fneg` on NEON).

use crate::dsp::arch_policy::mul_diff;
use core::ops::{Add, Mul, Sub};
use fearless_simd::{Simd, prelude::*};

/// Scalar element trait shared between `f32` and `f64` Bluestein execution kernels.
pub(crate) trait BluesteinFloat:
    Copy + Sized + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + 'static
{
    const ZERO: Self;
}

#[cfg(feature = "f32")]
impl BluesteinFloat for f32 {
    const ZERO: Self = 0.0;
}

#[cfg(feature = "f64")]
impl BluesteinFloat for f64 {
    const ZERO: Self = 0.0;
}

/// Scalar pre-chirp `a[..n] = conj_if_inv(x[..n]) * w[..n]` plus zero-padding of `a[n..]`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn pre_chirp_scalar<F: BluesteinFloat, const INV: bool>(
    re: &[F],
    im: &[F],
    w_re: &[F],
    w_im: &[F],
    a_re: &mut [F],
    a_im: &mut [F],
) {
    let n = re.len();
    for ((((&xr, &xi), (&wr, &wi)), ar), ai) in re
        .iter()
        .zip(im.iter())
        .zip(w_re.iter().zip(w_im.iter()))
        .zip(a_re[..n].iter_mut())
        .zip(a_im[..n].iter_mut())
    {
        if INV {
            *ar = xr * wr + xi * wi;
            *ai = xr * wi - xi * wr;
        } else {
            *ar = xr * wr - xi * wi;
            *ai = xr * wi + xi * wr;
        }
    }
    a_re[n..].fill(F::ZERO);
    a_im[n..].fill(F::ZERO);
}

/// Scalar complex spectral product `a *= b`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn spectral_mul_scalar<F: BluesteinFloat>(
    a_re: &mut [F],
    a_im: &mut [F],
    b_re: &[F],
    b_im: &[F],
) {
    for ((ar, ai), (&br, &bi)) in a_re
        .iter_mut()
        .zip(a_im.iter_mut())
        .zip(b_re.iter().zip(b_im.iter()))
    {
        let (x, y) = (*ar, *ai);
        *ar = x * br - y * bi;
        *ai = x * bi + y * br;
    }
}

/// Scalar post-chirp `x = scale * conj_if_inv(a[..n] * w[..n])`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn post_chirp_scalar<F: BluesteinFloat, const INV: bool>(
    a_re: &[F],
    a_im: &[F],
    w_re: &[F],
    w_im: &[F],
    re: &mut [F],
    im: &mut [F],
    scale: F,
    neg_scale: F,
) {
    for ((((&cr, &ci), (&wr, &wi)), or), oi) in a_re
        .iter()
        .zip(a_im.iter())
        .zip(w_re.iter().zip(w_im.iter()))
        .zip(re.iter_mut())
        .zip(im.iter_mut())
    {
        let pr = cr * wr - ci * wi;
        let pi = cr * wi + ci * wr;
        if INV {
            *or = pr * scale;
            *oi = pi * neg_scale;
        } else {
            *or = pr;
            *oi = pi;
        }
    }
}

/// Vectorized pre-chirp `a[..n] = conj_if_inv(x[..n]) * w[..n]` + zero-padding `a[n..]`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn pre_chirp_v<
    S: Simd,
    V: SimdFloat<S, Element = F>,
    F: BluesteinFloat,
    const W: usize,
    const INV: bool,
>(
    simd: S,
    re: &[F],
    im: &[F],
    w_re: &[F],
    w_im: &[F],
    a_re: &mut [F],
    a_im: &mut [F],
) {
    let n = re.len();
    let (xr_c, xr_t) = re.as_chunks::<W>();
    let (xi_c, xi_t) = im.as_chunks::<W>();
    let (wr_c, wr_t) = w_re.as_chunks::<W>();
    let (wi_c, wi_t) = w_im.as_chunks::<W>();
    let (ar_c, ar_t) = a_re[..n].as_chunks_mut::<W>();
    let (ai_c, ai_t) = a_im[..n].as_chunks_mut::<W>();
    for (((((xrc, xic), wrc), wic), arc), aic) in xr_c
        .iter()
        .zip(xi_c.iter())
        .zip(wr_c.iter())
        .zip(wi_c.iter())
        .zip(ar_c.iter_mut())
        .zip(ai_c.iter_mut())
    {
        let xr = V::from_slice(simd, xrc);
        let xi = V::from_slice(simd, xic);
        let wr = V::from_slice(simd, wrc);
        let wi = V::from_slice(simd, wic);
        let (zr, zi) = if INV {
            (xr.mul_add(wr, xi * wi), mul_diff!(xr, wi, xi, wr))
        } else {
            (mul_diff!(xr, wr, xi, wi), xr.mul_add(wi, xi * wr))
        };
        zr.store_slice(arc);
        zi.store_slice(aic);
    }
    pre_chirp_scalar::<F, INV>(xr_t, xi_t, wr_t, wi_t, ar_t, ai_t);
    a_re[n..].fill(F::ZERO);
    a_im[n..].fill(F::ZERO);
}

/// Vectorized complex spectral product `a *= b`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn spectral_mul_v<
    S: Simd,
    V: SimdFloat<S, Element = F>,
    F: BluesteinFloat,
    const W: usize,
>(
    simd: S,
    a_re: &mut [F],
    a_im: &mut [F],
    b_re: &[F],
    b_im: &[F],
) {
    let (ar_c, ar_t) = a_re.as_chunks_mut::<W>();
    let (ai_c, ai_t) = a_im.as_chunks_mut::<W>();
    let (br_c, br_t) = b_re.as_chunks::<W>();
    let (bi_c, bi_t) = b_im.as_chunks::<W>();
    for (((arc, aic), brc), bic) in ar_c
        .iter_mut()
        .zip(ai_c.iter_mut())
        .zip(br_c.iter())
        .zip(bi_c.iter())
    {
        let ar = V::from_slice(simd, arc);
        let ai = V::from_slice(simd, aic);
        let br = V::from_slice(simd, brc);
        let bi = V::from_slice(simd, bic);
        mul_diff!(ar, br, ai, bi).store_slice(arc);
        ar.mul_add(bi, ai * br).store_slice(aic);
    }
    spectral_mul_scalar(ar_t, ai_t, br_t, bi_t);
}

/// Vectorized post-chirp `x = scale * conj_if_inv(a[..n] * w[..n])`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn post_chirp_v<
    S: Simd,
    V: SimdFloat<S, Element = F>,
    F: BluesteinFloat,
    const W: usize,
    const INV: bool,
>(
    simd: S,
    a_re: &[F],
    a_im: &[F],
    w_re: &[F],
    w_im: &[F],
    re: &mut [F],
    im: &mut [F],
    scale: F,
    neg_scale: F,
) {
    let sv = V::splat(simd, scale);
    let nsv = V::splat(simd, neg_scale);
    let (ar_c, ar_t) = a_re.as_chunks::<W>();
    let (ai_c, ai_t) = a_im.as_chunks::<W>();
    let (wr_c, wr_t) = w_re.as_chunks::<W>();
    let (wi_c, wi_t) = w_im.as_chunks::<W>();
    let (rc, rt) = re.as_chunks_mut::<W>();
    let (ic, it) = im.as_chunks_mut::<W>();
    for (((((arc, aic), wrc), wic), oc), oi) in ar_c
        .iter()
        .zip(ai_c.iter())
        .zip(wr_c.iter())
        .zip(wi_c.iter())
        .zip(rc.iter_mut())
        .zip(ic.iter_mut())
    {
        let cr = V::from_slice(simd, arc);
        let ci = V::from_slice(simd, aic);
        let wr = V::from_slice(simd, wrc);
        let wi = V::from_slice(simd, wic);
        let pr = mul_diff!(cr, wr, ci, wi);
        let pi = cr.mul_add(wi, ci * wr);
        let (zr, zi) = if INV { (pr * sv, pi * nsv) } else { (pr, pi) };
        zr.store_slice(oc);
        zi.store_slice(oi);
    }
    post_chirp_scalar::<F, INV>(ar_t, ai_t, wr_t, wi_t, rt, it, scale, neg_scale);
}

/// Target-feature-preserving CFFT executor trait for single-dispatch Bluestein.
pub(crate) trait BluesteinCfft<S: Simd, F: BluesteinFloat> {
    fn exec_ip<const INV: bool>(simd: S, re: &mut [F], im: &mut [F], scratch: &mut [F], l: usize);
}

/// Complete single-dispatch Bluestein execution body shared by `f32` and `f64`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn bluestein_simd_exec<
    S: Simd,
    V: SimdFloat<S, Element = F>,
    F: BluesteinFloat,
    C: BluesteinCfft<S, F>,
    const W: usize,
    const INV: bool,
>(
    simd: S,
    re: &mut [F],
    im: &mut [F],
    w_re: &[F],
    w_im: &[F],
    b_re: &[F],
    b_im: &[F],
    a_re: &mut [F],
    a_im: &mut [F],
    cfft_scr: &mut [F],
    scale: F,
    neg_scale: F,
) {
    let n = re.len();
    let l = a_re.len();
    pre_chirp_v::<S, V, F, W, INV>(simd, re, im, w_re, w_im, a_re, a_im);
    C::exec_ip::<false>(simd, a_re, a_im, cfft_scr, l);
    spectral_mul_v::<S, V, F, W>(simd, a_re, a_im, b_re, b_im);
    C::exec_ip::<true>(simd, a_re, a_im, cfft_scr, l);
    post_chirp_v::<S, V, F, W, INV>(
        simd,
        &a_re[..n],
        &a_im[..n],
        w_re,
        w_im,
        re,
        im,
        scale,
        neg_scale,
    );
}
