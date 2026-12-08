// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Odd-stage (`r in {3, 5}`) width-`pow2_len` Stockham DIT kernel and its per-`k` twiddle
//! set in `f64`, used by the Cooley-Tukey odd-width driver in `f64_ct_odd`.

use crate::engine::mixed_radix::f64::kernels::{cmul_v, r3_bfly_v, r5_bfly_v};
use crate::engine::mixed_radix::trig::float::{ScalarTwRec, cmul_f64};
use fearless_simd::{Simd, prelude::*};

#[cfg_attr(not(debug_assertions), inline(always))]
fn z_pair<T: Copy>(z: T) -> (T, T) {
    (z, z)
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::mixed_radix) fn odd_stage_tw<const R: usize, const INV: bool>(
    k: usize,
    l: usize,
    rec: &mut ScalarTwRec,
    tw_odd: Option<&[f64]>,
) -> [(f64, f64); 4] {
    if k == 0 {
        return [(1.0, 0.0); 4];
    }
    if let Some(tbl) = tw_odd {
        let mut out = [(1.0, 0.0); 4];
        for (u, slot) in out.iter_mut().enumerate().take(R - 1) {
            let base = u * 2 * l;
            let wr = tbl[base + k];
            let wi = tbl[base + l + k];
            *slot = (wr, if INV { -wi } else { wi });
        }
        return out;
    }
    let w1 = (rec.re, rec.im);
    let w2 = cmul_f64(w1.0, w1.1, w1.0, w1.1);
    if R == 3 {
        return [w1, w2, (1.0, 0.0), (1.0, 0.0)];
    }
    let w3 = cmul_f64(w2.0, w2.1, w1.0, w1.1);
    let w4 = cmul_f64(w2.0, w2.1, w2.0, w2.1);
    [w1, w2, w3, w4]
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(in crate::engine::mixed_radix) fn odd_stage_width_f64<
    S: Simd,
    V: SimdFloat<S, Element = f64>,
    const W: usize,
    const R: usize,
    const INV: bool,
>(
    simd: S,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    l: usize,
    m: usize,
    n2: usize,
    tw_odd: Option<&[f64]>,
) {
    let ml = m * l;
    let den = (R * l) as u64;
    let mut rec = ScalarTwRec::new(0, 0, 1, den, INV);
    let z = V::splat(simd, 0.0);
    for k in 0..l {
        let tw = odd_stage_tw::<R, INV>(k, l, &mut rec, tw_odd);
        if k + 1 < l && tw_odd.is_none() {
            rec.advance();
        }
        for j in 0..m {
            let i_base = (j * l + k) * n2;
            let o_base = (j * (R * l) + k) * n2;
            let mut p = 0usize;
            while p < n2 {
                let mut x = [(z, z); 5];
                for u in 0..R {
                    let off = i_base + u * ml * n2 + p;
                    let xr = V::from_slice(simd, &src_re[off..off + W]);
                    let xi = V::from_slice(simd, &src_im[off..off + W]);
                    x[u] = if u == 0 || k == 0 {
                        (xr, xi)
                    } else {
                        let (wr, wi) = tw[u - 1];
                        cmul_v::<S, V>(xr, xi, V::splat(simd, wr), V::splat(simd, wi))
                    };
                }
                let y = if R == 3 {
                    let [y0, y1, y2] = r3_bfly_v::<S, V, INV>(simd, x[0], x[1], x[2]);
                    [y0, y1, y2, z_pair(z), z_pair(z)]
                } else {
                    r5_bfly_v::<S, V, INV>(simd, x)
                };
                for (u, &(yr, yi)) in y.iter().enumerate().take(R) {
                    let off = o_base + u * l * n2 + p;
                    yr.store_slice(&mut dst_re[off..off + W]);
                    yi.store_slice(&mut dst_im[off..off + W]);
                }
                p += W;
            }
        }
    }
}
