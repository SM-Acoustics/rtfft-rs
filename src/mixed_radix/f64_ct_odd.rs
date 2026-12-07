// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Odd-stage width-`pow2_len` Stockham DIT kernels (`r in {3, 5}`) and fused cross-twiddle
//! final odd stages (`Step A` & `Step B`) in `f64` for Cooley-Tukey mixed-radix FFTs.

use super::FloatFactorPlan;
use super::f64_kernels::{cmul_dir_v, cmul_v, r3_bfly_v, r5_bfly_v};
use super::trig_float::{ScalarTwRec, anchor_vec_f64, cmul_f64, twiddle_f64_dir};
use fearless_simd::{Simd, prelude::*};

#[inline(always)]
fn z_pair<T: Copy>(z: T) -> (T, T) {
    (z, z)
}

#[inline(always)]
fn odd_stage_tw<const R: usize, const INV: bool>(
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
fn odd_stage_width_f64<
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

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn step_b_last_width_f64<
    S: Simd,
    V: SimdFloat<S, Element = f64>,
    const W: usize,
    const R: usize,
    const INV: bool,
    const SCALE_ODD: bool,
>(
    simd: S,
    in_re: Option<&[f64]>,
    in_im: Option<&[f64]>,
    out_re: &mut [f64],
    out_im: &mut [f64],
    l: usize,
    n2: usize,
    tw_odd: Option<&[f64]>,
    cross_tw: Option<&[f64]>,
) {
    let odd_len = R * l;
    let n = odd_len * n2;
    let inv_odd = 1.0f64 / (odd_len as f64);
    let mut rec_odd = ScalarTwRec::new(0, 0, 1, odd_len as u64, INV);
    let step1_r = twiddle_f64_dir(l as u64, n as u64, INV);
    let step_w_r = twiddle_f64_dir((W * l) as u64, n as u64, INV);
    let tile_elems = 16usize.max(W);

    for k in 0..l {
        let tw_k = odd_stage_tw::<R, INV>(k, l, &mut rec_odd, tw_odd);
        if k + 1 < l && tw_odd.is_none() {
            rec_odd.advance();
        }
        let step1_k = if k > 0 {
            twiddle_f64_dir(k as u64, n as u64, INV)
        } else {
            (1.0, 0.0)
        };
        let step_w_k = if k > 0 {
            twiddle_f64_dir((W * k) as u64, n as u64, INV)
        } else {
            (1.0, 0.0)
        };

        let mut tile = 0usize;
        while tile < n2 {
            let end = (tile + tile_elems).min(n2);
            let (mut wr_s, mut wi_s, mut wr_b, mut wi_b) = if cross_tw.is_none() {
                let (ar, ai) = anchor_vec_f64::<W>(0, tile, l as u64, n as u64, INV, step1_r);
                if k > 0 {
                    let (br, bi) = anchor_vec_f64::<W>(0, tile, k as u64, n as u64, INV, step1_k);
                    (
                        V::from_slice(simd, &ar),
                        V::from_slice(simd, &ai),
                        V::from_slice(simd, &br),
                        V::from_slice(simd, &bi),
                    )
                } else {
                    let z = V::splat(simd, 0.0);
                    (
                        V::from_slice(simd, &ar),
                        V::from_slice(simd, &ai),
                        V::splat(simd, 1.0),
                        z,
                    )
                }
            } else {
                let z = V::splat(simd, 0.0);
                let one = V::splat(simd, 1.0);
                (one, z, one, z)
            };
            let z = V::splat(simd, 0.0);
            let inv_odd_v = V::splat(simd, inv_odd);
            let step_wr_v = V::splat(simd, step_w_r.0);
            let step_wi_v = V::splat(simd, step_w_r.1);
            let step_wkr_v = V::splat(simd, step_w_k.0);
            let step_wki_v = V::splat(simd, step_w_k.1);

            let mut p = tile;
            while p < end {
                let mut x = [(z, z); 5];
                for u in 0..R {
                    let off = (k + u * l) * n2 + p;
                    let (xr, xi) = match (in_re, in_im) {
                        (Some(sr), Some(si)) => (
                            V::from_slice(simd, &sr[off..off + W]),
                            V::from_slice(simd, &si[off..off + W]),
                        ),
                        _ => (
                            V::from_slice(simd, &out_re[off..off + W]),
                            V::from_slice(simd, &out_im[off..off + W]),
                        ),
                    };
                    x[u] = if u == 0 || k == 0 {
                        (xr, xi)
                    } else {
                        let (wr, wi) = tw_k[u - 1];
                        cmul_v::<S, V>(xr, xi, V::splat(simd, wr), V::splat(simd, wi))
                    };
                }
                let y = if R == 3 {
                    let [y0, y1, y2] = r3_bfly_v::<S, V, INV>(simd, x[0], x[1], x[2]);
                    [y0, y1, y2, (z, z), (z, z)]
                } else {
                    r5_bfly_v::<S, V, INV>(simd, x)
                };

                if let Some(ctw) = cross_tw {
                    for (u, &(yr0, yi0)) in y.iter().enumerate().take(R) {
                        let k1 = k + u * l;
                        let off = k1 * n2 + p;
                        let (mut yr, mut yi) = if k1 == 0 {
                            (yr0, yi0)
                        } else {
                            let cbase = (k1 - 1) * 2 * n2 + p;
                            let cw_r = V::from_slice(simd, &ctw[cbase..cbase + W]);
                            let cw_i = V::from_slice(simd, &ctw[cbase + n2..cbase + n2 + W]);
                            cmul_dir_v::<S, V, INV>(yr0, yi0, cw_r, cw_i)
                        };
                        if SCALE_ODD {
                            yr *= inv_odd_v;
                            yi *= inv_odd_v;
                        }
                        yr.store_slice(&mut out_re[off..off + W]);
                        yi.store_slice(&mut out_im[off..off + W]);
                    }
                } else {
                    let (mut cur_r, mut cur_i) = if SCALE_ODD && k > 0 {
                        (wr_b * inv_odd_v, wi_b * inv_odd_v)
                    } else {
                        (wr_b, wi_b)
                    };
                    for (u, &(yr0, yi0)) in y.iter().enumerate().take(R) {
                        let off = (k + u * l) * n2 + p;
                        let (yr, yi) = if u == 0 && k == 0 {
                            if SCALE_ODD {
                                (yr0 * inv_odd_v, yi0 * inv_odd_v)
                            } else {
                                (yr0, yi0)
                            }
                        } else {
                            cmul_v::<S, V>(yr0, yi0, cur_r, cur_i)
                        };
                        yr.store_slice(&mut out_re[off..off + W]);
                        yi.store_slice(&mut out_im[off..off + W]);
                        if u + 1 < R {
                            if u == 0 && k == 0 {
                                (cur_r, cur_i) = if SCALE_ODD {
                                    (wr_s * inv_odd_v, wi_s * inv_odd_v)
                                } else {
                                    (wr_s, wi_s)
                                };
                            } else {
                                (cur_r, cur_i) = cmul_v::<S, V>(cur_r, cur_i, wr_s, wi_s);
                            }
                        }
                    }
                    if p + W < end {
                        (wr_s, wi_s) = cmul_v::<S, V>(wr_s, wi_s, step_wr_v, step_wi_v);
                        if k > 0 {
                            (wr_b, wi_b) = cmul_v::<S, V>(wr_b, wi_b, step_wkr_v, step_wki_v);
                        }
                    }
                }
                p += W;
            }
            tile += tile_elems;
        }
    }
}

/// Runs all `odd_stages` across contiguous `pow2_len` rows and fuses cross-twiddles into the
/// final odd stage (`end_in_scr == true` leaves result in `scr`, `false` leaves it in `buf`).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn run_odd_width_stages_f64<
    S: Simd,
    V: SimdFloat<S, Element = f64>,
    const W: usize,
    const INV: bool,
    const SCALE_ODD: bool,
>(
    simd: S,
    plan: &FloatFactorPlan,
    in_re: Option<&[f64]>,
    in_im: Option<&[f64]>,
    buf_re: &mut [f64],
    buf_im: &mut [f64],
    scr_re: &mut [f64],
    scr_im: &mut [f64],
    tw_buf: Option<&[f64]>,
    end_in_scr: bool,
) {
    let n2 = plan.pow2_len;
    let k_stages = plan.odd_stages;
    let odd_tw_len = plan.twiddle_buf_len().saturating_sub(if n2 >= 2 {
        2 * (plan.odd_len - 1) * n2
    } else {
        0
    });
    let (odd_tw, cross_tw) = match tw_buf {
        Some(t) => (Some(&t[..odd_tw_len]), Some(&t[odd_tw_len..])),
        None => (None, None),
    };

    let mut l = 1usize;
    let mut tw_off = 0usize;
    let mut active_in_buf = true;
    for s_idx in 0..k_stages {
        let r = plan.odd_radices[s_idx] as usize;
        let is_last = s_idx + 1 == k_stages;
        let m = plan.odd_len / (r * l);
        let stage_tw = if l > 1 {
            let lt = 2 * (r - 1) * l;
            let sl = odd_tw.map(|t| &t[tw_off..tw_off + lt]);
            tw_off += lt;
            sl
        } else {
            None
        };

        if is_last {
            match (s_idx == 0, in_re, in_im) {
                (true, Some(ir), Some(ii)) => {
                    let (dr, di) = if end_in_scr {
                        (scr_re, scr_im)
                    } else {
                        (buf_re, buf_im)
                    };
                    if r == 3 {
                        step_b_last_width_f64::<S, V, W, 3, INV, SCALE_ODD>(
                            simd,
                            Some(ir),
                            Some(ii),
                            dr,
                            di,
                            l,
                            n2,
                            stage_tw,
                            cross_tw,
                        );
                    } else {
                        step_b_last_width_f64::<S, V, W, 5, INV, SCALE_ODD>(
                            simd,
                            Some(ir),
                            Some(ii),
                            dr,
                            di,
                            l,
                            n2,
                            stage_tw,
                            cross_tw,
                        );
                    }
                }
                _ if end_in_scr == active_in_buf => {
                    let (sr, si, dr, di): (&[f64], &[f64], &mut [f64], &mut [f64]) =
                        if active_in_buf {
                            (buf_re, buf_im, scr_re, scr_im)
                        } else {
                            (scr_re, scr_im, buf_re, buf_im)
                        };
                    if r == 3 {
                        step_b_last_width_f64::<S, V, W, 3, INV, SCALE_ODD>(
                            simd,
                            Some(sr),
                            Some(si),
                            dr,
                            di,
                            l,
                            n2,
                            stage_tw,
                            cross_tw,
                        );
                    } else {
                        step_b_last_width_f64::<S, V, W, 5, INV, SCALE_ODD>(
                            simd,
                            Some(sr),
                            Some(si),
                            dr,
                            di,
                            l,
                            n2,
                            stage_tw,
                            cross_tw,
                        );
                    }
                }
                _ => {
                    let (dr, di) = if end_in_scr {
                        (scr_re, scr_im)
                    } else {
                        (buf_re, buf_im)
                    };
                    if r == 3 {
                        step_b_last_width_f64::<S, V, W, 3, INV, SCALE_ODD>(
                            simd, None, None, dr, di, l, n2, stage_tw, cross_tw,
                        );
                    } else {
                        step_b_last_width_f64::<S, V, W, 5, INV, SCALE_ODD>(
                            simd, None, None, dr, di, l, n2, stage_tw, cross_tw,
                        );
                    }
                }
            }
            return;
        }

        match (s_idx == 0, in_re, in_im) {
            (true, Some(ir), Some(ii)) => {
                if r == 3 {
                    odd_stage_width_f64::<S, V, W, 3, INV>(
                        simd, ir, ii, scr_re, scr_im, l, m, n2, stage_tw,
                    );
                } else {
                    odd_stage_width_f64::<S, V, W, 5, INV>(
                        simd, ir, ii, scr_re, scr_im, l, m, n2, stage_tw,
                    );
                }
                active_in_buf = false;
            }
            _ if active_in_buf => {
                if r == 3 {
                    odd_stage_width_f64::<S, V, W, 3, INV>(
                        simd, buf_re, buf_im, scr_re, scr_im, l, m, n2, stage_tw,
                    );
                } else {
                    odd_stage_width_f64::<S, V, W, 5, INV>(
                        simd, buf_re, buf_im, scr_re, scr_im, l, m, n2, stage_tw,
                    );
                }
                active_in_buf = false;
            }
            _ => {
                if r == 3 {
                    odd_stage_width_f64::<S, V, W, 3, INV>(
                        simd, scr_re, scr_im, buf_re, buf_im, l, m, n2, stage_tw,
                    );
                } else {
                    odd_stage_width_f64::<S, V, W, 5, INV>(
                        simd, scr_re, scr_im, buf_re, buf_im, l, m, n2, stage_tw,
                    );
                }
                active_in_buf = true;
            }
        }
        l *= r;
    }
}
