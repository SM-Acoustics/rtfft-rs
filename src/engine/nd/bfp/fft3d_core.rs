// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free 3D BFP-32 core passes (forward & unscaled inverse) with per-pencil alignment.

use crate::engine::mixed_radix::bfp::kernel::mixed_cfft_bfp32_in_place;
use crate::engine::nd::bfp::common::align_pencil_to_shared_exp;
use crate::plan::factor::FactorPlan;

#[inline]
pub(in crate::engine::nd) const fn max3(a: usize, b: usize, c: usize) -> usize {
    let ab = if a > b { a } else { b };
    if ab > c { ab } else { c }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(in crate::engine::nd) fn forward_3d_bfp32_core(
    d0: usize,
    d1: usize,
    d2: usize,
    p0: &FactorPlan,
    p1: &FactorPlan,
    p2: &FactorPlan,
    re: &mut [i32],
    im: &mut [i32],
    out_exps: &mut [i32],
    scratch: &mut [i32],
) {
    let max_d = max3(d0, d1, d2);
    let (e2, rest) = scratch.split_at_mut(d0 * d1);
    let (e1, rest) = rest.split_at_mut(d0 * d2);
    let (tmp_e, rest) = rest.split_at_mut(max_d);
    let (line_buf, rest) = rest.split_at_mut(2 * max_d);
    let (l_re, l_im) = line_buf.split_at_mut(max_d);
    let (s_re, s_im) = rest[..2 * max_d].split_at_mut(max_d);

    for (p, exp_slot) in e2.iter_mut().enumerate() {
        let off = p * d2;
        let (exp_v, _, is_zero) = mixed_cfft_bfp32_in_place(
            p2,
            &mut re[off..off + d2],
            &mut im[off..off + d2],
            &mut s_re[..d2],
            &mut s_im[..d2],
            false,
        );
        *exp_slot = if is_zero { 0 } else { exp_v };
    }

    let plane = d1 * d2;
    for z in 0..d0 {
        let z_off = z * plane;
        for x in 0..d2 {
            for y in 0..d1 {
                let idx = z_off + y * d2 + x;
                l_re[y] = re[idx];
                l_im[y] = im[idx];
                tmp_e[y] = e2[z * d1 + y];
            }
            let (base_exp, is_zero) =
                align_pencil_to_shared_exp(&mut l_re[..d1], &mut l_im[..d1], &tmp_e[..d1]);
            let e_out = if is_zero {
                l_re[..d1].fill(0);
                l_im[..d1].fill(0);
                0
            } else {
                let (exp_v, _, oz) = mixed_cfft_bfp32_in_place(
                    p1,
                    &mut l_re[..d1],
                    &mut l_im[..d1],
                    &mut s_re[..d1],
                    &mut s_im[..d1],
                    false,
                );
                if oz { 0 } else { base_exp + exp_v }
            };
            e1[z * d2 + x] = e_out;
            for y in 0..d1 {
                let idx = z_off + y * d2 + x;
                re[idx] = l_re[y];
                im[idx] = l_im[y];
            }
        }
    }

    for y in 0..d1 {
        for x in 0..d2 {
            let yx = y * d2 + x;
            for z in 0..d0 {
                let idx = z * plane + yx;
                l_re[z] = re[idx];
                l_im[z] = im[idx];
                tmp_e[z] = e1[z * d2 + x];
            }
            let (base_exp, is_zero) =
                align_pencil_to_shared_exp(&mut l_re[..d0], &mut l_im[..d0], &tmp_e[..d0]);
            let e_out = if is_zero {
                l_re[..d0].fill(0);
                l_im[..d0].fill(0);
                0
            } else {
                let (exp_v, _, oz) = mixed_cfft_bfp32_in_place(
                    p0,
                    &mut l_re[..d0],
                    &mut l_im[..d0],
                    &mut s_re[..d0],
                    &mut s_im[..d0],
                    false,
                );
                if oz { 0 } else { base_exp + exp_v }
            };
            out_exps[yx] = e_out;
            for z in 0..d0 {
                let idx = z * plane + yx;
                re[idx] = l_re[z];
                im[idx] = l_im[z];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(in crate::engine::nd) fn inverse_3d_bfp32_core(
    d0: usize,
    d1: usize,
    d2: usize,
    p0: &FactorPlan,
    p1: &FactorPlan,
    p2: &FactorPlan,
    re: &mut [i32],
    im: &mut [i32],
    in_exps: &[i32],
    out_e2: &mut [i32],
    scratch: &mut [i32],
) {
    let max_d = max3(d0, d1, d2);
    let plane = d1 * d2;
    let (e0, rest) = scratch.split_at_mut(plane);
    let (e1, rest) = rest.split_at_mut(d0 * d2);
    let (tmp_e, rest) = rest.split_at_mut(max_d);
    let (line_buf, rest) = rest.split_at_mut(2 * max_d);
    let (l_re, l_im) = line_buf.split_at_mut(max_d);
    let (s_re, s_im) = rest[..2 * max_d].split_at_mut(max_d);

    for yx in 0..plane {
        for z in 0..d0 {
            let idx = z * plane + yx;
            l_re[z] = re[idx];
            l_im[z] = im[idx];
        }
        let (exp_v, _, oz) = mixed_cfft_bfp32_in_place(
            p0,
            &mut l_re[..d0],
            &mut l_im[..d0],
            &mut s_re[..d0],
            &mut s_im[..d0],
            true,
        );
        e0[yx] = if oz { 0 } else { in_exps[yx] + exp_v };
        for z in 0..d0 {
            let idx = z * plane + yx;
            re[idx] = l_re[z];
            im[idx] = l_im[z];
        }
    }

    for z in 0..d0 {
        let z_off = z * plane;
        for x in 0..d2 {
            for y in 0..d1 {
                let idx = z_off + y * d2 + x;
                l_re[y] = re[idx];
                l_im[y] = im[idx];
                tmp_e[y] = e0[y * d2 + x];
            }
            let (base_exp, is_zero) =
                align_pencil_to_shared_exp(&mut l_re[..d1], &mut l_im[..d1], &tmp_e[..d1]);
            let e_out = if is_zero {
                l_re[..d1].fill(0);
                l_im[..d1].fill(0);
                0
            } else {
                let (exp_v, _, oz) = mixed_cfft_bfp32_in_place(
                    p1,
                    &mut l_re[..d1],
                    &mut l_im[..d1],
                    &mut s_re[..d1],
                    &mut s_im[..d1],
                    true,
                );
                if oz { 0 } else { base_exp + exp_v }
            };
            e1[z * d2 + x] = e_out;
            for y in 0..d1 {
                let idx = z_off + y * d2 + x;
                re[idx] = l_re[y];
                im[idx] = l_im[y];
            }
        }
    }

    for z in 0..d0 {
        for y in 0..d1 {
            let p = z * d1 + y;
            let off = p * d2;
            let (base_exp, is_zero) = align_pencil_to_shared_exp(
                &mut re[off..off + d2],
                &mut im[off..off + d2],
                &e1[z * d2..z * d2 + d2],
            );
            out_e2[p] = if is_zero {
                0
            } else {
                let (exp_v, _, oz) = mixed_cfft_bfp32_in_place(
                    p2,
                    &mut re[off..off + d2],
                    &mut im[off..off + d2],
                    &mut s_re[..d2],
                    &mut s_im[..d2],
                    true,
                );
                if oz { 0 } else { base_exp + exp_v }
            };
        }
    }
}
