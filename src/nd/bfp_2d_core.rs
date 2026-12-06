// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free 2D BFP-32 core passes (forward & unscaled inverse) with per-pencil alignment.

use super::bfp_common::align_pencil_to_shared_exp;
use crate::mixed_radix::FactorPlan;
use crate::mixed_radix::bfp_core::mixed_cfft_bfp32_in_place;
use crate::nd::OutputLayout;

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn forward_2d_bfp32_core(
    rows: usize,
    cols: usize,
    row_plan: &FactorPlan,
    col_plan: &FactorPlan,
    layout: OutputLayout,
    re: &mut [i32],
    im: &mut [i32],
    col_exps: &mut [i32],
    scratch: &mut [i32],
) {
    let total = rows * cols;
    let max_dim = rows.max(cols);
    let (row_exps, rest) = scratch.split_at_mut(rows);
    let (line_buf, rest) = rest.split_at_mut(2 * max_dim);
    let (l_re, l_im) = line_buf.split_at_mut(max_dim);
    let (s_buf, rest) = rest.split_at_mut(2 * max_dim);
    let (s_re, s_im) = s_buf.split_at_mut(max_dim);

    for (r, rexp) in row_exps.iter_mut().enumerate().take(rows) {
        let off = r * cols;
        let (exp_r, _, is_zero) = mixed_cfft_bfp32_in_place(
            row_plan,
            &mut re[off..off + cols],
            &mut im[off..off + cols],
            &mut s_re[..cols],
            &mut s_im[..cols],
            false,
        );
        *rexp = if is_zero { 0 } else { exp_r };
    }

    let (t_re, t_im) = rest[..2 * total].split_at_mut(total);
    for (c, cexp) in col_exps.iter_mut().enumerate().take(cols) {
        for r in 0..rows {
            l_re[r] = re[r * cols + c];
            l_im[r] = im[r * cols + c];
        }
        let (base_exp, is_zero) =
            align_pencil_to_shared_exp(&mut l_re[..rows], &mut l_im[..rows], row_exps);
        let off = c * rows;
        if is_zero {
            t_re[off..off + rows].fill(0);
            t_im[off..off + rows].fill(0);
            *cexp = 0;
        } else {
            let (exp_c, _, out_zero) = mixed_cfft_bfp32_in_place(
                col_plan,
                &mut l_re[..rows],
                &mut l_im[..rows],
                &mut s_re[..rows],
                &mut s_im[..rows],
                false,
            );
            *cexp = if out_zero { 0 } else { base_exp + exp_c };
            t_re[off..off + rows].copy_from_slice(&l_re[..rows]);
            t_im[off..off + rows].copy_from_slice(&l_im[..rows]);
        }
    }

    match layout {
        OutputLayout::Normal => {
            for r in 0..rows {
                for c in 0..cols {
                    re[r * cols + c] = t_re[c * rows + r];
                    im[r * cols + c] = t_im[c * rows + r];
                }
            }
        }
        OutputLayout::Transposed => {
            re.copy_from_slice(t_re);
            im.copy_from_slice(t_im);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn inverse_2d_bfp32_core(
    rows: usize,
    cols: usize,
    row_plan: &FactorPlan,
    col_plan: &FactorPlan,
    layout: OutputLayout,
    re: &mut [i32],
    im: &mut [i32],
    col_exps: &[i32],
    row_exps_out: &mut [i32],
    scratch: &mut [i32],
) {
    let total = rows * cols;
    let max_dim = rows.max(cols);
    let (mid_exps, rest) = scratch.split_at_mut(cols);
    let (line_buf, rest) = rest.split_at_mut(2 * max_dim);
    let (l_re, l_im) = line_buf.split_at_mut(max_dim);
    let (s_buf, rest) = rest.split_at_mut(2 * max_dim);
    let (s_re, s_im) = s_buf.split_at_mut(max_dim);
    let (t_re, t_im) = rest[..2 * total].split_at_mut(total);

    for c in 0..cols {
        match layout {
            OutputLayout::Normal => {
                for r in 0..rows {
                    l_re[r] = re[r * cols + c];
                    l_im[r] = im[r * cols + c];
                }
            }
            OutputLayout::Transposed => {
                let off = c * rows;
                l_re[..rows].copy_from_slice(&re[off..off + rows]);
                l_im[..rows].copy_from_slice(&im[off..off + rows]);
            }
        }
        let (exp_c, _, is_zero) = mixed_cfft_bfp32_in_place(
            col_plan,
            &mut l_re[..rows],
            &mut l_im[..rows],
            &mut s_re[..rows],
            &mut s_im[..rows],
            true,
        );
        mid_exps[c] = if is_zero { 0 } else { col_exps[c] + exp_c };
        let off = c * rows;
        t_re[off..off + rows].copy_from_slice(&l_re[..rows]);
        t_im[off..off + rows].copy_from_slice(&l_im[..rows]);
    }

    for (r, rexp) in row_exps_out.iter_mut().enumerate().take(rows) {
        let off = r * cols;
        for c in 0..cols {
            re[off + c] = t_re[c * rows + r];
            im[off + c] = t_im[c * rows + r];
        }
        let (base_exp, is_zero) = align_pencil_to_shared_exp(
            &mut re[off..off + cols],
            &mut im[off..off + cols],
            mid_exps,
        );
        if is_zero {
            *rexp = 0;
        } else {
            let (exp_r, _, out_zero) = mixed_cfft_bfp32_in_place(
                row_plan,
                &mut re[off..off + cols],
                &mut im[off..off + cols],
                &mut s_re[..cols],
                &mut s_im[..cols],
                true,
            );
            *rexp = if out_zero { 0 } else { base_exp + exp_r };
        }
    }
}
