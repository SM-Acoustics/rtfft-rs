// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free 2D BFP-32 core passes (forward & unscaled inverse) with per-pencil alignment and
//! L1d-tiled (`TILE = 16`, `0 B` stack tile) split-complex transposition.

use crate::engine::mixed_radix::bfp::kernel::mixed_cfft_bfp32_in_place;
use crate::engine::nd::bfp::common::align_pencil_to_shared_exp;
use crate::plan::factor::FactorPlan;
use crate::plan::layout::OutputLayout;

/// L1d tile edge for split-complex `i32` transposition (`16 x 16 x 2 x 4 B = 2,048 B` per side,
/// `4 KiB` working set, zero stack array).
const TILE_I32: usize = 16;

#[inline(never)]
fn transpose_tiled_i32_pair(
    src_re: &[i32],
    src_im: &[i32],
    dst_re: &mut [i32],
    dst_im: &mut [i32],
    src_rows: usize,
    src_cols: usize,
) {
    let total = src_rows * src_cols;
    if src_rows == 0 || src_cols == 0 {
        return;
    }
    let (Some((sr, _)), Some((si, _)), Some((dr, _)), Some((di, _))) = (
        src_re.split_at_checked(total),
        src_im.split_at_checked(total),
        dst_re.split_at_mut_checked(total),
        dst_im.split_at_mut_checked(total),
    ) else {
        return;
    };

    let mut r0 = 0usize;
    while r0 < src_rows {
        let r_end = (r0 + TILE_I32).min(src_rows);
        let Some(row_off) = r0.checked_mul(src_cols) else {
            break;
        };
        let (Some((_, sr_tile)), Some((_, si_tile))) =
            (sr.split_at_checked(row_off), si.split_at_checked(row_off))
        else {
            break;
        };
        let mut c0 = 0usize;
        while c0 < src_cols {
            let c_len = (src_cols - c0).min(TILE_I32);
            let mut s_rows_r = sr_tile.chunks_exact(src_cols);
            let mut s_rows_i = si_tile.chunks_exact(src_cols);
            for r in r0..r_end {
                let (Some(s_row_r), Some(s_row_i)) = (s_rows_r.next(), s_rows_i.next()) else {
                    break;
                };
                for ((&vr, &vi), (d_col_r, d_col_i)) in
                    s_row_r.iter().zip(s_row_i.iter()).skip(c0).take(c_len).zip(
                        dr.chunks_exact_mut(src_rows)
                            .zip(di.chunks_exact_mut(src_rows))
                            .skip(c0)
                            .take(c_len),
                    )
                {
                    d_col_r[r] = vr;
                    d_col_i[r] = vi;
                }
            }
            c0 += TILE_I32;
        }
        r0 += TILE_I32;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(in crate::engine::nd) fn forward_2d_bfp32_core(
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
    if rows == 0 || cols == 0 {
        return;
    }
    let (Some((re, _)), Some((im, _)), Some((col_exps, _))) = (
        re.split_at_mut_checked(total),
        im.split_at_mut_checked(total),
        col_exps.split_at_mut_checked(cols),
    ) else {
        return;
    };
    let Some((row_exps, rest)) = scratch.split_at_mut_checked(rows) else {
        return;
    };
    let Some((_, rest)) = rest.split_at_mut_checked(2 * max_dim) else {
        return;
    };
    let Some((s_buf, rest)) = rest.split_at_mut_checked(2 * max_dim) else {
        return;
    };
    let Some((s_re, s_im)) = s_buf.split_at_mut_checked(max_dim) else {
        return;
    };
    let Some((t_buf, _)) = rest.split_at_mut_checked(2 * total) else {
        return;
    };
    let Some((t_re, t_im)) = t_buf.split_at_mut_checked(total) else {
        return;
    };

    let (Some((s_re_c, _)), Some((s_im_c, _))) = (
        s_re.split_at_mut_checked(cols),
        s_im.split_at_mut_checked(cols),
    ) else {
        return;
    };
    for ((row_r, row_i), rexp) in re
        .chunks_exact_mut(cols)
        .zip(im.chunks_exact_mut(cols))
        .zip(row_exps.iter_mut())
    {
        let (exp_r, _, is_zero) =
            mixed_cfft_bfp32_in_place(row_plan, row_r, row_i, s_re_c, s_im_c, false);
        *rexp = if is_zero { 0 } else { exp_r };
    }

    // L1d-tiled transpose (rows, cols) -> (cols, rows) so every column is contiguous.
    transpose_tiled_i32_pair(re, im, t_re, t_im, rows, cols);

    let (Some((s_re_r, _)), Some((s_im_r, _))) = (
        s_re.split_at_mut_checked(rows),
        s_im.split_at_mut_checked(rows),
    ) else {
        return;
    };
    for ((col_r, col_i), cexp) in t_re
        .chunks_exact_mut(rows)
        .zip(t_im.chunks_exact_mut(rows))
        .zip(col_exps.iter_mut())
    {
        let (base_exp, is_zero) = align_pencil_to_shared_exp(col_r, col_i, row_exps);
        if is_zero {
            col_r.fill(0);
            col_i.fill(0);
            *cexp = 0;
        } else {
            let (exp_c, _, out_zero) =
                mixed_cfft_bfp32_in_place(col_plan, col_r, col_i, s_re_r, s_im_r, false);
            *cexp = if out_zero { 0 } else { base_exp + exp_c };
        }
    }

    match layout {
        OutputLayout::Normal => transpose_tiled_i32_pair(t_re, t_im, re, im, cols, rows),
        OutputLayout::Transposed => {
            for (d, &s) in re.iter_mut().zip(t_re.iter()) {
                *d = s;
            }
            for (d, &s) in im.iter_mut().zip(t_im.iter()) {
                *d = s;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(in crate::engine::nd) fn inverse_2d_bfp32_core(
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
    if rows == 0 || cols == 0 {
        return;
    }
    let (Some((re, _)), Some((im, _)), Some((col_exps, _)), Some((row_exps_out, _))) = (
        re.split_at_mut_checked(total),
        im.split_at_mut_checked(total),
        col_exps.split_at_checked(cols),
        row_exps_out.split_at_mut_checked(rows),
    ) else {
        return;
    };
    let Some((mid_exps, rest)) = scratch.split_at_mut_checked(cols) else {
        return;
    };
    let Some((_, rest)) = rest.split_at_mut_checked(2 * max_dim) else {
        return;
    };
    let Some((s_buf, rest)) = rest.split_at_mut_checked(2 * max_dim) else {
        return;
    };
    let Some((s_re, s_im)) = s_buf.split_at_mut_checked(max_dim) else {
        return;
    };
    let Some((t_buf, _)) = rest.split_at_mut_checked(2 * total) else {
        return;
    };
    let Some((t_re, t_im)) = t_buf.split_at_mut_checked(total) else {
        return;
    };

    match layout {
        OutputLayout::Normal => transpose_tiled_i32_pair(re, im, t_re, t_im, rows, cols),
        OutputLayout::Transposed => {
            for (d, &s) in t_re.iter_mut().zip(re.iter()) {
                *d = s;
            }
            for (d, &s) in t_im.iter_mut().zip(im.iter()) {
                *d = s;
            }
        }
    }

    let (Some((s_re_r, _)), Some((s_im_r, _))) = (
        s_re.split_at_mut_checked(rows),
        s_im.split_at_mut_checked(rows),
    ) else {
        return;
    };
    for ((col_r, col_i), (&cexp, mexp)) in t_re
        .chunks_exact_mut(rows)
        .zip(t_im.chunks_exact_mut(rows))
        .zip(col_exps.iter().zip(mid_exps.iter_mut()))
    {
        let (exp_c, _, is_zero) =
            mixed_cfft_bfp32_in_place(col_plan, col_r, col_i, s_re_r, s_im_r, true);
        *mexp = if is_zero { 0 } else { cexp + exp_c };
    }

    // L1d-tiled transpose (cols, rows) -> (rows, cols) before contiguous row IFFTs.
    transpose_tiled_i32_pair(t_re, t_im, re, im, cols, rows);

    let (Some((s_re_c, _)), Some((s_im_c, _))) = (
        s_re.split_at_mut_checked(cols),
        s_im.split_at_mut_checked(cols),
    ) else {
        return;
    };
    for ((row_r, row_i), rexp) in re
        .chunks_exact_mut(cols)
        .zip(im.chunks_exact_mut(cols))
        .zip(row_exps_out.iter_mut())
    {
        let (base_exp, is_zero) = align_pencil_to_shared_exp(row_r, row_i, mid_exps);
        if is_zero {
            *rexp = 0;
        } else {
            let (exp_r, _, out_zero) =
                mixed_cfft_bfp32_in_place(row_plan, row_r, row_i, s_re_c, s_im_c, true);
            *rexp = if out_zero { 0 } else { base_exp + exp_r };
        }
    }
}
