// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Pure scalar Stockham Radix-4 / Radix-8 real FFT engine
//! (`SimdBackend::scalar()`, `Level::Fallback`, and FPU microcontrollers).

mod pass0;
mod real;
pub(crate) mod stage;

use crate::fft::FftSize;
use pass0::{
    stockham_r4_pass0_split_inv_scalar, stockham_r4_pass0_time_scalar,
    stockham_r8_pass0_split_inv_scalar, stockham_r8_pass0_time_scalar,
};
use real::{c2r_preprocess_natural_scalar, r2c_untangle_scalar};
pub(crate) use stage::{stockham_r4_final_inv_interleave_scalar, stockham_r4_stage_scalar};

/// Complete scalar forward real FFT (`time_in[..N]` -> split-complex `spec_re`, `spec_im`).
#[inline(always)]
pub(crate) fn rfft_forward_scalar(
    size: FftSize,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_re, sc_im) = scratch[..2 * m].split_at_mut(m);
    let (sp_re, sp_im) = (&mut spec_re[..m], &mut spec_im[..m]);
    let mut in_scratch = (num_passes & 1) == 1;

    let mut s = if first_is_r8 {
        if in_scratch {
            stockham_r8_pass0_time_scalar(time_in, sc_re, sc_im, m);
        } else {
            stockham_r8_pass0_time_scalar(time_in, sp_re, sp_im, m);
        }
        8
    } else {
        if in_scratch {
            stockham_r4_pass0_time_scalar(time_in, sc_re, sc_im, m);
        } else {
            stockham_r4_pass0_time_scalar(time_in, sp_re, sp_im, m);
        }
        4
    };

    while s < m {
        if in_scratch {
            stockham_r4_stage_scalar(sc_re, sc_im, sp_re, sp_im, m, s, false);
        } else {
            stockham_r4_stage_scalar(sp_re, sp_im, sc_re, sc_im, m, s, false);
        }
        in_scratch = !in_scratch;
        s <<= 2;
    }

    r2c_untangle_scalar(sc_re, sc_im, spec_re, spec_im, m);
}

/// Complete scalar normalized inverse real FFT (split-complex `spec_re`, `spec_im` ->
/// `time_out[..N]`).
#[inline(always)]
pub(crate) fn rfft_inverse_scalar(
    size: FftSize,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
) {
    let m = size.half_len();
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_re, sc_im) = scratch[..2 * m].split_at_mut(m);
    {
        let (to_re, to_im) = time_out[..2 * m].split_at_mut(m);
        let mut in_scratch = (num_passes & 1) == 1;

        if in_scratch {
            c2r_preprocess_natural_scalar(spec_re, spec_im, sc_re, sc_im, m);
        } else {
            c2r_preprocess_natural_scalar(spec_re, spec_im, to_re, to_im, m);
        }

        let mut s = if first_is_r8 {
            if in_scratch {
                stockham_r8_pass0_split_inv_scalar(sc_re, sc_im, to_re, to_im, m);
            } else {
                stockham_r8_pass0_split_inv_scalar(to_re, to_im, sc_re, sc_im, m);
            }
            8
        } else {
            if in_scratch {
                stockham_r4_pass0_split_inv_scalar(sc_re, sc_im, to_re, to_im, m);
            } else {
                stockham_r4_pass0_split_inv_scalar(to_re, to_im, sc_re, sc_im, m);
            }
            4
        };
        in_scratch = !in_scratch;

        while s * 4 < m {
            if in_scratch {
                stockham_r4_stage_scalar(sc_re, sc_im, to_re, to_im, m, s, true);
            } else {
                stockham_r4_stage_scalar(to_re, to_im, sc_re, sc_im, m, s, true);
            }
            in_scratch = !in_scratch;
            s <<= 2;
        }
    }

    stockham_r4_final_inv_interleave_scalar(sc_re, sc_im, time_out, m);
}
