// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Time-distributed (staged) Q1.15 BFP real FFT/IFFT entry points.

use super::{
    Q15StepState, fixed_fft_scratch_len_i32, fixed_fft_staged_steps, fixed_fft_supports_size,
};
use crate::engine::cfft::q15::helpers::sat_i16_from_i32;
use crate::engine::cfft::q15::stages::{
    bit_reverse, cfft_radix2_bfp_stage, normalize_shift, spectrum_peak, write_q15_inverse_output,
};
use crate::error::FftError;
use crate::plan::fft::FftSize;

/// Executes one bounded-cost forward Q1.15 BFP RFFT stage (`step` in `0..fixed_fft_staged_steps(size)`)
/// inside caller-owned `scratch` (`len >= 2 * N`).
///
/// Produces bit-identical output and block exponent to [`super::rfft_q15_bfp_with_scratch`].
/// Returns `Ok(Some(exp))` on the final step (`step + 1 == fixed_fft_staged_steps(size)`) and
/// `Ok(None)` on intermediate steps.
pub fn rfft_q15_bfp_step_with_scratch(
    size: FftSize,
    step: usize,
    time_in: &[i16],
    spec_re: &mut [i16],
    spec_im: &mut [i16],
    scratch: &mut [i32],
    state: &mut Q15StepState,
) -> Result<Option<i8>, FftError> {
    let n = size.len();
    if !fixed_fft_supports_size(size) {
        return Err(FftError::UnsupportedSize { size: n });
    }
    let total_steps = fixed_fft_staged_steps(size);
    if step >= total_steps {
        return Err(FftError::InvalidStep);
    }
    let bins = size.bins();
    if spec_re.len() != bins {
        return Err(FftError::BufferLenMismatch {
            expected: bins,
            actual: spec_re.len(),
        });
    }
    if spec_im.len() != bins {
        return Err(FftError::BufferLenMismatch {
            expected: bins,
            actual: spec_im.len(),
        });
    }
    let req_scratch = fixed_fft_scratch_len_i32(size);
    if scratch.len() < req_scratch {
        return Err(FftError::ScratchTooSmall {
            required: req_scratch,
            provided: scratch.len(),
        });
    }

    let (re, im) = scratch[..req_scratch].split_at_mut(n);
    if step == 0 {
        if time_in.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: time_in.len(),
            });
        }
        let mut peak = 0u32;
        for &v in time_in {
            peak = peak.max((v as i32).unsigned_abs());
        }
        if peak == 0 {
            state.is_zero = true;
            state.exp_acc = 0;
            spec_re.fill(0);
            spec_im.fill(0);
        } else {
            state.is_zero = false;
            let pre_shift = normalize_shift(peak);
            let bits = size.log2();
            for (i, dst) in re.iter_mut().enumerate() {
                let src = bit_reverse(i, bits);
                *dst = (time_in[src] as i32) << pre_shift;
            }
            im.fill(0);
            let shift = cfft_radix2_bfp_stage(re, im, n, 1, false);
            state.exp_acc = shift - pre_shift as i32;
        }
    } else if !state.is_zero {
        let half = 1usize << step;
        state.exp_acc += cfft_radix2_bfp_stage(re, im, n, half, false);
    }

    if step + 1 == total_steps {
        if state.is_zero {
            return Ok(Some(0));
        }
        let exp = state.exp_acc.clamp(i8::MIN as i32, i8::MAX as i32) as i8;
        for k in 0..bins {
            spec_re[k] = sat_i16_from_i32(re[k]);
            spec_im[k] = sat_i16_from_i32(im[k]);
        }
        spec_im[0] = 0;
        spec_im[bins - 1] = 0;
        Ok(Some(exp))
    } else {
        Ok(None)
    }
}

/// Executes one bounded-cost normalized inverse Q1.15 BFP RFFT stage
/// (`step` in `0..fixed_fft_staged_steps(size)`) inside caller-owned `scratch` (`len >= 2 * N`).
///
/// Produces bit-identical output and saturation count to [`super::irfft_q15_bfp_with_scratch`].
/// Returns `Ok(Some(sat_count))` on the final step and `Ok(None)` on intermediate steps.
#[allow(clippy::too_many_arguments)]
pub fn irfft_q15_bfp_step_with_scratch(
    size: FftSize,
    step: usize,
    spec_re: &[i16],
    spec_im: &[i16],
    exponent: i8,
    time_out: &mut [i16],
    scratch: &mut [i32],
    state: &mut Q15StepState,
) -> Result<Option<u64>, FftError> {
    let n = size.len();
    if !fixed_fft_supports_size(size) {
        return Err(FftError::UnsupportedSize { size: n });
    }
    let total_steps = fixed_fft_staged_steps(size);
    if step >= total_steps {
        return Err(FftError::InvalidStep);
    }
    let half = size.half_len();
    let bins = size.bins();
    let req_scratch = fixed_fft_scratch_len_i32(size);
    if scratch.len() < req_scratch {
        return Err(FftError::ScratchTooSmall {
            required: req_scratch,
            provided: scratch.len(),
        });
    }

    let (re, im) = scratch[..req_scratch].split_at_mut(n);
    if step == 0 {
        if spec_re.len() != bins {
            return Err(FftError::BufferLenMismatch {
                expected: bins,
                actual: spec_re.len(),
            });
        }
        if spec_im.len() != bins {
            return Err(FftError::BufferLenMismatch {
                expected: bins,
                actual: spec_im.len(),
            });
        }
        let peak = spectrum_peak(spec_re, spec_im, half);
        if peak == 0 {
            state.is_zero = true;
            state.exp_acc = 0;
        } else {
            state.is_zero = false;
            let pre_shift = normalize_shift(peak);
            let bits = size.log2();
            re[0] = (spec_re[0] as i32) << pre_shift;
            im[0] = 0;
            let br_half = bit_reverse(half, bits);
            re[br_half] = (spec_re[half] as i32) << pre_shift;
            im[br_half] = 0;
            for k in 1..half {
                let r = (spec_re[k] as i32) << pre_shift;
                let i = (spec_im[k] as i32) << pre_shift;
                let br_k = bit_reverse(k, bits);
                let br_nk = bit_reverse(n - k, bits);
                re[br_k] = r;
                im[br_k] = i;
                re[br_nk] = r;
                im[br_nk] = -i;
            }
            let shift = cfft_radix2_bfp_stage(re, im, n, 1, true);
            state.exp_acc = (exponent as i32) + shift - (pre_shift as i32) - (size.log2() as i32);
        }
    } else if !state.is_zero {
        let stage_half = 1usize << step;
        state.exp_acc += cfft_radix2_bfp_stage(re, im, n, stage_half, true);
    }

    if step + 1 == total_steps {
        if time_out.len() != n {
            return Err(FftError::BufferLenMismatch {
                expected: n,
                actual: time_out.len(),
            });
        }
        if state.is_zero {
            time_out.fill(0);
            return Ok(Some(0));
        }
        Ok(Some(write_q15_inverse_output(re, state.exp_acc, time_out)))
    } else {
        Ok(None)
    }
}
