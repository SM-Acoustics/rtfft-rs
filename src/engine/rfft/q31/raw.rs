// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Raw slice and word-abstracted Q1.31 BFP-32 real FFT/IFFT primitives.

use crate::error::FftError;
use crate::plan::fft::FftSize;

pub use super::{
    Q31FftState, Q31StagedFftState, Q31StepState, ZERO_SPECTRUM_EXP, fft_q31_staged_steps,
    fft_q31_supports_size, irfft_q31_scratch_len_i32, q31_fft_steps, q31_fft_supports,
    q31_irfft_words, q31_rfft_words, rfft_q31_scratch_len_i32,
};
pub use crate::engine::cfft::q31::bfp::{
    Words32, Words64, acc_i64_to_q31_spectrum_in_place, load_i32_from_i16, load_i64_from_i16,
    q31_spectrum_to_i32, q31_spectrum_to_q15, round_shift_even_i32, round_shift_even_i64,
    scale_rne_sat, store_i32_to_i16, store_i64_to_i16,
};
pub use crate::engine::cfft::q31::stages::{q31_irfft_sample, q31_irfft_step, q31_rfft_step};

/// Executes one bounded-cost forward Q1.31 BFP-32 real FFT step
/// (`step` in `0..fft_q31_staged_steps(size)`) inside caller-owned `scratch`
/// (`scratch.len() >= rfft_q31_scratch_len_i32(size)`).
///
/// - `time_in` (`len == size.len()`) is read only at `step == 0` (may be `&[]` on later steps).
/// - `spec_re` and `spec_im` (`len == size.bins()`) are written only on the final step
///   (`step + 1 == fft_q31_staged_steps(size)`).
/// - Returns `Ok(Some(exp))` on the final step where
///   `X[k] = ((spec_re[k] + j * spec_im[k]) / 2^31) * 2^exp` (`0` for an all-zero input), and
///   `Ok(None)` on intermediate steps.
/// - Produces bit-identical output and block exponent to [`rfft_q31_bfp_with_scratch`].
///
/// # Errors
/// - [`FftError::UnsupportedSize`] if `size` is outside `N64..=N2048`.
/// - [`FftError::InvalidStep`] if `step >= fft_q31_staged_steps(size)`.
/// - [`FftError::ScratchTooSmall`] if `scratch.len() < rfft_q31_scratch_len_i32(size)`.
/// - [`FftError::BufferLenMismatch`] if `time_in` (at `step == 0`) or `spec_re`/`spec_im`
///   (on the final step) have the wrong length.
pub fn rfft_q31_bfp_step_with_scratch(
    size: FftSize,
    step: usize,
    time_in: &[i32],
    spec_re: &mut [i32],
    spec_im: &mut [i32],
    scratch: &mut [i32],
    state: &mut Q31StepState,
) -> Result<Option<i32>, FftError> {
    let n = size.len();
    if !fft_q31_supports_size(size) {
        return Err(FftError::UnsupportedSize { size: n });
    }
    let total_steps = fft_q31_staged_steps(size);
    if step >= total_steps {
        return Err(FftError::InvalidStep);
    }
    let req_scratch = rfft_q31_scratch_len_i32(size);
    if scratch.len() < req_scratch {
        return Err(FftError::ScratchTooSmall {
            required: req_scratch,
            provided: scratch.len(),
        });
    }
    if step == 0 && time_in.len() != n {
        return Err(FftError::BufferLenMismatch {
            expected: n,
            actual: time_in.len(),
        });
    }
    let bins = size.bins();
    if step + 1 == total_steps {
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
    }

    let res = q31_rfft_step(
        n,
        step,
        |i| time_in[i],
        -31,
        &mut scratch[..req_scratch],
        state,
    );
    if let Some(e_internal) = res {
        spec_re.copy_from_slice(&scratch[..bins]);
        spec_im.copy_from_slice(&scratch[bins..2 * bins]);
        if state.zero {
            Ok(Some(0))
        } else {
            Ok(Some(e_internal.saturating_add(31)))
        }
    } else {
        Ok(None)
    }
}

/// Computes forward real-to-complex Q1.31 BFP-32 FFT (`N = 64 ..= 2048`) inside caller-owned
/// `scratch` (`scratch.len() >= rfft_q31_scratch_len_i32(size)`).
///
/// Returns the block exponent `exp` such that
/// `X[k] = ((spec_re[k] + j * spec_im[k]) / 2^31) * 2^exp` (`0` for an all-zero input),
/// bit-identical to running [`rfft_q31_bfp_step_with_scratch`] over all steps.
///
/// # Errors
/// - [`FftError::UnsupportedSize`] if `size` is outside `N64..=N2048`.
/// - [`FftError::BufferLenMismatch`] if `time_in.len() != N` or
///   `spec_re.len() != N/2 + 1` or `spec_im.len() != N/2 + 1`.
/// - [`FftError::ScratchTooSmall`] if `scratch.len() < N + 2`.
pub fn rfft_q31_bfp_with_scratch(
    size: FftSize,
    time_in: &[i32],
    spec_re: &mut [i32],
    spec_im: &mut [i32],
    scratch: &mut [i32],
) -> Result<i32, FftError> {
    let n = size.len();
    if !fft_q31_supports_size(size) {
        return Err(FftError::UnsupportedSize { size: n });
    }
    let bins = size.bins();
    if time_in.len() != n {
        return Err(FftError::BufferLenMismatch {
            expected: n,
            actual: time_in.len(),
        });
    }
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
    let req_scratch = rfft_q31_scratch_len_i32(size);
    if scratch.len() < req_scratch {
        return Err(FftError::ScratchTooSmall {
            required: req_scratch,
            provided: scratch.len(),
        });
    }

    let mut state = Q31StepState::new();
    let mut exp = 0i32;
    let steps = fft_q31_staged_steps(size);
    for step in 0..steps {
        if let Some(e) = rfft_q31_bfp_step_with_scratch(
            size, step, time_in, spec_re, spec_im, scratch, &mut state,
        )? {
            exp = e;
        }
    }
    Ok(exp)
}

/// Executes one bounded-cost normalized inverse Q1.31 BFP-32 real FFT step
/// (`step` in `0..fft_q31_staged_steps(size)`) inside caller-owned `scratch`
/// (`scratch.len() >= irfft_q31_scratch_len_i32(size)`).
///
/// - `spec_re`, `spec_im` (`len == size.bins()`) and `exponent` are read only at
///   `step == 0` (the slices may be `&[]` on later steps). DC and Nyquist imaginary components
///   are treated as `0` to enforce Hermitian symmetry.
/// - `time_out` (`len == size.len()`) is written only on the final step
///   (`step + 1 == fft_q31_staged_steps(size)`), including `1 / N` normalization and symmetric
///   saturation to `[-i32::MAX, +i32::MAX]`.
/// - Returns `Ok(Some(sat_count))` on the final step and `Ok(None)` on intermediate steps,
///   bit-identical to [`irfft_q31_bfp_with_scratch`].
///
/// # Errors
/// - [`FftError::UnsupportedSize`] if `size` is outside `N64..=N2048`.
/// - [`FftError::InvalidStep`] if `step >= fft_q31_staged_steps(size)`.
/// - [`FftError::ScratchTooSmall`] if `scratch.len() < irfft_q31_scratch_len_i32(size)`.
/// - [`FftError::BufferLenMismatch`] if `spec_re`/`spec_im` (at `step == 0`) or `time_out`
///   (on the final step) have the wrong length.
#[allow(clippy::too_many_arguments)]
pub fn irfft_q31_bfp_step_with_scratch(
    size: FftSize,
    step: usize,
    spec_re: &[i32],
    spec_im: &[i32],
    exponent: i32,
    time_out: &mut [i32],
    scratch: &mut [i32],
    state: &mut Q31StepState,
) -> Result<Option<u64>, FftError> {
    let n = size.len();
    if !fft_q31_supports_size(size) {
        return Err(FftError::UnsupportedSize { size: n });
    }
    let total_steps = fft_q31_staged_steps(size);
    if step >= total_steps {
        return Err(FftError::InvalidStep);
    }
    let req_scratch = irfft_q31_scratch_len_i32(size);
    if scratch.len() < req_scratch {
        return Err(FftError::ScratchTooSmall {
            required: req_scratch,
            provided: scratch.len(),
        });
    }
    let bins = size.bins();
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
        scratch[..bins].copy_from_slice(spec_re);
        scratch[bins..2 * bins].copy_from_slice(spec_im);
        // Enforce real DC and Nyquist bins so spurious imaginary values cannot distort headroom.
        scratch[bins] = 0;
        scratch[2 * bins - 1] = 0;
    }
    if step + 1 == total_steps && time_out.len() != n {
        return Err(FftError::BufferLenMismatch {
            expected: n,
            actual: time_out.len(),
        });
    }

    let e_x = exponent.saturating_sub(31);
    let res = q31_irfft_step(n, step, e_x, &mut scratch[..req_scratch], state);
    if let Some(e_t) = res {
        if state.zero {
            time_out.fill(0);
            return Ok(Some(0));
        }
        let sh = e_t.saturating_add(31);
        let mut sats = 0u64;
        for (i, dst) in time_out.iter_mut().enumerate() {
            let v = q31_irfft_sample(&scratch[..req_scratch], n, i);
            let (q, sat) = scale_rne_sat(v, sh, -(i32::MAX as i64), i32::MAX as i64);
            *dst = q as i32;
            if sat {
                sats = sats.saturating_add(1);
            }
        }
        Ok(Some(sats))
    } else {
        Ok(None)
    }
}

/// Computes normalized inverse complex-to-real Q1.31 BFP-32 FFT (`N = 64 ..= 2048`) inside
/// caller-owned `scratch` (`scratch.len() >= irfft_q31_scratch_len_i32(size)`).
///
/// Applies `1 / N` normalization in the block exponent, rounds once (RNE) to Q1.31 with
/// symmetric saturation to `[-i32::MAX, +i32::MAX]`, and returns the number of saturated output
/// samples. Bit-identical to running [`irfft_q31_bfp_step_with_scratch`] over all steps.
///
/// # Errors
/// - [`FftError::UnsupportedSize`] if `size` is outside `N64..=N2048`.
/// - [`FftError::BufferLenMismatch`] if `spec_re.len() != N/2 + 1`,
///   `spec_im.len() != N/2 + 1`, or `time_out.len() != N`.
/// - [`FftError::ScratchTooSmall`] if `scratch.len() < 2 * N + 2`.
pub fn irfft_q31_bfp_with_scratch(
    size: FftSize,
    spec_re: &[i32],
    spec_im: &[i32],
    exponent: i32,
    time_out: &mut [i32],
    scratch: &mut [i32],
) -> Result<u64, FftError> {
    let n = size.len();
    if !fft_q31_supports_size(size) {
        return Err(FftError::UnsupportedSize { size: n });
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
    if time_out.len() != n {
        return Err(FftError::BufferLenMismatch {
            expected: n,
            actual: time_out.len(),
        });
    }
    let req_scratch = irfft_q31_scratch_len_i32(size);
    if scratch.len() < req_scratch {
        return Err(FftError::ScratchTooSmall {
            required: req_scratch,
            provided: scratch.len(),
        });
    }

    let mut state = Q31StepState::new();
    let mut sats = 0u64;
    let steps = fft_q31_staged_steps(size);
    for step in 0..steps {
        if let Some(s) = irfft_q31_bfp_step_with_scratch(
            size, step, spec_re, spec_im, exponent, time_out, scratch, &mut state,
        )? {
            sats = s;
        }
    }
    Ok(sats)
}
