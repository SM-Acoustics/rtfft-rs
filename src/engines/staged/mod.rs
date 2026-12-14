// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Time-distributed zero-extra-RAM DIT in-place real FFT engine (`rfft_forward_step` /
//! `rfft_inverse_step`).

mod bitrev;
mod scalar;
mod simd;

use crate::backend::Backend;
use crate::simd::prelude::*;
use bitrev::{pack_time_bitrev, unpack_time_scalar, unpack_time_simd};
use scalar::{
    c2r_preprocess_in_place_bitrev_scalar, r2c_untangle_in_place_scalar, radix4_stage01_scalar,
    stage_scalar,
};
use simd::{
    c2r_preprocess_in_place_bitrev_simd, r2c_untangle_in_place_simd, radix4_stage01_simd,
    stage_half4_simd, stage_half8_simd, stage_native_simd,
};

/// Radix-2 DIT stage of half-width `half` on the dispatched instruction set.
#[inline(always)]
fn stage_simd<I: Isa>(
    isa: I,
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
    half: usize,
    inverse: bool,
) {
    match half {
        4 => stage_half4_simd(isa, re, im, m, inverse),
        8 => stage_half8_simd(isa, re, im, m, inverse),
        _ => stage_native_simd(isa, re, im, m, half, inverse),
    }
}

/// One forward staged step on the dispatched instruction set.
struct StagedFwdKernel<'a> {
    step: usize,
    total_steps: usize,
    time_in: &'a [f32],
    spec_re: &'a mut [f32],
    spec_im: &'a mut [f32],
    m: usize,
}

impl Kernel for StagedFwdKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        let Self {
            step,
            total_steps,
            time_in,
            spec_re,
            spec_im,
            m,
        } = self;
        isa.vectorize(
            #[inline(always)]
            || {
                if step == 0 {
                    pack_time_bitrev(time_in, &mut spec_re[..m], &mut spec_im[..m], m);
                    radix4_stage01_simd(isa, &mut spec_re[..m], &mut spec_im[..m], m, false);
                } else if step + 1 == total_steps {
                    r2c_untangle_in_place_simd(isa, spec_re, spec_im, m);
                } else {
                    let half = 2usize << step;
                    stage_simd(isa, &mut spec_re[..m], &mut spec_im[..m], m, half, false);
                }
            },
        );
    }
}

/// One inverse staged step on the dispatched instruction set.
struct StagedInvKernel<'a> {
    step: usize,
    total_steps: usize,
    spec_re: &'a mut [f32],
    spec_im: &'a mut [f32],
    time_out: &'a mut [f32],
    m: usize,
}

impl Kernel for StagedInvKernel<'_> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, isa: I) {
        let Self {
            step,
            total_steps,
            spec_re,
            spec_im,
            time_out,
            m,
        } = self;
        isa.vectorize(
            #[inline(always)]
            || {
                if step == 0 {
                    c2r_preprocess_in_place_bitrev_simd(isa, spec_re, spec_im, m);
                    radix4_stage01_simd(isa, &mut spec_re[..m], &mut spec_im[..m], m, true);
                } else if step + 1 == total_steps {
                    unpack_time_simd(isa, spec_re, spec_im, time_out, m);
                } else {
                    let half = 2usize << step;
                    stage_simd(isa, &mut spec_re[..m], &mut spec_im[..m], m, half, true);
                }
            },
        );
    }
}

/// Executes one time-distributed forward staged step in-place in `(spec_re, spec_im)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn staged_fwd_step(
    backend: Backend,
    is_scalar: bool,
    step: usize,
    total_steps: usize,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    if !is_scalar {
        backend.dispatch(StagedFwdKernel {
            step,
            total_steps,
            time_in,
            spec_re,
            spec_im,
            m,
        });
    } else if step == 0 {
        pack_time_bitrev(time_in, &mut spec_re[..m], &mut spec_im[..m], m);
        radix4_stage01_scalar(&mut spec_re[..m], &mut spec_im[..m], m, false);
    } else if step + 1 == total_steps {
        r2c_untangle_in_place_scalar(spec_re, spec_im, m);
    } else {
        let half = 2usize << step;
        stage_scalar(&mut spec_re[..m], &mut spec_im[..m], m, half, false);
    }
}

/// Executes one time-distributed inverse staged step in-place in `(spec_re, spec_im)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn staged_inv_step(
    backend: Backend,
    is_scalar: bool,
    step: usize,
    total_steps: usize,
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    time_out: &mut [f32],
    m: usize,
) {
    if !is_scalar {
        backend.dispatch(StagedInvKernel {
            step,
            total_steps,
            spec_re,
            spec_im,
            time_out,
            m,
        });
    } else if step == 0 {
        c2r_preprocess_in_place_bitrev_scalar(spec_re, spec_im, m);
        radix4_stage01_scalar(&mut spec_re[..m], &mut spec_im[..m], m, true);
    } else if step + 1 == total_steps {
        unpack_time_scalar(spec_re, spec_im, time_out, m);
    } else {
        let half = 2usize << step;
        stage_scalar(&mut spec_re[..m], &mut spec_im[..m], m, half, true);
    }
}
