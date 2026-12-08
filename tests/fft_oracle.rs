// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SM-ENG-006 v3 oracle residuals: the power-of-two, mixed-radix and Bluestein transforms of all
//! four domains against an O(N^2) double-double DFT (`support::dft_dd`), on inputs from the
//! Q1.15 grid so every domain transforms the same exact numbers.
//!
//! Metric: `rel_l2 = ||X - X_ref||_2 / ||X_ref||_2` over the whole spectrum (`SNR = -20 log10`).
//! Tolerances are the SNR floors the per-family suites already assert (`tests/*_suite.rs`), so
//! this file adds the evidence report without introducing a second, different contract.
//! With `SM_ORACLE_RESIDUALS_OUT` set, the raw maxima and their ABNT NBR 5891:2014 summary are
//! written there after every assertion passed.
#![cfg(all(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]

mod support;

use rtfft::{Backend, FftSize};
use support::{Family, SplitMix64, dft_dd, q15_grid, rel_l2, write_report};

const SEED: u64 = 0x5EED_0006_0F2F_0AC1;
const AMP: f64 = 0.9; // the "0 dBFS" amplitude of the fixed-point suites
const POW2: [FftSize; 3] = [FftSize::N64, FftSize::N256, FftSize::N1024];
const MIXED: [usize; 2] = [60, 360];
const PRIMES: [usize; 2] = [97, 251];

/// Tolerance on `rel_l2` for an SNR floor in dB.
fn floor(db: f64) -> f64 {
    10f64.powf(-db / 20.0)
}

struct Case {
    re: Vec<f64>,
    im: Vec<f64>,
    ref_re: Vec<f64>,
    ref_im: Vec<f64>,
}

impl Case {
    fn complex(rng: &mut SplitMix64, n: usize) -> Self {
        let (re, im) = (q15_grid(rng, n, AMP), q15_grid(rng, n, AMP));
        let (ref_re, ref_im) = dft_dd(&re, &im);
        Self {
            re,
            im,
            ref_re,
            ref_im,
        }
    }

    /// Real input; the reference keeps the `N / 2 + 1` bins a real FFT returns.
    fn real(rng: &mut SplitMix64, n: usize) -> Self {
        let re = q15_grid(rng, n, AMP);
        let (mut ref_re, mut ref_im) = dft_dd(&re, &vec![0.0; n]);
        ref_re.truncate(n / 2 + 1);
        ref_im.truncate(n / 2 + 1);
        Self {
            im: vec![0.0; n],
            re,
            ref_re,
            ref_im,
        }
    }

    fn err(&self, re: &[f64], im: &[f64]) -> f64 {
        rel_l2((&self.ref_re, &self.ref_im), (re, im))
    }
}

fn to_f64<T: Copy + Into<f64>>(v: &[T], scale: f64) -> Vec<f64> {
    v.iter().map(|&x| x.into() * scale).collect()
}

fn q31(v: &[f64]) -> Vec<i32> {
    v.iter().map(|&x| rtfft::q31::f64_to_q31(x)).collect()
}

fn q15(v: &[f64]) -> Vec<i16> {
    v.iter().map(|&x| rtfft::q15::f64_to_q15(x)).collect()
}

fn pow2_real(c: &Case, size: FftSize) -> [f64; 4] {
    let (n, bins, b) = (size.len(), size.bins(), Backend::auto());
    let x32: Vec<f32> = c.re.iter().map(|&v| v as f32).collect();
    let (mut r32, mut i32_) = (vec![0f32; bins], vec![0f32; bins]);
    let p = rtfft::f32::RfftPlan::with_backend(size, b);
    p.forward(
        &x32,
        &mut r32,
        &mut i32_,
        &mut vec![0f32; size.scratch_len()],
    )
    .unwrap();
    let e32 = c.err(&to_f64(&r32, 1.0), &to_f64(&i32_, 1.0));

    let p = rtfft::f64::RfftPlan::new(n).unwrap();
    let (mut r64, mut i64_) = (vec![0f64; bins], vec![0f64; bins]);
    p.forward(&c.re, &mut r64, &mut i64_, &mut vec![0f64; p.scratch_len()])
        .unwrap();
    let e64 = c.err(&r64, &i64_);

    let p = rtfft::q31::RfftPlan::new(size).unwrap();
    let (mut rq, mut iq) = (vec![0i32; bins], vec![0i32; bins]);
    let exp = p.forward(
        &q31(&c.re),
        &mut rq,
        &mut iq,
        &mut vec![0i32; p.forward_scratch_len()],
    );
    let s = 2f64.powi(exp.unwrap()) / rtfft::q31::Q31_SCALE_F64;
    let eq31 = c.err(&to_f64(&rq, s), &to_f64(&iq, s));

    let p = rtfft::q15::RfftPlan::new(size).unwrap();
    let (mut rh, mut ih) = (vec![0i16; bins], vec![0i16; bins]);
    let exp = p.forward(
        &q15(&c.re),
        &mut rh,
        &mut ih,
        &mut vec![0i32; p.scratch_len()],
    );
    let s = 2f64.powi(i32::from(exp.unwrap())) / rtfft::q15::Q15_SCALE_F64;
    [e32, e64, eq31, c.err(&to_f64(&rh, s), &to_f64(&ih, s))]
}

fn pow2_complex(c: &Case, n: usize) -> [f64; 4] {
    let (b, re32, im32) = (Backend::auto(), f32s(&c.re), f32s(&c.im));
    let p = rtfft::f32::CfftPlan::with_backend(n, b).unwrap();
    let (mut r, mut i) = (vec![0f32; n], vec![0f32; n]);
    p.forward(
        &re32,
        &im32,
        &mut r,
        &mut i,
        &mut vec![0f32; p.scratch_len()],
    )
    .unwrap();
    let e32 = c.err(&to_f64(&r, 1.0), &to_f64(&i, 1.0));

    let p = rtfft::f64::CfftPlan::with_backend(n, b).unwrap();
    let (mut r, mut i) = (vec![0f64; n], vec![0f64; n]);
    p.forward(
        &c.re,
        &c.im,
        &mut r,
        &mut i,
        &mut vec![0f64; p.scratch_len()],
    )
    .unwrap();
    let e64 = c.err(&r, &i);

    let p = rtfft::q31::CfftPlan::new(n).unwrap();
    let (mut r, mut i) = (vec![0i32; n], vec![0i32; n]);
    let s = 2f64.powi(p.forward(&q31(&c.re), &q31(&c.im), &mut r, &mut i).unwrap());
    let eq31 = c.err(
        &to_f64(&r, s / rtfft::q31::Q31_SCALE_F64),
        &to_f64(&i, s / rtfft::q31::Q31_SCALE_F64),
    );

    let p = rtfft::q15::CfftPlan::new(n).unwrap();
    let (mut r, mut i) = (vec![0i16; n], vec![0i16; n]);
    let exp = p.forward(
        &q15(&c.re),
        &q15(&c.im),
        &mut r,
        &mut i,
        &mut vec![0i32; p.scratch_len()],
    );
    let s = 2f64.powi(exp.unwrap()) / rtfft::q15::Q15_SCALE_F64;
    [e32, e64, eq31, c.err(&to_f64(&r, s), &to_f64(&i, s))]
}

fn mixed(c: &Case, n: usize) -> [f64; 4] {
    let (b, re32, im32) = (Backend::auto(), f32s(&c.re), f32s(&c.im));
    let p = rtfft::f32::MixedCfftPlan::with_backend(n, b).unwrap();
    let (mut r, mut i) = (vec![0f32; n], vec![0f32; n]);
    p.forward(
        &re32,
        &im32,
        &mut r,
        &mut i,
        &mut vec![0f32; p.scratch_len()],
    )
    .unwrap();
    let e32 = c.err(&to_f64(&r, 1.0), &to_f64(&i, 1.0));

    let p = rtfft::f64::MixedCfftPlan::with_backend(n, b).unwrap();
    let (mut r, mut i) = (vec![0f64; n], vec![0f64; n]);
    p.forward(
        &c.re,
        &c.im,
        &mut r,
        &mut i,
        &mut vec![0f64; p.scratch_len()],
    )
    .unwrap();
    let e64 = c.err(&r, &i);

    let p = rtfft::q31::MixedCfftPlan::new(n).unwrap();
    let (mut r, mut i) = (q31(&c.re), q31(&c.im));
    let exp = p.forward_in_place(&mut r, &mut i, &mut vec![0i32; p.scratch_len()]);
    let s = 2f64.powi(exp.unwrap()) / rtfft::q31::Q31_SCALE_F64;
    let eq31 = c.err(&to_f64(&r, s), &to_f64(&i, s));

    let p = rtfft::q15::MixedCfftPlan::new(n).unwrap();
    let (mut r, mut i) = (q15(&c.re), q15(&c.im));
    let exp = p.forward_in_place(&mut r, &mut i, &mut vec![0i32; p.scratch_len()]);
    let s = 2f64.powi(i32::from(exp.unwrap())) / rtfft::q15::Q15_SCALE_F64;
    [e32, e64, eq31, c.err(&to_f64(&r, s), &to_f64(&i, s))]
}

fn bluestein(c: &Case, n: usize) -> [f64; 4] {
    let (b, re32, im32) = (Backend::auto(), f32s(&c.re), f32s(&c.im));
    let p = rtfft::f32::BluesteinPlan::with_backend(n, b).unwrap();
    let (mut pb, mut sc) = (vec![0f32; p.plan_len()], vec![0f32; p.scratch_len()]);
    p.init_plan_buf(&mut pb, &mut sc).unwrap();
    let (mut r, mut i) = (vec![0f32; n], vec![0f32; n]);
    p.forward(&re32, &im32, &mut r, &mut i, &pb, &mut sc)
        .unwrap();
    let e32 = c.err(&to_f64(&r, 1.0), &to_f64(&i, 1.0));

    let p = rtfft::f64::BluesteinPlan::with_backend(n, b).unwrap();
    let (mut pb, mut sc) = (vec![0f64; p.plan_len()], vec![0f64; p.scratch_len()]);
    p.init_plan_buf(&mut pb, &mut sc).unwrap();
    let (mut r, mut i) = (vec![0f64; n], vec![0f64; n]);
    p.forward(&c.re, &c.im, &mut r, &mut i, &pb, &mut sc)
        .unwrap();
    let e64 = c.err(&r, &i);

    let p = rtfft::q31::BluesteinPlan::new(n).unwrap();
    let (mut pb, mut sc) = (vec![0i32; p.plan_len()], vec![0i32; p.scratch_len()]);
    p.init_plan_buf(&mut pb, &mut sc).unwrap();
    let (mut r, mut i) = (q31(&c.re), q31(&c.im));
    let exp = p.forward_in_place(&mut r, &mut i, &pb, &mut sc);
    let s = 2f64.powi(exp.unwrap()) / rtfft::q31::Q31_SCALE_F64;
    let eq31 = c.err(&to_f64(&r, s), &to_f64(&i, s));

    let p = rtfft::q15::BluesteinPlan::new(n).unwrap();
    let (mut pb, mut sc) = (vec![0i32; p.plan_len()], vec![0i32; p.scratch_len()]);
    p.init_plan_buf(&mut pb, &mut sc).unwrap();
    let (mut r, mut i) = (q15(&c.re), q15(&c.im));
    let exp = p.forward_in_place(&mut r, &mut i, &pb, &mut sc);
    let s = 2f64.powi(i32::from(exp.unwrap())) / rtfft::q15::Q15_SCALE_F64;
    [e32, e64, eq31, c.err(&to_f64(&r, s), &to_f64(&i, s))]
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// (algorithm, `[f32, f64, q31, q15]` SNR floors in dB, per-size errors in that order).
type Group = (&'static str, [f64; 4], Vec<[f64; 4]>);

#[test]
fn all_domains_match_double_double_dft_oracle() {
    let mut rng = SplitMix64(SEED);
    // SNR floors from tests/*_suite.rs.
    let mut groups: Vec<Group> = vec![
        ("rfft_pow2", [120.0, 290.0, 148.0, 56.0], Vec::new()),
        ("cfft_pow2", [120.0, 290.0, 140.0, 62.0], Vec::new()),
        ("mixed_cfft", [120.0, 290.0, 140.0, 75.0], Vec::new()),
        ("bluestein", [120.0, 275.0, 140.0, 75.0], Vec::new()),
    ];
    for size in POW2 {
        groups[0]
            .2
            .push(pow2_real(&Case::real(&mut rng, size.len()), size));
        groups[1].2.push(pow2_complex(
            &Case::complex(&mut rng, size.len()),
            size.len(),
        ));
    }
    for n in MIXED {
        groups[2].2.push(mixed(&Case::complex(&mut rng, n), n));
    }
    for n in PRIMES {
        groups[3].2.push(bluestein(&Case::complex(&mut rng, n), n));
    }

    let mut names = Vec::new();
    let mut fams = Vec::new();
    for (algo, floors, errs) in &groups {
        for (d, domain) in ["f32", "f64", "q31", "q15"].into_iter().enumerate() {
            let max = errs.iter().map(|e| e[d]).fold(0.0, f64::max);
            let tol = floor(floors[d]);
            let snr = -20.0 * max.log10();
            eprintln!("{algo}_{domain}: max rel_l2 {max:.3e} ({snr:.1} dB), tolerance {tol:.3e}");
            assert!(
                max <= tol,
                "{algo}_{domain}: rel_l2 {max:e} > {tol:e} ({floors:?} dB)"
            );
            names.push(format!("{algo}_{domain}"));
            fams.push((tol, max));
        }
    }
    let families: Vec<Family<'_>> = names
        .iter()
        .zip(&fams)
        .map(|(name, &(tolerance, max))| Family {
            name,
            tolerance,
            max: Some(max),
        })
        .collect();
    let extra = [
        (
            "metric",
            "\"rel_l2 = ||X - X_ref||_2 / ||X_ref||_2 over the spectrum\"".to_owned(),
        ),
        (
            "input",
            format!("\"Q1.15 grid, uniform in [-{AMP}, {AMP}], SplitMix64 seed {SEED:#x}\""),
        ),
        ("backend", "\"Backend::auto() for f32/f64\"".to_owned()),
        (
            "sizes",
            format!(
                "{{\"pow2\": [64, 256, 1024], \"mixed\": {MIXED:?}, \"bluestein\": {PRIMES:?}}}"
            ),
        ),
    ];
    write_report(
        "rtfft",
        "double-double O(N^2) DFT (rtcore_dsp::double64)",
        &families,
        &extra,
    );
}
