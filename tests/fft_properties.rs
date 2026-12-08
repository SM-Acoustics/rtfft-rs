// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Randomized algebraic properties of every complex transform (power-of-two, mixed-radix,
//! Bluestein) in all four domains, plus the exact DC/Nyquist structure of the real FFTs.
//!
//! The expected values are relations between transforms of seeded random inputs, not stored
//! outputs, so they cannot be matched by fitting fixtures (CapCode, arXiv:2606.07379); the seed
//! is fixed for reproducibility. Inputs sit on a `2^-14` grid with `|x| <= 0.45`, so `a x + b y`
//! with `a, b` in `{+-1/2, +-1}` is exact in `f32`, `f64`, Q1.31 and Q1.15. Each property
//! compares results that each carry at most the family's oracle error (`tests/fft_oracle.rs`),
//! so its bound is `4x` that floor. Bit-identity with `b888343` is `tests/bit_parity.rs`.
#![cfg(all(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]

mod support;

use rtfft::{Backend, FftSize};
use support::{SplitMix64, rel_l2};

const SEED: u64 = 0x5EED_0006_CA9C_0DE5;
const TRIALS: usize = 3;

#[derive(Clone, Copy, Debug)]
enum Algo {
    Pow2,
    Mixed,
    Bluestein,
}

#[derive(Clone, Copy, Debug)]
enum Dom {
    F32,
    F64,
    Q31,
    Q15,
}

/// Oracle SNR floors (dB) of `tests/fft_oracle.rs`, as a `rel_l2` tolerance times 4.
fn tol(algo: Algo, dom: Dom) -> f64 {
    let db = match (algo, dom) {
        (_, Dom::F32) => 120.0,
        (Algo::Bluestein, Dom::F64) => 275.0,
        (_, Dom::F64) => 290.0,
        (_, Dom::Q31) => 140.0,
        (Algo::Pow2, Dom::Q15) => 62.0,
        (_, Dom::Q15) => 75.0,
    };
    4.0 * 10f64.powf(-db / 20.0)
}

fn sizes(algo: Algo) -> &'static [usize] {
    match algo {
        Algo::Pow2 => &[64, 128, 256, 512, 1024],
        Algo::Mixed => &[60, 90, 120, 360, 480],
        Algo::Bluestein => &[67, 97, 101, 251],
    }
}

type Spec = (Vec<f64>, Vec<f64>);

/// Forward transform and the roundtrip `inverse(forward(x))`, both as `f64`.
fn run(algo: Algo, dom: Dom, re: &[f64], im: &[f64]) -> (Spec, Spec) {
    let n = re.len();
    let b = Backend::auto();
    let f = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
    let fx = |v: &[i32], s: f64| v.iter().map(|&x| f64::from(x) * s).collect::<Vec<f64>>();
    let fh = |v: &[i16], s: f64| v.iter().map(|&x| f64::from(x) * s).collect::<Vec<f64>>();
    let q31 = |v: &[f64]| {
        v.iter()
            .map(|&x| rtfft::q31::f64_to_q31(x))
            .collect::<Vec<i32>>()
    };
    let q15 = |v: &[f64]| {
        v.iter()
            .map(|&x| rtfft::q15::f64_to_q15(x))
            .collect::<Vec<i16>>()
    };
    let (s31, s15) = (
        1.0 / rtfft::q31::Q31_SCALE_F64,
        1.0 / rtfft::q15::Q15_SCALE_F64,
    );
    let (r32, i32_): (Vec<f32>, Vec<f32>) = (
        re.iter().map(|&x| x as f32).collect(),
        im.iter().map(|&x| x as f32).collect(),
    );
    match (algo, dom) {
        (Algo::Pow2, Dom::F32) => {
            let p = rtfft::f32::CfftPlan::with_backend(n, b).unwrap();
            let (mut sr, mut si, mut sc) =
                (vec![0f32; n], vec![0f32; n], vec![0f32; p.scratch_len()]);
            p.forward(&r32, &i32_, &mut sr, &mut si, &mut sc).unwrap();
            let (mut tr, mut ti) = (vec![0f32; n], vec![0f32; n]);
            p.inverse(&sr, &si, &mut tr, &mut ti, &mut sc).unwrap();
            ((f(&sr), f(&si)), (f(&tr), f(&ti)))
        }
        (Algo::Pow2, Dom::F64) => {
            let p = rtfft::f64::CfftPlan::with_backend(n, b).unwrap();
            let (mut sr, mut si, mut sc) =
                (vec![0f64; n], vec![0f64; n], vec![0f64; p.scratch_len()]);
            p.forward(re, im, &mut sr, &mut si, &mut sc).unwrap();
            let (mut tr, mut ti) = (vec![0f64; n], vec![0f64; n]);
            p.inverse(&sr, &si, &mut tr, &mut ti, &mut sc).unwrap();
            ((sr, si), (tr, ti))
        }
        (Algo::Pow2, Dom::Q31) => {
            let p = rtfft::q31::CfftPlan::new(n).unwrap();
            let (mut sr, mut si) = (vec![0i32; n], vec![0i32; n]);
            let exp = p.forward(&q31(re), &q31(im), &mut sr, &mut si).unwrap();
            let (mut tr, mut ti) = (vec![0i32; n], vec![0i32; n]);
            p.inverse(&sr, &si, exp, &mut tr, &mut ti).unwrap();
            let s = 2f64.powi(exp) * s31;
            ((fx(&sr, s), fx(&si, s)), (fx(&tr, s31), fx(&ti, s31)))
        }
        (Algo::Pow2, Dom::Q15) => {
            let p = rtfft::q15::CfftPlan::new(n).unwrap();
            let (mut sr, mut si, mut sc) =
                (vec![0i16; n], vec![0i16; n], vec![0i32; p.scratch_len()]);
            let exp = p
                .forward(&q15(re), &q15(im), &mut sr, &mut si, &mut sc)
                .unwrap();
            let (mut tr, mut ti) = (vec![0i16; n], vec![0i16; n]);
            p.inverse(&sr, &si, exp, &mut tr, &mut ti, &mut sc).unwrap();
            let s = 2f64.powi(exp) * s15;
            ((fh(&sr, s), fh(&si, s)), (fh(&tr, s15), fh(&ti, s15)))
        }
        (Algo::Mixed, Dom::F32) => {
            let p = rtfft::f32::MixedCfftPlan::with_backend(n, b).unwrap();
            let (mut sr, mut si, mut sc) =
                (vec![0f32; n], vec![0f32; n], vec![0f32; p.scratch_len()]);
            p.forward(&r32, &i32_, &mut sr, &mut si, &mut sc).unwrap();
            let (mut tr, mut ti) = (sr.clone(), si.clone());
            p.inverse_in_place(&mut tr, &mut ti, &mut sc).unwrap();
            ((f(&sr), f(&si)), (f(&tr), f(&ti)))
        }
        (Algo::Mixed, Dom::F64) => {
            let p = rtfft::f64::MixedCfftPlan::with_backend(n, b).unwrap();
            let (mut sr, mut si, mut sc) =
                (vec![0f64; n], vec![0f64; n], vec![0f64; p.scratch_len()]);
            p.forward(re, im, &mut sr, &mut si, &mut sc).unwrap();
            let (mut tr, mut ti) = (sr.clone(), si.clone());
            p.inverse_in_place(&mut tr, &mut ti, &mut sc).unwrap();
            ((sr, si), (tr, ti))
        }
        (Algo::Mixed, Dom::Q31) => {
            let p = rtfft::q31::MixedCfftPlan::new(n).unwrap();
            let (mut r, mut i, mut sc) = (q31(re), q31(im), vec![0i32; p.scratch_len()]);
            let exp = p.forward_in_place(&mut r, &mut i, &mut sc).unwrap();
            let s = 2f64.powi(exp) * s31;
            let spec = (fx(&r, s), fx(&i, s));
            p.inverse_in_place(&mut r, &mut i, exp, &mut sc).unwrap();
            (spec, (fx(&r, s31), fx(&i, s31)))
        }
        (Algo::Mixed, Dom::Q15) => {
            let p = rtfft::q15::MixedCfftPlan::new(n).unwrap();
            let (mut r, mut i, mut sc) = (q15(re), q15(im), vec![0i32; p.scratch_len()]);
            let exp = p.forward_in_place(&mut r, &mut i, &mut sc).unwrap();
            let s = 2f64.powi(i32::from(exp)) * s15;
            let spec = (fh(&r, s), fh(&i, s));
            p.inverse_in_place(&mut r, &mut i, exp, &mut sc).unwrap();
            (spec, (fh(&r, s15), fh(&i, s15)))
        }
        (Algo::Bluestein, Dom::F32) => {
            let p = rtfft::f32::BluesteinPlan::with_backend(n, b).unwrap();
            let (mut pb, mut sc) = (vec![0f32; p.plan_len()], vec![0f32; p.scratch_len()]);
            p.init_plan_buf(&mut pb, &mut sc).unwrap();
            let (mut sr, mut si) = (vec![0f32; n], vec![0f32; n]);
            p.forward(&r32, &i32_, &mut sr, &mut si, &pb, &mut sc)
                .unwrap();
            let (mut tr, mut ti) = (vec![0f32; n], vec![0f32; n]);
            p.inverse(&sr, &si, &mut tr, &mut ti, &pb, &mut sc).unwrap();
            ((f(&sr), f(&si)), (f(&tr), f(&ti)))
        }
        (Algo::Bluestein, Dom::F64) => {
            let p = rtfft::f64::BluesteinPlan::with_backend(n, b).unwrap();
            let (mut pb, mut sc) = (vec![0f64; p.plan_len()], vec![0f64; p.scratch_len()]);
            p.init_plan_buf(&mut pb, &mut sc).unwrap();
            let (mut sr, mut si) = (vec![0f64; n], vec![0f64; n]);
            p.forward(re, im, &mut sr, &mut si, &pb, &mut sc).unwrap();
            let (mut tr, mut ti) = (vec![0f64; n], vec![0f64; n]);
            p.inverse(&sr, &si, &mut tr, &mut ti, &pb, &mut sc).unwrap();
            ((sr, si), (tr, ti))
        }
        (Algo::Bluestein, Dom::Q31) => {
            let p = rtfft::q31::BluesteinPlan::new(n).unwrap();
            let (mut pb, mut sc) = (vec![0i32; p.plan_len()], vec![0i32; p.scratch_len()]);
            p.init_plan_buf(&mut pb, &mut sc).unwrap();
            let (mut r, mut i) = (q31(re), q31(im));
            let exp = p.forward_in_place(&mut r, &mut i, &pb, &mut sc).unwrap();
            let s = 2f64.powi(exp) * s31;
            let spec = (fx(&r, s), fx(&i, s));
            p.inverse_in_place(&mut r, &mut i, exp, &pb, &mut sc)
                .unwrap();
            (spec, (fx(&r, s31), fx(&i, s31)))
        }
        (Algo::Bluestein, Dom::Q15) => {
            let p = rtfft::q15::BluesteinPlan::new(n).unwrap();
            let (mut pb, mut sc) = (vec![0i32; p.plan_len()], vec![0i32; p.scratch_len()]);
            p.init_plan_buf(&mut pb, &mut sc).unwrap();
            let (mut r, mut i) = (q15(re), q15(im));
            let exp = p.forward_in_place(&mut r, &mut i, &pb, &mut sc).unwrap();
            let s = 2f64.powi(i32::from(exp)) * s15;
            let spec = (fh(&r, s), fh(&i, s));
            p.inverse_in_place(&mut r, &mut i, exp, &pb, &mut sc)
                .unwrap();
            (spec, (fh(&r, s15), fh(&i, s15)))
        }
    }
}

/// `n` values on the `2^-14` grid in `[-0.45, 0.45]`.
fn grid(rng: &mut SplitMix64, n: usize) -> Vec<f64> {
    let m = (0.45 * 16384.0) as i64;
    (0..n).map(|_| rng.range(-m, m) as f64 / 16384.0).collect()
}

fn check(label: &str, err: f64, bound: f64) {
    assert!(err <= bound, "{label}: {err:e} > {bound:e}");
}

#[test]
fn linearity_shift_hermitian_parseval_and_roundtrip() {
    let mut rng = SplitMix64(SEED);
    let halves = [-1.0, -0.5, 0.5, 1.0];
    for algo in [Algo::Pow2, Algo::Mixed, Algo::Bluestein] {
        for dom in [Dom::F32, Dom::F64, Dom::Q31, Dom::Q15] {
            let t = tol(algo, dom);
            for trial in 0..TRIALS {
                let set = sizes(algo);
                let n = set[rng.range(0, set.len() as i64 - 1) as usize];
                let label = format!("{algo:?} {dom:?} N={n} trial {trial}");
                let (xr, xi, yr, yi) = (
                    grid(&mut rng, n),
                    grid(&mut rng, n),
                    grid(&mut rng, n),
                    grid(&mut rng, n),
                );
                let ((xr_s, xi_s), (bxr, bxi)) = run(algo, dom, &xr, &xi);

                // Roundtrip: inverse(forward(x)) == x.
                check(
                    &format!("{label} roundtrip"),
                    rel_l2((&xr, &xi), (&bxr, &bxi)),
                    t,
                );

                // Linearity: F(a x + b y) == a F(x) + b F(y).
                let a = halves[rng.range(0, 3) as usize];
                let c = halves[rng.range(0, 3) as usize];
                let zr: Vec<f64> = xr.iter().zip(&yr).map(|(x, y)| a * x + c * y).collect();
                let zi: Vec<f64> = xi.iter().zip(&yi).map(|(x, y)| a * x + c * y).collect();
                let ((yr_s, yi_s), _) = run(algo, dom, &yr, &yi);
                let ((zr_s, zi_s), _) = run(algo, dom, &zr, &zi);
                let lr: Vec<f64> = xr_s.iter().zip(&yr_s).map(|(x, y)| a * x + c * y).collect();
                let li: Vec<f64> = xi_s.iter().zip(&yi_s).map(|(x, y)| a * x + c * y).collect();
                check(
                    &format!("{label} linearity a={a} b={c}"),
                    rel_l2((&lr, &li), (&zr_s, &zi_s)),
                    t,
                );

                // Circular shift: F(x[(t - m) mod N])[k] == F(x)[k] e^{-2 pi i k m / N}.
                let m = rng.range(1, n as i64 - 1) as usize;
                let sr: Vec<f64> = (0..n).map(|t| xr[(t + n - m) % n]).collect();
                let si: Vec<f64> = (0..n).map(|t| xi[(t + n - m) % n]).collect();
                let ((gr, gi), _) = run(algo, dom, &sr, &si);
                let (wr, wi): (Vec<f64>, Vec<f64>) = (0..n)
                    .map(|k| {
                        let ang = -std::f64::consts::TAU * ((k * m) % n) as f64 / n as f64;
                        let (s, co) = ang.sin_cos();
                        (xr_s[k] * co - xi_s[k] * s, xr_s[k] * s + xi_s[k] * co)
                    })
                    .unzip();
                check(
                    &format!("{label} shift m={m}"),
                    rel_l2((&wr, &wi), (&gr, &gi)),
                    t,
                );

                // Hermitian symmetry of a real input: X[N - k] == conj(X[k]).
                let ((hr, hi), _) = run(algo, dom, &xr, &vec![0.0; n]);
                let cr: Vec<f64> = (0..n).map(|k| hr[(n - k) % n]).collect();
                let ci: Vec<f64> = (0..n).map(|k| -hi[(n - k) % n]).collect();
                check(
                    &format!("{label} Hermitian"),
                    rel_l2((&hr, &hi), (&cr, &ci)),
                    t,
                );

                // Parseval: sum |x|^2 == (1/N) sum |X|^2.
                let e_t: f64 = xr.iter().chain(&xi).map(|v| v * v).sum();
                let e_f: f64 = xr_s.iter().chain(&xi_s).map(|v| v * v).sum::<f64>() / n as f64;
                check(
                    &format!("{label} Parseval"),
                    ((e_f - e_t) / e_t).abs(),
                    2.0 * t,
                );
            }
        }
    }
}

#[test]
fn real_ffts_have_exactly_real_dc_and_nyquist_bins() {
    let mut rng = SplitMix64(SEED ^ 0x0DC0);
    for size in [FftSize::N64, FftSize::N256, FftSize::N1024] {
        let (n, bins) = (size.len(), size.bins());
        let x = grid(&mut rng, n);
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let (mut re32, mut im32) = (vec![0f32; bins], vec![0f32; bins]);
        let p = rtfft::f32::RfftPlan::with_backend(size, Backend::auto());
        p.forward(
            &x32,
            &mut re32,
            &mut im32,
            &mut vec![0f32; size.scratch_len()],
        )
        .unwrap();
        assert_eq!(
            (im32[0].to_bits(), im32[bins - 1].to_bits()),
            (0, 0),
            "f32 N={n}"
        );

        let p = rtfft::f64::RfftPlan::new(n).unwrap();
        let (mut re64, mut im64) = (vec![0f64; bins], vec![0f64; bins]);
        p.forward(&x, &mut re64, &mut im64, &mut vec![0f64; p.scratch_len()])
            .unwrap();
        assert_eq!(
            (im64[0].to_bits(), im64[bins - 1].to_bits()),
            (0, 0),
            "f64 N={n}"
        );

        let p = rtfft::q31::RfftPlan::new(size).unwrap();
        let xq: Vec<i32> = x.iter().map(|&v| rtfft::q31::f64_to_q31(v)).collect();
        let (mut rq, mut iq) = (vec![0i32; bins], vec![0i32; bins]);
        p.forward(
            &xq,
            &mut rq,
            &mut iq,
            &mut vec![0i32; p.forward_scratch_len()],
        )
        .unwrap();
        assert_eq!((iq[0], iq[bins - 1]), (0, 0), "q31 N={n}");

        let p = rtfft::q15::RfftPlan::new(size).unwrap();
        let xh: Vec<i16> = x.iter().map(|&v| rtfft::q15::f64_to_q15(v)).collect();
        let (mut rh, mut ih) = (vec![0i16; bins], vec![0i16; bins]);
        p.forward(&xh, &mut rh, &mut ih, &mut vec![0i32; p.scratch_len()])
            .unwrap();
        assert_eq!((ih[0], ih[bins - 1]), (0, 0), "q15 N={n}");
    }
}
