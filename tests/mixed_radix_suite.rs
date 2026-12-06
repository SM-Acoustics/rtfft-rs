// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Verification suite for PR 3: mixed-radix (`N = 2^a * 3^b * 5^c`) CFFT & even/odd RFFT
//! across `f32`, `f64`, `q31`, and `q15`, including 50-digit `mpmath` golden vectors,
//! Neumaier compensated dynamic `f64` oracle, and explicit G2 `q15` SNR/LSB floors.

#![cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]

use std::f64::consts::PI;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }
}

/// Neumaier (1974) compensated summation accumulator for high-accuracy `f64` oracle sums.
#[derive(Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }
    #[inline]
    fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

/// Direct `O(N^2)` `f64` DFT oracle using Neumaier compensated summation (for arbitrary `N`).
fn oracle_dft_neumaier(in_re: &[f64], in_im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = in_re.len();
    let mut out_re = vec![0.0f64; n];
    let mut out_im = vec![0.0f64; n];
    let two_pi_n = -2.0 * PI / (n as f64);
    for k in 0..n {
        let mut sr = NeumaierSum::default();
        let mut si = NeumaierSum::default();
        for t in 0..n {
            let idx = ((k as u64) * (t as u64)) % (n as u64);
            let ang = two_pi_n * (idx as f64);
            let (s, c) = ang.sin_cos();
            sr.add(in_re[t] * c - in_im[t] * s);
            si.add(in_re[t] * s + in_im[t] * c);
        }
        out_re[k] = sr.finish();
        out_im[k] = si.finish();
    }
    (out_re, out_im)
}

fn cplx_snr_db(ref_re: &[f64], ref_im: &[f64], cand_re: &[f64], cand_im: &[f64]) -> f64 {
    let mut sig = NeumaierSum::default();
    let mut err = NeumaierSum::default();
    for i in 0..ref_re.len() {
        sig.add(ref_re[i] * ref_re[i] + ref_im[i] * ref_im[i]);
        let dr = ref_re[i] - cand_re[i];
        let di = ref_im[i] - cand_im[i];
        err.add(dr * dr + di * di);
    }
    let e = err.finish();
    if e == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig.finish() / e).log10()
    }
}

fn real_snr_db(reference: &[f64], cand: &[f64]) -> f64 {
    let mut sig = NeumaierSum::default();
    let mut err = NeumaierSum::default();
    for (&r, &c) in reference.iter().zip(cand.iter()) {
        sig.add(r * r);
        let d = r - c;
        err.add(d * d);
    }
    let e = err.finish();
    if e == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig.finish() / e).log10()
    }
}

fn parseval_err_cplx(in_re: &[f64], in_im: &[f64], out_re: &[f64], out_im: &[f64]) -> f64 {
    let n = in_re.len() as f64;
    let mut et = NeumaierSum::default();
    let mut ef = NeumaierSum::default();
    for i in 0..in_re.len() {
        et.add(in_re[i] * in_re[i] + in_im[i] * in_im[i]);
        ef.add(out_re[i] * out_re[i] + out_im[i] * out_im[i]);
    }
    (ef.finish() / n - et.finish()).abs() / et.finish()
}

fn parseval_err_real(time: &[f64], spec_re: &[f64], spec_im: &[f64]) -> f64 {
    let n = time.len();
    let mut et = NeumaierSum::default();
    for &x in time {
        et.add(x * x);
    }
    let mut ef = NeumaierSum::default();
    ef.add(spec_re[0] * spec_re[0] + spec_im[0] * spec_im[0]);
    let last_pair = if n.is_multiple_of(2) {
        let m = n / 2;
        ef.add(spec_re[m] * spec_re[m] + spec_im[m] * spec_im[m]);
        m
    } else {
        spec_re.len()
    };
    for k in 1..last_pair {
        ef.add(2.0 * (spec_re[k] * spec_re[k] + spec_im[k] * spec_im[k]));
    }
    (ef.finish() / (n as f64) - et.finish()).abs() / et.finish()
}

#[cfg(feature = "f64")]
fn load_golden_f64(bytes: &[u8], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    assert_eq!(bytes.len(), 4 * n * 8);
    let mut vals = Vec::with_capacity(4 * n);
    let (chunks, rem) = bytes.as_chunks::<8>();
    assert!(rem.is_empty());
    for &chunk in chunks {
        vals.push(f64::from_le_bytes(chunk));
    }
    (
        vals[0..n].to_vec(),
        vals[n..2 * n].to_vec(),
        vals[2 * n..3 * n].to_vec(),
        vals[3 * n..4 * n].to_vec(),
    )
}

#[cfg(feature = "f64")]
#[test]
fn f64_matches_50_digit_mpmath_golden_vectors() {
    use rtfft::{CfftF64Plan, MixedCfftF64Plan};

    let pow2_cases: &[(usize, &[u8])] = &[
        (64, include_bytes!("golden/cfft_f64_64.bin")),
        (1024, include_bytes!("golden/cfft_f64_1024.bin")),
        (4096, include_bytes!("golden/cfft_f64_4096.bin")),
    ];
    for &(n, bytes) in pow2_cases {
        let (in_re, in_im, ref_re, ref_im) = load_golden_f64(bytes, n);
        let plan = CfftF64Plan::new(n).unwrap();
        let mut out_re = vec![0.0f64; n];
        let mut out_im = vec![0.0f64; n];
        let mut scratch = vec![0.0f64; plan.scratch_len()];
        plan.forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut scratch)
            .unwrap();
        let snr = cplx_snr_db(&ref_re, &ref_im, &out_re, &out_im);
        let pe = parseval_err_cplx(&in_re, &in_im, &out_re, &out_im);
        assert!(snr > 290.0, "CfftF64 mpmath N={n} SNR={snr:.2} dB");
        assert!(pe < 1e-13, "CfftF64 mpmath N={n} Parseval={pe:.2e}");
    }

    // Mixed-radix N = 480 against 50-digit mpmath golden vector
    let (in_re, in_im, ref_re, ref_im) =
        load_golden_f64(include_bytes!("golden/cfft_f64_480.bin"), 480);
    let plan = MixedCfftF64Plan::new(480).unwrap();
    let mut out_re = vec![0.0f64; 480];
    let mut out_im = vec![0.0f64; 480];
    let mut scratch = vec![0.0f64; plan.scratch_len()];
    plan.forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut scratch)
        .unwrap();
    let snr = cplx_snr_db(&ref_re, &ref_im, &out_re, &out_im);
    let pe = parseval_err_cplx(&in_re, &in_im, &out_re, &out_im);
    assert!(snr > 290.0, "MixedCfftF64 mpmath N=480 SNR={snr:.2} dB");
    assert!(pe < 1e-13, "MixedCfftF64 mpmath N=480 Parseval={pe:.2e}");
}

#[cfg(feature = "f32")]
#[test]
fn mixed_radix_f32_cfft_and_rfft_even_and_odd_match_oracle() {
    use rtfft::{Backend, FftError, MixedCfftF32Plan, MixedRfftF32Plan, is_smooth_235};

    assert!(!is_smooth_235(1));
    assert!(!is_smooth_235(7));
    assert!(!is_smooth_235(14));
    assert!(is_smooth_235(480) && is_smooth_235(75) && is_smooth_235(3072));
    assert_eq!(
        MixedCfftF32Plan::new(14).unwrap_err(),
        FftError::UnsupportedSize { size: 14 }
    );

    let sizes = [
        2, 3, 5, 6, 9, 15, 25, 45, 75, 125, 480, 960, 1000, 1536, 1920, 3072,
    ];
    for &n in &sizes {
        let mut rng = Rng::new(0x3200 + n as u64);
        let in_re64: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let in_im64: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let in_re: Vec<f32> = in_re64.iter().map(|&v| v as f32).collect();
        let in_im: Vec<f32> = in_im64.iter().map(|&v| v as f32).collect();
        let in_re_exact: Vec<f64> = in_re.iter().map(|&v| v as f64).collect();
        let in_im_exact: Vec<f64> = in_im.iter().map(|&v| v as f64).collect();
        let (ref_re, ref_im) = oracle_dft_neumaier(&in_re_exact, &in_im_exact);

        for backend in [Backend::scalar(), Backend::auto()] {
            let plan = MixedCfftF32Plan::with_backend(n, backend).unwrap();
            let mut out_re = vec![0.0f32; n];
            let mut out_im = vec![0.0f32; n];
            let mut scr = vec![0.0f32; plan.scratch_len()];
            plan.forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut scr)
                .unwrap();
            let cand_re: Vec<f64> = out_re.iter().map(|&v| v as f64).collect();
            let cand_im: Vec<f64> = out_im.iter().map(|&v| v as f64).collect();
            let snr = cplx_snr_db(&ref_re, &ref_im, &cand_re, &cand_im);
            let pe = parseval_err_cplx(&in_re_exact, &in_im_exact, &cand_re, &cand_im);
            assert!(
                snr > 120.0,
                "MixedCfftF32 {backend:?} N={n} SNR={snr:.2} dB"
            );
            assert!(
                pe < 1e-5,
                "MixedCfftF32 {backend:?} N={n} Parseval={pe:.2e}"
            );

            plan.inverse_in_place(&mut out_re, &mut out_im, &mut scr)
                .unwrap();
            let rec_re: Vec<f64> = out_re.iter().map(|&v| v as f64).collect();
            let rec_im: Vec<f64> = out_im.iter().map(|&v| v as f64).collect();
            let rt_snr = cplx_snr_db(&in_re_exact, &in_im_exact, &rec_re, &rec_im);
            assert!(
                rt_snr > 120.0,
                "MixedCfftF32 roundtrip {backend:?} N={n} SNR={rt_snr:.2} dB"
            );
        }

        // Real FFT (both even and odd N)
        let rplan = MixedRfftF32Plan::new(n).unwrap();
        let bins = rplan.bins();
        let zeros = vec![0.0f64; n];
        let (rref_re, rref_im) = oracle_dft_neumaier(&in_re_exact, &zeros);
        let mut sp_re = vec![0.0f32; bins];
        let mut sp_im = vec![0.0f32; bins];
        let mut rscr = vec![0.0f32; rplan.scratch_len()];
        rplan
            .forward(&in_re, &mut sp_re, &mut sp_im, &mut rscr)
            .unwrap();
        assert_eq!(sp_im[0], 0.0);
        if n.is_multiple_of(2) {
            assert_eq!(sp_im[n / 2], 0.0);
        }
        let sp_re64: Vec<f64> = sp_re.iter().map(|&v| v as f64).collect();
        let sp_im64: Vec<f64> = sp_im.iter().map(|&v| v as f64).collect();
        let rsnr = cplx_snr_db(&rref_re[..bins], &rref_im[..bins], &sp_re64, &sp_im64);
        let rpe = parseval_err_real(&in_re_exact, &sp_re64, &sp_im64);
        assert!(rsnr > 120.0, "MixedRfftF32 N={n} SNR={rsnr:.2} dB");
        assert!(rpe < 1e-5, "MixedRfftF32 N={n} Parseval={rpe:.2e}");

        let mut rec = vec![0.0f32; n];
        rplan.inverse(&sp_re, &sp_im, &mut rec, &mut rscr).unwrap();
        let rec64: Vec<f64> = rec.iter().map(|&v| v as f64).collect();
        let rt_rsnr = real_snr_db(&in_re_exact, &rec64);
        assert!(
            rt_rsnr > 120.0,
            "MixedRfftF32 roundtrip N={n} SNR={rt_rsnr:.2} dB"
        );
    }
}

#[cfg(feature = "f64")]
#[test]
fn mixed_radix_f64_cfft_and_rfft_even_and_odd_exceed_290_db() {
    use rtfft::{Backend, MixedCfftF64Plan, MixedRfftF64Plan};

    let sizes = [
        2, 3, 5, 6, 9, 15, 25, 45, 75, 125, 480, 960, 1000, 1536, 1920, 3072,
    ];
    for &n in &sizes {
        let mut rng = Rng::new(0x6400 + n as u64);
        let in_re: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let in_im: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let (ref_re, ref_im) = oracle_dft_neumaier(&in_re, &in_im);

        for backend in [Backend::scalar(), Backend::auto()] {
            let plan = MixedCfftF64Plan::with_backend(n, backend).unwrap();
            let mut out_re = vec![0.0f64; n];
            let mut out_im = vec![0.0f64; n];
            let mut scr = vec![0.0f64; plan.scratch_len()];
            plan.forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut scr)
                .unwrap();
            let snr = cplx_snr_db(&ref_re, &ref_im, &out_re, &out_im);
            let pe = parseval_err_cplx(&in_re, &in_im, &out_re, &out_im);
            assert!(
                snr > 290.0,
                "MixedCfftF64 {backend:?} N={n} SNR={snr:.2} dB"
            );
            assert!(
                pe < 1e-13,
                "MixedCfftF64 {backend:?} N={n} Parseval={pe:.2e}"
            );

            plan.inverse_in_place(&mut out_re, &mut out_im, &mut scr)
                .unwrap();
            let rt_snr = cplx_snr_db(&in_re, &in_im, &out_re, &out_im);
            assert!(
                rt_snr > 290.0,
                "MixedCfftF64 roundtrip {backend:?} N={n} SNR={rt_snr:.2} dB"
            );
        }

        let rplan = MixedRfftF64Plan::new(n).unwrap();
        let bins = rplan.bins();
        let zeros = vec![0.0f64; n];
        let (rref_re, rref_im) = oracle_dft_neumaier(&in_re, &zeros);
        let mut sp_re = vec![0.0f64; bins];
        let mut sp_im = vec![0.0f64; bins];
        let mut rscr = vec![0.0f64; rplan.scratch_len()];
        rplan
            .forward(&in_re, &mut sp_re, &mut sp_im, &mut rscr)
            .unwrap();
        assert_eq!(sp_im[0], 0.0);
        if n.is_multiple_of(2) {
            assert_eq!(sp_im[n / 2], 0.0);
        }
        let rsnr = cplx_snr_db(&rref_re[..bins], &rref_im[..bins], &sp_re, &sp_im);
        let rpe = parseval_err_real(&in_re, &sp_re, &sp_im);
        assert!(rsnr > 290.0, "MixedRfftF64 N={n} SNR={rsnr:.2} dB");
        assert!(rpe < 1e-13, "MixedRfftF64 N={n} Parseval={rpe:.2e}");

        let mut rec = vec![0.0f64; n];
        rplan.inverse(&sp_re, &sp_im, &mut rec, &mut rscr).unwrap();
        let rt_rsnr = real_snr_db(&in_re, &rec);
        assert!(
            rt_rsnr > 290.0,
            "MixedRfftF64 roundtrip N={n} SNR={rt_rsnr:.2} dB"
        );
    }
}

#[cfg(feature = "q31")]
#[test]
fn mixed_radix_q31_0dbfs_minus60dbfs_and_symmetric_saturation() {
    use rtfft::q31::{Q31_SCALE_F64, f64_to_q31};
    use rtfft::{Q31MixedCfftPlan, Q31MixedRfftPlan};

    let sizes = [2, 3, 5, 15, 25, 75, 125, 480, 960, 1000, 1536, 1920, 3072];
    for &n in &sizes {
        for &(label, amp) in &[("0dBFS", 0.9), ("-60dBFS", 1e-3)] {
            let mut rng = Rng::new(0x3100 + n as u64 + if amp < 0.01 { 77 } else { 0 });
            let in_re_q: Vec<i32> = (0..n).map(|_| f64_to_q31(amp * rng.next_f64())).collect();
            let in_im_q: Vec<i32> = (0..n).map(|_| f64_to_q31(amp * rng.next_f64())).collect();
            let in_re64: Vec<f64> = in_re_q.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let in_im64: Vec<f64> = in_im_q.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let (ref_re, ref_im) = oracle_dft_neumaier(&in_re64, &in_im64);

            let cplan = Q31MixedCfftPlan::new(n).unwrap();
            let mut re = in_re_q.clone();
            let mut im = in_im_q.clone();
            let mut scr = vec![0i32; cplan.scratch_len()];
            let exp = cplan.forward_in_place(&mut re, &mut im, &mut scr).unwrap();
            let scale = 2.0f64.powi(exp) / Q31_SCALE_F64;
            let cand_re: Vec<f64> = re.iter().map(|&v| v as f64 * scale).collect();
            let cand_im: Vec<f64> = im.iter().map(|&v| v as f64 * scale).collect();
            let snr = cplx_snr_db(&ref_re, &ref_im, &cand_re, &cand_im);
            let pe = parseval_err_cplx(&in_re64, &in_im64, &cand_re, &cand_im);
            assert!(snr > 140.0, "Q31MixedCfft {label} N={n} SNR={snr:.2} dB");
            assert!(pe < 1e-8, "Q31MixedCfft {label} N={n} Parseval={pe:.2e}");

            let sat = cplan
                .inverse_in_place(&mut re, &mut im, exp, &mut scr)
                .unwrap();
            assert_eq!(
                sat, 0,
                "Q31MixedCfft unexpected saturation at {label} N={n}"
            );
            let rec_re: Vec<f64> = re.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let rec_im: Vec<f64> = im.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let rt_snr = cplx_snr_db(&in_re64, &in_im64, &rec_re, &rec_im);
            assert!(
                rt_snr > 140.0,
                "Q31MixedCfft roundtrip {label} N={n} SNR={rt_snr:.2} dB"
            );

            // Real FFT (even & odd N)
            let rplan = Q31MixedRfftPlan::new(n).unwrap();
            let bins = rplan.bins();
            let zeros = vec![0.0f64; n];
            let (rref_re, rref_im) = oracle_dft_neumaier(&in_re64, &zeros);
            let mut sp_re = vec![0i32; bins];
            let mut sp_im = vec![0i32; bins];
            let mut rscr = vec![0i32; rplan.scratch_len()];
            let rexp = rplan
                .forward(&in_re_q, &mut sp_re, &mut sp_im, &mut rscr)
                .unwrap();
            assert_eq!(sp_im[0], 0);
            if n.is_multiple_of(2) {
                assert_eq!(sp_im[n / 2], 0);
            }
            let rscale = 2.0f64.powi(rexp) / Q31_SCALE_F64;
            let sp_re64: Vec<f64> = sp_re.iter().map(|&v| v as f64 * rscale).collect();
            let sp_im64: Vec<f64> = sp_im.iter().map(|&v| v as f64 * rscale).collect();
            let rsnr = cplx_snr_db(&rref_re[..bins], &rref_im[..bins], &sp_re64, &sp_im64);
            let rpe = parseval_err_real(&in_re64, &sp_re64, &sp_im64);
            assert!(rsnr > 140.0, "Q31MixedRfft {label} N={n} SNR={rsnr:.2} dB");
            assert!(rpe < 1e-8, "Q31MixedRfft {label} N={n} Parseval={rpe:.2e}");
            let mut out = vec![0i32; n];
            let rsat = rplan
                .inverse(&sp_re, &sp_im, rexp, &mut out, &mut rscr)
                .unwrap();
            assert_eq!(rsat, 0);
            let out64: Vec<f64> = out.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let rt_rsnr = real_snr_db(&in_re64, &out64);
            assert!(
                rt_rsnr > 140.0,
                "Q31MixedRfft roundtrip {label} N={n} SNR={rt_rsnr:.2} dB"
            );
        }
    }

    // +6 dBFS symmetric saturation check (zero wrap-around)
    let rplan = Q31MixedRfftPlan::new(75).unwrap();
    let mut sp_re = vec![0i32; rplan.bins()];
    let mut sp_im = vec![0i32; rplan.bins()];
    let mut scr = vec![0i32; rplan.scratch_len()];
    let dc_pos = vec![f64_to_q31(0.9); 75];
    let exp = rplan
        .forward(&dc_pos, &mut sp_re, &mut sp_im, &mut scr)
        .unwrap();
    let mut out = vec![0i32; 75];
    let sat = rplan
        .inverse(&sp_re, &sp_im, exp + 1, &mut out, &mut scr)
        .unwrap();
    assert_eq!(sat, 75);
    assert!(out.iter().all(|&v| v == i32::MAX));
    let dc_neg = vec![f64_to_q31(-0.9); 75];
    let exp_n = rplan
        .forward(&dc_neg, &mut sp_re, &mut sp_im, &mut scr)
        .unwrap();
    let sat_n = rplan
        .inverse(&sp_re, &sp_im, exp_n + 1, &mut out, &mut scr)
        .unwrap();
    assert_eq!(sat_n, 75);
    assert!(out.iter().all(|&v| v == -i32::MAX));
}

#[cfg(feature = "q15")]
#[test]
fn mixed_radix_q15_meets_explicit_g2_snr_and_lsb_floors() {
    use rtfft::q15::{Q15_SCALE_F64, f64_to_q15};
    use rtfft::{Q15MixedCfftPlan, Q15MixedRfftPlan};

    let sizes = [2, 3, 5, 15, 25, 75, 125, 480, 960, 1000, 1536, 1920, 3072];
    for &n in &sizes {
        // 1. Broadband 0 dBFS & -40 dBFS (CFFT & RFFT)
        for &(label, amp, fwd_floor) in &[("0dBFS", 0.9, 75.0), ("-40dBFS", 0.01, 72.0)] {
            let mut rng = Rng::new(0x1500 + n as u64 + if amp < 0.1 { 99 } else { 0 });
            let in_re_q: Vec<i16> = (0..n).map(|_| f64_to_q15(amp * rng.next_f64())).collect();
            let in_im_q: Vec<i16> = (0..n).map(|_| f64_to_q15(amp * rng.next_f64())).collect();
            let in_re64: Vec<f64> = in_re_q.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
            let in_im64: Vec<f64> = in_im_q.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
            let (ref_re, ref_im) = oracle_dft_neumaier(&in_re64, &in_im64);

            let cplan = Q15MixedCfftPlan::new(n).unwrap();
            let mut re = in_re_q.clone();
            let mut im = in_im_q.clone();
            let mut scr = vec![0i32; cplan.scratch_len()];
            let exp = cplan.forward_in_place(&mut re, &mut im, &mut scr).unwrap();
            let scale = 2.0f64.powi(exp as i32) / Q15_SCALE_F64;
            let cand_re: Vec<f64> = re.iter().map(|&v| v as f64 * scale).collect();
            let cand_im: Vec<f64> = im.iter().map(|&v| v as f64 * scale).collect();
            let snr = cplx_snr_db(&ref_re, &ref_im, &cand_re, &cand_im);
            let pe = parseval_err_cplx(&in_re64, &in_im64, &cand_re, &cand_im);
            assert!(
                snr >= fwd_floor,
                "Q15MixedCfft {label} N={n} SNR={snr:.2} dB < {fwd_floor}"
            );
            assert!(pe < 1e-3, "Q15MixedCfft {label} N={n} Parseval={pe:.2e}");

            let sat = cplan
                .inverse_in_place(&mut re, &mut im, exp, &mut scr)
                .unwrap();
            assert_eq!(sat, 0);
            if amp > 0.1 {
                let rec_re: Vec<f64> = re.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
                let rec_im: Vec<f64> = im.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
                let rt_snr = cplx_snr_db(&in_re64, &in_im64, &rec_re, &rec_im);
                assert!(
                    rt_snr >= 72.0,
                    "Q15MixedCfft roundtrip 0dBFS N={n} SNR={rt_snr:.2} dB"
                );
            } else {
                let mse: f64 = re
                    .iter()
                    .zip(&in_re_q)
                    .chain(im.iter().zip(&in_im_q))
                    .map(|(&a, &b)| {
                        let d = (a as i32 - b as i32) as f64;
                        d * d
                    })
                    .sum::<f64>()
                    / ((2 * n) as f64);
                let rms_lsb = mse.sqrt();
                assert!(
                    rms_lsb <= 2.0,
                    "Q15MixedCfft -40dBFS N={n} RMS={rms_lsb:.3} LSB > 2 LSB"
                );
            }

            // Real FFT (even & odd N)
            let rplan = Q15MixedRfftPlan::new(n).unwrap();
            let bins = rplan.bins();
            let zeros = vec![0.0f64; n];
            let (rref_re, rref_im) = oracle_dft_neumaier(&in_re64, &zeros);
            let mut sp_re = vec![0i16; bins];
            let mut sp_im = vec![0i16; bins];
            let mut rscr = vec![0i32; rplan.scratch_len()];
            let rexp = rplan
                .forward(&in_re_q, &mut sp_re, &mut sp_im, &mut rscr)
                .unwrap();
            assert_eq!(sp_im[0], 0);
            if n.is_multiple_of(2) {
                assert_eq!(sp_im[n / 2], 0);
            }
            let rscale = 2.0f64.powi(rexp as i32) / Q15_SCALE_F64;
            let sp_re64: Vec<f64> = sp_re.iter().map(|&v| v as f64 * rscale).collect();
            let sp_im64: Vec<f64> = sp_im.iter().map(|&v| v as f64 * rscale).collect();
            let rsnr = cplx_snr_db(&rref_re[..bins], &rref_im[..bins], &sp_re64, &sp_im64);
            let rpe = parseval_err_real(&in_re64, &sp_re64, &sp_im64);
            assert!(
                rsnr >= fwd_floor,
                "Q15MixedRfft {label} N={n} SNR={rsnr:.2} dB < {fwd_floor}"
            );
            assert!(rpe < 1e-3, "Q15MixedRfft {label} N={n} Parseval={rpe:.2e}");

            let mut out = vec![0i16; n];
            let rsat = rplan
                .inverse(&sp_re, &sp_im, rexp, &mut out, &mut rscr)
                .unwrap();
            assert_eq!(rsat, 0);
            if amp > 0.1 {
                let out64: Vec<f64> = out.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
                let rt_rsnr = real_snr_db(&in_re64, &out64);
                assert!(
                    rt_rsnr >= 72.0,
                    "Q15MixedRfft roundtrip 0dBFS N={n} SNR={rt_rsnr:.2} dB"
                );
            } else {
                let mse: f64 = out
                    .iter()
                    .zip(&in_re_q)
                    .map(|(&a, &b)| {
                        let d = (a as i32 - b as i32) as f64;
                        d * d
                    })
                    .sum::<f64>()
                    / (n as f64);
                let rms_lsb = mse.sqrt();
                assert!(
                    rms_lsb <= 2.0,
                    "Q15MixedRfft -40dBFS N={n} RMS={rms_lsb:.3} LSB > 2 LSB"
                );
            }
        }
    }

    // 2. Pure sine 0 dBFS roundtrip >= 80 dB on even (480) and odd (75) sizes
    for &n in &[75usize, 480usize] {
        let rplan = Q15MixedRfftPlan::new(n).unwrap();
        let sine: Vec<i16> = (0..n)
            .map(|k| f64_to_q15(0.95 * (2.0 * PI * 7.0 * (k as f64) / (n as f64)).sin()))
            .collect();
        let sine64: Vec<f64> = sine.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
        let mut sp_re = vec![0i16; rplan.bins()];
        let mut sp_im = vec![0i16; rplan.bins()];
        let mut scr = vec![0i32; rplan.scratch_len()];
        let exp = rplan
            .forward(&sine, &mut sp_re, &mut sp_im, &mut scr)
            .unwrap();
        let mut out = vec![0i16; n];
        let sat = rplan
            .inverse(&sp_re, &sp_im, exp, &mut out, &mut scr)
            .unwrap();
        assert_eq!(sat, 0);
        let out64: Vec<f64> = out.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
        let snr = real_snr_db(&sine64, &out64);
        assert!(
            snr >= 80.0,
            "Q15MixedRfft 0dBFS sine roundtrip N={n} SNR={snr:.2} dB < 80 dB"
        );
    }

    // 3. +6 dBFS symmetric saturation check (zero wrap-around)
    let rplan = Q15MixedRfftPlan::new(75).unwrap();
    let mut sp_re = vec![0i16; rplan.bins()];
    let mut sp_im = vec![0i16; rplan.bins()];
    let mut scr = vec![0i32; rplan.scratch_len()];
    let pos = vec![f64_to_q15(0.9); 75];
    let exp = rplan
        .forward(&pos, &mut sp_re, &mut sp_im, &mut scr)
        .unwrap();
    let mut out = vec![0i16; 75];
    let sat = rplan
        .inverse(&sp_re, &sp_im, exp + 1, &mut out, &mut scr)
        .unwrap();
    assert_eq!(sat, 75);
    assert!(out.iter().all(|&v| v == i16::MAX));
    let neg = vec![f64_to_q15(-0.9); 75];
    let exp_n = rplan
        .forward(&neg, &mut sp_re, &mut sp_im, &mut scr)
        .unwrap();
    let sat_n = rplan
        .inverse(&sp_re, &sp_im, exp_n + 1, &mut out, &mut scr)
        .unwrap();
    assert_eq!(sat_n, 75);
    assert!(out.iter().all(|&v| v == -i16::MAX));
}
