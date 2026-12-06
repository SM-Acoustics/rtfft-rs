// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Verification suite for PR 4: Bluestein arbitrary/prime-length FFT (`f32`, `f64`, `q31`, `q15`),
//! 50-digit `mpmath` golden vector (`N = 1009`), Neumaier compensated `f64` oracle across primes
//! `17, 127, 257, 499, 1009, 2003`, explicit G2 `q15` floors, and optional `feature = "alloc"`
//! heap-owning wrappers.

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

const PRIMES: &[usize] = &[17, 127, 257, 499, 1009, 2003];

#[cfg(feature = "f64")]
#[test]
fn bluestein_f64_matches_50_digit_mpmath_and_primes() {
    use rtfft::{Backend, BluesteinF64Plan};

    // 1. 50-digit mpmath golden vector at prime N = 1009
    let bytes = include_bytes!("golden/cfft_f64_1009.bin");
    let n = 1009;
    let (chunks, rem) = bytes.as_chunks::<8>();
    assert!(rem.is_empty() && chunks.len() == 4 * n);
    let vals: Vec<f64> = chunks.iter().map(|&c| f64::from_le_bytes(c)).collect();
    let (in_re, in_im, ref_re, ref_im) = (
        &vals[0..n],
        &vals[n..2 * n],
        &vals[2 * n..3 * n],
        &vals[3 * n..4 * n],
    );
    let plan = BluesteinF64Plan::new(n).unwrap();
    let mut pbuf = vec![0.0f64; plan.plan_len()];
    let mut scr = vec![0.0f64; plan.scratch_len()];
    plan.init_plan_buf(&mut pbuf, &mut scr).unwrap();
    let mut out_re = vec![0.0f64; n];
    let mut out_im = vec![0.0f64; n];
    plan.forward(in_re, in_im, &mut out_re, &mut out_im, &pbuf, &mut scr)
        .unwrap();
    let snr = cplx_snr_db(ref_re, ref_im, &out_re, &out_im);
    let pe = parseval_err_cplx(in_re, in_im, &out_re, &out_im);
    assert!(snr > 275.0, "BluesteinF64 mpmath N=1009 SNR={snr:.2} dB");
    assert!(pe < 1e-13, "BluesteinF64 mpmath N=1009 Parseval={pe:.2e}");

    // 2. All prime sizes against Neumaier compensated f64 oracle (Scalar & SIMD)
    for &p in PRIMES {
        let mut rng = Rng::new(0xB640 + p as u64);
        let re: Vec<f64> = (0..p).map(|_| rng.next_f64()).collect();
        let im: Vec<f64> = (0..p).map(|_| rng.next_f64()).collect();
        let (ore, oim) = oracle_dft_neumaier(&re, &im);

        for backend in [Backend::scalar(), Backend::auto()] {
            let plan = BluesteinF64Plan::with_backend(p, backend).unwrap();
            let mut pbuf = vec![0.0f64; plan.plan_len()];
            let mut scr = vec![0.0f64; plan.scratch_len()];
            plan.init_plan_buf(&mut pbuf, &mut scr).unwrap();
            let mut out_re = re.clone();
            let mut out_im = im.clone();
            plan.forward_in_place(&mut out_re, &mut out_im, &pbuf, &mut scr)
                .unwrap();
            let snr = cplx_snr_db(&ore, &oim, &out_re, &out_im);
            let pe = parseval_err_cplx(&re, &im, &out_re, &out_im);
            assert!(
                snr > 275.0,
                "BluesteinF64 {backend:?} N={p} SNR={snr:.2} dB"
            );
            assert!(
                pe < 1e-13,
                "BluesteinF64 {backend:?} N={p} Parseval={pe:.2e}"
            );

            plan.inverse_in_place(&mut out_re, &mut out_im, &pbuf, &mut scr)
                .unwrap();
            let rt_snr = cplx_snr_db(&re, &im, &out_re, &out_im);
            assert!(
                rt_snr > 275.0,
                "BluesteinF64 roundtrip {backend:?} N={p} SNR={rt_snr:.2} dB"
            );
        }
    }
}

#[cfg(feature = "f32")]
#[test]
fn bluestein_f32_primes_exceed_120_db_and_parseval() {
    use rtfft::{Backend, BluesteinF32Plan, FftError};

    assert_eq!(
        BluesteinF32Plan::new(1).unwrap_err(),
        FftError::UnsupportedSize { size: 1 }
    );

    for &p in PRIMES {
        let mut rng = Rng::new(0xB320 + p as u64);
        let re: Vec<f32> = (0..p).map(|_| rng.next_f64() as f32).collect();
        let im: Vec<f32> = (0..p).map(|_| rng.next_f64() as f32).collect();
        let re64: Vec<f64> = re.iter().map(|&v| v as f64).collect();
        let im64: Vec<f64> = im.iter().map(|&v| v as f64).collect();
        let (ore, oim) = oracle_dft_neumaier(&re64, &im64);

        for backend in [Backend::scalar(), Backend::auto()] {
            let plan = BluesteinF32Plan::with_backend(p, backend).unwrap();
            let mut pbuf = vec![0.0f32; plan.plan_len()];
            let mut scr = vec![0.0f32; plan.scratch_len()];
            plan.init_plan_buf(&mut pbuf, &mut scr).unwrap();
            let mut out_re = re.clone();
            let mut out_im = im.clone();
            plan.forward_in_place(&mut out_re, &mut out_im, &pbuf, &mut scr)
                .unwrap();
            let cand_re: Vec<f64> = out_re.iter().map(|&v| v as f64).collect();
            let cand_im: Vec<f64> = out_im.iter().map(|&v| v as f64).collect();
            let snr = cplx_snr_db(&ore, &oim, &cand_re, &cand_im);
            let pe = parseval_err_cplx(&re64, &im64, &cand_re, &cand_im);
            assert!(
                snr > 120.0,
                "BluesteinF32 {backend:?} N={p} SNR={snr:.2} dB"
            );
            assert!(
                pe < 1e-5,
                "BluesteinF32 {backend:?} N={p} Parseval={pe:.2e}"
            );

            plan.inverse_in_place(&mut out_re, &mut out_im, &pbuf, &mut scr)
                .unwrap();
            let rec_re: Vec<f64> = out_re.iter().map(|&v| v as f64).collect();
            let rec_im: Vec<f64> = out_im.iter().map(|&v| v as f64).collect();
            let rt_snr = cplx_snr_db(&re64, &im64, &rec_re, &rec_im);
            assert!(
                rt_snr > 120.0,
                "BluesteinF32 roundtrip {backend:?} N={p} SNR={rt_snr:.2} dB"
            );
        }
    }
}

#[cfg(feature = "q31")]
#[test]
fn bluestein_q31_primes_exceed_140_db_and_symmetric_saturation() {
    use rtfft::Q31BluesteinPlan;
    use rtfft::q31::{Q31_SCALE_F64, f64_to_q31};

    for &p in PRIMES {
        let plan = Q31BluesteinPlan::new(p).unwrap();
        let mut pbuf = vec![0i32; plan.plan_len()];
        let mut scr = vec![0i32; plan.scratch_len()];
        plan.init_plan_buf(&mut pbuf, &mut scr).unwrap();

        for &(label, amp) in &[("0dBFS", 0.9), ("-60dBFS", 1e-3)] {
            let mut rng = Rng::new(0xB310 + p as u64 + if amp < 0.01 { 55 } else { 0 });
            let in_re_q: Vec<i32> = (0..p).map(|_| f64_to_q31(amp * rng.next_f64())).collect();
            let in_im_q: Vec<i32> = (0..p).map(|_| f64_to_q31(amp * rng.next_f64())).collect();
            let in_re64: Vec<f64> = in_re_q.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let in_im64: Vec<f64> = in_im_q.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let (ore, oim) = oracle_dft_neumaier(&in_re64, &in_im64);

            let mut re = in_re_q.clone();
            let mut im = in_im_q.clone();
            let exp = plan
                .forward_in_place(&mut re, &mut im, &pbuf, &mut scr)
                .unwrap();
            let scale = 2.0f64.powi(exp) / Q31_SCALE_F64;
            let cand_re: Vec<f64> = re.iter().map(|&v| v as f64 * scale).collect();
            let cand_im: Vec<f64> = im.iter().map(|&v| v as f64 * scale).collect();
            let snr = cplx_snr_db(&ore, &oim, &cand_re, &cand_im);
            let pe = parseval_err_cplx(&in_re64, &in_im64, &cand_re, &cand_im);
            assert!(snr > 140.0, "Q31Bluestein {label} N={p} SNR={snr:.2} dB");
            assert!(pe < 1e-8, "Q31Bluestein {label} N={p} Parseval={pe:.2e}");

            let sat = plan
                .inverse_in_place(&mut re, &mut im, exp, &pbuf, &mut scr)
                .unwrap();
            assert_eq!(sat, 0);
            let rec_re: Vec<f64> = re.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let rec_im: Vec<f64> = im.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let rt_snr = cplx_snr_db(&in_re64, &in_im64, &rec_re, &rec_im);
            assert!(
                rt_snr > 140.0,
                "Q31Bluestein roundtrip {label} N={p} SNR={rt_snr:.2} dB"
            );
        }
    }

    // +6 dBFS symmetric saturation check (0 wrap-around) at prime N = 127
    let plan = Q31BluesteinPlan::new(127).unwrap();
    let mut pbuf = vec![0i32; plan.plan_len()];
    let mut scr = vec![0i32; plan.scratch_len()];
    plan.init_plan_buf(&mut pbuf, &mut scr).unwrap();
    let mut re = vec![f64_to_q31(0.9); 127];
    let mut im = vec![0i32; 127];
    let exp = plan
        .forward_in_place(&mut re, &mut im, &pbuf, &mut scr)
        .unwrap();
    let sat = plan
        .inverse_in_place(&mut re, &mut im, exp + 1, &pbuf, &mut scr)
        .unwrap();
    assert_eq!(sat, 127);
    assert!(re.iter().all(|&v| v == i32::MAX));
    let mut re_n = vec![f64_to_q31(-0.9); 127];
    let mut im_n = vec![0i32; 127];
    let exp_n = plan
        .forward_in_place(&mut re_n, &mut im_n, &pbuf, &mut scr)
        .unwrap();
    let sat_n = plan
        .inverse_in_place(&mut re_n, &mut im_n, exp_n + 1, &pbuf, &mut scr)
        .unwrap();
    assert_eq!(sat_n, 127);
    assert!(re_n.iter().all(|&v| v == -i32::MAX));
}

#[cfg(feature = "q15")]
#[test]
fn bluestein_q15_primes_meet_explicit_g2_floors() {
    use rtfft::Q15BluesteinPlan;
    use rtfft::q15::{Q15_SCALE_F64, f64_to_q15};

    for &p in PRIMES {
        let plan = Q15BluesteinPlan::new(p).unwrap();
        let mut pbuf = vec![0i32; plan.plan_len()];
        let mut scr = vec![0i32; plan.scratch_len()];
        plan.init_plan_buf(&mut pbuf, &mut scr).unwrap();

        for &(label, amp, fwd_floor) in &[("0dBFS", 0.9, 75.0), ("-40dBFS", 0.01, 72.0)] {
            let mut rng = Rng::new(0xB150 + p as u64 + if amp < 0.1 { 33 } else { 0 });
            let in_re_q: Vec<i16> = (0..p).map(|_| f64_to_q15(amp * rng.next_f64())).collect();
            let in_im_q: Vec<i16> = (0..p).map(|_| f64_to_q15(amp * rng.next_f64())).collect();
            let in_re64: Vec<f64> = in_re_q.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
            let in_im64: Vec<f64> = in_im_q.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
            let (ore, oim) = oracle_dft_neumaier(&in_re64, &in_im64);

            let mut re = in_re_q.clone();
            let mut im = in_im_q.clone();
            let exp = plan
                .forward_in_place(&mut re, &mut im, &pbuf, &mut scr)
                .unwrap();
            let scale = 2.0f64.powi(exp as i32) / Q15_SCALE_F64;
            let cand_re: Vec<f64> = re.iter().map(|&v| v as f64 * scale).collect();
            let cand_im: Vec<f64> = im.iter().map(|&v| v as f64 * scale).collect();
            let snr = cplx_snr_db(&ore, &oim, &cand_re, &cand_im);
            let pe = parseval_err_cplx(&in_re64, &in_im64, &cand_re, &cand_im);
            assert!(
                snr >= fwd_floor,
                "Q15Bluestein {label} N={p} SNR={snr:.2} dB < {fwd_floor}"
            );
            assert!(pe < 1e-3, "Q15Bluestein {label} N={p} Parseval={pe:.2e}");

            let sat = plan
                .inverse_in_place(&mut re, &mut im, exp, &pbuf, &mut scr)
                .unwrap();
            assert_eq!(sat, 0);
            if amp > 0.1 {
                let rec_re: Vec<f64> = re.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
                let rec_im: Vec<f64> = im.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
                let rt_snr = cplx_snr_db(&in_re64, &in_im64, &rec_re, &rec_im);
                assert!(
                    rt_snr >= 72.0,
                    "Q15Bluestein roundtrip 0dBFS N={p} SNR={rt_snr:.2} dB"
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
                    / ((2 * p) as f64);
                let rms_lsb = mse.sqrt();
                assert!(
                    rms_lsb <= 2.0,
                    "Q15Bluestein -40dBFS N={p} RMS={rms_lsb:.3} LSB > 2 LSB"
                );
            }
        }
    }

    // 0 dBFS sine roundtrip >= 80 dB + +6 dBFS symmetric saturation at prime N = 257
    let plan = Q15BluesteinPlan::new(257).unwrap();
    let mut pbuf = vec![0i32; plan.plan_len()];
    let mut scr = vec![0i32; plan.scratch_len()];
    plan.init_plan_buf(&mut pbuf, &mut scr).unwrap();
    let sine_re: Vec<i16> = (0..257)
        .map(|k| f64_to_q15(0.95 * (2.0 * PI * 11.0 * (k as f64) / 257.0).cos()))
        .collect();
    let sine_im: Vec<i16> = (0..257)
        .map(|k| f64_to_q15(0.95 * (2.0 * PI * 11.0 * (k as f64) / 257.0).sin()))
        .collect();
    let ref_re64: Vec<f64> = sine_re.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
    let ref_im64: Vec<f64> = sine_im.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
    let mut re = sine_re.clone();
    let mut im = sine_im.clone();
    let exp = plan
        .forward_in_place(&mut re, &mut im, &pbuf, &mut scr)
        .unwrap();
    let sat = plan
        .inverse_in_place(&mut re, &mut im, exp, &pbuf, &mut scr)
        .unwrap();
    assert_eq!(sat, 0);
    let rec_re: Vec<f64> = re.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
    let rec_im: Vec<f64> = im.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
    let snr = cplx_snr_db(&ref_re64, &ref_im64, &rec_re, &rec_im);
    assert!(
        snr >= 80.0,
        "Q15Bluestein 0dBFS sine roundtrip N=257 SNR={snr:.2} dB < 80 dB"
    );

    let mut pos = vec![f64_to_q15(0.9); 257];
    let mut z = vec![0i16; 257];
    let exp_p = plan
        .forward_in_place(&mut pos, &mut z, &pbuf, &mut scr)
        .unwrap();
    let sat_p = plan
        .inverse_in_place(&mut pos, &mut z, exp_p + 1, &pbuf, &mut scr)
        .unwrap();
    assert_eq!(sat_p, 257);
    assert!(pos.iter().all(|&v| v == i16::MAX));
}

#[cfg(feature = "alloc")]
#[test]
fn bluestein_owned_alloc_wrappers_match_oracle() {
    let n = 127;
    let mut rng = Rng::new(0xA110_C127);
    let re64: Vec<f64> = (0..n).map(|_| rng.next_f64() * 0.8).collect();
    let im64: Vec<f64> = (0..n).map(|_| rng.next_f64() * 0.8).collect();
    let (ore, oim) = oracle_dft_neumaier(&re64, &im64);

    #[cfg(feature = "f32")]
    {
        let mut owned = rtfft::OwnedBluesteinF32::new(n).unwrap();
        let mut re: Vec<f32> = re64.iter().map(|&v| v as f32).collect();
        let mut im: Vec<f32> = im64.iter().map(|&v| v as f32).collect();
        owned.forward_in_place(&mut re, &mut im).unwrap();
        let cr: Vec<f64> = re.iter().map(|&v| v as f64).collect();
        let ci: Vec<f64> = im.iter().map(|&v| v as f64).collect();
        assert!(cplx_snr_db(&ore, &oim, &cr, &ci) > 120.0);
        owned.inverse_in_place(&mut re, &mut im).unwrap();
    }

    #[cfg(feature = "f64")]
    {
        let mut owned = rtfft::OwnedBluesteinF64::new(n).unwrap();
        let mut re = re64.clone();
        let mut im = im64.clone();
        owned.forward_in_place(&mut re, &mut im).unwrap();
        assert!(cplx_snr_db(&ore, &oim, &re, &im) > 275.0);
        owned.inverse_in_place(&mut re, &mut im).unwrap();
        assert!(cplx_snr_db(&re64, &im64, &re, &im) > 275.0);
    }

    #[cfg(feature = "q31")]
    {
        use rtfft::q31::{Q31_SCALE_F64, f64_to_q31};
        let mut owned = rtfft::OwnedQ31Bluestein::new(n).unwrap();
        let mut re: Vec<i32> = re64.iter().map(|&v| f64_to_q31(v)).collect();
        let mut im: Vec<i32> = im64.iter().map(|&v| f64_to_q31(v)).collect();
        let exp = owned.forward_in_place(&mut re, &mut im).unwrap();
        let sc = 2.0f64.powi(exp) / Q31_SCALE_F64;
        let cr: Vec<f64> = re.iter().map(|&v| v as f64 * sc).collect();
        let ci: Vec<f64> = im.iter().map(|&v| v as f64 * sc).collect();
        assert!(cplx_snr_db(&ore, &oim, &cr, &ci) > 140.0);
        assert_eq!(owned.inverse_in_place(&mut re, &mut im, exp).unwrap(), 0);
    }

    #[cfg(feature = "q15")]
    {
        use rtfft::q15::{Q15_SCALE_F64, f64_to_q15};
        let mut owned = rtfft::OwnedQ15Bluestein::new(n).unwrap();
        let mut re: Vec<i16> = re64.iter().map(|&v| f64_to_q15(v)).collect();
        let mut im: Vec<i16> = im64.iter().map(|&v| f64_to_q15(v)).collect();
        let exp = owned.forward_in_place(&mut re, &mut im).unwrap();
        let sc = 2.0f64.powi(exp as i32) / Q15_SCALE_F64;
        let cr: Vec<f64> = re.iter().map(|&v| v as f64 * sc).collect();
        let ci: Vec<f64> = im.iter().map(|&v| v as f64 * sc).collect();
        assert!(cplx_snr_db(&ore, &oim, &cr, &ci) >= 75.0);
        assert_eq!(owned.inverse_in_place(&mut re, &mut im, exp).unwrap(), 0);
    }
}
