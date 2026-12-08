// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Verification suite for PR 2: public split-complex CFFT (`f32`, `f64`, `q31`, `q15`),
//! `f64::RfftPlan`, Bailey Four-Step (`N > 16384`), and two-table `Theta(sqrt(N))` accuracy.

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

/// Independent radix-2 DIT `f64` complex FFT oracle, spot-checked against direct O(N^2) DFT.
fn oracle_cfft_f64(in_re: &[f64], in_im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = in_re.len();
    let bits = n.trailing_zeros();
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for i in 0..n {
        let r = i.reverse_bits() >> (usize::BITS - bits);
        re[r] = in_re[i];
        im[r] = in_im[i];
    }
    let mut half = 1usize;
    while half < n {
        let ang = -PI / half as f64;
        for base in (0..n).step_by(2 * half) {
            for j in 0..half {
                let (si, co) = (ang * j as f64).sin_cos();
                let (i0, i1) = (base + j, base + j + half);
                let tr = re[i1] * co - im[i1] * si;
                let ti = re[i1] * si + im[i1] * co;
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
        half <<= 1;
    }
    if n <= 1024 {
        for &k in &[0usize, 1, n / 2, n - 1] {
            let (mut dr, mut di) = (0.0f64, 0.0f64);
            for t in 0..n {
                let a = -2.0 * PI * ((k * t) % n) as f64 / n as f64;
                let (s, c) = a.sin_cos();
                dr += in_re[t] * c - in_im[t] * s;
                di += in_re[t] * s + in_im[t] * c;
            }
            assert!(
                (re[k] - dr).abs() < 1e-9 && (im[k] - di).abs() < 1e-9,
                "oracle_cfft_f64 diverged at N={n} k={k}"
            );
        }
    }
    (re, im)
}

fn cplx_snr_db(ref_re: &[f64], ref_im: &[f64], cand_re: &[f64], cand_im: &[f64]) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for i in 0..ref_re.len() {
        sig += ref_re[i] * ref_re[i] + ref_im[i] * ref_im[i];
        let dr = ref_re[i] - cand_re[i];
        let di = ref_im[i] - cand_im[i];
        err += dr * dr + di * di;
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

#[cfg(any(feature = "f32", feature = "f64", feature = "q31"))]
fn parseval_err_cplx(in_re: &[f64], in_im: &[f64], out_re: &[f64], out_im: &[f64]) -> f64 {
    let n = in_re.len() as f64;
    let e_t: f64 = in_re.iter().zip(in_im).map(|(&r, &i)| r * r + i * i).sum();
    let e_f: f64 = out_re
        .iter()
        .zip(out_im)
        .map(|(&r, &i)| r * r + i * i)
        .sum();
    (e_f / n - e_t).abs() / e_t
}

#[cfg(feature = "f32")]
#[test]
fn cfft_f32_direct_and_four_step_match_oracle() {
    use rtfft::{Backend, FftError};

    assert_eq!(
        rtfft::f32::CfftPlan::new(1).unwrap_err(),
        FftError::UnsupportedSize { size: 1 }
    );
    assert_eq!(
        rtfft::f32::CfftPlan::new(48).unwrap_err(),
        FftError::UnsupportedSize { size: 48 }
    );
    assert_eq!(
        rtfft::f32::CfftPlan::new(1 << 21).unwrap_err(),
        FftError::UnsupportedSize { size: 1 << 21 }
    );

    let sizes = [
        2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 32768, 65536,
    ];
    let backends = [Backend::scalar(), Backend::auto()];

    for &backend in &backends {
        for &n in &sizes {
            let plan = rtfft::f32::CfftPlan::with_backend(n, backend).unwrap();
            let mut rng = Rng::new(0xF32C_0001 ^ (n as u64));
            let in_re: Vec<f32> = (0..n).map(|_| rng.next_f64() as f32).collect();
            let in_im: Vec<f32> = (0..n).map(|_| rng.next_f64() as f32).collect();
            let ref_in_re: Vec<f64> = in_re.iter().map(|&v| f64::from(v)).collect();
            let ref_in_im: Vec<f64> = in_im.iter().map(|&v| f64::from(v)).collect();
            let (ora_re, ora_im) = oracle_cfft_f64(&ref_in_re, &ref_in_im);

            let mut out_re = vec![f32::NAN; n];
            let mut out_im = vec![f32::NAN; n];
            let mut back_re = vec![f32::NAN; n];
            let mut back_im = vec![f32::NAN; n];
            let mut sc = vec![f32::NAN; plan.scratch_len()];

            plan.forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut sc)
                .unwrap();
            let cand_re: Vec<f64> = out_re.iter().map(|&v| f64::from(v)).collect();
            let cand_im: Vec<f64> = out_im.iter().map(|&v| f64::from(v)).collect();
            let fwd_snr = cplx_snr_db(&ora_re, &ora_im, &cand_re, &cand_im);
            let pv = parseval_err_cplx(&ref_in_re, &ref_in_im, &cand_re, &cand_im);
            assert!(
                fwd_snr > 120.0,
                "CfftF32 {} N={n}: fwd SNR {fwd_snr:.2} dB <= 120 dB",
                backend.name()
            );
            assert!(
                pv < 1e-5,
                "CfftF32 {} N={n}: Parseval {pv:e} >= 1e-5",
                backend.name()
            );

            plan.inverse(&out_re, &out_im, &mut back_re, &mut back_im, &mut sc)
                .unwrap();
            let b_re: Vec<f64> = back_re.iter().map(|&v| f64::from(v)).collect();
            let b_im: Vec<f64> = back_im.iter().map(|&v| f64::from(v)).collect();
            let rt_snr = cplx_snr_db(&ref_in_re, &ref_in_im, &b_re, &b_im);
            assert!(
                rt_snr > 120.0,
                "CfftF32 {} N={n}: roundtrip SNR {rt_snr:.2} dB <= 120 dB",
                backend.name()
            );

            // In-place parity check (including Four-Step N = 32768, 65536).
            let mut ip_re = in_re.clone();
            let mut ip_im = in_im.clone();
            plan.forward_in_place(&mut ip_re, &mut ip_im, &mut sc)
                .unwrap();
            let ip_fwd_re: Vec<f64> = ip_re.iter().map(|&v| f64::from(v)).collect();
            let ip_fwd_im: Vec<f64> = ip_im.iter().map(|&v| f64::from(v)).collect();
            assert!(cplx_snr_db(&ora_re, &ora_im, &ip_fwd_re, &ip_fwd_im) > 120.0);
            plan.inverse_in_place(&mut ip_re, &mut ip_im, &mut sc)
                .unwrap();
            let ip_b_re: Vec<f64> = ip_re.iter().map(|&v| f64::from(v)).collect();
            let ip_b_im: Vec<f64> = ip_im.iter().map(|&v| f64::from(v)).collect();
            assert!(cplx_snr_db(&ref_in_re, &ref_in_im, &ip_b_re, &ip_b_im) > 120.0);
        }
    }
}

#[cfg(feature = "f64")]
#[test]
fn cfft_and_rfft_f64_exceed_290_db_and_parseval_1e13() {
    use rtfft::{Backend, FftError, f64::RfftPlan};

    let stage_rom = if cfg!(feature = "compact-fft-rom") {
        0
    } else {
        393_024
    };
    assert_eq!(rtfft::f64::CfftPlan::rom_bytes(), 16_400 + stage_rom);
    assert_eq!(
        rtfft::f64::CfftPlan::new(3).unwrap_err(),
        FftError::UnsupportedSize { size: 3 }
    );
    assert_eq!(
        RfftPlan::new(2).unwrap_err(),
        FftError::UnsupportedSize { size: 2 }
    );

    let cfft_sizes = [
        2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 32768, 65536,
    ];
    let backends = [Backend::scalar(), Backend::auto()];

    for &backend in &backends {
        for &n in &cfft_sizes {
            let plan = rtfft::f64::CfftPlan::with_backend(n, backend).unwrap();
            let mut rng = Rng::new(0xF64C_0002 ^ (n as u64));
            let in_re: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
            let in_im: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
            let (ora_re, ora_im) = oracle_cfft_f64(&in_re, &in_im);

            let mut out_re = vec![f64::NAN; n];
            let mut out_im = vec![f64::NAN; n];
            let mut back_re = vec![f64::NAN; n];
            let mut back_im = vec![f64::NAN; n];
            let mut sc = vec![f64::NAN; plan.scratch_len()];

            plan.forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut sc)
                .unwrap();
            let fwd_snr = cplx_snr_db(&ora_re, &ora_im, &out_re, &out_im);
            let pv = parseval_err_cplx(&in_re, &in_im, &out_re, &out_im);
            assert!(
                fwd_snr > 290.0,
                "CfftF64 {} N={n}: fwd SNR {fwd_snr:.2} dB <= 290 dB",
                backend.name()
            );
            assert!(
                pv < 1e-13,
                "CfftF64 {} N={n}: Parseval {pv:e} >= 1e-13",
                backend.name()
            );

            plan.inverse(&out_re, &out_im, &mut back_re, &mut back_im, &mut sc)
                .unwrap();
            let rt_snr = cplx_snr_db(&in_re, &in_im, &back_re, &back_im);
            assert!(
                rt_snr > 290.0,
                "CfftF64 {} N={n}: roundtrip SNR {rt_snr:.2} dB <= 290 dB",
                backend.name()
            );

            let mut ip_re = in_re.clone();
            let mut ip_im = in_im.clone();
            plan.forward_in_place(&mut ip_re, &mut ip_im, &mut sc)
                .unwrap();
            assert!(cplx_snr_db(&ora_re, &ora_im, &ip_re, &ip_im) > 290.0);
            plan.inverse_in_place(&mut ip_re, &mut ip_im, &mut sc)
                .unwrap();
            assert!(cplx_snr_db(&in_re, &in_im, &ip_re, &ip_im) > 290.0);
        }

        for &n in &[4usize, 16, 64, 256, 1024, 4096, 32768] {
            let plan = RfftPlan::with_backend(n, backend).unwrap();
            let mut rng = Rng::new(0xF64A_0003 ^ (n as u64));
            let x: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
            let zeros = vec![0.0f64; n];
            let (ora_re, ora_im) = oracle_cfft_f64(&x, &zeros);

            let bins = plan.bins();
            let mut sr = vec![f64::NAN; bins];
            let mut si = vec![f64::NAN; bins];
            let mut y = vec![f64::NAN; n];
            let mut sc = vec![f64::NAN; plan.scratch_len()];

            plan.forward(&x, &mut sr, &mut si, &mut sc).unwrap();
            assert_eq!(si[0], 0.0);
            assert_eq!(si[bins - 1], 0.0);
            let fwd_snr = cplx_snr_db(&ora_re[..bins], &ora_im[..bins], &sr, &si);
            assert!(
                fwd_snr > 290.0,
                "RtFftF64 {} N={n}: fwd SNR {fwd_snr:.2} dB <= 290 dB",
                backend.name()
            );

            let e_t: f64 = x.iter().map(|&v| v * v).sum();
            let mut e_f = 0.0f64;
            for k in 0..bins {
                let w = if k == 0 || k == bins - 1 { 1.0 } else { 2.0 };
                e_f += w * (sr[k] * sr[k] + si[k] * si[k]);
            }
            let pv = (e_f / n as f64 - e_t).abs() / e_t;
            assert!(
                pv < 1e-13,
                "RtFftF64 {} N={n}: Parseval {pv:e} >= 1e-13",
                backend.name()
            );

            plan.inverse(&sr, &si, &mut y, &mut sc).unwrap();
            let (mut sig, mut err) = (0.0f64, 0.0f64);
            for (&a, &b) in x.iter().zip(&y) {
                sig += a * a;
                err += (a - b) * (a - b);
            }
            let rt_snr = 10.0 * (sig / err).log10();
            assert!(
                rt_snr > 290.0,
                "RtFftF64 {} N={n}: roundtrip SNR {rt_snr:.2} dB <= 290 dB",
                backend.name()
            );
        }
    }
}

#[cfg(feature = "q31")]
#[test]
fn q31_cfft_oracle_0dbfs_minus60dbfs_and_symmetric_saturation() {
    use rtfft::FftError;
    use rtfft::q31::{f64_to_q31, q31_to_f64};

    assert_eq!(rtfft::q31::CfftPlan::rom_bytes(), 2_052);
    assert_eq!(
        rtfft::q31::CfftPlan::new(2).unwrap_err(),
        FftError::UnsupportedSize { size: 2 }
    );
    assert_eq!(
        rtfft::q31::CfftPlan::new(4096).unwrap_err(),
        FftError::UnsupportedSize { size: 4096 }
    );

    for log2n in 2..=11 {
        let n = 1usize << log2n;
        let plan = rtfft::q31::CfftPlan::new(n).unwrap();
        for &(amp, tag) in &[(0.95f64, "0dBFS"), (0.001f64, "-60dBFS")] {
            let mut rng = Rng::new(0x0031_C000 ^ (n as u64) ^ (amp.to_bits()));
            let in_re: Vec<i32> = (0..n).map(|_| f64_to_q31(rng.next_f64() * amp)).collect();
            let in_im: Vec<i32> = (0..n).map(|_| f64_to_q31(rng.next_f64() * amp)).collect();
            let ref_in_re: Vec<f64> = in_re.iter().map(|&v| q31_to_f64(v)).collect();
            let ref_in_im: Vec<f64> = in_im.iter().map(|&v| q31_to_f64(v)).collect();
            let (ora_re, ora_im) = oracle_cfft_f64(&ref_in_re, &ref_in_im);

            let mut out_re = vec![0i32; n];
            let mut out_im = vec![0i32; n];
            let exp = plan
                .forward(&in_re, &in_im, &mut out_re, &mut out_im)
                .unwrap();
            let scale = 2.0f64.powi(exp);
            let cand_re: Vec<f64> = out_re.iter().map(|&v| q31_to_f64(v) * scale).collect();
            let cand_im: Vec<f64> = out_im.iter().map(|&v| q31_to_f64(v) * scale).collect();

            let fwd_snr = cplx_snr_db(&ora_re, &ora_im, &cand_re, &cand_im);
            let pv = parseval_err_cplx(&ref_in_re, &ref_in_im, &cand_re, &cand_im);
            assert!(
                fwd_snr > 140.0,
                "Q31Cfft N={n} {tag}: fwd SNR {fwd_snr:.2} dB <= 140 dB"
            );
            assert!(pv < 1e-8, "Q31Cfft N={n} {tag}: Parseval {pv:e} >= 1e-8");

            let mut back_re = vec![0i32; n];
            let mut back_im = vec![0i32; n];
            let sats = plan
                .inverse(&out_re, &out_im, exp, &mut back_re, &mut back_im)
                .unwrap();
            assert_eq!(sats, 0, "Q31Cfft N={n} {tag}: unexpected saturation");
            let b_re: Vec<f64> = back_re.iter().map(|&v| q31_to_f64(v)).collect();
            let b_im: Vec<f64> = back_im.iter().map(|&v| q31_to_f64(v)).collect();
            let rt_snr = cplx_snr_db(&ref_in_re, &ref_in_im, &b_re, &b_im);
            assert!(
                rt_snr > 140.0,
                "Q31Cfft N={n} {tag}: roundtrip SNR {rt_snr:.2} dB <= 140 dB"
            );

            // Bit-identical in-place parity.
            let mut ip_re = in_re.clone();
            let mut ip_im = in_im.clone();
            let ip_exp = plan.forward_in_place(&mut ip_re, &mut ip_im).unwrap();
            assert_eq!(ip_exp, exp);
            assert_eq!(ip_re, out_re);
            assert_eq!(ip_im, out_im);
            let ip_sats = plan
                .inverse_in_place(&mut ip_re, &mut ip_im, ip_exp)
                .unwrap();
            assert_eq!(ip_sats, 0);
            assert_eq!(ip_re, back_re);
            assert_eq!(ip_im, back_im);
        }

        // +6 dBFS overload -> symmetric saturation, zero wrap-around.
        let mut ov_re = vec![0i32; n];
        let ov_im = vec![0i32; n];
        ov_re[0] = i32::MAX;
        let mut rec_re = vec![0i32; n];
        let mut rec_im = vec![0i32; n];
        let sats = plan
            .inverse(&ov_re, &ov_im, log2n + 2, &mut rec_re, &mut rec_im)
            .unwrap();
        assert!(sats > 0);
        assert!(rec_re.iter().all(|&v| v == i32::MAX));
    }
}

#[cfg(feature = "q15")]
#[test]
fn q15_cfft_oracle_0dbfs_and_low_level_no_collapse() {
    use rtfft::FftError;
    use rtfft::q15::{f64_to_q15, q15_to_f64};

    assert_eq!(rtfft::q15::CfftPlan::rom_bytes(), 1_026);
    assert_eq!(
        rtfft::q15::CfftPlan::new(2).unwrap_err(),
        FftError::UnsupportedSize { size: 2 }
    );
    assert_eq!(
        rtfft::q15::CfftPlan::new(4096).unwrap_err(),
        FftError::UnsupportedSize { size: 4096 }
    );

    for log2n in 2..=11 {
        let n = 1usize << log2n;
        let plan = rtfft::q15::CfftPlan::new(n).unwrap();
        let mut sc = vec![0i32; plan.scratch_len()];
        for &(amp, min_snr, tag) in &[(0.9f64, 62.0, "0dBFS"), (0.01f64, 48.0, "-40dBFS")] {
            let mut rng = Rng::new(0x0015_C000 ^ (n as u64) ^ amp.to_bits());
            let in_re: Vec<i16> = (0..n).map(|_| f64_to_q15(rng.next_f64() * amp)).collect();
            let in_im: Vec<i16> = (0..n).map(|_| f64_to_q15(rng.next_f64() * amp)).collect();
            let ref_in_re: Vec<f64> = in_re.iter().map(|&v| q15_to_f64(v)).collect();
            let ref_in_im: Vec<f64> = in_im.iter().map(|&v| q15_to_f64(v)).collect();
            let (ora_re, ora_im) = oracle_cfft_f64(&ref_in_re, &ref_in_im);

            let mut out_re = vec![0i16; n];
            let mut out_im = vec![0i16; n];
            let exp = plan
                .forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut sc)
                .unwrap();
            let scale = 2.0f64.powi(exp);
            let cand_re: Vec<f64> = out_re.iter().map(|&v| q15_to_f64(v) * scale).collect();
            let cand_im: Vec<f64> = out_im.iter().map(|&v| q15_to_f64(v) * scale).collect();
            let fwd_snr = cplx_snr_db(&ora_re, &ora_im, &cand_re, &cand_im);
            assert!(
                fwd_snr > min_snr,
                "Q15Cfft N={n} {tag}: fwd SNR {fwd_snr:.2} dB <= {min_snr} dB"
            );

            let mut back_re = vec![0i16; n];
            let mut back_im = vec![0i16; n];
            let sats = plan
                .inverse(&out_re, &out_im, exp, &mut back_re, &mut back_im, &mut sc)
                .unwrap();
            assert_eq!(sats, 0, "Q15Cfft N={n} {tag}: unexpected saturation");
            let b_re: Vec<f64> = back_re.iter().map(|&v| q15_to_f64(v)).collect();
            let b_im: Vec<f64> = back_im.iter().map(|&v| q15_to_f64(v)).collect();
            let rt_snr = cplx_snr_db(&ref_in_re, &ref_in_im, &b_re, &b_im);
            assert!(
                rt_snr > min_snr,
                "Q15Cfft N={n} {tag}: roundtrip SNR {rt_snr:.2} dB <= {min_snr} dB"
            );
        }
    }
}
