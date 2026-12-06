// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Metrological verification suite for `rtfft::q15` (`Q15FftPlan` + BFP-16 monolithic and
//! staged vs `f64` DFT oracle, Parseval energy check, BFP headroom, error contracts, and helpers).

#![cfg(feature = "q15")]

use rtfft::q15::{
    MAX_FIXED_FFT, Q15FftPlan, Q15StepState, bfp_downscale_i32_stage, f32_to_q15, f64_to_q15,
    fixed_fft_rom_bytes, fixed_fft_scratch_len_i32, fixed_fft_staged_steps,
    fixed_fft_supports_size, irfft_q15_bfp, irfft_q15_bfp_step_with_scratch,
    irfft_q15_bfp_with_scratch, mul_q15, q15_to_f32, q15_to_f64, rfft_q15_bfp,
    rfft_q15_bfp_step_with_scratch, rfft_q15_bfp_with_scratch, round_even_sat_q15_from_i64,
    round_sat_q15_from_i64, sat_i16_from_i32,
};
use rtfft::{FftError, FftSize};
use std::f64::consts::PI;

const SUPPORTED_SIZES: [FftSize; 6] = [
    FftSize::N64,
    FftSize::N128,
    FftSize::N256,
    FftSize::N512,
    FftSize::N1024,
    FftSize::N2048,
];

fn ref_dft_f64(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bins = n / 2 + 1;
    let mut re = vec![0.0f64; bins];
    let mut im = vec![0.0f64; bins];
    for k in 0..bins {
        for (t, &xt) in x.iter().enumerate() {
            let ang = 2.0 * PI * (k as f64) * (t as f64) / (n as f64);
            re[k] += xt * ang.cos();
            im[k] -= xt * ang.sin();
        }
    }
    (re, im)
}

fn snr_db(reference: &[f64], actual: &[f64]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        sig += r * r;
        let d = r - a;
        err += d * d;
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

const fn assert_plan_traits<T: Send + Sync + Copy + Clone>() {}

#[test]
fn q15_plan_ergonomics_and_capability_contract() {
    assert_plan_traits::<Q15FftPlan>();
    assert_plan_traits::<Q15StepState>();

    const CONST_PLAN: Q15FftPlan = match Q15FftPlan::new(FftSize::N256) {
        Ok(p) => p,
        Err(_) => panic!("N256 must be supported"),
    };
    assert_eq!(CONST_PLAN.size(), FftSize::N256);
    assert_eq!(CONST_PLAN.len(), 256);
    assert!(!CONST_PLAN.is_empty());
    assert_eq!(CONST_PLAN.bins(), 129);
    assert_eq!(CONST_PLAN.scratch_len(), 512);
    assert_eq!(CONST_PLAN.forward_scratch_len(), 512);
    assert_eq!(CONST_PLAN.inverse_scratch_len(), 512);
    assert_eq!(CONST_PLAN.steps(), 8);
    assert_eq!(Q15FftPlan::rom_bytes(), 1_026);
    assert_eq!(fixed_fft_rom_bytes(), 1_026);
    assert_eq!(MAX_FIXED_FFT, 2048);

    for &size in &FftSize::ALL {
        let supported = size.len() <= 2048;
        assert_eq!(fixed_fft_supports_size(size), supported);
        assert_eq!(fixed_fft_scratch_len_i32(size), 2 * size.len());
        assert_eq!(fixed_fft_staged_steps(size), size.log2() as usize);
        if supported {
            let plan = Q15FftPlan::new(size).unwrap();
            assert_eq!(plan.len(), size.len());
            assert_eq!(plan.bins(), size.bins());
            assert_eq!(plan.scratch_len(), 2 * size.len());
            assert_eq!(plan.steps(), size.log2() as usize);
        } else {
            assert_eq!(
                Q15FftPlan::new(size),
                Err(FftError::UnsupportedSize { size: size.len() })
            );
        }
    }
}

#[test]
fn q15_oracle_snr_parseval_and_roundtrip_all_sizes() {
    for &size in &SUPPORTED_SIZES {
        let plan = Q15FftPlan::new(size).unwrap();
        let n = plan.len();
        let bins = plan.bins();
        let mut spec_re = vec![0i16; bins];
        let mut spec_im = vec![0i16; bins];
        let mut roundtrip = vec![0i16; n];
        let mut scratch = vec![0i32; plan.scratch_len()];

        let mut impulse = vec![0i16; n];
        impulse[0] = f64_to_q15(0.5);
        let dc = vec![f64_to_q15(0.5); n];
        let nyquist: Vec<i16> = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    f64_to_q15(0.5)
                } else {
                    f64_to_q15(-0.5)
                }
            })
            .collect();
        let bin_sine: Vec<i16> = (0..n)
            .map(|i| f64_to_q15(0.6 * (2.0 * PI * 13.0 * i as f64 / n as f64).sin()))
            .collect();
        let off_bin: Vec<i16> = (0..n)
            .map(|i| f64_to_q15(0.6 * (2.0 * PI * 997.0 * i as f64 / 48_000.0).sin()))
            .collect();
        let mut seed = 0x51A0_2048u64 ^ (n as u64);
        let noise_full: Vec<i16> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let f = ((seed >> 11) as f64 / ((1u64 << 53) as f64)) * 1.4 - 0.7;
                f64_to_q15(f)
            })
            .collect();
        let noise_quiet: Vec<i16> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let f = ((seed >> 11) as f64 / ((1u64 << 53) as f64)) * 2e-3 - 1e-3;
                f64_to_q15(f)
            })
            .collect();

        for (label, sig) in [
            ("impulse", &impulse),
            ("dc", &dc),
            ("nyquist", &nyquist),
            ("bin_sine", &bin_sine),
            ("off_bin_997hz", &off_bin),
            ("noise_full", &noise_full),
            ("noise_-60dBFS", &noise_quiet),
        ] {
            let exp = plan
                .forward(sig, &mut spec_re, &mut spec_im, &mut scratch)
                .unwrap();
            assert_eq!(spec_im[0], 0);
            assert_eq!(spec_im[bins - 1], 0);

            if n <= 256 {
                let mut re2 = vec![0i16; bins];
                let mut im2 = vec![0i16; bins];
                let exp2 = rfft_q15_bfp(size, sig, &mut re2, &mut im2).unwrap();
                assert_eq!((exp, &spec_re, &spec_im), (exp2, &re2, &im2));
            } else {
                assert_eq!(
                    rfft_q15_bfp(size, sig, &mut spec_re, &mut spec_im),
                    Err(FftError::UnsupportedSize { size: n })
                );
                let _ = plan
                    .forward(sig, &mut spec_re, &mut spec_im, &mut scratch)
                    .unwrap();
            }

            let sig_f64: Vec<f64> = sig.iter().map(|&v| q15_to_f64(v)).collect();
            let (ref_re, ref_im) = ref_dft_f64(&sig_f64);
            let scale = 2.0f64.powi(exp as i32);
            let got_re: Vec<f64> = spec_re.iter().map(|&v| q15_to_f64(v) * scale).collect();
            let got_im: Vec<f64> = spec_im.iter().map(|&v| q15_to_f64(v) * scale).collect();

            let mut ref_all = ref_re;
            ref_all.extend_from_slice(&ref_im);
            let mut got_all = got_re.clone();
            got_all.extend_from_slice(&got_im);
            let spec_snr = snr_db(&ref_all, &got_all);
            assert!(
                spec_snr > 56.0,
                "N={n} {label} forward spectrum SNR={spec_snr:.2} dB < 56 dB"
            );

            // Parseval energy conservation
            let time_energy: f64 = sig_f64.iter().map(|v| v * v).sum();
            let mut freq_energy = got_re[0] * got_re[0] + got_re[bins - 1] * got_re[bins - 1];
            for k in 1..(bins - 1) {
                freq_energy += 2.0 * (got_re[k] * got_re[k] + got_im[k] * got_im[k]);
            }
            freq_energy /= n as f64;
            let parseval_rel = (time_energy - freq_energy).abs() / time_energy.max(1e-30);
            assert!(
                parseval_rel < 1e-4,
                "N={n} {label} Parseval rel error {parseval_rel:.3e}"
            );

            let sats = plan
                .inverse(&spec_re, &spec_im, exp, &mut roundtrip, &mut scratch)
                .unwrap();
            assert_eq!(sats, 0, "N={n} {label} unexpected saturation");
            if n <= 256 {
                let mut rt2 = vec![0i16; n];
                let sats2 = irfft_q15_bfp(size, &spec_re, &spec_im, exp, &mut rt2).unwrap();
                assert_eq!((sats, &roundtrip), (sats2, &rt2));
            }
            let rt_f64: Vec<f64> = roundtrip.iter().map(|&v| q15_to_f64(v)).collect();
            let rt_snr = snr_db(&sig_f64, &rt_f64);
            // BFP-16 ceiling: ~54-75 dB for full-scale; quiet -60 dBFS signals (input peaks ~32
            // LSBs) lose precision only at final 16-bit write-back after 1/N scaling.
            let min_rt = if label == "noise_-60dBFS" {
                40.0
            } else if n <= 256 {
                60.0
            } else {
                54.0
            };
            assert!(
                rt_snr > min_rt,
                "N={n} {label} roundtrip SNR={rt_snr:.2} dB < {min_rt:.1} dB"
            );
        }
    }
}

#[test]
fn q15_staged_matches_monolithic_bit_identical_all_sizes() {
    let mut seed = 0x0016_0015u64;
    for &size in &SUPPORTED_SIZES {
        let plan = Q15FftPlan::new(size).unwrap();
        let n = plan.len();
        let bins = plan.bins();
        let steps = plan.steps();

        let quiet: Vec<i16> = (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let f = ((seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                f32_to_q15(f * 1e-3)
            })
            .collect();
        let full: Vec<i16> = (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let f = ((seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                f32_to_q15(f * 0.95)
            })
            .collect();
        let cases: [Vec<i16>; 3] = [vec![0i16; n], quiet, full];

        for (case_idx, time_in) in cases.iter().enumerate() {
            let mut mono_re = vec![0i16; bins];
            let mut mono_im = vec![0i16; bins];
            let mut sc_mono = vec![0i32; plan.scratch_len()];
            let mono_exp = plan
                .forward(time_in, &mut mono_re, &mut mono_im, &mut sc_mono)
                .unwrap();

            let mut staged_re = vec![0i16; bins];
            let mut staged_im = vec![0i16; bins];
            let mut sc_staged = vec![0i32; plan.scratch_len()];
            let mut fstate = Q15StepState::new();
            let mut staged_exp = None;
            for step in 0..steps {
                let t_slice: &[i16] = if step == 0 { time_in } else { &[] };
                let res = plan
                    .forward_step(
                        step,
                        t_slice,
                        &mut staged_re,
                        &mut staged_im,
                        &mut sc_staged,
                        &mut fstate,
                    )
                    .unwrap();
                if step + 1 < steps {
                    assert!(res.is_none());
                } else {
                    staged_exp = res;
                }
            }
            assert_eq!(
                staged_exp,
                Some(mono_exp),
                "Q15 forward exp mismatch size={size:?} case={case_idx}"
            );
            assert_eq!(staged_re, mono_re);
            assert_eq!(staged_im, mono_im);

            let mut mono_out = vec![0i16; n];
            let mono_sats = plan
                .inverse(&mono_re, &mono_im, mono_exp, &mut mono_out, &mut sc_mono)
                .unwrap();

            let mut staged_out = vec![0i16; n];
            let mut istate = Q15StepState::new();
            let mut staged_sats = None;
            for step in 0..steps {
                let o_slice: &mut [i16] = if step + 1 == steps {
                    &mut staged_out
                } else {
                    &mut []
                };
                let res = plan
                    .inverse_step(
                        step,
                        &mono_re,
                        &mono_im,
                        mono_exp,
                        o_slice,
                        &mut sc_staged,
                        &mut istate,
                    )
                    .unwrap();
                if step + 1 < steps {
                    assert!(res.is_none());
                } else {
                    staged_sats = res;
                }
            }
            assert_eq!(
                staged_sats,
                Some(mono_sats),
                "Q15 inverse sat mismatch size={size:?} case={case_idx}"
            );
            assert_eq!(staged_out, mono_out);
        }
    }
}

#[test]
fn q15_error_contracts_and_helpers() {
    for &bad in &[FftSize::N4096, FftSize::N8192, FftSize::N16384] {
        let n = bad.len();
        let bins = bad.bins();
        let sig = vec![0i16; n];
        let mut re = vec![0i16; bins];
        let mut im = vec![0i16; bins];
        let mut out = vec![0i16; n];
        let mut sc = vec![0i32; fixed_fft_scratch_len_i32(bad)];
        let mut st = Q15StepState::new();
        assert_eq!(
            rfft_q15_bfp_with_scratch(bad, &sig, &mut re, &mut im, &mut sc),
            Err(FftError::UnsupportedSize { size: n })
        );
        assert_eq!(
            irfft_q15_bfp_with_scratch(bad, &re, &im, 0, &mut out, &mut sc),
            Err(FftError::UnsupportedSize { size: n })
        );
        assert_eq!(
            rfft_q15_bfp_step_with_scratch(bad, 0, &sig, &mut re, &mut im, &mut sc, &mut st),
            Err(FftError::UnsupportedSize { size: n })
        );
        assert_eq!(
            irfft_q15_bfp_step_with_scratch(bad, 0, &re, &im, 0, &mut out, &mut sc, &mut st),
            Err(FftError::UnsupportedSize { size: n })
        );
    }

    let plan = Q15FftPlan::new(FftSize::N64).unwrap();
    let n = plan.len();
    let bins = plan.bins();
    let sig = vec![0i16; n];
    let mut re = vec![0i16; bins];
    let mut im = vec![0i16; bins];
    let mut out = vec![0i16; n];
    let mut sc = vec![0i32; plan.scratch_len()];
    let mut st = Q15StepState::new();

    assert_eq!(
        plan.forward(&sig[..n - 1], &mut re, &mut im, &mut sc),
        Err(FftError::BufferLenMismatch {
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        plan.forward(&sig, &mut re[..bins - 1], &mut im, &mut sc),
        Err(FftError::BufferLenMismatch {
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        plan.forward(&sig, &mut re, &mut im, &mut sc[..plan.scratch_len() - 1]),
        Err(FftError::ScratchTooSmall {
            required: plan.scratch_len(),
            provided: plan.scratch_len() - 1
        })
    );
    assert_eq!(
        plan.inverse(&re, &im, 0, &mut out[..n - 1], &mut sc),
        Err(FftError::BufferLenMismatch {
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        plan.forward_step(plan.steps(), &sig, &mut re, &mut im, &mut sc, &mut st),
        Err(FftError::InvalidStep)
    );
    assert_eq!(
        plan.inverse_step(plan.steps(), &re, &im, 0, &mut out, &mut sc, &mut st),
        Err(FftError::InvalidStep)
    );

    // Helpers contract
    assert_eq!(sat_i16_from_i32(40_000), i16::MAX);
    assert_eq!(sat_i16_from_i32(-40_000), i16::MIN);
    assert_eq!(mul_q15(i16::MIN, i16::MIN), i16::MAX);
    assert_eq!(round_sat_q15_from_i64(1i64 << 14), (1, false));
    assert_eq!(round_even_sat_q15_from_i64(1i64 << 14), (0, false));
    assert_eq!(
        round_even_sat_q15_from_i64((1i64 << 15) + (1i64 << 14)),
        (2, false)
    );
    assert_eq!(f32_to_q15(f32::NAN), 0);
    assert_eq!(f32_to_q15(-1.0), i16::MIN);
    assert_eq!(f64_to_q15(1.0), i16::MAX);
    assert_eq!(q15_to_f32(16384), 0.5);
    assert_eq!(q15_to_f64(-32768), -1.0);

    let mut bre = [70_000i32, -10_000];
    let mut bim = [0i32, 10_000];
    assert_eq!(bfp_downscale_i32_stage(&mut bre, &mut bim), 2);
    assert!(bre.iter().chain(&bim).all(|v| v.abs() <= 32_767));
}
