// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Metrological verification suite for `rtfft::q31` (`Q31FftPlan` + raw `Words32` `[i32]`/`[i16]`
//! monolithic and staged vs `f64` DFT oracle, Parseval identity, `-60 dBFS` headroom preservation,
//! extreme Q1.31 inputs, and error contracts).

#![cfg(feature = "q31")]

use rtfft::q31::raw::{
    Words32, acc_i64_to_q31_spectrum_in_place, load_i64_from_i16, q31_fft_steps, q31_irfft_sample,
    q31_irfft_step, q31_irfft_words, q31_rfft_step, q31_spectrum_to_i32, q31_spectrum_to_q15,
    scale_rne_sat, store_i64_to_i16,
};
use rtfft::q31::{
    MAX_FFT_Q31_SIZE, MIN_FFT_Q31_SIZE, Q31_SCALE_F32, Q31_SCALE_F64, Q31_SHIFT, Q31FftPlan,
    Q31StepState, f32_to_q31, f64_to_q31, fft_q31_rom_bytes, fft_q31_staged_steps,
    fft_q31_supports_size, irfft_q31_bfp_step_with_scratch, irfft_q31_bfp_with_scratch,
    irfft_q31_scratch_len_i32, q31_to_f32, q31_to_f64, rfft_q31_bfp_step_with_scratch,
    rfft_q31_bfp_with_scratch, rfft_q31_scratch_len_i32, round_even_sat_q31_from_i64, sat_q31_sym,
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
        let mut r = 0.0;
        let mut i = 0.0;
        for (t, &xt) in x.iter().enumerate() {
            let ang = 2.0 * PI * ((k * t) % n) as f64 / (n as f64);
            r += xt * ang.cos();
            i -= xt * ang.sin();
        }
        re[k] = r;
        im[k] = i;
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

fn pseudo_noise(n: usize, seed: &mut u64, amp: f64) -> Vec<i32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            let f = ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
            f64_to_q31(f * amp)
        })
        .collect()
}

const fn assert_plan_traits<T: Send + Sync + Copy + Clone>() {}

#[test]
fn q31_plan_ergonomics_and_capability_contract() {
    assert_plan_traits::<Q31FftPlan>();
    assert_plan_traits::<Q31StepState>();

    const CONST_PLAN: Q31FftPlan = match Q31FftPlan::new(FftSize::N256) {
        Ok(p) => p,
        Err(_) => panic!("N256 must be supported"),
    };
    assert_eq!(CONST_PLAN.size(), FftSize::N256);
    assert_eq!(CONST_PLAN.len(), 256);
    assert!(!CONST_PLAN.is_empty());
    assert_eq!(CONST_PLAN.bins(), 129);
    assert_eq!(CONST_PLAN.forward_scratch_len(), 258);
    assert_eq!(CONST_PLAN.inverse_scratch_len(), 514);
    assert_eq!(CONST_PLAN.steps(), 5);
    assert_eq!(Q31FftPlan::rom_bytes(), 2_052);
    assert_eq!(fft_q31_rom_bytes(), 2_052);

    assert_eq!(MIN_FFT_Q31_SIZE, 64);
    assert_eq!(MAX_FFT_Q31_SIZE, 2048);
    assert_eq!(Q31_SHIFT, 31);
    assert_eq!(Q31_SCALE_F32, 2_147_483_648.0);
    assert_eq!(Q31_SCALE_F64, 2_147_483_648.0);

    for &size in &FftSize::ALL {
        let supported = size.len() <= 2048;
        let expected_steps = (size.log2() as usize / 2) + 1;
        assert_eq!(fft_q31_supports_size(size), supported, "{size:?}");
        assert_eq!(fft_q31_staged_steps(size), expected_steps);
        assert_eq!(rfft_q31_scratch_len_i32(size), size.len() + 2);
        assert_eq!(irfft_q31_scratch_len_i32(size), 2 * size.len() + 2);
        if supported {
            let plan = Q31FftPlan::new(size).unwrap();
            assert_eq!(plan.len(), size.len());
            assert_eq!(plan.bins(), size.bins());
            assert_eq!(plan.forward_scratch_len(), size.len() + 2);
            assert_eq!(plan.inverse_scratch_len(), 2 * size.len() + 2);
            assert_eq!(plan.steps(), expected_steps);
        } else {
            assert_eq!(
                Q31FftPlan::new(size),
                Err(FftError::UnsupportedSize { size: size.len() })
            );
        }
    }
}

#[test]
fn q31_oracle_snr_parseval_and_roundtrip_all_sizes() {
    let mut seed = 0x51A7_900D_u64;
    for &size in &SUPPORTED_SIZES {
        let plan = Q31FftPlan::new(size).unwrap();
        let n = plan.len();
        let bins = plan.bins();
        let mut spec_re = vec![0i32; bins];
        let mut spec_im = vec![0i32; bins];
        let mut out = vec![0i32; n];
        let mut sc_fwd = vec![0i32; plan.forward_scratch_len()];
        let mut sc_inv = vec![0i32; plan.inverse_scratch_len()];

        let noise_full = pseudo_noise(n, &mut seed, 0.9);
        let noise_quiet = pseudo_noise(n, &mut seed, 1e-3);
        let multitone: Vec<i32> = (0..n)
            .map(|t| {
                let s = 0.4 * (2.0 * PI * 3.0 * t as f64 / n as f64).sin()
                    + 0.3 * (2.0 * PI * 11.37 * t as f64 / n as f64).cos();
                f64_to_q31(s)
            })
            .collect();

        for (label, sig, is_quiet) in [
            ("noise_0dBFS", &noise_full, false),
            ("noise_-60dBFS", &noise_quiet, true),
            ("multitone", &multitone, false),
        ] {
            let exp = plan
                .forward(sig, &mut spec_re, &mut spec_im, &mut sc_fwd)
                .unwrap();
            assert_eq!(spec_im[0], 0, "N={n} {label} DC imag must be 0");
            assert_eq!(spec_im[bins - 1], 0, "N={n} {label} Nyquist imag must be 0");

            let sig_f64: Vec<f64> = sig.iter().map(|&v| q31_to_f64(v)).collect();
            let (ref_re, ref_im) = ref_dft_f64(&sig_f64);
            let scale = 2.0f64.powi(exp);
            let got_re: Vec<f64> = spec_re.iter().map(|&v| q31_to_f64(v) * scale).collect();
            let got_im: Vec<f64> = spec_im.iter().map(|&v| q31_to_f64(v) * scale).collect();

            let mut ref_all = ref_re;
            ref_all.extend_from_slice(&ref_im);
            let mut got_all = got_re.clone();
            got_all.extend_from_slice(&got_im);
            let fwd_snr = snr_db(&ref_all, &got_all);

            // Parseval identity: sum |x[n]|^2 == (1/N) * (|X[0]|^2 + |X[N/2]|^2 + 2 * sum |X[k]|^2)
            let time_energy: f64 = sig_f64.iter().map(|v| v * v).sum();
            let mut freq_energy = got_re[0] * got_re[0] + got_re[bins - 1] * got_re[bins - 1];
            for k in 1..(bins - 1) {
                freq_energy += 2.0 * (got_re[k] * got_re[k] + got_im[k] * got_im[k]);
            }
            freq_energy /= n as f64;
            let parseval_rel = (time_energy - freq_energy).abs() / time_energy.max(1e-30);
            assert!(
                parseval_rel < 1e-8,
                "N={n} {label} Parseval rel error {parseval_rel:.3e} >= 1e-8"
            );

            let sats = plan
                .inverse(&spec_re, &spec_im, exp, &mut out, &mut sc_inv)
                .unwrap();
            assert_eq!(sats, 0, "N={n} {label} unexpected saturation");
            let out_f64: Vec<f64> = out.iter().map(|&v| q31_to_f64(v)).collect();
            let rt_snr = snr_db(&sig_f64, &out_f64);

            if is_quiet {
                assert!(
                    fwd_snr >= 155.0,
                    "N={n} {label} fwd SNR {fwd_snr:.2} < 155 dB"
                );
                assert!(rt_snr >= 142.0, "N={n} {label} rt SNR {rt_snr:.2} < 142 dB");
            } else if label == "multitone" {
                assert!(
                    fwd_snr >= 148.0,
                    "N={n} {label} fwd SNR {fwd_snr:.2} < 148 dB"
                );
                assert!(rt_snr >= 142.0, "N={n} {label} rt SNR {rt_snr:.2} < 142 dB");
            } else {
                assert!(
                    fwd_snr >= 155.0,
                    "N={n} {label} fwd SNR {fwd_snr:.2} < 155 dB"
                );
                assert!(rt_snr >= 142.0, "N={n} {label} rt SNR {rt_snr:.2} < 142 dB");
            }
        }
    }
}

#[test]
fn q31_staged_matches_monolithic_and_words32_i16_bit_identical_all_sizes() {
    let mut seed = 0xBEEF_CAFE_u64;
    for &size in &SUPPORTED_SIZES {
        let plan = Q31FftPlan::new(size).unwrap();
        let n = plan.len();
        let bins = plan.bins();
        let steps = plan.steps();

        let noise = pseudo_noise(n, &mut seed, 0.75);
        let quiet = pseudo_noise(n, &mut seed, 1e-3);
        let silence = vec![0i32; n];
        let mut impulse = vec![0i32; n];
        impulse[0] = i32::MAX;

        for (label, sig) in [
            ("noise", &noise),
            ("quiet", &quiet),
            ("silence", &silence),
            ("impulse", &impulse),
        ] {
            let mut re_m = vec![0i32; bins];
            let mut im_m = vec![0i32; bins];
            let mut out_m = vec![0i32; n];
            let mut sc_m = vec![0i32; plan.inverse_scratch_len()];

            let exp_m = plan.forward(sig, &mut re_m, &mut im_m, &mut sc_m).unwrap();
            let sats_m = plan
                .inverse(&re_m, &im_m, exp_m, &mut out_m, &mut sc_m)
                .unwrap();

            // Staged via Q31FftPlan::forward_step / inverse_step with empty slices off-boundary.
            let mut re_s = vec![0i32; bins];
            let mut im_s = vec![0i32; bins];
            let mut out_s = vec![0i32; n];
            let mut sc_s = vec![0i32; plan.inverse_scratch_len()];

            let mut fstate = Q31StepState::new();
            let mut exp_s = None;
            for step in 0..steps {
                let t_in: &[i32] = if step == 0 { sig } else { &[] };
                let (r_out, i_out): (&mut [i32], &mut [i32]) = if step + 1 == steps {
                    (&mut re_s, &mut im_s)
                } else {
                    (&mut [], &mut [])
                };
                let res = plan
                    .forward_step(step, t_in, r_out, i_out, &mut sc_s, &mut fstate)
                    .unwrap();
                if step + 1 == steps {
                    exp_s = res;
                } else {
                    assert_eq!(res, None, "N={n} {label} fwd step {step}");
                }
            }
            assert_eq!(exp_s, Some(exp_m), "N={n} {label} exponent mismatch");
            assert_eq!(re_s, re_m, "N={n} {label} spec_re mismatch");
            assert_eq!(im_s, im_m, "N={n} {label} spec_im mismatch");

            let mut istate = Q31StepState::new();
            let mut sats_s = None;
            for step in 0..steps {
                let (sr, si): (&[i32], &[i32]) = if step == 0 {
                    (&re_s, &im_s)
                } else {
                    (&[], &[])
                };
                let t_out: &mut [i32] = if step + 1 == steps {
                    &mut out_s
                } else {
                    &mut []
                };
                let res = plan
                    .inverse_step(step, sr, si, exp_m, t_out, &mut sc_s, &mut istate)
                    .unwrap();
                if step + 1 == steps {
                    sats_s = res;
                } else {
                    assert_eq!(res, None, "N={n} {label} inv step {step}");
                }
            }
            assert_eq!(sats_s, Some(sats_m), "N={n} {label} sat count mismatch");
            assert_eq!(out_s, out_m, "N={n} {label} time_out mismatch");

            // Packed `&mut [i16]` (`Words32`) bit-exact parity with `&mut [i32]`.
            let mut buf32 = vec![0i32; q31_irfft_words(n)];
            let mut buf16 = vec![0i16; 2 * q31_irfft_words(n)];
            let mut st32 = Q31StepState::new();
            let mut st16 = Q31StepState::new();
            let (mut e32, mut e16) = (None, None);
            for step in 0..q31_fft_steps(n) {
                e32 = q31_rfft_step(n, step, |i| sig[i], -31, &mut buf32[..], &mut st32);
                e16 = q31_rfft_step(n, step, |i| sig[i], -31, &mut buf16[..], &mut st16);
            }
            assert_eq!(e32, e16);
            for k in 0..bins {
                assert_eq!(buf32[k], buf16[..].ld(k));
                assert_eq!(buf32[bins + k], buf16[..].ld(bins + k));
            }
            let e_int = e32.unwrap();
            let mut it32 = None;
            let mut it16 = None;
            let mut ist32 = Q31StepState::new();
            let mut ist16 = Q31StepState::new();
            for step in 0..q31_fft_steps(n) {
                it32 = q31_irfft_step(n, step, e_int, &mut buf32[..], &mut ist32);
                it16 = q31_irfft_step(n, step, e_int, &mut buf16[..], &mut ist16);
            }
            assert_eq!(it32, it16);
            for i in 0..n {
                assert_eq!(
                    q31_irfft_sample(&buf32[..], n, i),
                    q31_irfft_sample(&buf16[..], n, i)
                );
            }
        }
    }
}

#[test]
fn q31_extremes_silence_tiny_bfp_and_raw_storage_helpers() {
    for &size in &[FftSize::N64, FftSize::N256, FftSize::N2048] {
        let plan = Q31FftPlan::new(size).unwrap();
        let n = plan.len();
        let bins = plan.bins();
        let mut re = vec![0i32; bins];
        let mut im = vec![0i32; bins];
        let mut out = vec![0i32; n];
        let mut sc = vec![0i32; plan.inverse_scratch_len()];

        // 1. All-zero silence: exact zero spectrum, exp = 0, exact zero output.
        let zeros = vec![0i32; n];
        re.fill(123);
        im.fill(456);
        out.fill(789);
        let exp = plan.forward(&zeros, &mut re, &mut im, &mut sc).unwrap();
        assert_eq!(exp, 0);
        assert!(re.iter().all(|&v| v == 0));
        assert!(im.iter().all(|&v| v == 0));
        assert_eq!(plan.inverse(&re, &im, exp, &mut out, &mut sc).unwrap(), 0);
        assert!(out.iter().all(|&v| v == 0));

        // 2. Single-LSB impulse (-186 dBFS): BFP normalization preserves full precision.
        let mut tiny = vec![0i32; n];
        tiny[0] = 1;
        tiny[n / 2] = -1;
        let exp = plan.forward(&tiny, &mut re, &mut im, &mut sc).unwrap();
        assert!(exp < 0);
        assert_eq!(plan.inverse(&re, &im, exp, &mut out, &mut sc).unwrap(), 0);
        assert_eq!(out, tiny);

        // 3. Full-scale extremes + symmetric saturation.
        let dc_min = vec![i32::MIN; n];
        let dc_near_max = vec![i32::MAX - 1024; n];
        let nyq: Vec<i32> = (0..n)
            .map(|t| if t % 2 == 0 { i32::MAX } else { i32::MIN })
            .collect();
        for (sig, want_sat) in [(&dc_min, true), (&dc_near_max, false), (&nyq, true)] {
            let exp = plan.forward(sig, &mut re, &mut im, &mut sc).unwrap();
            let sats = plan.inverse(&re, &im, exp, &mut out, &mut sc).unwrap();
            assert_eq!(sats > 0, want_sat);
            for (&want, &got) in sig.iter().zip(&out) {
                assert!(got.abs_diff(want.max(-i32::MAX)) <= 2);
            }
        }

        // 3b. +6 dBFS overload (2x full-scale via exp + 1): must saturate symmetrically to
        //     ±i32::MAX with zero wrap-around.
        let mut seed = 0x6D8F_5000u64 ^ (n as u64);
        let full_sig = pseudo_noise(n, &mut seed, 0.95);
        let exp_ov = plan.forward(&full_sig, &mut re, &mut im, &mut sc).unwrap();
        let sats_ov = plan
            .inverse(&re, &im, exp_ov + 1, &mut out, &mut sc)
            .unwrap();
        assert!(
            sats_ov > 0,
            "N={n}: +6 dBFS overload must trigger symmetric saturation"
        );
        for (&orig, &got) in full_sig.iter().zip(&out) {
            let scaled_f64 = 2.0 * q31_to_f64(orig);
            if scaled_f64 > 1.001 {
                assert_eq!(got, i32::MAX, "N={n}: positive overload must clamp to +MAX");
            } else if scaled_f64 < -1.001 {
                assert_eq!(
                    got,
                    -i32::MAX,
                    "N={n}: negative overload must clamp symmetrically to -MAX"
                );
            }
        }

        // 4. Extreme exponents and dirty DC/Nyquist imaginary cleanup.
        let mut dc_spec = vec![0i32; bins];
        dc_spec[0] = 1 << 28;
        let zero_im = vec![0i32; bins];
        assert_eq!(
            plan.inverse(&dc_spec, &zero_im, i32::MIN, &mut out, &mut sc)
                .unwrap(),
            0
        );
        assert!(out.iter().all(|&v| v == 0));
        assert_eq!(
            plan.inverse(&dc_spec, &zero_im, i32::MAX, &mut out, &mut sc)
                .unwrap(),
            n as u64
        );
        assert!(out.iter().all(|&v| v == i32::MAX));

        let mut dirty_im = vec![0i32; bins];
        dirty_im[0] = i32::MAX;
        dirty_im[bins - 1] = i32::MIN;
        let mut clean_out = vec![0i32; n];
        plan.inverse(&dc_spec, &zero_im, 2, &mut clean_out, &mut sc)
            .unwrap();
        plan.inverse(&dc_spec, &dirty_im, 2, &mut out, &mut sc)
            .unwrap();
        assert_eq!(out, clean_out);
    }

    // Raw storage quantization helpers (`q31_spectrum_to_q15`, `q31_spectrum_to_i32`, `acc_i64_to_q31_spectrum_in_place`).
    let n = 128;
    let bins = n / 2 + 1;
    let x: Vec<i32> = (0..n as i32).map(|t| ((t * 37) % 200) - 100).collect();
    let mut buf16 = vec![0i16; 2 * q31_irfft_words(n)];
    let mut st = Q31StepState::new();
    let mut e = None;
    for step in 0..q31_fft_steps(n) {
        e = q31_rfft_step(n, step, |i| x[i], -15, &mut buf16[..], &mut st);
    }
    let e = e.unwrap();
    let (mut q15_re, mut q15_im) = (vec![0i16; bins], vec![0i16; bins]);
    let se15 = q31_spectrum_to_q15(&buf16[..], n, e, &mut q15_re, &mut q15_im);
    assert!(
        q15_re
            .iter()
            .chain(&q15_im)
            .map(|v| v.unsigned_abs())
            .max()
            .unwrap()
            >= 16_384
    );
    let (mut i32_re, mut i32_im) = (vec![0i32; bins], vec![0i32; bins]);
    let se32 = q31_spectrum_to_i32(&buf16[..], n, e, 24, &mut i32_re, &mut i32_im);
    for k in 0..bins {
        let full = buf16[..].ld(k) as f64 * 2.0f64.powi(e);
        let stored15 = q15_re[k] as f64 * 2.0f64.powi(se15 - 15);
        let stored32 = i32_re[k] as f64 * 2.0f64.powi(se32);
        assert!((full - stored15).abs() <= 2.0f64.powi(se15 - 15) * 0.5 + 1e-12);
        assert!((full - stored32).abs() <= 2.0f64.powi(se32) * 0.5 + 1e-12);
    }

    let mut ws = vec![0i16; 8 * bins];
    for k in 0..bins {
        store_i64_to_i16(&mut ws, 4 * k, (k as i64 - 20) << 33);
        store_i64_to_i16(&mut ws, 4 * (bins + k), -(k as i64) << 30);
    }
    assert_eq!(load_i64_from_i16(&ws, 0), (-20i64) << 33);
    let ex = acc_i64_to_q31_spectrum_in_place(&mut ws[..], bins, -10).unwrap();
    for k in 0..bins {
        let r = ws[..].ld(k) as f64 * 2.0f64.powi(ex);
        let i = ws[..].ld(bins + k) as f64 * 2.0f64.powi(ex);
        assert_eq!(r, (k as f64 - 20.0) * 2.0f64.powi(33 - 10));
        assert_eq!(i, -(k as f64) * 2.0f64.powi(30 - 10));
    }
    assert_eq!(scale_rne_sat(3, -1, -10, 10), (2, false));
}

#[test]
fn q31_error_contracts_and_conversion_helpers() {
    for &bad in &[FftSize::N4096, FftSize::N8192, FftSize::N16384] {
        let mut sc = vec![0i32; irfft_q31_scratch_len_i32(bad)];
        let mut re = vec![0i32; bad.bins()];
        let mut im = vec![0i32; bad.bins()];
        let mut time = vec![0i32; bad.len()];
        let mut st = Q31StepState::new();
        assert_eq!(
            rfft_q31_bfp_with_scratch(bad, &time, &mut re, &mut im, &mut sc),
            Err(FftError::UnsupportedSize { size: bad.len() })
        );
        assert_eq!(
            irfft_q31_bfp_with_scratch(bad, &re, &im, 0, &mut time, &mut sc),
            Err(FftError::UnsupportedSize { size: bad.len() })
        );
        assert_eq!(
            rfft_q31_bfp_step_with_scratch(bad, 0, &time, &mut re, &mut im, &mut sc, &mut st),
            Err(FftError::UnsupportedSize { size: bad.len() })
        );
        assert_eq!(
            irfft_q31_bfp_step_with_scratch(bad, 0, &re, &im, 0, &mut time, &mut sc, &mut st),
            Err(FftError::UnsupportedSize { size: bad.len() })
        );
    }

    let plan = Q31FftPlan::new(FftSize::N64).unwrap();
    let n = plan.len();
    let bins = plan.bins();
    let time = vec![0i32; n];
    let mut time_out = vec![0i32; n];
    let mut re = vec![0i32; bins];
    let mut im = vec![0i32; bins];
    let mut sc_fwd = vec![0i32; plan.forward_scratch_len()];
    let mut sc_inv = vec![0i32; plan.inverse_scratch_len()];
    let mut st = Q31StepState::new();

    assert_eq!(
        plan.forward(&time, &mut re, &mut im, &mut sc_fwd[..n + 1]),
        Err(FftError::ScratchTooSmall {
            required: n + 2,
            provided: n + 1
        })
    );
    assert_eq!(
        plan.inverse(&re, &im, 0, &mut time_out, &mut sc_inv[..2 * n + 1]),
        Err(FftError::ScratchTooSmall {
            required: 2 * n + 2,
            provided: 2 * n + 1
        })
    );
    assert_eq!(
        plan.forward(&time[..n - 1], &mut re, &mut im, &mut sc_fwd),
        Err(FftError::BufferLenMismatch {
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        plan.forward(&time, &mut re[..bins - 1], &mut im, &mut sc_fwd),
        Err(FftError::BufferLenMismatch {
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        plan.inverse(&re, &im[..bins - 1], 0, &mut time_out, &mut sc_inv),
        Err(FftError::BufferLenMismatch {
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        plan.inverse(&re, &im, 0, &mut time_out[..n - 1], &mut sc_inv),
        Err(FftError::BufferLenMismatch {
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        plan.forward_step(plan.steps(), &time, &mut re, &mut im, &mut sc_fwd, &mut st),
        Err(FftError::InvalidStep)
    );
    assert_eq!(
        plan.inverse_step(
            plan.steps(),
            &re,
            &im,
            0,
            &mut time_out,
            &mut sc_inv,
            &mut st
        ),
        Err(FftError::InvalidStep)
    );

    assert_eq!(sat_q31_sym(i32::MIN as i64), (-i32::MAX, true));
    assert_eq!(round_even_sat_q31_from_i64(1i64 << 30), (0, false));
    assert_eq!(
        round_even_sat_q31_from_i64((1i64 << 31) + (1i64 << 30)),
        (2, false)
    );
    assert_eq!(f32_to_q31(f32::NAN), 0);
    assert_eq!(f32_to_q31(-1.0), -i32::MAX);
    assert_eq!(f64_to_q31(1.0), i32::MAX);
    for &q in &[i32::MIN, -i32::MAX, -1, 0, 1, (1 << 24) + 1, i32::MAX] {
        assert_eq!(
            q31_to_f32(q).to_bits(),
            (q as f32 / Q31_SCALE_F32).to_bits()
        );
        assert_eq!(
            q31_to_f64(q).to_bits(),
            (q as f64 / Q31_SCALE_F64).to_bits()
        );
        if q != i32::MIN {
            assert_eq!(f64_to_q31(q31_to_f64(q)), q);
        }
    }
}
