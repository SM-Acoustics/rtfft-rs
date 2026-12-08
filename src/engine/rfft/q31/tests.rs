// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

extern crate std;

use super::raw::{
    acc_i64_to_q31_spectrum_in_place, q31_irfft_sample, q31_irfft_step, q31_rfft_step,
    q31_spectrum_to_q15, scale_rne_sat,
};
use super::*;
use crate::engine::cfft::q31::bfp::{Words32, bit_reverse, headroom_shift, store_i64_to_i16};
use crate::engine::cfft::q31::stages::{cfft_stage, opcount};
use std::{println, vec, vec::Vec};

fn dft(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    (0..=n / 2)
        .map(|k| {
            let (mut r, mut i) = (0.0, 0.0);
            for (t, &v) in x.iter().enumerate() {
                let a = -2.0 * core::f64::consts::PI * ((k * t) % n) as f64 / n as f64;
                r += v * a.cos();
                i += v * a.sin();
            }
            (r, i)
        })
        .collect()
}

fn snr_db(sig: f64, err: f64) -> f64 {
    10.0 * (sig / err.max(1e-300)).log10()
}

fn rng(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

fn forward<B: Words32 + ?Sized>(x: &[i32], e_in: i32, buf: &mut B) -> i32 {
    let n = x.len();
    let mut st = Q31FftState::new();
    let mut out = None;
    for step in 0..q31_fft_steps(n) {
        out = q31_rfft_step(n, step, |i| x[i], e_in, buf, &mut st);
    }
    out.unwrap()
}

fn inverse<B: Words32 + ?Sized>(n: usize, e: i32, buf: &mut B) -> i32 {
    let mut st = Q31FftState::new();
    let mut out = None;
    for step in 0..q31_fft_steps(n) {
        out = q31_irfft_step(n, step, e, buf, &mut st);
    }
    out.unwrap()
}

/// f64 DFT oracle: forward SNR and forward+inverse roundtrip SNR >= 120 dB for every
/// supported size, at full scale (Q1.31 input), at -60 dBFS and for a Q1.15 input, with both
/// `[i32]` and packed `[i16]` buffer representations.
#[test]
fn oracle_forward_and_roundtrip_snr_at_least_120_db() {
    let mut seed = 0x5EED_1234_u64;
    let mut n = MIN_FFT_Q31_SIZE;
    while n <= MAX_FFT_Q31_SIZE {
        for (amp, q15) in [(1.0f64, false), (1e-3, false), (0.5, true)] {
            let x: Vec<i32> = (0..n)
                .map(|_| {
                    let v = rng(&mut seed) * amp;
                    if q15 {
                        ((v * 32768.0).round() as i32).clamp(-32768, 32767)
                    } else {
                        (v * 2_147_483_647.0).round() as i32
                    }
                })
                .collect();
            let e_in = if q15 { -15 } else { -31 };
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 * (2.0f64).powi(e_in)).collect();
            let reference = dft(&xf);

            let mut buf32 = vec![0i32; q31_irfft_words(n)];
            let e32 = forward(&x, e_in, &mut buf32[..]);
            let mut buf16 = vec![0i16; 2 * q31_irfft_words(n)];
            let e16 = forward(&x, e_in, &mut buf16[..]);
            assert_eq!(e32, e16);

            let (mut s, mut err) = (0.0, 0.0);
            for (k, &(r, i)) in reference.iter().enumerate() {
                let scale = (2.0f64).powi(e32);
                let gr = buf32[k] as f64 * scale;
                let gi = buf32[n / 2 + 1 + k] as f64 * scale;
                assert_eq!(buf32[k], buf16[..].ld(k));
                assert_eq!(buf32[n / 2 + 1 + k], buf16[..].ld(n / 2 + 1 + k));
                s += r * r + i * i;
                err += (r - gr).powi(2) + (i - gi).powi(2);
            }
            let fwd = snr_db(s, err);
            let et = inverse(n, e32, &mut buf32[..]);
            let et16 = inverse(n, e16, &mut buf16[..]);
            assert_eq!(et, et16);

            let (mut s, mut err) = (0.0, 0.0);
            for (t, &v) in xf.iter().enumerate() {
                let got = q31_irfft_sample(&buf32[..], n, t) as f64 * (2.0f64).powi(et);
                assert_eq!(
                    q31_irfft_sample(&buf32[..], n, t),
                    q31_irfft_sample(&buf16[..], n, t)
                );
                s += v * v;
                err += (v - got).powi(2);
            }
            let rt = snr_db(s, err);
            println!(
                "fft_q31_bfp N={n:5} amp={amp:7.0e} q15_in={q15}: forward SNR {fwd:7.2} dB, roundtrip SNR {rt:7.2} dB"
            );
            assert!(fwd >= 120.0, "N={n} forward SNR {fwd:.2}");
            assert!(rt >= 120.0, "N={n} roundtrip SNR {rt:.2}");
        }
        n *= 2;
    }
}

#[test]
fn extremes_do_not_overflow_and_zero_is_exact() {
    for n in [64usize, 256, 2048] {
        for pat in 0..3 {
            let x: Vec<i32> = (0..n)
                .map(|t| match pat {
                    0 => i32::MIN,
                    1 => {
                        if t % 2 == 0 {
                            i32::MAX
                        } else {
                            i32::MIN
                        }
                    }
                    _ => {
                        if t == 0 {
                            i32::MIN
                        } else {
                            0
                        }
                    }
                })
                .collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 / 2_147_483_648.0).collect();
            let mut buf = vec![0i32; q31_irfft_words(n)];
            let e = forward(&x, -31, &mut buf[..]);
            let reference = dft(&xf);
            let scale = (2.0f64).powi(e);
            for (k, &(r, i)) in reference.iter().enumerate() {
                assert!(
                    (buf[k] as f64 * scale - r).abs() <= 1e-6 * n as f64,
                    "{pat} {k}"
                );
                assert!((buf[n / 2 + 1 + k] as f64 * scale - i).abs() <= 1e-6 * n as f64);
            }
            let et = inverse(n, e, &mut buf[..]);
            for (t, &v) in xf.iter().enumerate() {
                let got = q31_irfft_sample(&buf[..], n, t) as f64 * (2.0f64).powi(et);
                assert!((got - v).abs() < 1e-8, "pat={pat} n={n} t={t}");
            }
        }
        let mut buf = vec![7i32; q31_irfft_words(n)];
        let zero = vec![0i32; n];
        assert_eq!(forward(&zero, -15, &mut buf[..]), ZERO_SPECTRUM_EXP);
        assert!(buf[..q31_rfft_words(n)].iter().all(|&v| v == 0));
        assert_eq!(inverse(n, 0, &mut buf[..]), ZERO_SPECTRUM_EXP);
        assert!((0..n).all(|t| q31_irfft_sample(&buf[..], n, t) == 0));
    }
}

#[test]
fn radix4_reduces_complex_multiplications_vs_radix2_baseline() {
    for lg in 6..=11u32 {
        let n = 1usize << lg;
        let m = n / 2;
        let lm = lg - 1;
        let x: Vec<i32> = (0..n as i32)
            .map(|t| (t * 7919) % 30_011 - 15_000)
            .collect();
        let mut buf = vec![0i32; q31_irfft_words(n)];
        let _ = opcount::take();
        let e = forward(&x, -15, &mut buf[..]);
        let (rf_pairs, rf_cmul) = opcount::take();
        let _ = inverse(n, e, &mut buf[..]);
        let (ri_pairs, ri_cmul) = opcount::take();

        // Radix-2 M-point complex baseline + untangle (`m/2 - 1` cmuls).
        let mut cre = vec![0i32; 2 * m];
        for k in 0..m {
            let src = bit_reverse(k, lm);
            cre[k] = x[2 * src] << 14;
            cre[m + k] = x[2 * src + 1] << 14;
        }
        let mut half = 1;
        let mut or = 0;
        while half < m {
            let s = headroom_shift(or, STAGE_LIMIT_BITS);
            or = cfft_stage(&mut cre[..], 0, m, m, half, false, s);
            half <<= 1;
        }
        let (r2_cfft_pairs, r2_cfft_cmul) = opcount::take();
        let untangle_cmul = (m / 2 - 1) as u64;
        let r2_total_cmul = r2_cfft_cmul + untangle_cmul;
        let r4_cfft_cmul = rf_cmul - untangle_cmul;
        let cfft_saving_pct = (1.0 - r4_cfft_cmul as f64 / r2_cfft_cmul as f64) * 100.0;
        let total_saving_pct = (1.0 - rf_cmul as f64 / r2_total_cmul as f64) * 100.0;

        println!(
            "N={n:5}: R2 cfft_cmul={r2_cfft_cmul:4} (total {r2_total_cmul:4}) | \
             R4 cfft_cmul={r4_cfft_cmul:4} (total {rf_cmul:4}) | \
             cfft -{cfft_saving_pct:.1}% total -{total_saving_pct:.1}%"
        );

        assert_eq!(rf_pairs, r2_cfft_pairs + (m / 2) as u64);
        assert_eq!(ri_pairs, rf_pairs);
        assert_eq!(rf_cmul, ri_cmul);
        assert!(
            r4_cfft_cmul < r2_cfft_cmul,
            "N={n}: Radix-4 must use fewer cmuls than Radix-2"
        );
        if n >= 128 {
            assert!(
                cfft_saving_pct >= 24.0,
                "N={n}: expected >= 24% complex FFT cmul reduction, got {cfft_saving_pct:.2}%"
            );
        }
    }
}

#[test]
fn q15_storage_and_accumulator_helpers() {
    let n = 128;
    let x: Vec<i32> = (0..n as i32).map(|t| ((t * 37) % 200) - 100).collect();
    let mut buf = vec![0i16; 2 * q31_irfft_words(n)];
    let e = forward(&x, -15, &mut buf[..]);
    let (mut re, mut im) = (vec![0i16; n / 2 + 1], vec![0i16; n / 2 + 1]);
    let se = q31_spectrum_to_q15(&buf[..], n, e, &mut re, &mut im);
    let peak = re
        .iter()
        .chain(&im)
        .map(|v| v.unsigned_abs())
        .max()
        .unwrap();
    assert!((16_384..=32_767).contains(&peak), "peak {peak}");
    for (k, &r) in re.iter().enumerate() {
        let full = buf[..].ld(k) as f64 * (2.0f64).powi(e);
        let stored = r as f64 * (2.0f64).powi(se - 15);
        assert!((full - stored).abs() <= (2.0f64).powi(se - 15) * 0.5 + 1e-12);
    }

    let bins = n / 2 + 1;
    let mut ws = vec![0i16; 8 * bins];
    for k in 0..bins {
        store_i64_to_i16(&mut ws, 4 * k, (k as i64 - 20) << 33);
        store_i64_to_i16(&mut ws, 4 * (bins + k), -(k as i64) << 30);
    }
    let ex = acc_i64_to_q31_spectrum_in_place(&mut ws[..], bins, -10).unwrap();
    for k in 0..bins {
        let r = ws[..].ld(k) as f64 * (2.0f64).powi(ex);
        let i = ws[..].ld(bins + k) as f64 * (2.0f64).powi(ex);
        assert_eq!(r, (k as f64 - 20.0) * (2.0f64).powi(33 - 10));
        assert_eq!(i, -(k as f64) * (2.0f64).powi(30 - 10));
    }
    assert_eq!(scale_rne_sat(3, -1, -10, 10), (2, false));
    assert_eq!(scale_rne_sat(5, -1, -10, 10), (2, false));
    assert_eq!(scale_rne_sat(-5, -1, -10, 10), (-2, false));
    assert_eq!(scale_rne_sat(6, 1, -10, 10), (10, true));
    assert_eq!(scale_rne_sat(-1, 40, -10, 10), (-10, true));
}
