// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Integration tests for `Backend::avx2_wide()`, feature `avx2-wide`, and `Backend::auto_tuned()`.

#![cfg(feature = "f32")]

use rtfft::{Backend, FftError};
#[cfg(any(feature = "std", target_arch = "x86", target_arch = "x86_64"))]
use rtfft::{FftSize, f32::RfftPlan};
#[cfg(any(feature = "std", target_arch = "x86", target_arch = "x86_64"))]
use std::f64::consts::PI;

#[cfg(any(feature = "std", target_arch = "x86", target_arch = "x86_64"))]
fn deterministic_signal(n: usize, mut x: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        })
        .collect()
}

#[cfg(any(feature = "std", target_arch = "x86", target_arch = "x86_64"))]
fn oracle_rfft_f64(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bits = n.trailing_zeros();
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for (i, &v) in x.iter().enumerate() {
        re[i.reverse_bits() >> (usize::BITS - bits)] = f64::from(v);
    }
    let mut half = 1;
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
        half *= 2;
    }
    re.truncate(n / 2 + 1);
    im.truncate(n / 2 + 1);
    (re, im)
}

#[cfg(any(feature = "std", target_arch = "x86", target_arch = "x86_64"))]
fn verify_backend_all_sizes(backend: Backend) {
    for &size in &FftSize::ALL {
        let plan = RfftPlan::with_backend(size, backend);
        let n = size.len();
        let bins = size.bins();
        let x = deterministic_signal(n, 0xA050_A804 ^ n as u64);
        let (xr, xi) = oracle_rfft_f64(&x);

        let mut sr = vec![0.0f32; bins];
        let mut si = vec![0.0f32; bins];
        let mut y = vec![0.0f32; n];
        let mut sc = vec![0.0f32; size.scratch_len()];

        plan.forward(&x, &mut sr, &mut si, &mut sc).unwrap();
        assert_eq!(si[0], 0.0);
        assert_eq!(si[bins - 1], 0.0);

        let (mut sig, mut err, mut e_f) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..bins {
            let w = if k == 0 || k == bins - 1 { 1.0 } else { 2.0 };
            let (cr, ci) = (f64::from(sr[k]), f64::from(si[k]));
            sig += w * (xr[k] * xr[k] + xi[k] * xi[k]);
            err += w * ((cr - xr[k]).powi(2) + (ci - xi[k]).powi(2));
            e_f += w * (cr * cr + ci * ci);
        }
        let fwd_snr = 10.0 * (sig / err).log10();
        let e_t: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
        let parseval = (e_f / n as f64 - e_t).abs() / e_t;
        assert!(
            fwd_snr > 120.0,
            "{} N={n}: forward SNR {fwd_snr:.2} dB <= 120 dB",
            backend.name()
        );
        assert!(
            parseval < 1e-5,
            "{} N={n}: Parseval {parseval:e} >= 1e-5",
            backend.name()
        );

        plan.inverse(&sr, &si, &mut y, &mut sc).unwrap();
        let (mut r_sig, mut r_err) = (0.0f64, 0.0f64);
        for (&a, &b) in x.iter().zip(&y) {
            r_sig += f64::from(a).powi(2);
            r_err += (f64::from(b) - f64::from(a)).powi(2);
        }
        let rt_snr = 10.0 * (r_sig / r_err).log10();
        assert!(
            rt_snr > 120.0,
            "{} N={n}: roundtrip SNR {rt_snr:.2} dB <= 120 dB",
            backend.name()
        );

        // Zero-signal exactness check.
        let zeros = vec![0.0f32; n];
        plan.forward(&zeros, &mut sr, &mut si, &mut sc).unwrap();
        plan.inverse(&sr, &si, &mut y, &mut sc).unwrap();
        assert!(y.iter().all(|&v| v == 0.0));
    }
}

#[test]
fn avx2_wide_contract_and_oracle() {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match Backend::avx2_wide() {
        Ok(b) => {
            assert!(b.is_simd());
            assert!(b.is_avx2_wide());
            assert_eq!(b.name(), "fearless_simd::Avx2+FMA(AoSoA-8)");
            verify_backend_all_sizes(b);
        }
        Err(err) => assert_eq!(err, FftError::BackendUnavailable),
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        assert_eq!(
            Backend::avx2_wide().unwrap_err(),
            FftError::BackendUnavailable
        );
        assert!(!Backend::auto().is_avx2_wide());
    }
}

#[test]
fn auto_respects_avx2_wide_feature_flag() {
    let auto = Backend::auto();
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    assert!(!auto.is_avx2_wide());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if auto.level().as_avx512().is_none() && auto.level().as_avx2().is_some() {
            assert_eq!(auto.is_avx2_wide(), cfg!(feature = "avx2-wide"));
        } else {
            assert!(!auto.is_avx2_wide());
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn auto_tuned_is_idempotent_and_matches_oracle() {
    let b1 = Backend::auto_tuned();
    let b2 = Backend::auto_tuned();
    assert_eq!(b1.name(), b2.name());
    assert_eq!(b1.is_avx2_wide(), b2.is_avx2_wide());
    println!(
        "auto_tuned: name={} is_avx2_wide={}",
        b1.name(),
        b1.is_avx2_wide()
    );
    verify_backend_all_sizes(b1);
}
