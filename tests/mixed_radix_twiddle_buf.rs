// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Verification of `with_twiddle_buf`, large pure-odd `l > 16` recurrence (`3^7`, `5^5`),
//! out-of-place/in-place Cooley-Tukey `f32`/`f64` parity, and `FftError` checks.

#![cfg(any(feature = "f32", feature = "f64"))]

use core::f64::consts::PI;
use rtfft::Backend;
#[cfg(feature = "f32")]
use rtfft::FftError;

struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn oracle_dft(in_re: &[f64], in_im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = in_re.len();
    let mut out_re = vec![0.0f64; n];
    let mut out_im = vec![0.0f64; n];
    for (k, (or, oi)) in out_re.iter_mut().zip(&mut out_im).enumerate() {
        let (mut sr, mut si) = (0.0f64, 0.0f64);
        for t in 0..n {
            let theta = -2.0 * PI * (((k * t) % n) as f64) / (n as f64);
            let (s, c) = theta.sin_cos();
            sr += in_re[t] * c - in_im[t] * s;
            si += in_re[t] * s + in_im[t] * c;
        }
        *or = sr;
        *oi = si;
    }
    (out_re, out_im)
}

fn snr_db(ref_re: &[f64], ref_im: &[f64], re: &[f64], im: &[f64]) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for i in 0..ref_re.len() {
        sig += ref_re[i].powi(2) + ref_im[i].powi(2);
        err += (re[i] - ref_re[i]).powi(2) + (im[i] - ref_im[i]).powi(2);
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

#[cfg(feature = "f32")]
#[test]
fn f32_twiddle_buf_and_large_odd_recurrence_snr() {
    use rtfft::MixedCfftF32Plan;

    let sizes = [
        6, 12, 16, 24, 30, 32, 60, 120, 300, 480, 675, 864, 960, 1000, 1125, 1920, 2187, 3072, 3125,
    ];
    for &n in &sizes {
        let mut rng = Rng(0x9E37_79B9_u64 ^ n as u64);
        let in_re64: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let in_im64: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let in_re: Vec<f32> = in_re64.iter().map(|&v| v as f32).collect();
        let in_im: Vec<f32> = in_im64.iter().map(|&v| v as f32).collect();
        let (ref_re, ref_im) = oracle_dft(
            &in_re.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &in_im.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        );

        let plan = MixedCfftF32Plan::with_backend(n, Backend::auto()).unwrap();
        let req = plan.twiddle_buf_len();
        if req > 0 {
            let mut short = vec![0.0f32; req - 1];
            assert!(matches!(
                plan.init_twiddle_buf(&mut short),
                Err(FftError::BufferLenMismatch { .. })
            ));
            assert!(matches!(
                plan.with_twiddle_buf(&short),
                Err(FftError::BufferLenMismatch { .. })
            ));
        }

        let mut tw_buf = vec![0.0f32; req];
        plan.init_twiddle_buf(&mut tw_buf).unwrap();
        let tw_plan = plan.with_twiddle_buf(&tw_buf).unwrap();

        let mut scr = vec![f32::NAN; plan.scratch_len()];
        let mut out_re = vec![f32::NAN; n];
        let mut out_im = vec![f32::NAN; n];

        // 1. Default recurrence out-of-place forward + inverse roundtrip
        plan.forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut scr)
            .unwrap();
        let s_def = snr_db(
            &ref_re,
            &ref_im,
            &out_re.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &out_im.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        );
        assert!(s_def > 120.0, "f32 default fwd N={n} SNR={s_def:.2} dB");

        let mut rec_re = vec![f32::NAN; n];
        let mut rec_im = vec![f32::NAN; n];
        plan.inverse(&out_re, &out_im, &mut rec_re, &mut rec_im, &mut scr)
            .unwrap();
        let r_def = snr_db(
            &in_re.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &in_im.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &rec_re.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &rec_im.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        );
        assert!(r_def > 120.0, "f32 default inv N={n} SNR={r_def:.2} dB");

        // 2. Caller-owned precomputed twiddle buffer (out-of-place & in-place)
        out_re.fill(f32::NAN);
        out_im.fill(f32::NAN);
        scr.fill(f32::NAN);
        tw_plan
            .forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut scr)
            .unwrap();
        let s_tw = snr_db(
            &ref_re,
            &ref_im,
            &out_re.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &out_im.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        );
        assert!(s_tw > 120.0, "f32 tw_buf fwd N={n} SNR={s_tw:.2} dB");

        tw_plan
            .inverse_in_place(&mut out_re, &mut out_im, &mut scr)
            .unwrap();
        let r_tw = snr_db(
            &in_re.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &in_im.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &out_re.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &out_im.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        );
        assert!(r_tw > 120.0, "f32 tw_buf inv N={n} SNR={r_tw:.2} dB");
    }
}

#[cfg(feature = "f64")]
#[test]
fn f64_twiddle_buf_and_large_odd_recurrence_snr() {
    use rtfft::MixedCfftF64Plan;

    let sizes = [
        6, 12, 16, 24, 30, 32, 60, 120, 300, 480, 675, 864, 960, 1000, 1125, 1920, 2187, 3072, 3125,
    ];
    for &n in &sizes {
        let mut rng = Rng(0x517C_C1B7_u64 ^ n as u64);
        let in_re: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let in_im: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let (ref_re, ref_im) = oracle_dft(&in_re, &in_im);

        let plan = MixedCfftF64Plan::with_backend(n, Backend::auto()).unwrap();
        let mut tw_buf = vec![0.0f64; plan.twiddle_buf_len()];
        plan.init_twiddle_buf(&mut tw_buf).unwrap();
        let tw_plan = plan.with_twiddle_buf(&tw_buf).unwrap();

        let mut scr = vec![f64::NAN; plan.scratch_len()];
        let mut out_re = vec![f64::NAN; n];
        let mut out_im = vec![f64::NAN; n];

        plan.forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut scr)
            .unwrap();
        let s_def = snr_db(&ref_re, &ref_im, &out_re, &out_im);
        assert!(s_def > 290.0, "f64 default fwd N={n} SNR={s_def:.2} dB");

        plan.inverse_in_place(&mut out_re, &mut out_im, &mut scr)
            .unwrap();
        let r_def = snr_db(&in_re, &in_im, &out_re, &out_im);
        assert!(r_def > 290.0, "f64 default inv N={n} SNR={r_def:.2} dB");

        out_re.fill(f64::NAN);
        out_im.fill(f64::NAN);
        scr.fill(f64::NAN);
        tw_plan
            .forward(&in_re, &in_im, &mut out_re, &mut out_im, &mut scr)
            .unwrap();
        let s_tw = snr_db(&ref_re, &ref_im, &out_re, &out_im);
        assert!(s_tw > 290.0, "f64 tw_buf fwd N={n} SNR={s_tw:.2} dB");

        let mut rec_re = vec![f64::NAN; n];
        let mut rec_im = vec![f64::NAN; n];
        tw_plan
            .inverse(&out_re, &out_im, &mut rec_re, &mut rec_im, &mut scr)
            .unwrap();
        let r_tw = snr_db(&in_re, &in_im, &rec_re, &rec_im);
        assert!(r_tw > 290.0, "f64 tw_buf inv N={n} SNR={r_tw:.2} dB");
    }
}
