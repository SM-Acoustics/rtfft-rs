// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Verification suite for `rtfft` (`RtFftPlan` + `RtFft` monolithic and staged vs independent
//! `f64` DFT oracle, Parseval energy conservation, boundary error contracts, and opt-in
//! `MicroFft` equivalence).

#[cfg(feature = "microfft-fallback")]
use rtfft::MicroFft;
use rtfft::{Backend, FftEngine, FftError, FftSize, RtFft, RtFftPlan};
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
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32() * scale).collect()
    }
}

fn reference_dft_bin_f64(x: &[f32], k: usize) -> (f64, f64) {
    let n = x.len();
    let mut sr = 0.0f64;
    let mut si = 0.0f64;
    for (m, &xm) in x.iter().enumerate() {
        let angle = -2.0 * PI * (k as f64) * (m as f64) / (n as f64);
        sr += (xm as f64) * angle.cos();
        si += (xm as f64) * angle.sin();
    }
    (sr, si)
}

fn reference_rfft_f64(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bins = n / 2 + 1;
    if n <= 512 {
        let mut re = vec![0.0f64; bins];
        let mut im = vec![0.0f64; bins];
        for k in 0..bins {
            let (sr, si) = reference_dft_bin_f64(x, k);
            re[k] = sr;
            im[k] = si;
        }
        return (re, im);
    }

    let bits = n.trailing_zeros();
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for (i, &v) in x.iter().enumerate() {
        let rev = i.reverse_bits() >> (usize::BITS - bits);
        re[rev] = v as f64;
    }
    let mut half = 1usize;
    while half < n {
        let step = half << 1;
        let angle_step = -2.0 * PI / (step as f64);
        for base in (0..n).step_by(step) {
            for j in 0..half {
                let ang = angle_step * (j as f64);
                let (si, co) = ang.sin_cos();
                let i0 = base + j;
                let i1 = i0 + half;
                let tr = re[i1] * co - im[i1] * si;
                let ti = re[i1] * si + im[i1] * co;
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
        half = step;
    }
    re.truncate(bins);
    im.truncate(bins);

    for &k in &[0usize, 1, 7, n / 8, n / 4, n / 3, bins - 2, bins - 1] {
        let (dr, di) = reference_dft_bin_f64(x, k);
        assert!(
            (re[k] - dr).abs() < 1e-9 && (im[k] - di).abs() < 1e-9,
            "f64 FFT oracle diverged from direct DFT at N={n} k={k}"
        );
    }
    (re, im)
}

fn snr_db(reference: &[f64], candidate: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        let d = r - (c as f64);
        sig += r * r;
        err += d * d;
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

fn active_backends() -> Vec<Backend> {
    let mut list = vec![Backend::scalar(), Backend::baseline()];
    let best = Backend::auto();
    if best.name() != Backend::baseline().name() {
        list.push(best);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Ok(b) = Backend::try_sse2() {
            list.push(b);
        }
        if let Ok(b) = Backend::try_sse4_2() {
            list.push(b);
        }
        if let Ok(b) = Backend::try_avx2() {
            list.push(b);
        }
        if let Ok(b) = Backend::try_avx512() {
            list.push(b);
        }
    }
    list
}

const fn assert_plan_send_sync<T: Send + Sync + Copy + Clone>() {}

fn via_trait<E: FftEngine>(engine: &E, size: FftSize) {
    assert!(engine.supports_size(size));
    assert_eq!(engine.scratch_len(size), size.scratch_len());
}

#[test]
fn plan_ergonomics_and_traits() {
    assert_plan_send_sync::<RtFftPlan>();
    assert_plan_send_sync::<RtFft>();

    const BASELINE_PLAN: RtFftPlan = RtFftPlan::baseline(FftSize::N256);
    const SCALAR_PLAN: RtFftPlan = RtFftPlan::scalar(FftSize::N256);
    assert_eq!(BASELINE_PLAN.size(), FftSize::N256);
    assert_eq!(BASELINE_PLAN.len(), 256);
    assert_eq!(BASELINE_PLAN.bins(), 129);
    assert_eq!(BASELINE_PLAN.scratch_len(), 256);
    assert!(SCALAR_PLAN.backend().is_scalar());

    let engine = RtFft::default();
    via_trait(&engine, FftSize::N128);
    let auto_plan = RtFftPlan::new(FftSize::N128);
    let via_engine = engine.plan(FftSize::N128);
    assert_eq!(auto_plan.name(), via_engine.name());
    assert_eq!(auto_plan.is_simd(), via_engine.is_simd());
    assert_eq!(auto_plan.bins(), FftSize::N128.bins());
    assert_eq!(auto_plan.scratch_len(), FftSize::N128.scratch_len());
}

#[test]
fn monolithic_matches_f64_dft_oracle_and_parseval_all_sizes() {
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_0001);
    for backend in active_backends() {
        let fft = RtFft::with_backend(backend);
        for size in FftSize::ALL {
            let plan = fft.plan(size);
            let n = plan.len();
            let bins = plan.bins();
            let x = rng.vec_f32(n, 0.9);
            let (ref_re, ref_im) = reference_rfft_f64(&x);

            let mut re = vec![0.0f32; bins];
            let mut im = vec![0.0f32; bins];
            let mut scratch = vec![0.0f32; plan.scratch_len()];
            plan.forward(&x, &mut re, &mut im, &mut scratch).unwrap();

            assert_eq!(im[0], 0.0, "DC imag must be zero");
            assert_eq!(im[bins - 1], 0.0, "Nyquist imag must be zero");

            let snr_re = snr_db(&ref_re, &re);
            let snr_im = snr_db(&ref_im, &im);
            assert!(
                snr_re > 120.0 && snr_im > 120.0,
                "{} N={n}: forward SNR too low (re={snr_re:.1}, im={snr_im:.1})",
                backend.name()
            );

            // Parseval energy conservation
            let time_energy: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let mut freq_energy = (re[0] as f64).powi(2) + (re[bins - 1] as f64).powi(2);
            for k in 1..(bins - 1) {
                freq_energy += 2.0 * ((re[k] as f64).powi(2) + (im[k] as f64).powi(2));
            }
            freq_energy /= n as f64;
            let rel_err = (time_energy - freq_energy).abs() / time_energy.max(1e-12);
            assert!(
                rel_err < 1e-5,
                "{} N={n}: Parseval rel_err={rel_err}",
                backend.name()
            );

            // Normalized inverse roundtrip
            let mut out = vec![0.0f32; n];
            plan.inverse(&re, &im, &mut out, &mut scratch).unwrap();
            let x_f64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let rt_snr = snr_db(&x_f64, &out);
            assert!(
                rt_snr > 120.0,
                "{} N={n}: roundtrip SNR too low ({rt_snr:.1} dB)",
                backend.name()
            );
        }
    }
}

#[test]
fn staged_matches_monolithic_all_sizes() {
    let mut rng = Rng::new(0x1234_ABCD_5678_90EF);
    for backend in active_backends() {
        let fft = RtFft::with_backend(backend);
        assert!(fft.supports_staged());
        for size in FftSize::ALL {
            let plan = fft.plan(size);
            let n = plan.len();
            let bins = plan.bins();
            let x = rng.vec_f32(n, 0.85);

            let mut mono_re = vec![0.0f32; bins];
            let mut mono_im = vec![0.0f32; bins];
            let mut mono_out = vec![0.0f32; n];
            let mut scratch = vec![0.0f32; plan.scratch_len()];

            fft.forward(size, &x, &mut mono_re, &mut mono_im, &mut scratch)
                .unwrap();
            fft.inverse(size, &mono_re, &mono_im, &mut mono_out, &mut scratch)
                .unwrap();

            let mut st_re = vec![0.0f32; bins];
            let mut st_im = vec![0.0f32; bins];
            let mut st_out = vec![0.0f32; n];
            let fwd_steps = plan.forward_steps();
            for step in 0..fwd_steps {
                let time_arg = if step == 0 { &x[..] } else { &[] };
                plan.forward_step(step, time_arg, &mut st_re, &mut st_im)
                    .unwrap();
            }

            let mono_re_f64: Vec<f64> = mono_re.iter().map(|&v| v as f64).collect();
            let mono_im_f64: Vec<f64> = mono_im.iter().map(|&v| v as f64).collect();
            assert!(
                snr_db(&mono_re_f64, &st_re) > 120.0 && snr_db(&mono_im_f64, &st_im) > 120.0,
                "{} N={n}: staged forward diverged",
                backend.name()
            );

            let inv_steps = plan.inverse_steps();
            for step in 0..inv_steps {
                let out_arg = if step + 1 == inv_steps {
                    &mut st_out[..]
                } else {
                    &mut []
                };
                plan.inverse_step(step, &mut st_re, &mut st_im, out_arg)
                    .unwrap();
            }

            let mono_out_f64: Vec<f64> = mono_out.iter().map(|&v| v as f64).collect();
            assert!(
                snr_db(&mono_out_f64, &st_out) > 120.0,
                "{} N={n}: staged inverse diverged",
                backend.name()
            );
        }
    }
}

#[test]
fn error_contracts_reject_invalid_sizes_and_buffers() {
    for size in FftSize::ALL {
        assert_eq!(FftSize::from_len(size.len()), Ok(size));
        assert_eq!(size.scratch_len(), size.len());
        assert_eq!(size.bins(), size.len() / 2 + 1);
    }
    assert_eq!(
        FftSize::from_len(32),
        Err(FftError::UnsupportedSize { size: 32 })
    );
    assert_eq!(
        FftSize::from_len(1000),
        Err(FftError::UnsupportedSize { size: 1000 })
    );
    assert_eq!(
        FftSize::from_len(32768),
        Err(FftError::UnsupportedSize { size: 32768 })
    );

    let plan = RtFftPlan::baseline(FftSize::N64);
    let x = [0.0f32; 65];
    let mut re = [0.0f32; 33];
    let mut im = [0.0f32; 33];
    let mut out = [0.0f32; 65];
    let mut scratch = [0.0f32; 64];

    assert_eq!(
        plan.forward(&x[..63], &mut re, &mut im, &mut scratch),
        Err(FftError::BufferLenMismatch {
            expected: 64,
            actual: 63
        })
    );
    assert_eq!(
        plan.forward(&x, &mut re, &mut im, &mut scratch),
        Err(FftError::BufferLenMismatch {
            expected: 64,
            actual: 65
        })
    );
    assert_eq!(
        plan.forward(&x[..64], &mut re[..32], &mut im, &mut scratch),
        Err(FftError::BufferLenMismatch {
            expected: 33,
            actual: 32
        })
    );
    assert_eq!(
        plan.forward(&x[..64], &mut re, &mut im[..32], &mut scratch),
        Err(FftError::BufferLenMismatch {
            expected: 33,
            actual: 32
        })
    );
    assert_eq!(
        plan.forward(&x[..64], &mut re, &mut im, &mut scratch[..63]),
        Err(FftError::ScratchTooSmall {
            required: 64,
            provided: 63
        })
    );
    assert_eq!(
        plan.inverse(&re, &im, &mut out[..63], &mut scratch),
        Err(FftError::BufferLenMismatch {
            expected: 64,
            actual: 63
        })
    );
    assert_eq!(
        plan.inverse(&re, &im, &mut out, &mut scratch),
        Err(FftError::BufferLenMismatch {
            expected: 64,
            actual: 65
        })
    );
    assert_eq!(
        plan.forward_step(plan.forward_steps(), &x[..64], &mut re, &mut im),
        Err(FftError::InvalidStep)
    );
    assert_eq!(
        plan.inverse_step(plan.inverse_steps(), &mut re, &mut im, &mut out[..64]),
        Err(FftError::InvalidStep)
    );

    #[cfg(feature = "microfft-fallback")]
    {
        let micro = MicroFft::new();
        assert!(!micro.supports_staged());
        assert_eq!(micro.forward_steps(FftSize::N64), 1);
        assert_eq!(micro.inverse_steps(FftSize::N64), 1);
        assert_eq!(
            micro.forward_step(FftSize::N64, 1, &x[..64], &mut re, &mut im, &mut scratch),
            Err(FftError::InvalidStep)
        );
        assert_eq!(
            micro.inverse_step(
                FftSize::N64,
                1,
                &mut re,
                &mut im,
                &mut out[..64],
                &mut scratch
            ),
            Err(FftError::InvalidStep)
        );
        assert_eq!(
            micro.forward(FftSize::N64, &x[..64], &mut re, &mut im, &mut scratch[..63]),
            Err(FftError::ScratchTooSmall {
                required: 64,
                provided: 63
            })
        );
    }
}

#[cfg(feature = "microfft-fallback")]
#[test]
fn rt_fft_matches_opt_in_microfft_fallback() {
    let mut rng = Rng::new(0xFEED_FACE_1234_5678);
    let engine = RtFft::new();
    let micro = MicroFft::new();

    for size in FftSize::ALL {
        let plan = engine.plan(size);
        let n = plan.len();
        let bins = plan.bins();
        let x = rng.vec_f32(n, 0.9);

        let mut s_re = vec![0.0f32; bins];
        let mut s_im = vec![0.0f32; bins];
        let mut s_out = vec![0.0f32; n];
        let mut s_sc = vec![0.0f32; plan.scratch_len()];

        let mut m_re = vec![0.0f32; bins];
        let mut m_im = vec![0.0f32; bins];
        let mut m_out = vec![0.0f32; n];
        let mut m_sc = vec![0.0f32; micro.scratch_len(size)];

        plan.forward(&x, &mut s_re, &mut s_im, &mut s_sc).unwrap();
        micro
            .forward(size, &x, &mut m_re, &mut m_im, &mut m_sc)
            .unwrap();

        let m_re_f64: Vec<f64> = m_re.iter().map(|&v| v as f64).collect();
        let m_im_f64: Vec<f64> = m_im.iter().map(|&v| v as f64).collect();
        assert!(
            snr_db(&m_re_f64, &s_re) > 120.0 && snr_db(&m_im_f64, &s_im) > 120.0,
            "N={n}: RtFft vs MicroFft forward mismatch"
        );

        plan.inverse(&s_re, &s_im, &mut s_out, &mut s_sc).unwrap();
        micro
            .inverse(size, &m_re, &m_im, &mut m_out, &mut m_sc)
            .unwrap();

        let m_out_f64: Vec<f64> = m_out.iter().map(|&v| v as f64).collect();
        assert!(
            snr_db(&m_out_f64, &s_out) > 120.0,
            "N={n}: RtFft vs MicroFft inverse mismatch"
        );
    }
}
