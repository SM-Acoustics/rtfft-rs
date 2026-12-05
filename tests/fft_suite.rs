// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Verification suite for `rtfft` (`SimdFft` monolithic + staged vs independent `f64` DFT oracle,
//! Parseval energy conservation, boundary error handling, and opt-in `MicroFft` equivalence).

#[cfg(feature = "microfft-fallback")]
use rtfft::MicroFft;
use rtfft::{FftBackend, FftError, FftSize, SimdBackend, SimdFft};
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

fn active_backends() -> Vec<SimdBackend> {
    let mut list = vec![SimdBackend::scalar(), SimdBackend::baseline()];
    let best = SimdBackend::detect_or_baseline();
    if best.name() != SimdBackend::baseline().name() {
        list.push(best);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Ok(b) = SimdBackend::try_sse2() {
            list.push(b);
        }
        if let Ok(b) = SimdBackend::try_sse4_2() {
            list.push(b);
        }
        if let Ok(b) = SimdBackend::try_avx2() {
            list.push(b);
        }
        if let Ok(b) = SimdBackend::try_avx512() {
            list.push(b);
        }
    }
    list
}

#[test]
fn monolithic_matches_f64_dft_oracle_and_parseval_all_sizes() {
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_0001);
    for backend in active_backends() {
        let fft = SimdFft::new(backend);
        for size in FftSize::ALL {
            let n = size.len();
            let bins = size.spectrum_bins();
            let x = rng.vec_f32(n, 0.9);
            let (ref_re, ref_im) = reference_rfft_f64(&x);

            let mut re = vec![0.0f32; bins];
            let mut im = vec![0.0f32; bins];
            let mut scratch = vec![0.0f32; fft.scratch_len_f32(size)];
            fft.rfft_forward(size, &x, &mut re, &mut im, &mut scratch)
                .unwrap();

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
            fft.rfft_inverse(size, &re, &im, &mut out, &mut scratch)
                .unwrap();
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
        let fft = SimdFft::new(backend);
        assert!(fft.supports_staged_fft());
        for size in FftSize::ALL {
            let n = size.len();
            let bins = size.spectrum_bins();
            let x = rng.vec_f32(n, 0.85);

            let mut mono_re = vec![0.0f32; bins];
            let mut mono_im = vec![0.0f32; bins];
            let mut mono_out = vec![0.0f32; n];
            let mut scratch = vec![0.0f32; fft.scratch_len_f32(size)];

            fft.rfft_forward(size, &x, &mut mono_re, &mut mono_im, &mut scratch)
                .unwrap();
            fft.rfft_inverse(size, &mono_re, &mono_im, &mut mono_out, &mut scratch)
                .unwrap();

            let mut st_re = vec![0.0f32; bins];
            let mut st_im = vec![0.0f32; bins];
            let mut st_out = vec![0.0f32; n];
            let fwd_steps = fft.staged_forward_steps(size);
            for step in 0..fwd_steps {
                let time_arg = if step == 0 { &x[..] } else { &[] };
                fft.rfft_forward_step(size, step, time_arg, &mut st_re, &mut st_im, &mut [])
                    .unwrap();
            }

            let mono_re_f64: Vec<f64> = mono_re.iter().map(|&v| v as f64).collect();
            let mono_im_f64: Vec<f64> = mono_im.iter().map(|&v| v as f64).collect();
            assert!(
                snr_db(&mono_re_f64, &st_re) > 120.0 && snr_db(&mono_im_f64, &st_im) > 120.0,
                "{} N={n}: staged forward diverged",
                backend.name()
            );

            let inv_steps = fft.staged_inverse_steps(size);
            for step in 0..inv_steps {
                let out_arg = if step + 1 == inv_steps {
                    &mut st_out[..]
                } else {
                    &mut []
                };
                fft.rfft_inverse_step(size, step, &mut st_re, &mut st_im, out_arg, &mut [])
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
    }
    assert_eq!(
        FftSize::from_len(32),
        Err(FftError::UnsupportedFftSize { fft_size: 32 })
    );
    assert_eq!(
        FftSize::from_len(1000),
        Err(FftError::UnsupportedFftSize { fft_size: 1000 })
    );
    assert_eq!(
        FftSize::from_len(32768),
        Err(FftError::UnsupportedFftSize { fft_size: 32768 })
    );

    let fft = SimdFft::new(SimdBackend::baseline());
    let size = FftSize::N64;
    let x = [0.0f32; 65];
    let mut re = [0.0f32; 33];
    let mut im = [0.0f32; 33];
    let mut out = [0.0f32; 65];
    let mut scratch = [0.0f32; 64];

    assert_eq!(
        fft.rfft_forward(size, &x[..63], &mut re, &mut im, &mut scratch),
        Err(FftError::MismatchedBufferLength {
            expected: 64,
            actual: 63
        })
    );
    assert_eq!(
        fft.rfft_forward(size, &x, &mut re, &mut im, &mut scratch),
        Err(FftError::MismatchedBufferLength {
            expected: 64,
            actual: 65
        })
    );
    assert_eq!(
        fft.rfft_forward(size, &x[..64], &mut re[..32], &mut im, &mut scratch),
        Err(FftError::MismatchedBufferLength {
            expected: 33,
            actual: 32
        })
    );
    assert_eq!(
        fft.rfft_forward(size, &x[..64], &mut re, &mut im[..32], &mut scratch),
        Err(FftError::MismatchedBufferLength {
            expected: 33,
            actual: 32
        })
    );
    assert_eq!(
        fft.rfft_forward(size, &x[..64], &mut re, &mut im, &mut scratch[..63]),
        Err(FftError::WorkspaceTooSmall {
            required: 64,
            provided: 63
        })
    );
    assert_eq!(
        fft.rfft_inverse(size, &re, &im, &mut out[..63], &mut scratch),
        Err(FftError::MismatchedBufferLength {
            expected: 64,
            actual: 63
        })
    );
    assert_eq!(
        fft.rfft_inverse(size, &re, &im, &mut out, &mut scratch),
        Err(FftError::MismatchedBufferLength {
            expected: 64,
            actual: 65
        })
    );
    assert_eq!(
        fft.rfft_forward_step(
            size,
            fft.staged_forward_steps(size),
            &x[..64],
            &mut re,
            &mut im,
            &mut []
        ),
        Err(FftError::InvalidStateTransition)
    );
    assert_eq!(
        fft.rfft_inverse_step(
            size,
            fft.staged_inverse_steps(size),
            &mut re,
            &mut im,
            &mut out[..64],
            &mut []
        ),
        Err(FftError::InvalidStateTransition)
    );

    #[cfg(feature = "microfft-fallback")]
    {
        let micro = MicroFft::new();
        assert!(!micro.supports_staged_fft());
        assert_eq!(micro.staged_forward_steps(size), 1);
        assert_eq!(micro.staged_inverse_steps(size), 1);
        assert_eq!(
            micro.rfft_forward_step(size, 1, &x[..64], &mut re, &mut im, &mut scratch),
            Err(FftError::InvalidStateTransition)
        );
        assert_eq!(
            micro.rfft_inverse_step(size, 1, &mut re, &mut im, &mut out[..64], &mut scratch),
            Err(FftError::InvalidStateTransition)
        );
        assert_eq!(
            micro.rfft_forward(size, &x[..64], &mut re, &mut im, &mut scratch[..63]),
            Err(FftError::WorkspaceTooSmall {
                required: 64,
                provided: 63
            })
        );
    }
}

#[cfg(feature = "microfft-fallback")]
#[test]
fn simd_fft_matches_opt_in_microfft_fallback() {
    let mut rng = Rng::new(0xFEED_FACE_1234_5678);
    let simd = SimdFft::new(SimdBackend::detect_or_baseline());
    let micro = MicroFft::new();

    for size in FftSize::ALL {
        let n = size.len();
        let bins = size.spectrum_bins();
        let x = rng.vec_f32(n, 0.9);

        let mut s_re = vec![0.0f32; bins];
        let mut s_im = vec![0.0f32; bins];
        let mut s_out = vec![0.0f32; n];
        let mut s_sc = vec![0.0f32; simd.scratch_len_f32(size)];

        let mut m_re = vec![0.0f32; bins];
        let mut m_im = vec![0.0f32; bins];
        let mut m_out = vec![0.0f32; n];
        let mut m_sc = vec![0.0f32; micro.scratch_len_f32(size)];

        simd.rfft_forward(size, &x, &mut s_re, &mut s_im, &mut s_sc)
            .unwrap();
        micro
            .rfft_forward(size, &x, &mut m_re, &mut m_im, &mut m_sc)
            .unwrap();

        let m_re_f64: Vec<f64> = m_re.iter().map(|&v| v as f64).collect();
        let m_im_f64: Vec<f64> = m_im.iter().map(|&v| v as f64).collect();
        assert!(
            snr_db(&m_re_f64, &s_re) > 120.0 && snr_db(&m_im_f64, &s_im) > 120.0,
            "N={n}: SimdFft vs MicroFft forward mismatch"
        );

        simd.rfft_inverse(size, &s_re, &s_im, &mut s_out, &mut s_sc)
            .unwrap();
        micro
            .rfft_inverse(size, &m_re, &m_im, &mut m_out, &mut m_sc)
            .unwrap();

        let m_out_f64: Vec<f64> = m_out.iter().map(|&v| v as f64).collect();
        assert!(
            snr_db(&m_out_f64, &s_out) > 120.0,
            "N={n}: SimdFft vs MicroFft inverse mismatch"
        );
    }
}
