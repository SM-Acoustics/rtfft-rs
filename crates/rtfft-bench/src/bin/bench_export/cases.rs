// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Rust engine cases for `rfft_pow2`, `cfft_pow2`, `mixed_radix` and `bluestein_prime`.

use crate::harness::{Case, Elem, Meta, roundtrip_flops, signal, snr_db};
use realfft::RealFftPlanner;
use rtfft::{Backend, FftSize};
use rtfft_bench::microfft_soa::MicrofftSoa;
use rustfft::{FftNum, FftPlanner, num_complex::Complex};
use std::hint::black_box;
use zldsp_fft::Rfft as ZlRfft;

pub type Built = Result<Case, String>;

pub fn meta<T: Elem>(engine: &str, kind: &'static str, layout: &'static str, n: usize) -> Meta {
    Meta {
        engine: engine.to_string(),
        lang: "rust",
        domain: T::DOMAIN,
        kind,
        layout,
        n,
        flops: roundtrip_flops(n, kind != "rfft_pow2"),
    }
}

/// Real roundtrip `rt(x, y)` returning the saturation count (`0` for floats).
pub fn real_case<T: Elem>(m: Meta, mut rt: impl FnMut(&[T], &mut [T]) -> u64 + 'static) -> Built {
    let x: Vec<T> = signal(m.n, 0x5EED ^ m.n as u64);
    let mut y = vec![T::default(); m.n];
    Case::verified::<T>(
        m,
        Box::new(move |check| {
            let sats = rt(black_box(&x), &mut y);
            black_box(&y);
            match (check, sats) {
                (false, _) => 0.0,
                (true, 0) => snr_db(&[(&x[..], &y[..])]),
                (true, _) => f64::NAN,
            }
        }),
    )
}

/// In-place split-complex roundtrip `rt(re, im)`; the input copy is part of every timed call.
pub fn cplx_case<T: Elem>(
    m: Meta,
    mut rt: impl FnMut(&mut [T], &mut [T]) -> u64 + 'static,
) -> Built {
    let (xr, xi): (Vec<T>, Vec<T>) = (
        signal(m.n, 0xC0FE ^ m.n as u64),
        signal(m.n, 0xBEEF ^ m.n as u64),
    );
    let (mut re, mut im) = (xr.clone(), xi.clone());
    Case::verified::<T>(
        m,
        Box::new(move |check| {
            re.copy_from_slice(black_box(&xr));
            im.copy_from_slice(black_box(&xi));
            let sats = rt(&mut re, &mut im);
            black_box((&re, &im));
            match (check, sats) {
                (false, _) => 0.0,
                (true, 0) => snr_db(&[(&xr[..], &re[..]), (&xi[..], &im[..])]),
                (true, _) => f64::NAN,
            }
        }),
    )
}

fn rt_plan(label: &str, size: FftSize, backend: Backend) -> Built {
    let plan = rtfft::f32::RfftPlan::with_backend(size, backend);
    let (mut re, mut im, mut sc) = (
        vec![0.0; plan.bins()],
        vec![0.0; plan.bins()],
        vec![0.0; plan.scratch_len()],
    );
    real_case::<f32>(
        meta::<f32>(label, "rfft_pow2", "SoA+1/N", size.len()),
        move |x, y| {
            plan.forward(x, &mut re, &mut im, &mut sc).unwrap();
            plan.inverse(&re, &im, y, &mut sc).unwrap();
            0
        },
    )
}

fn rt_f64(n: usize) -> Built {
    let plan = rtfft::f64::RfftPlan::new(n).map_err(|e| format!("RtFftF64Plan N={n}: {e:?}"))?;
    let (mut re, mut im, mut sc) = (
        vec![0.0; plan.bins()],
        vec![0.0; plan.bins()],
        vec![0.0; plan.scratch_len()],
    );
    real_case::<f64>(
        meta::<f64>("RtFftF64Plan", "rfft_pow2", "SoA+1/N", n),
        move |x, y| {
            plan.forward(x, &mut re, &mut im, &mut sc).unwrap();
            plan.inverse(&re, &im, y, &mut sc).unwrap();
            0
        },
    )
}

fn realfft_case<T: Elem + FftNum>(n: usize) -> Built {
    let mut planner = RealFftPlanner::<T>::new();
    let (fwd, inv) = (planner.plan_fft_forward(n), planner.plan_fft_inverse(n));
    let (mut fs, mut is) = (fwd.make_scratch_vec(), inv.make_scratch_vec());
    let mut work = vec![T::default(); n];
    let mut spec = fwd.make_output_vec();
    let scale = <T as Elem>::from_f64(1.0 / n as f64);
    real_case::<T>(
        meta::<T>("realfft", "rfft_pow2", "AoS+1/N", n),
        move |x, y| {
            work.copy_from_slice(x);
            fwd.process_with_scratch(&mut work, &mut spec, &mut fs)
                .unwrap();
            inv.process_with_scratch(&mut spec, y, &mut is).unwrap();
            y.iter_mut().for_each(|v| *v = *v * scale);
            0
        },
    )
}

fn zldsp(size: FftSize) -> Built {
    let mut fft = ZlRfft::<f32>::new(size.log2() as usize);
    let bins = fft.spectrum_size();
    let (mut re, mut im) = (vec![0.0f32; bins], vec![0.0f32; bins]);
    // zldsp backward is unnormalized by N/2 (its packed half-length convention).
    let scale = 2.0 / size.len() as f32;
    real_case::<f32>(
        meta::<f32>("zldsp-fft", "rfft_pow2", "SoA+1/N", size.len()),
        move |x, y| {
            fft.forward_soa(x, &mut re, &mut im);
            fft.backward_soa(&re, &im, y);
            y.iter_mut().for_each(|v| *v *= scale);
            0
        },
    )
}

fn microfft(size: FftSize) -> Built {
    let mut m = MicrofftSoa::new(size);
    real_case::<f32>(
        meta::<f32>("microfft", "rfft_pow2", "SoA+1/N", size.len()),
        move |x, y| {
            m.forward_soa(x);
            m.inverse_soa();
            y.copy_from_slice(&m.out);
            0
        },
    )
}

fn q31_rfft(size: FftSize) -> Built {
    let plan = rtfft::q31::RfftPlan::new(size).map_err(|e| format!("Q31FftPlan: {e:?}"))?;
    let (mut re, mut im) = (vec![0i32; plan.bins()], vec![0i32; plan.bins()]);
    let mut sc = vec![0i32; plan.forward_scratch_len().max(plan.inverse_scratch_len())];
    real_case::<i32>(
        meta::<i32>("Q31FftPlan", "rfft_pow2", "BFP-32", size.len()),
        move |x, y| {
            let e = plan.forward(x, &mut re, &mut im, &mut sc).unwrap();
            plan.inverse(&re, &im, e, y, &mut sc).unwrap()
        },
    )
}

fn q15_rfft(size: FftSize) -> Built {
    let plan = rtfft::q15::RfftPlan::new(size).map_err(|e| format!("Q15FftPlan: {e:?}"))?;
    let (mut re, mut im) = (vec![0i16; plan.bins()], vec![0i16; plan.bins()]);
    let mut sc = vec![0i32; plan.scratch_len()];
    real_case::<i16>(
        meta::<i16>("Q15FftPlan", "rfft_pow2", "BFP-16", size.len()),
        move |x, y| {
            let e = plan.forward(x, &mut re, &mut im, &mut sc).unwrap();
            plan.inverse(&re, &im, e, y, &mut sc).unwrap()
        },
    )
}

/// All `rfft_pow2` cases for one size (fixed-point only for `N <= 2048`).
pub fn rfft_pow2(size: FftSize) -> Vec<Built> {
    let n = size.len();
    let mut v = vec![
        rt_plan("RtFftPlan (auto)", size, Backend::auto()),
        rt_plan("RtFftPlan (auto_tuned)", size, Backend::auto_tuned()),
        rt_plan("RtFftPlan (scalar)", size, Backend::scalar()),
    ];
    if let Ok(b) = Backend::avx2_wide() {
        v.push(rt_plan("RtFftPlan (avx2_wide)", size, b));
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Ok(b) = Backend::try_avx512() {
        v.push(rt_plan("RtFftPlan (avx512)", size, b));
    }
    v.extend([
        rt_f64(n),
        realfft_case::<f32>(n),
        realfft_case::<f64>(n),
        zldsp(size),
        microfft(size),
    ]);
    if n <= 2048 {
        v.extend([q31_rfft(size), q15_rfft(size)]);
    }
    v
}

fn rustfft_case<T: Elem + FftNum>(kind: &'static str, n: usize) -> Built {
    let mut planner = FftPlanner::<T>::new();
    let (fwd, inv) = (planner.plan_fft_forward(n), planner.plan_fft_inverse(n));
    let mut sc = vec![
        Complex::<T>::default();
        fwd.get_inplace_scratch_len()
            .max(inv.get_inplace_scratch_len())
    ];
    let mut buf = vec![Complex::<T>::default(); n];
    let scale = <T as Elem>::from_f64(1.0 / n as f64);
    cplx_case::<T>(meta::<T>("rustfft", kind, "AoS+1/N", n), move |re, im| {
        for ((c, &r), &i) in buf.iter_mut().zip(re.iter()).zip(im.iter()) {
            *c = Complex::new(r, i);
        }
        fwd.process_with_scratch(&mut buf, &mut sc);
        inv.process_with_scratch(&mut buf, &mut sc);
        for ((c, r), i) in buf.iter().zip(re.iter_mut()).zip(im.iter_mut()) {
            (*r, *i) = (c.re * scale, c.im * scale);
        }
        0
    })
}

/// Generates a split-complex float case for a plan with `forward_in_place` / `inverse_in_place`.
macro_rules! split_float {
    ($ty:ty, $plan:expr, $name:expr, $kind:expr, $n:expr) => {{
        match $plan {
            Ok(p) => {
                let mut sc = vec![<$ty>::default(); p.scratch_len()];
                cplx_case::<$ty>(meta::<$ty>($name, $kind, "SoA+1/N", $n), move |re, im| {
                    p.forward_in_place(re, im, &mut sc).unwrap();
                    p.inverse_in_place(re, im, &mut sc).unwrap();
                    0
                })
            }
            Err(e) => Err(format!("{} N={}: {e:?}", $name, $n)),
        }
    }};
}

/// Generates a split-complex float Bluestein case (precomputed chirp `plan_buf`).
macro_rules! bluestein_float {
    ($ty:ty, $plan:expr, $name:expr, $n:expr) => {{
        match $plan {
            Ok(p) => {
                let mut sc = vec![<$ty>::default(); p.scratch_len()];
                let mut pb = vec![<$ty>::default(); p.plan_len()];
                p.init_plan_buf(&mut pb, &mut sc).unwrap();
                cplx_case::<$ty>(
                    meta::<$ty>($name, "bluestein_prime", "SoA+1/N", $n),
                    move |re, im| {
                        p.forward_in_place(re, im, &pb, &mut sc).unwrap();
                        p.inverse_in_place(re, im, &pb, &mut sc).unwrap();
                        0
                    },
                )
            }
            Err(e) => Err(format!("{} N={}: {e:?}", $name, $n)),
        }
    }};
}

/// `cfft_pow2` cases (`N = 64 ..= 65536`).
pub fn cfft_pow2(n: usize) -> Vec<Built> {
    vec![
        split_float!(
            f32,
            rtfft::f32::CfftPlan::new(n),
            "CfftF32Plan",
            "cfft_pow2",
            n
        ),
        split_float!(
            f64,
            rtfft::f64::CfftPlan::new(n),
            "CfftF64Plan",
            "cfft_pow2",
            n
        ),
        rustfft_case::<f32>("cfft_pow2", n),
        rustfft_case::<f64>("cfft_pow2", n),
    ]
}

fn q31_mixed(n: usize) -> Built {
    let p =
        rtfft::q31::MixedCfftPlan::new(n).map_err(|e| format!("Q31MixedCfftPlan N={n}: {e:?}"))?;
    let mut sc = vec![0i32; p.scratch_len()];
    cplx_case::<i32>(
        meta::<i32>("Q31MixedCfftPlan", "mixed_radix", "BFP-32", n),
        move |re, im| {
            let e = p.forward_in_place(re, im, &mut sc).unwrap();
            p.inverse_in_place(re, im, e, &mut sc).unwrap()
        },
    )
}

/// `mixed_radix` cases (`N = 480, 960, 1000, 1920, 3072`).
pub fn mixed_radix(n: usize) -> Vec<Built> {
    vec![
        split_float!(
            f32,
            rtfft::f32::MixedCfftPlan::new(n),
            "MixedCfftF32Plan",
            "mixed_radix",
            n
        ),
        split_float!(
            f64,
            rtfft::f64::MixedCfftPlan::new(n),
            "MixedCfftF64Plan",
            "mixed_radix",
            n
        ),
        q31_mixed(n),
        rustfft_case::<f32>("mixed_radix", n),
        rustfft_case::<f64>("mixed_radix", n),
    ]
}

fn q31_bluestein(n: usize) -> Built {
    let p =
        rtfft::q31::BluesteinPlan::new(n).map_err(|e| format!("Q31BluesteinPlan N={n}: {e:?}"))?;
    let mut sc = vec![0i32; p.scratch_len()];
    let mut pb = vec![0i32; p.plan_len()];
    p.init_plan_buf(&mut pb, &mut sc).unwrap();
    cplx_case::<i32>(
        meta::<i32>("Q31BluesteinPlan", "bluestein_prime", "BFP-32", n),
        move |re, im| {
            let e = p.forward_in_place(re, im, &pb, &mut sc).unwrap();
            p.inverse_in_place(re, im, e, &pb, &mut sc).unwrap()
        },
    )
}

/// `bluestein_prime` cases (`N = 127, 499, 1009, 2003`).
pub fn bluestein_prime(n: usize) -> Vec<Built> {
    vec![
        bluestein_float!(
            f32,
            rtfft::f32::BluesteinPlan::new(n),
            "BluesteinF32Plan",
            n
        ),
        bluestein_float!(
            f64,
            rtfft::f64::BluesteinPlan::new(n),
            "BluesteinF64Plan",
            n
        ),
        q31_bluestein(n),
        rustfft_case::<f32>("bluestein_prime", n),
        rustfft_case::<f64>("bluestein_prime", n),
    ]
}
