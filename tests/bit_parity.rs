// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Bit-parity snapshot of every plan family against the pre-F2 baseline (`b888343`).
//!
//! Each case runs seeded inputs through a plan and hashes the exact output bits (and returned
//! block exponents). The file deliberately uses only the legacy root names, which exist in
//! `b888343` and as deprecated aliases afterwards, so the same harness compiles on both sides:
//! - `tests/golden/bit_parity_b888343{,_compact}.txt` pin the host-independent cases (fixed point and
//!   `f32` on `Backend::scalar()`) generated from `b888343`; this test fails on any differing bit.
//! - With `SM_PARITY_BACKEND=auto` it hashes the native SIMD backend instead, and
//!   `SM_PARITY_OUT=<file>` writes the lines, so CI can diff base and head on one runner.

#![cfg(all(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]
#![allow(deprecated)]

use rtfft::{
    Backend, BluesteinF32Plan, BluesteinF64Plan, CfftF32Plan, CfftF64Plan, Fft2dF32Plan,
    Fft2dF64Plan, Fft3dF32Plan, Fft3dF64Plan, FftSize, MixedCfftF32Plan, MixedCfftF64Plan,
    MixedRfftF32Plan, MixedRfftF64Plan, Q15BluesteinPlan, Q15CfftPlan, Q15Fft2dPlan, Q15Fft3dPlan,
    Q15FftPlan, Q15MixedCfftPlan, Q15MixedRfftPlan, Q15StepState, Q31BluesteinPlan, Q31CfftPlan,
    Q31Fft2dPlan, Q31Fft3dPlan, Q31FftPlan, Q31MixedCfftPlan, Q31MixedRfftPlan, Q31StepState,
    Rfft2dF32Plan, Rfft2dF64Plan, Rfft3dF32Plan, Rfft3dF64Plan, RtFftF64Plan, RtFftPlan,
};

// `compact-fft-rom` swaps the f32 twiddle ROM, so each ROM profile has its own snapshot.
#[cfg(not(feature = "compact-fft-rom"))]
const GOLDEN: &str = include_str!("golden/bit_parity_b888343.txt");
#[cfg(feature = "compact-fft-rom")]
const GOLDEN: &str = include_str!("golden/bit_parity_b888343_compact.txt");

/// FNV-1a over 64-bit words.
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn word(&mut self, w: u64) {
        for b in w.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn f32s(&mut self, v: &[f32]) {
        v.iter().for_each(|x| self.word(u64::from(x.to_bits())));
    }
    fn f64s(&mut self, v: &[f64]) {
        v.iter().for_each(|x| self.word(x.to_bits()));
    }
    fn i32s(&mut self, v: &[i32]) {
        v.iter().for_each(|&x| self.word(x as u32 as u64));
    }
    fn i16s(&mut self, v: &[i16]) {
        v.iter().for_each(|&x| self.word(x as u16 as u64));
    }
    fn i8s(&mut self, v: &[i8]) {
        v.iter().for_each(|&x| self.word(x as u8 as u64));
    }
}

/// Seeded SplitMix64 inputs: floats in [-1, 1), Q1.31/Q1.15 at about -6 dBFS.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f64s(&mut self, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
            .collect()
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        self.f64s(n).into_iter().map(|x| x as f32).collect()
    }
    fn i32s(&mut self, n: usize) -> Vec<i32> {
        (0..n).map(|_| (self.next() as i32) >> 1).collect()
    }
    fn i16s(&mut self, n: usize) -> Vec<i16> {
        (0..n).map(|_| (self.next() as i16) >> 1).collect()
    }
}

struct Run {
    backend: Backend,
    lines: Vec<String>,
}

impl Run {
    fn record<T: core::fmt::Debug>(&mut self, case: String, out: Result<Fnv, T>) {
        self.lines.push(match out {
            Ok(h) => format!("{case} {:016x}", h.0),
            Err(e) => format!("{case} ERR {e:?}"),
        });
    }
}

const POW2_SIZES: [FftSize; 9] = [
    FftSize::N64,
    FftSize::N128,
    FftSize::N256,
    FftSize::N512,
    FftSize::N1024,
    FftSize::N2048,
    FftSize::N4096,
    FftSize::N8192,
    FftSize::N16384,
];
const CFFT_SIZES: [usize; 12] = [2, 4, 8, 16, 32, 64, 256, 1024, 4096, 16384, 32768, 65536];
const MIXED_SIZES: [usize; 12] = [6, 12, 15, 30, 60, 120, 240, 480, 1000, 1536, 3000, 3840];
const BLUESTEIN_SIZES: [usize; 10] = [2, 3, 7, 13, 17, 97, 101, 251, 509, 1009];
const FIXED_POW2: [usize; 6] = [64, 128, 256, 512, 1024, 2048];
const FIXED_CFFT: [usize; 7] = [4, 8, 16, 64, 256, 1024, 2048];

fn rfft_f32(run: &mut Run, rng: &mut Rng) {
    for size in POW2_SIZES {
        let plan = RtFftPlan::with_backend(size, run.backend);
        let n = size.len();
        let x = rng.f32s(n);
        let (mut re, mut im) = (vec![0.0; size.bins()], vec![0.0; size.bins()]);
        let mut y = vec![0.0; n];
        let mut sc = vec![0.0; plan.scratch_len()];
        let out = plan.forward(&x, &mut re, &mut im, &mut sc).and_then(|()| {
            plan.inverse(&re, &im, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.f32s(&re);
            h.f32s(&im);
            h.f32s(&y);
            Ok(h)
        });
        run.record(format!("rfft_f32 {n}"), out);
        // Staged (time-distributed) transforms must match their own monolithic run bit for bit.
        let (mut sr, mut si, mut sy) =
            (vec![0.0; size.bins()], vec![0.0; size.bins()], vec![0.0; n]);
        let out = (0..plan.forward_steps())
            .try_for_each(|s| plan.forward_step(s, &x, &mut sr, &mut si))
            .and_then(|()| {
                (0..plan.inverse_steps())
                    .try_for_each(|s| plan.inverse_step(s, &mut sr, &mut si, &mut sy))
            })
            .map(|()| {
                let mut h = Fnv::new();
                h.f32s(&sr);
                h.f32s(&si);
                h.f32s(&sy);
                h
            });
        run.record(format!("rfft_f32_staged {n}"), out);
    }
}

fn rfft_f64(run: &mut Run, rng: &mut Rng) {
    for n in [4, 8, 16, 64, 256, 1024, 4096, 16384, 32768] {
        let out = RtFftF64Plan::with_backend(n, run.backend).and_then(|plan| {
            let x = rng.f64s(n);
            let (mut re, mut im) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
            let (mut y, mut sc) = (vec![0.0; n], vec![0.0; plan.scratch_len()]);
            plan.forward(&x, &mut re, &mut im, &mut sc)?;
            plan.inverse(&re, &im, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.f64s(&re);
            h.f64s(&im);
            h.f64s(&y);
            Ok(h)
        });
        run.record(format!("rfft_f64 {n}"), out);
    }
}

macro_rules! float_cfft {
    ($run:expr, $rng:expr, $name:literal, $plan:expr, $n:expr, $gen:ident, $hash:ident) => {{
        let out = $plan.and_then(|plan| {
            let (xr, xi) = ($rng.$gen($n), $rng.$gen($n));
            let (mut yr, mut yi) = (vec![0.0; $n], vec![0.0; $n]);
            let (mut zr, mut zi) = (vec![0.0; $n], vec![0.0; $n]);
            let mut sc = vec![0.0; plan.scratch_len()];
            plan.forward(&xr, &xi, &mut yr, &mut yi, &mut sc)?;
            plan.inverse(&yr, &yi, &mut zr, &mut zi, &mut sc)?;
            let (mut pr, mut pi) = (xr.clone(), xi.clone());
            plan.forward_in_place(&mut pr, &mut pi, &mut sc)?;
            plan.inverse_in_place(&mut pr, &mut pi, &mut sc)?;
            let mut h = Fnv::new();
            for v in [&yr, &yi, &zr, &zi, &pr, &pi] {
                h.$hash(v);
            }
            Ok(h)
        });
        $run.record(format!("{} {}", $name, $n), out);
    }};
}

fn cfft_float(run: &mut Run, rng: &mut Rng) {
    for n in CFFT_SIZES {
        float_cfft!(
            run,
            rng,
            "cfft_f32",
            CfftF32Plan::with_backend(n, run.backend),
            n,
            f32s,
            f32s
        );
        float_cfft!(
            run,
            rng,
            "cfft_f64",
            CfftF64Plan::with_backend(n, run.backend),
            n,
            f64s,
            f64s
        );
    }
    for n in MIXED_SIZES {
        float_cfft!(
            run,
            rng,
            "mixed_cfft_f32",
            MixedCfftF32Plan::with_backend(n, run.backend),
            n,
            f32s,
            f32s
        );
        float_cfft!(
            run,
            rng,
            "mixed_cfft_f64",
            MixedCfftF64Plan::with_backend(n, run.backend),
            n,
            f64s,
            f64s
        );
        // Caller-owned twiddle buffers must reproduce the on-the-fly twiddles.
        let out = MixedCfftF32Plan::with_backend(n, run.backend).and_then(|plan| {
            let mut tw = vec![0.0f32; plan.twiddle_buf_len()];
            plan.init_twiddle_buf(&mut tw)?;
            let bound = plan.with_twiddle_buf(&tw)?;
            let (mut re, mut im) = (rng.f32s(n), rng.f32s(n));
            let mut sc = vec![0.0; bound.scratch_len()];
            bound.forward_in_place(&mut re, &mut im, &mut sc)?;
            let mut h = Fnv::new();
            h.f32s(&re);
            h.f32s(&im);
            Ok(h)
        });
        run.record(format!("mixed_cfft_f32_tw {n}"), out);
        let out = MixedCfftF64Plan::with_backend(n, run.backend).and_then(|plan| {
            let mut tw = vec![0.0f64; plan.twiddle_buf_len()];
            plan.init_twiddle_buf(&mut tw)?;
            let bound = plan.with_twiddle_buf(&tw)?;
            let (mut re, mut im) = (rng.f64s(n), rng.f64s(n));
            let mut sc = vec![0.0; bound.scratch_len()];
            bound.forward_in_place(&mut re, &mut im, &mut sc)?;
            let mut h = Fnv::new();
            h.f64s(&re);
            h.f64s(&im);
            Ok(h)
        });
        run.record(format!("mixed_cfft_f64_tw {n}"), out);
    }
}

macro_rules! float_rfft {
    ($run:expr, $rng:expr, $name:literal, $plan:expr, $n:expr, $gen:ident, $hash:ident) => {{
        let out = $plan.and_then(|plan| {
            let x = $rng.$gen($n);
            let (mut re, mut im) = (vec![0.0; plan.bins()], vec![0.0; plan.bins()]);
            let (mut y, mut sc) = (vec![0.0; $n], vec![0.0; plan.scratch_len()]);
            plan.forward(&x, &mut re, &mut im, &mut sc)?;
            plan.inverse(&re, &im, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.$hash(&re);
            h.$hash(&im);
            h.$hash(&y);
            Ok(h)
        });
        $run.record(format!("{} {}", $name, $n), out);
    }};
}

fn mixed_rfft_float(run: &mut Run, rng: &mut Rng) {
    for n in MIXED_SIZES {
        float_rfft!(
            run,
            rng,
            "mixed_rfft_f32",
            MixedRfftF32Plan::with_backend(n, run.backend),
            n,
            f32s,
            f32s
        );
        float_rfft!(
            run,
            rng,
            "mixed_rfft_f64",
            MixedRfftF64Plan::with_backend(n, run.backend),
            n,
            f64s,
            f64s
        );
    }
}

macro_rules! float_bluestein {
    ($run:expr, $rng:expr, $name:literal, $plan:expr, $n:expr, $zero:expr, $gen:ident, $hash:ident) => {{
        let out = $plan.and_then(|plan| {
            let mut pbuf = vec![$zero; plan.plan_len()];
            let mut sc = vec![$zero; plan.scratch_len()];
            plan.init_plan_buf(&mut pbuf, &mut sc)?;
            let (xr, xi) = ($rng.$gen($n), $rng.$gen($n));
            let (mut yr, mut yi) = (vec![$zero; $n], vec![$zero; $n]);
            plan.forward(&xr, &xi, &mut yr, &mut yi, &pbuf, &mut sc)?;
            let (mut pr, mut pi) = (yr.clone(), yi.clone());
            plan.inverse_in_place(&mut pr, &mut pi, &pbuf, &mut sc)?;
            let mut h = Fnv::new();
            for v in [&pbuf, &yr, &yi, &pr, &pi] {
                h.$hash(v);
            }
            Ok(h)
        });
        $run.record(format!("{} {}", $name, $n), out);
    }};
}

fn bluestein_float(run: &mut Run, rng: &mut Rng) {
    for n in BLUESTEIN_SIZES {
        float_bluestein!(
            run,
            rng,
            "bluestein_f32",
            BluesteinF32Plan::with_backend(n, run.backend),
            n,
            0.0f32,
            f32s,
            f32s
        );
        float_bluestein!(
            run,
            rng,
            "bluestein_f64",
            BluesteinF64Plan::with_backend(n, run.backend),
            n,
            0.0f64,
            f64s,
            f64s
        );
    }
}

fn nd_float(run: &mut Run, rng: &mut Rng) {
    for (r, c) in [(8, 8), (12, 10), (16, 30), (64, 48)] {
        let out = Fft2dF32Plan::new(r, c).and_then(|p| {
            let (mut re, mut im) = (rng.f32s(r * c), rng.f32s(r * c));
            let mut sc = vec![0.0; p.scratch_len()];
            p.forward_in_place(&mut re, &mut im, &mut sc)?;
            let mut h = Fnv::new();
            h.f32s(&re);
            h.f32s(&im);
            p.inverse_in_place(&mut re, &mut im, &mut sc)?;
            h.f32s(&re);
            h.f32s(&im);
            Ok(h)
        });
        run.record(format!("fft2d_f32 {r}x{c}"), out);
        let out = Fft2dF64Plan::new(r, c).and_then(|p| {
            let (mut re, mut im) = (rng.f64s(r * c), rng.f64s(r * c));
            let mut sc = vec![0.0; p.scratch_len()];
            p.forward_in_place(&mut re, &mut im, &mut sc)?;
            let mut h = Fnv::new();
            h.f64s(&re);
            h.f64s(&im);
            p.inverse_in_place(&mut re, &mut im, &mut sc)?;
            h.f64s(&re);
            h.f64s(&im);
            Ok(h)
        });
        run.record(format!("fft2d_f64 {r}x{c}"), out);
        let out = Rfft2dF32Plan::new(r, c).and_then(|p| {
            let x = rng.f32s(r * c);
            let (mut sr, mut si) = (vec![0.0; p.spec_len()], vec![0.0; p.spec_len()]);
            let (mut y, mut sc) = (vec![0.0; r * c], vec![0.0; p.scratch_len()]);
            p.forward(&x, &mut sr, &mut si, &mut sc)?;
            p.inverse(&sr, &si, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.f32s(&sr);
            h.f32s(&si);
            h.f32s(&y);
            Ok(h)
        });
        run.record(format!("rfft2d_f32 {r}x{c}"), out);
        let out = Rfft2dF64Plan::new(r, c).and_then(|p| {
            let x = rng.f64s(r * c);
            let (mut sr, mut si) = (vec![0.0; p.spec_len()], vec![0.0; p.spec_len()]);
            let (mut y, mut sc) = (vec![0.0; r * c], vec![0.0; p.scratch_len()]);
            p.forward(&x, &mut sr, &mut si, &mut sc)?;
            p.inverse(&sr, &si, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.f64s(&sr);
            h.f64s(&si);
            h.f64s(&y);
            Ok(h)
        });
        run.record(format!("rfft2d_f64 {r}x{c}"), out);
    }
    for (a, b, c) in [(4, 6, 8), (8, 8, 10)] {
        let n = a * b * c;
        let out = Fft3dF32Plan::with_backend(a, b, c, run.backend).and_then(|p| {
            let (mut re, mut im) = (rng.f32s(n), rng.f32s(n));
            let mut sc = vec![0.0; p.scratch_len()];
            p.forward_in_place(&mut re, &mut im, &mut sc)?;
            p.inverse_in_place(&mut re, &mut im, &mut sc)?;
            let mut h = Fnv::new();
            h.f32s(&re);
            h.f32s(&im);
            Ok(h)
        });
        run.record(format!("fft3d_f32 {a}x{b}x{c}"), out);
        let out = Fft3dF64Plan::with_backend(a, b, c, run.backend).and_then(|p| {
            let (mut re, mut im) = (rng.f64s(n), rng.f64s(n));
            let mut sc = vec![0.0; p.scratch_len()];
            p.forward_in_place(&mut re, &mut im, &mut sc)?;
            p.inverse_in_place(&mut re, &mut im, &mut sc)?;
            let mut h = Fnv::new();
            h.f64s(&re);
            h.f64s(&im);
            Ok(h)
        });
        run.record(format!("fft3d_f64 {a}x{b}x{c}"), out);
        let out = Rfft3dF32Plan::with_backend(a, b, c, run.backend).and_then(|p| {
            let x = rng.f32s(n);
            let spec = n / c * (c / 2 + 1);
            let (mut sr, mut si) = (vec![0.0; spec], vec![0.0; spec]);
            let (mut y, mut sc) = (vec![0.0; n], vec![0.0; p.scratch_len()]);
            p.forward(&x, &mut sr, &mut si, &mut sc)?;
            p.inverse(&sr, &si, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.f32s(&sr);
            h.f32s(&si);
            h.f32s(&y);
            Ok(h)
        });
        run.record(format!("rfft3d_f32 {a}x{b}x{c}"), out);
        let out = Rfft3dF64Plan::with_backend(a, b, c, run.backend).and_then(|p| {
            let x = rng.f64s(n);
            let spec = n / c * (c / 2 + 1);
            let (mut sr, mut si) = (vec![0.0; spec], vec![0.0; spec]);
            let (mut y, mut sc) = (vec![0.0; n], vec![0.0; p.scratch_len()]);
            p.forward(&x, &mut sr, &mut si, &mut sc)?;
            p.inverse(&sr, &si, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.f64s(&sr);
            h.f64s(&si);
            h.f64s(&y);
            Ok(h)
        });
        run.record(format!("rfft3d_f64 {a}x{b}x{c}"), out);
    }
}

fn fixed_pow2(run: &mut Run, rng: &mut Rng) {
    for n in FIXED_POW2 {
        let size = FftSize::from_len(n).unwrap();
        let out = Q31FftPlan::new(size).and_then(|p| {
            let x = rng.i32s(n);
            let (mut re, mut im) = (vec![0; p.bins()], vec![0; p.bins()]);
            let words = rtfft::q31::rfft_q31_scratch_len_i32(size)
                .max(rtfft::q31::irfft_q31_scratch_len_i32(size));
            let (mut y, mut sc) = (vec![0; n], vec![0; words]);
            let exp = p.forward(&x, &mut re, &mut im, &mut sc)?;
            let sat = p.inverse(&re, &im, exp, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.i32s(&re);
            h.i32s(&im);
            h.i32s(&y);
            h.word(exp as u64);
            h.word(sat);
            // Staged steps must reproduce the monolithic transform.
            let (mut sr, mut si, mut sy) = (vec![0; p.bins()], vec![0; p.bins()], vec![0; n]);
            let mut st = Q31StepState::new();
            let mut sexp = 0;
            for s in 0..p.steps() {
                if let Some(e) = p.forward_step(s, &x, &mut sr, &mut si, &mut sc, &mut st)? {
                    sexp = e;
                }
            }
            let mut st = Q31StepState::new();
            for s in 0..p.steps() {
                if let Some(v) = p.inverse_step(s, &sr, &si, sexp, &mut sy, &mut sc, &mut st)? {
                    h.word(v);
                }
            }
            h.i32s(&sr);
            h.i32s(&si);
            h.i32s(&sy);
            h.word(sexp as u64);
            Ok(h)
        });
        run.record(format!("rfft_q31 {n}"), out);
        let out = Q15FftPlan::new(size).and_then(|p| {
            let x = rng.i16s(n);
            let (mut re, mut im) = (vec![0; p.bins()], vec![0; p.bins()]);
            let (mut y, mut sc) = (vec![0; n], vec![0; p.scratch_len()]);
            let exp = p.forward(&x, &mut re, &mut im, &mut sc)?;
            let sat = p.inverse(&re, &im, exp, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.i16s(&re);
            h.i16s(&im);
            h.i16s(&y);
            h.word(exp as u64);
            h.word(sat);
            let (mut sr, mut si, mut sy) = (vec![0; p.bins()], vec![0; p.bins()], vec![0; n]);
            let mut st = Q15StepState::new();
            let mut sexp = 0;
            let steps = p.steps();
            for s in 0..steps {
                if let Some(e) = p.forward_step(s, &x, &mut sr, &mut si, &mut sc, &mut st)? {
                    sexp = e;
                }
            }
            let mut st = Q15StepState::new();
            for s in 0..steps {
                if let Some(v) = p.inverse_step(s, &sr, &si, sexp, &mut sy, &mut sc, &mut st)? {
                    h.word(v);
                }
            }
            h.i16s(&sr);
            h.i16s(&si);
            h.i16s(&sy);
            h.word(sexp as u64);
            Ok(h)
        });
        run.record(format!("rfft_q15 {n}"), out);
    }
    for n in FIXED_CFFT {
        let out = Q31CfftPlan::new(n).and_then(|p| {
            let (xr, xi) = (rng.i32s(n), rng.i32s(n));
            let (mut yr, mut yi) = (vec![0; n], vec![0; n]);
            let (mut zr, mut zi) = (vec![0; n], vec![0; n]);
            let exp = p.forward(&xr, &xi, &mut yr, &mut yi)?;
            let sat = p.inverse(&yr, &yi, exp, &mut zr, &mut zi)?;
            let (mut pr, mut pi) = (xr.clone(), xi.clone());
            let pexp = p.forward_in_place(&mut pr, &mut pi)?;
            let psat = p.inverse_in_place(&mut pr, &mut pi, pexp)?;
            let mut h = Fnv::new();
            for v in [&yr, &yi, &zr, &zi, &pr, &pi] {
                h.i32s(v);
            }
            for w in [exp as u64, sat, pexp as u64, psat] {
                h.word(w);
            }
            Ok(h)
        });
        run.record(format!("cfft_q31 {n}"), out);
        let out = Q15CfftPlan::new(n).and_then(|p| {
            let (xr, xi) = (rng.i16s(n), rng.i16s(n));
            let (mut yr, mut yi) = (vec![0; n], vec![0; n]);
            let (mut zr, mut zi) = (vec![0; n], vec![0; n]);
            let mut sc = vec![0; p.scratch_len()];
            let exp = p.forward(&xr, &xi, &mut yr, &mut yi, &mut sc)?;
            let sat = p.inverse(&yr, &yi, exp, &mut zr, &mut zi, &mut sc)?;
            let mut h = Fnv::new();
            for v in [&yr, &yi, &zr, &zi] {
                h.i16s(v);
            }
            h.word(exp as u64);
            h.word(sat);
            Ok(h)
        });
        run.record(format!("cfft_q15 {n}"), out);
    }
}

fn fixed_mixed_bluestein(run: &mut Run, rng: &mut Rng) {
    for n in MIXED_SIZES {
        let out = Q31MixedCfftPlan::new(n).and_then(|p| {
            let (mut re, mut im) = (rng.i32s(n), rng.i32s(n));
            let mut sc = vec![0; p.scratch_len()];
            let exp = p.forward_in_place(&mut re, &mut im, &mut sc)?;
            let mut h = Fnv::new();
            h.i32s(&re);
            h.i32s(&im);
            h.word(exp as u64);
            h.word(p.inverse_in_place(&mut re, &mut im, exp, &mut sc)?);
            h.i32s(&re);
            h.i32s(&im);
            Ok(h)
        });
        run.record(format!("mixed_cfft_q31 {n}"), out);
        let out = Q15MixedCfftPlan::new(n).and_then(|p| {
            let (mut re, mut im) = (rng.i16s(n), rng.i16s(n));
            let mut sc = vec![0; p.scratch_len()];
            let exp = p.forward_in_place(&mut re, &mut im, &mut sc)?;
            let mut h = Fnv::new();
            h.i16s(&re);
            h.i16s(&im);
            h.word(exp as u64);
            h.word(p.inverse_in_place(&mut re, &mut im, exp, &mut sc)?);
            h.i16s(&re);
            h.i16s(&im);
            Ok(h)
        });
        run.record(format!("mixed_cfft_q15 {n}"), out);
        let out = Q31MixedRfftPlan::new(n).and_then(|p| {
            let x = rng.i32s(n);
            let (mut re, mut im) = (vec![0; p.bins()], vec![0; p.bins()]);
            let (mut y, mut sc) = (vec![0; n], vec![0; p.scratch_len()]);
            let exp = p.forward(&x, &mut re, &mut im, &mut sc)?;
            let sat = p.inverse(&re, &im, exp, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.i32s(&re);
            h.i32s(&im);
            h.i32s(&y);
            h.word(exp as u64);
            h.word(sat);
            Ok(h)
        });
        run.record(format!("mixed_rfft_q31 {n}"), out);
        let out = Q15MixedRfftPlan::new(n).and_then(|p| {
            let x = rng.i16s(n);
            let (mut re, mut im) = (vec![0; p.bins()], vec![0; p.bins()]);
            let (mut y, mut sc) = (vec![0; n], vec![0; p.scratch_len()]);
            let exp = p.forward(&x, &mut re, &mut im, &mut sc)?;
            let sat = p.inverse(&re, &im, exp, &mut y, &mut sc)?;
            let mut h = Fnv::new();
            h.i16s(&re);
            h.i16s(&im);
            h.i16s(&y);
            h.word(exp as u64);
            h.word(sat);
            Ok(h)
        });
        run.record(format!("mixed_rfft_q15 {n}"), out);
    }
    for n in BLUESTEIN_SIZES {
        let out = Q31BluesteinPlan::new(n).and_then(|p| {
            let mut pbuf = vec![0; p.plan_len()];
            let mut sc = vec![0; p.scratch_len()];
            p.init_plan_buf(&mut pbuf, &mut sc)?;
            let (mut re, mut im) = (rng.i32s(n), rng.i32s(n));
            let exp = p.forward_in_place(&mut re, &mut im, &pbuf, &mut sc)?;
            let mut h = Fnv::new();
            h.i32s(&pbuf);
            h.i32s(&re);
            h.i32s(&im);
            h.word(exp as u64);
            h.word(p.inverse_in_place(&mut re, &mut im, exp, &pbuf, &mut sc)?);
            h.i32s(&re);
            h.i32s(&im);
            Ok(h)
        });
        run.record(format!("bluestein_q31 {n}"), out);
        let out = Q15BluesteinPlan::new(n).and_then(|p| {
            let mut pbuf = vec![0; p.plan_len()];
            let mut sc = vec![0; p.scratch_len()];
            p.init_plan_buf(&mut pbuf, &mut sc)?;
            let (mut re, mut im) = (rng.i16s(n), rng.i16s(n));
            let exp = p.forward_in_place(&mut re, &mut im, &pbuf, &mut sc)?;
            let mut h = Fnv::new();
            h.i32s(&pbuf);
            h.i16s(&re);
            h.i16s(&im);
            h.word(exp as u64);
            h.word(p.inverse_in_place(&mut re, &mut im, exp, &pbuf, &mut sc)?);
            h.i16s(&re);
            h.i16s(&im);
            Ok(h)
        });
        run.record(format!("bluestein_q15 {n}"), out);
    }
}

fn nd_fixed(run: &mut Run, rng: &mut Rng) {
    for (r, c) in [(8, 8), (12, 10), (16, 30)] {
        let out = Q31Fft2dPlan::new(r, c).and_then(|p| {
            let (mut re, mut im) = (rng.i32s(r * c), rng.i32s(r * c));
            let (mut ex, mut sc) = (vec![0; p.exps_len()], vec![0; p.scratch_len()]);
            p.forward_in_place(&mut re, &mut im, &mut ex, &mut sc)?;
            let mut h = Fnv::new();
            h.i32s(&re);
            h.i32s(&im);
            h.i32s(&ex);
            h.word(p.inverse_in_place(&mut re, &mut im, &ex, &mut sc)?);
            h.i32s(&re);
            h.i32s(&im);
            Ok(h)
        });
        run.record(format!("fft2d_q31 {r}x{c}"), out);
        let out = Q15Fft2dPlan::new(r, c).and_then(|p| {
            let (mut re, mut im) = (rng.i16s(r * c), rng.i16s(r * c));
            let (mut ex, mut sc) = (vec![0; p.exps_len()], vec![0; p.scratch_len()]);
            p.forward_in_place(&mut re, &mut im, &mut ex, &mut sc)?;
            let mut h = Fnv::new();
            h.i16s(&re);
            h.i16s(&im);
            h.i8s(&ex);
            h.word(p.inverse_in_place(&mut re, &mut im, &ex, &mut sc)?);
            h.i16s(&re);
            h.i16s(&im);
            Ok(h)
        });
        run.record(format!("fft2d_q15 {r}x{c}"), out);
    }
    for (a, b, c) in [(4, 6, 8), (8, 8, 10)] {
        let n = a * b * c;
        let out = Q31Fft3dPlan::new(a, b, c).and_then(|p| {
            let (mut re, mut im) = (rng.i32s(n), rng.i32s(n));
            let (mut ex, mut sc) = (vec![0; p.exps_len()], vec![0; p.scratch_len()]);
            p.forward_in_place(&mut re, &mut im, &mut ex, &mut sc)?;
            let mut h = Fnv::new();
            h.i32s(&re);
            h.i32s(&im);
            h.i32s(&ex);
            h.word(p.inverse_in_place(&mut re, &mut im, &ex, &mut sc)?);
            h.i32s(&re);
            h.i32s(&im);
            Ok(h)
        });
        run.record(format!("fft3d_q31 {a}x{b}x{c}"), out);
        let out = Q15Fft3dPlan::new(a, b, c).and_then(|p| {
            let (mut re, mut im) = (rng.i16s(n), rng.i16s(n));
            let (mut ex, mut sc) = (vec![0; p.exps_len()], vec![0; p.scratch_len()]);
            p.forward_in_place(&mut re, &mut im, &mut ex, &mut sc)?;
            let mut h = Fnv::new();
            h.i16s(&re);
            h.i16s(&im);
            h.i8s(&ex);
            h.word(p.inverse_in_place(&mut re, &mut im, &ex, &mut sc)?);
            h.i16s(&re);
            h.i16s(&im);
            Ok(h)
        });
        run.record(format!("fft3d_q15 {a}x{b}x{c}"), out);
    }
}

fn snapshot(backend: Backend, with_fixed: bool) -> Vec<String> {
    let mut run = Run {
        backend,
        lines: Vec::new(),
    };
    let mut rng = Rng(0x5EED_0006_0F2F_F7F7);
    rfft_f32(&mut run, &mut rng);
    rfft_f64(&mut run, &mut rng);
    cfft_float(&mut run, &mut rng);
    mixed_rfft_float(&mut run, &mut rng);
    bluestein_float(&mut run, &mut rng);
    nd_float(&mut run, &mut rng);
    if with_fixed {
        fixed_pow2(&mut run, &mut rng);
        fixed_mixed_bluestein(&mut run, &mut rng);
        nd_fixed(&mut run, &mut rng);
    }
    run.lines
}

/// Cases whose bits cannot depend on the build host: all fixed point, and `f32` on
/// `Backend::scalar()`. `f64` uses the two-table twiddles `build.rs` computes with the host's
/// libm `cos`/`sin` (glibc, macOS and Windows differ from Android in the last bit), and 2D plans
/// always run the native backend; both are diffed base vs head on each runner by CI.
fn host_independent(line: &str) -> bool {
    let family = line.split(' ').next().unwrap_or("");
    !(family.contains("_f64") || family.starts_with("fft2d_f") || family.starts_with("rfft2d_f"))
}

#[test]
fn bit_parity_against_b888343() {
    let native = std::env::var("SM_PARITY_BACKEND").is_ok_and(|v| v == "auto");
    let lines = if native {
        snapshot(Backend::auto(), true)
    } else {
        snapshot(Backend::scalar(), true)
    };
    if let Ok(path) = std::env::var("SM_PARITY_OUT") {
        std::fs::write(&path, lines.join("\n") + "\n").expect("write SM_PARITY_OUT");
    }
    if native {
        return; // native SIMD hashes are compared base vs head on the same runner by CI
    }
    let golden: Vec<&str> = GOLDEN.lines().filter(|l| !l.starts_with('#')).collect();
    let lines: Vec<String> = lines.into_iter().filter(|l| host_independent(l)).collect();
    assert_eq!(
        golden.len(),
        lines.len(),
        "case count differs from the b888343 snapshot"
    );
    let diffs: Vec<String> = golden
        .iter()
        .zip(&lines)
        .filter(|(g, l)| *g != l)
        .map(|(g, l)| format!("  b888343: {g}\n  now:     {l}"))
        .collect();
    assert!(
        diffs.is_empty(),
        "{} case(s) differ from b888343:\n{}",
        diffs.len(),
        diffs.join("\n")
    );
}
