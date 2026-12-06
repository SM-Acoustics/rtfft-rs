// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Coherent two-tone spectrum and residual noise floor (`f64`, `Q1.31`, `f32`, `Q1.15`).
//!
//! Signal: `-1 dBFS` at bin `137` + `-60 dBFS` at bin `409`, `N = 2048`, rectangular window
//! (coherent, so no leakage). Each format is compared against a direct `f64` DFT of *its own*
//! quantized input (Neumaier-compensated sums, exact `(i * k) mod N` twiddle index), isolating the
//! transform error from input quantization. Amplitude spectrum `2 |X[k]| / N` in dBFS.

use crate::harness::Elem;
use rtfft::{Backend, FftSize, Q15FftPlan, Q31FftPlan, RtFftF64Plan, RtFftPlan};
use std::f64::consts::PI;
use std::fmt::Write as _;

const N: usize = 2048;
const BINS: usize = N / 2 + 1;
const K1: usize = 137;
const K2: usize = 409;
/// Floor for `log10` of exact zeros (`-400 dBFS`), below any physical residual.
const DB_FLOOR: f64 = 1e-20;

/// Neumaier-compensated accumulator.
#[derive(Default)]
struct Neumaier {
    sum: f64,
    c: f64,
}

impl Neumaier {
    fn add(&mut self, v: f64) {
        let t = self.sum + v;
        self.c += if self.sum.abs() >= v.abs() {
            (self.sum - t) + v
        } else {
            (v - t) + self.sum
        };
        self.sum = t;
    }
    fn get(&self) -> f64 {
        self.sum + self.c
    }
}

/// Direct real-input DFT, bins `0..=N/2`.
fn oracle(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (cos, sin): (Vec<f64>, Vec<f64>) = (0..N)
        .map(|j| {
            let a = 2.0 * PI * j as f64 / N as f64;
            (a.cos(), a.sin())
        })
        .unzip();
    (0..BINS)
        .map(|k| {
            let (mut re, mut im) = (Neumaier::default(), Neumaier::default());
            for (i, &v) in x.iter().enumerate() {
                let j = (i * k) % N;
                re.add(v * cos[j]);
                im.add(-v * sin[j]);
            }
            (re.get(), im.get())
        })
        .unzip()
}

fn dbfs(re: f64, im: f64) -> f64 {
    20.0 * (re.hypot(im) * 2.0 / N as f64).max(DB_FLOOR).log10()
}

/// Spectrum of one format: `(mag_dbfs, err_dbfs)` per bin.
fn columns(x: &[f64], re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (ore, oim) = oracle(x);
    (0..BINS)
        .map(|k| (dbfs(re[k], im[k]), dbfs(re[k] - ore[k], im[k] - oim[k])))
        .unzip()
}

fn quantize<T: Elem>(x: &[f64]) -> (Vec<T>, Vec<f64>) {
    let q: Vec<T> = x.iter().map(|&v| T::from_f64(v)).collect();
    let back = q.iter().map(|v| v.to_f64()).collect();
    (q, back)
}

/// Writes `bin,freq_norm,{f64,q31,f32,q15}_mag_dbfs,{...}_err_dbfs` and returns RMS error floors.
pub fn export(path: &str) -> Result<String, String> {
    let size = FftSize::N2048;
    let a1 = 10f64.powf(-1.0 / 20.0);
    let a2 = 10f64.powf(-60.0 / 20.0);
    // Exact phase index `(k * i) mod N` keeps the f64 tone generation at full precision.
    let phase = |k: usize, i: usize| 2.0 * PI * ((k * i) % N) as f64 / N as f64;
    let x: Vec<f64> = (0..N)
        .map(|i| a1 * phase(K1, i).sin() + a2 * phase(K2, i).sin())
        .collect();
    let e = |e: rtfft::FftError| format!("{e:?}");

    let p64 = RtFftF64Plan::new(N).map_err(e)?;
    let (mut r64, mut i64v, mut s64) = (
        vec![0.0; BINS],
        vec![0.0; BINS],
        vec![0.0; p64.scratch_len()],
    );
    p64.forward(&x, &mut r64, &mut i64v, &mut s64).map_err(e)?;
    let c64 = columns(&x, &r64, &i64v);

    let (x32, x32b) = quantize::<f32>(&x);
    let p32 = RtFftPlan::with_backend(size, Backend::auto());
    let (mut r32, mut i32v, mut s32) = (
        vec![0.0f32; BINS],
        vec![0.0f32; BINS],
        vec![0.0f32; p32.scratch_len()],
    );
    p32.forward(&x32, &mut r32, &mut i32v, &mut s32)
        .map_err(e)?;
    let up = |v: &[f32]| v.iter().map(|&s| f64::from(s)).collect::<Vec<_>>();
    let c32 = columns(&x32b, &up(&r32), &up(&i32v));

    let (xq31, xq31b) = quantize::<i32>(&x);
    let pq31 = Q31FftPlan::new(size).map_err(e)?;
    let (mut rq, mut iq, mut sq) = (
        vec![0i32; BINS],
        vec![0i32; BINS],
        vec![0i32; pq31.forward_scratch_len()],
    );
    let ex = pq31.forward(&xq31, &mut rq, &mut iq, &mut sq).map_err(e)?;
    let s = 2f64.powi(ex);
    let deq = |v: &[i32]| v.iter().map(|&q| q.to_f64() * s).collect::<Vec<_>>();
    let cq31 = columns(&xq31b, &deq(&rq), &deq(&iq));

    let (xq15, xq15b) = quantize::<i16>(&x);
    let pq15 = Q15FftPlan::new(size).map_err(e)?;
    let (mut rh, mut ih, mut sh) = (
        vec![0i16; BINS],
        vec![0i16; BINS],
        vec![0i32; pq15.scratch_len()],
    );
    let eh = pq15.forward(&xq15, &mut rh, &mut ih, &mut sh).map_err(e)?;
    let sh2 = 2f64.powi(i32::from(eh));
    let deh = |v: &[i16]| v.iter().map(|&q| q.to_f64() * sh2).collect::<Vec<_>>();
    let cq15 = columns(&xq15b, &deh(&rh), &deh(&ih));

    let mut csv = String::from(
        "bin,freq_norm,f64_mag_dbfs,q31_mag_dbfs,f32_mag_dbfs,q15_mag_dbfs,\
         f64_err_dbfs,q31_err_dbfs,f32_err_dbfs,q15_err_dbfs\n",
    );
    let cols = [&c64, &cq31, &c32, &cq15];
    for k in 0..BINS {
        let _ = write!(csv, "{k},{:.9}", k as f64 / N as f64);
        for c in cols {
            let _ = write!(csv, ",{:.4}", c.0[k]);
        }
        for c in cols {
            let _ = write!(csv, ",{:.4}", c.1[k]);
        }
        csv.push('\n');
    }
    std::fs::write(path, csv).map_err(|e| format!("{path}: {e}"))?;
    let rms_db = |c: &(Vec<f64>, Vec<f64>)| {
        let p: f64 = c.1.iter().map(|d| 10f64.powf(d / 10.0)).sum::<f64>() / BINS as f64;
        10.0 * p.log10()
    };
    Ok(format!(
        "RMS residual floor (dBFS): f64 {:.2}, q31 {:.2}, f32 {:.2}, q15 {:.2}",
        rms_db(&c64),
        rms_db(&cq31),
        rms_db(&c32),
        rms_db(&cq15)
    ))
}
