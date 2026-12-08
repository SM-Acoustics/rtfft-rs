// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Coherent two-tone spectrum and residual noise floor (`f64`, `Q1.31`, `f32`, `Q1.15`).
//!
//! Signal: `-1 dBFS` at bin `137` + `-60 dBFS` at bin `409`, `N = 2048`, rectangular window
//! (coherent, so no leakage). Amplitude spectrum `2 |X[k]| / N` in dBFS.
//!
//! The residual is *not* computed here: an `f64` reference DFT has rounding of the same order as
//! the `f64` FFT under test. This module exports exact data instead (each format's own quantized
//! input in `<stem>_input.csv`, and its raw spectrum `X_impl` in `{fmt}_re` / `{fmt}_im`, printed
//! with the shortest round-trip representation, so both are bit-exact in `f64`).
//! `scripts/gen_f64_golden.py --spectrum <csv>` then computes `X_ref` with `mpmath` at
//! `mp.dps = 50` (~166 bits), forms `|X_impl - X_ref|` in that precision, and writes the
//! `{fmt}_err_dbfs` columns.

use crate::harness::Elem;
use rtfft::{Backend, FftSize, Q15FftPlan, Q31FftPlan, RtFftF64Plan, RtFftPlan};
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::path::Path;

const N: usize = 2048;
const BINS: usize = N / 2 + 1;
const K1: usize = 137;
const K2: usize = 409;
/// Floor for `log10` of exact zeros (`-400 dBFS`), below any physical residual.
const DB_FLOOR: f64 = 1e-20;

fn dbfs(re: f64, im: f64) -> f64 {
    20.0 * (re.hypot(im) * 2.0 / N as f64).max(DB_FLOOR).log10()
}

/// One format: its quantized input (exact in `f64`) and its raw spectrum.
struct Format {
    input: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
}

fn quantize<T: Elem>(x: &[f64]) -> (Vec<T>, Vec<f64>) {
    let q: Vec<T> = x.iter().map(|&v| T::from_f64(v)).collect();
    let back = q.iter().map(|v| v.to_f64()).collect();
    (q, back)
}

/// Writes `bin,freq_norm,{f64,q31,f32,q15}_mag_dbfs,{fmt}_re,{fmt}_im` and `<stem>_input.csv`.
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
    let c64 = Format {
        input: x.clone(),
        re: r64,
        im: i64v,
    };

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
    let c32 = Format {
        input: x32b,
        re: up(&r32),
        im: up(&i32v),
    };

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
    let cq31 = Format {
        input: xq31b,
        re: deq(&rq),
        im: deq(&iq),
    };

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
    let cq15 = Format {
        input: xq15b,
        re: deh(&rh),
        im: deh(&ih),
    };

    let cols = [&c64, &cq31, &c32, &cq15];
    let mut csv = String::from(
        "bin,freq_norm,f64_mag_dbfs,q31_mag_dbfs,f32_mag_dbfs,q15_mag_dbfs,\
         f64_re,f64_im,q31_re,q31_im,f32_re,f32_im,q15_re,q15_im\n",
    );
    for k in 0..BINS {
        let _ = write!(csv, "{k},{:.9}", k as f64 / N as f64);
        for c in cols {
            let _ = write!(csv, ",{:.4}", dbfs(c.re[k], c.im[k]));
        }
        for c in cols {
            let _ = write!(csv, ",{:e},{:e}", c.re[k], c.im[k]);
        }
        csv.push('\n');
    }
    let mut inp = String::from("i,f64,q31,f32,q15\n");
    for i in 0..N {
        let _ = write!(inp, "{i}");
        for c in cols {
            let _ = write!(inp, ",{:e}", c.input[i]);
        }
        inp.push('\n');
    }
    let input_path = Path::new(path).with_file_name(format!(
        "{}_input.csv",
        Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("spectrum")
    ));
    std::fs::write(path, csv).map_err(|e| format!("{path}: {e}"))?;
    std::fs::write(&input_path, inp).map_err(|e| format!("{}: {e}", input_path.display()))?;
    Ok(format!(
        "wrote {path} and {}; run `python3 scripts/gen_f64_golden.py --spectrum {path}` for the \
         mpmath (mp.dps = 50) residual columns",
        input_path.display()
    ))
}
