// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Structured CSV exporter for `rtfft-bench` (`bench_results.csv` + `spectrum_noise_floor.csv`).
//!
//! Feeds `scripts/plot_bench.py` and `.github/workflows/bench-artifacts.yml` under the exact
//! unified roundtrip contract (`forward RFFT + normalized 1/N inverse C2R`, SNR verified).

use realfft::{RealFftPlanner, num_complex::Complex};
use rtfft::q31::{Q31FftPlan, f64_to_q31, q31_to_f64};
use rtfft::{Backend, FftSize, RtFftPlan};
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use zldsp_fft::Rfft as ZlRfft;

const Q31_SIZES: [FftSize; 6] = [
    FftSize::N64,
    FftSize::N128,
    FftSize::N256,
    FftSize::N512,
    FftSize::N1024,
    FftSize::N2048,
];

struct CliArgs {
    rounds: usize,
    bench_csv: String,
    spectrum_csv: String,
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = std::env::args().collect();
    let mut rounds = 21usize;
    let mut bench_csv = String::from("target/bench_results.csv");
    let mut spectrum_csv = String::from("target/spectrum_noise_floor.csv");
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--rounds" && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse::<usize>() {
                rounds = v.max(1);
            }
            i += 2;
        } else if args[i] == "--bench-csv" && i + 1 < args.len() {
            bench_csv = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--spectrum-csv" && i + 1 < args.len() {
            spectrum_csv = args[i + 1].clone();
            i += 2;
        } else {
            i += 1;
        }
    }
    CliArgs {
        rounds,
        bench_csv,
        spectrum_csv,
    }
}

fn host_cpu() -> String {
    fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name") || l.starts_with("Hardware"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().replace(',', ";"))
        })
        .or_else(|| {
            std::env::var("PROCESSOR_IDENTIFIER")
                .ok()
                .map(|v| v.replace(',', ";"))
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn make_signal(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        })
        .collect()
}

fn make_q31_signal(len: usize, seed: u64) -> Vec<i32> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let f = ((s >> 11) as f64 / (1u64 << 53) as f64) * 1.8 - 0.9;
            f64_to_q31(f)
        })
        .collect()
}

fn roundtrip_snr_f32(expected: &[f32], got: &[f32]) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for (&a, &b) in expected.iter().zip(got.iter()) {
        let (da, db) = (f64::from(a), f64::from(b));
        sig += da * da;
        err += (db - da) * (db - da);
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

fn roundtrip_snr_q31(expected: &[i32], got: &[i32]) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for (&a, &b) in expected.iter().zip(got.iter()) {
        let (da, db) = (q31_to_f64(a), q31_to_f64(b));
        sig += da * da;
        err += (db - da) * (db - da);
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

fn median_of_batches(calls: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut batches = [0.0f64; 15];
    for slot in &mut batches {
        let t0 = Instant::now();
        for _ in 0..calls {
            f();
        }
        *slot = t0.elapsed().as_nanos() as f64 / calls as f64;
    }
    batches.sort_by(f64::total_cmp);
    batches[batches.len() / 2]
}

trait BenchCase {
    fn label(&self) -> &'static str;
    fn verify(&mut self, x: &[f32]) -> f64;
    fn run_round(&mut self, x: &[f32], calls: usize) -> f64;
}

struct RtPlanBench {
    name: &'static str,
    plan: RtFftPlan,
    re: Vec<f32>,
    im: Vec<f32>,
    out: Vec<f32>,
    scratch: Vec<f32>,
}

impl RtPlanBench {
    fn new(name: &'static str, size: FftSize, backend: Backend) -> Self {
        let plan = RtFftPlan::new(size, backend);
        Self {
            name,
            re: vec![0.0; plan.bins()],
            im: vec![0.0; plan.bins()],
            out: vec![0.0; plan.len()],
            scratch: vec![0.0; plan.scratch_len()],
            plan,
        }
    }
}

impl BenchCase for RtPlanBench {
    fn label(&self) -> &'static str {
        self.name
    }

    fn verify(&mut self, x: &[f32]) -> f64 {
        self.plan
            .forward(x, &mut self.re, &mut self.im, &mut self.scratch)
            .unwrap();
        self.plan
            .inverse(&self.re, &self.im, &mut self.out, &mut self.scratch)
            .unwrap();
        roundtrip_snr_f32(x, &self.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> f64 {
        let fwd = median_of_batches(calls, || {
            self.plan
                .forward(black_box(x), &mut self.re, &mut self.im, &mut self.scratch)
                .unwrap();
            black_box(&self.re);
        });
        let inv = median_of_batches(calls, || {
            self.plan
                .inverse(
                    black_box(&self.re),
                    black_box(&self.im),
                    &mut self.out,
                    &mut self.scratch,
                )
                .unwrap();
            black_box(&self.out);
        });
        fwd + inv
    }
}

struct ZldspBench {
    rfft: ZlRfft<f32>,
    inv_scale: f32,
    re: Vec<f32>,
    im: Vec<f32>,
    out: Vec<f32>,
}

impl ZldspBench {
    fn new(size: FftSize) -> Self {
        let rfft = ZlRfft::<f32>::new(size.log2() as usize);
        let bins = rfft.spectrum_size();
        Self {
            rfft,
            inv_scale: 2.0 / (size.len() as f32),
            re: vec![0.0; bins],
            im: vec![0.0; bins],
            out: vec![0.0; size.len()],
        }
    }
}

impl BenchCase for ZldspBench {
    fn label(&self) -> &'static str {
        "zldsp-fft (SoA+1/N)"
    }

    fn verify(&mut self, x: &[f32]) -> f64 {
        self.rfft.forward_soa(x, &mut self.re, &mut self.im);
        self.rfft.backward_soa(&self.re, &self.im, &mut self.out);
        for v in &mut self.out {
            *v *= self.inv_scale;
        }
        roundtrip_snr_f32(x, &self.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> f64 {
        let fwd = median_of_batches(calls, || {
            self.rfft
                .forward_soa(black_box(x), &mut self.re, &mut self.im);
            black_box(&self.re);
        });
        let inv = median_of_batches(calls, || {
            self.rfft
                .backward_soa(black_box(&self.re), black_box(&self.im), &mut self.out);
            for v in &mut self.out {
                *v *= self.inv_scale;
            }
            black_box(&self.out);
        });
        fwd + inv
    }
}

struct RealfftBench {
    fwd: Arc<dyn realfft::RealToComplex<f32>>,
    inv: Arc<dyn realfft::ComplexToReal<f32>>,
    inv_scale: f32,
    in_work: Vec<f32>,
    spec: Vec<Complex<f32>>,
    spec_work: Vec<Complex<f32>>,
    out: Vec<f32>,
    fwd_scratch: Vec<Complex<f32>>,
    inv_scratch: Vec<Complex<f32>>,
}

impl RealfftBench {
    fn new(size: FftSize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(size.len());
        let inv = planner.plan_fft_inverse(size.len());
        let fwd_scratch = fwd.make_scratch_vec();
        let inv_scratch = inv.make_scratch_vec();
        Self {
            fwd,
            inv,
            inv_scale: 1.0 / (size.len() as f32),
            in_work: vec![0.0; size.len()],
            spec: vec![Complex::default(); size.bins()],
            spec_work: vec![Complex::default(); size.bins()],
            out: vec![0.0; size.len()],
            fwd_scratch,
            inv_scratch,
        }
    }
}

impl BenchCase for RealfftBench {
    fn label(&self) -> &'static str {
        "realfft (AoS+1/N)"
    }

    fn verify(&mut self, x: &[f32]) -> f64 {
        self.in_work.copy_from_slice(x);
        self.fwd
            .process_with_scratch(&mut self.in_work, &mut self.spec, &mut self.fwd_scratch)
            .unwrap();
        self.spec_work.copy_from_slice(&self.spec);
        self.inv
            .process_with_scratch(&mut self.spec_work, &mut self.out, &mut self.inv_scratch)
            .unwrap();
        for v in &mut self.out {
            *v *= self.inv_scale;
        }
        roundtrip_snr_f32(x, &self.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> f64 {
        let fwd = median_of_batches(calls, || {
            self.in_work.copy_from_slice(black_box(x));
            self.fwd
                .process_with_scratch(&mut self.in_work, &mut self.spec, &mut self.fwd_scratch)
                .unwrap();
            black_box(&self.spec);
        });
        let inv = median_of_batches(calls, || {
            self.spec_work.copy_from_slice(black_box(&self.spec));
            self.inv
                .process_with_scratch(&mut self.spec_work, &mut self.out, &mut self.inv_scratch)
                .unwrap();
            for v in &mut self.out {
                *v *= self.inv_scale;
            }
            black_box(&self.out);
        });
        fwd + inv
    }
}

fn summarize(samples: &mut [f64], n: usize) -> (f64, f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    let min_ns = samples[0];
    let med_ns = samples[samples.len() / 2];
    let p95_idx = ((samples.len() - 1) * 95) / 100;
    let p95_ns = samples[p95_idx];
    // Standard FFTW convention: 2.5 * N * log2(N) per real FFT -> 5.0 * N * log2(N) roundtrip.
    let flops = 5.0 * (n as f64) * (n as f64).log2();
    let gflops = flops / min_ns;
    (min_ns, med_ns, p95_ns, gflops)
}

fn write_parent_dir(path: &str) {
    if let Some(parent) = Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).expect("failed to create output directory");
    }
}

fn export_spectrum_noise_floor(path: &str) {
    let size = FftSize::N2048;
    let n = size.len();
    let bins = size.bins();
    let k1 = 137usize;
    let k2 = 409usize;
    let amp1 = 0.891_250_938_133_745_6f64; // -1 dBFS
    let amp2 = 0.001f64; // -60 dBFS

    let x_f64: Vec<f64> = (0..n)
        .map(|i| {
            let t = 2.0 * PI * (i as f64) / (n as f64);
            amp1 * (k1 as f64 * t).sin() + amp2 * (k2 as f64 * t).sin()
        })
        .collect();
    let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
    let x_q31: Vec<i32> = x_f64.iter().map(|&v| f64_to_q31(v)).collect();

    let plan_f32 = RtFftPlan::new(size, Backend::auto());
    let (mut f32_re, mut f32_im, mut sc_f32) = (
        vec![0.0f32; bins],
        vec![0.0f32; bins],
        vec![0.0f32; plan_f32.scratch_len()],
    );
    plan_f32
        .forward(&x_f32, &mut f32_re, &mut f32_im, &mut sc_f32)
        .unwrap();

    let plan_q31 = Q31FftPlan::new(size).unwrap();
    let (mut q31_re, mut q31_im, mut sc_q31) = (
        vec![0i32; bins],
        vec![0i32; bins],
        vec![0i32; plan_q31.forward_scratch_len()],
    );
    let exp = plan_q31
        .forward(&x_q31, &mut q31_re, &mut q31_im, &mut sc_q31)
        .unwrap();
    let q31_scale = 2.0f64.powi(exp) / 2_147_483_648.0;
    let norm = 2.0 / (n as f64);

    let mut csv =
        String::from("bin,freq_norm,f32_mag_dbfs,q31_mag_dbfs,f32_err_dbfs,q31_err_dbfs\n");
    for k in 0..bins {
        let mut ref_re = 0.0f64;
        let mut ref_im = 0.0f64;
        let w = -2.0 * PI * (k as f64) / (n as f64);
        for (i, &xv) in x_f64.iter().enumerate() {
            let a = w * (i as f64);
            ref_re += xv * a.cos();
            ref_im += xv * a.sin();
        }
        let (r32, i32v) = (f64::from(f32_re[k]), f64::from(f32_im[k]));
        let (rq, iq) = (f64::from(q31_re[k]) * q31_scale, f64::from(q31_im[k]) * q31_scale);
        let to_db = |re: f64, im: f64| -> f64 {
            let m = (re.hypot(im) * norm).max(1e-12);
            20.0 * m.log10()
        };
        let _ = writeln!(
            csv,
            "{k},{:.6},{:.3},{:.3},{:.3},{:.3}",
            (k as f64) / (n as f64),
            to_db(r32, i32v),
            to_db(rq, iq),
            to_db(r32 - ref_re, i32v - ref_im),
            to_db(rq - ref_re, iq - ref_im),
        );
    }
    write_parent_dir(path);
    fs::write(path, csv).expect("failed to write spectrum CSV");
}

fn main() {
    let cli = parse_args();
    let arch = std::env::consts::ARCH;
    let cpu = host_cpu();
    let auto = Backend::auto();

    let mut csv =
        String::from("engine,domain,arch,cpu,n,min_ns,median_ns,p95_ns,gflops,snr_db\n");

    for size in FftSize::ALL {
        let n = size.len();
        let x = make_signal(n, 0x5EED ^ (n as u64));
        let calls = (65_536 / n).max(2);
        let mut cases: Vec<Box<dyn BenchCase>> = vec![
            Box::new(RtPlanBench::new("RtFftPlan (auto)", size, auto)),
            Box::new(RtPlanBench::new("RtFftPlan (scalar)", size, Backend::scalar())),
            Box::new(ZldspBench::new(size)),
            Box::new(RealfftBench::new(size)),
        ];
        let snrs: Vec<f64> = cases
            .iter_mut()
            .map(|c| {
                let s = c.verify(&x);
                assert!(s > 100.0, "{} N={n}: SNR too low ({s:.1} dB)", c.label());
                s
            })
            .collect();

        let k_len = cases.len();
        let mut runs: Vec<Vec<f64>> = vec![Vec::with_capacity(cli.rounds); k_len];
        for r in 0..cli.rounds {
            for off in 0..k_len {
                let idx = (r + off) % k_len;
                runs[idx].push(cases[idx].run_round(&x, calls));
            }
        }
        for (idx, c) in cases.iter().enumerate() {
            let (min_ns, med_ns, p95_ns, gflops) = summarize(&mut runs[idx], n);
            let _ = writeln!(
                csv,
                "{},f32,{arch},{cpu},{n},{min_ns:.2},{med_ns:.2},{p95_ns:.2},{gflops:.3},{:.2}",
                c.label(),
                snrs[idx]
            );
        }
    }

    for size in Q31_SIZES {
        let plan = Q31FftPlan::new(size).unwrap();
        let n = plan.len();
        let x = make_q31_signal(n, 0x5EED_0031 ^ (n as u64));
        let (mut re, mut im, mut out, mut sc) = (
            vec![0i32; plan.bins()],
            vec![0i32; plan.bins()],
            vec![0i32; n],
            vec![0i32; plan.inverse_scratch_len()],
        );
        let exp = plan.forward(&x, &mut re, &mut im, &mut sc).unwrap();
        let sats = plan.inverse(&re, &im, exp, &mut out, &mut sc).unwrap();
        assert_eq!(sats, 0, "N={n}: unexpected Q31 saturation");
        let snr = roundtrip_snr_q31(&x, &out);
        assert!(snr > 140.0, "N={n}: Q31 SNR too low ({snr:.2} dB)");
        let calls = (16_384 / n).max(2);
        let mut runs = Vec::with_capacity(cli.rounds);
        for _ in 0..cli.rounds {
            let fwd = median_of_batches(calls, || {
                let e = plan.forward(black_box(&x), &mut re, &mut im, &mut sc).unwrap();
                black_box(e);
            });
            let inv = median_of_batches(calls, || {
                let s = plan
                    .inverse(black_box(&re), black_box(&im), exp, &mut out, &mut sc)
                    .unwrap();
                black_box(s);
            });
            runs.push(fwd + inv);
        }
        let (min_ns, med_ns, p95_ns, gflops) = summarize(&mut runs, n);
        let _ = writeln!(
            csv,
            "Q31FftPlan (BFP-32),q31,{arch},{cpu},{n},{min_ns:.2},{med_ns:.2},{p95_ns:.2},{gflops:.3},{snr:.2}"
        );
    }

    write_parent_dir(&cli.bench_csv);
    fs::write(&cli.bench_csv, csv).expect("failed to write bench CSV");
    export_spectrum_noise_floor(&cli.spectrum_csv);
    println!(
        "Exported {} and {}",
        cli.bench_csv, cli.spectrum_csv
    );
}
