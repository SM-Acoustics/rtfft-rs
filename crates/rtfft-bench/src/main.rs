// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Reproducible multi-library real FFT benchmark (`N = 64 ..= 16384`) under a unified contract:
//! forward RFFT + normalized `1 / N` inverse C2R returning time-domain `y ~= x`.

use realfft::{RealFftPlanner, num_complex::Complex};
use rtfft::{Backend, FftSize, MicroFft, RtFftPlan};
use std::hint::black_box;
use std::time::Instant;
use zldsp_fft::Rfft as ZlRfft;

#[derive(Clone, Copy)]
struct Sample {
    fwd_ns: f64,
    inv_ns: f64,
}

trait BenchCase {
    fn label(&self) -> &'static str;
    fn run_round(&mut self, x: &[f32], calls: usize) -> Sample;
    fn verify(&mut self, x: &[f32]) -> f64;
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

fn roundtrip_snr(expected: &[f32], got: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&a, &b) in expected.iter().zip(got.iter()) {
        let da = f64::from(a);
        let db = f64::from(b);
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
        let plan = RtFftPlan::with_backend(size, backend);
        Self {
            name,
            plan,
            re: vec![0.0; plan.bins()],
            im: vec![0.0; plan.bins()],
            out: vec![0.0; plan.len()],
            scratch: vec![0.0; plan.scratch_len()],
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
        roundtrip_snr(x, &self.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> Sample {
        let fwd_ns = median_of_batches(calls, || {
            self.plan
                .forward(black_box(x), &mut self.re, &mut self.im, &mut self.scratch)
                .unwrap();
            black_box(&self.re);
        });
        let inv_ns = median_of_batches(calls, || {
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
        Sample { fwd_ns, inv_ns }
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
        let order = size.log2() as usize;
        let rfft = ZlRfft::<f32>::new(order);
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
        roundtrip_snr(x, &self.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> Sample {
        let fwd_ns = median_of_batches(calls, || {
            self.rfft
                .forward_soa(black_box(x), &mut self.re, &mut self.im);
            black_box(&self.re);
        });
        let inv_ns = median_of_batches(calls, || {
            self.rfft
                .backward_soa(black_box(&self.re), black_box(&self.im), &mut self.out);
            for v in &mut self.out {
                *v *= self.inv_scale;
            }
            black_box(&self.out);
        });
        Sample { fwd_ns, inv_ns }
    }
}

struct RealfftBench {
    fwd: std::sync::Arc<dyn realfft::RealToComplex<f32>>,
    inv: std::sync::Arc<dyn realfft::ComplexToReal<f32>>,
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
        roundtrip_snr(x, &self.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> Sample {
        let fwd_ns = median_of_batches(calls, || {
            self.in_work.copy_from_slice(black_box(x));
            self.fwd
                .process_with_scratch(&mut self.in_work, &mut self.spec, &mut self.fwd_scratch)
                .unwrap();
            black_box(&self.spec);
        });
        let inv_ns = median_of_batches(calls, || {
            self.spec_work.copy_from_slice(black_box(&self.spec));
            self.inv
                .process_with_scratch(&mut self.spec_work, &mut self.out, &mut self.inv_scratch)
                .unwrap();
            for v in &mut self.out {
                *v *= self.inv_scale;
            }
            black_box(&self.out);
        });
        Sample { fwd_ns, inv_ns }
    }
}

struct MicrofftBench {
    engine: MicroFft,
    size: FftSize,
    re: Vec<f32>,
    im: Vec<f32>,
    out: Vec<f32>,
    scratch: Vec<f32>,
}

impl MicrofftBench {
    fn new(size: FftSize) -> Self {
        let engine = MicroFft::new();
        Self {
            engine,
            size,
            re: vec![0.0; size.bins()],
            im: vec![0.0; size.bins()],
            out: vec![0.0; size.len()],
            scratch: vec![0.0; engine.scratch_len(size)],
        }
    }
}

impl BenchCase for MicrofftBench {
    fn label(&self) -> &'static str {
        "microfft (SoA+1/N)"
    }

    fn verify(&mut self, x: &[f32]) -> f64 {
        self.engine
            .forward(self.size, x, &mut self.re, &mut self.im, &mut self.scratch)
            .unwrap();
        self.engine
            .inverse(
                self.size,
                &self.re,
                &self.im,
                &mut self.out,
                &mut self.scratch,
            )
            .unwrap();
        roundtrip_snr(x, &self.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> Sample {
        let fwd_ns = median_of_batches(calls, || {
            self.engine
                .forward(
                    self.size,
                    black_box(x),
                    &mut self.re,
                    &mut self.im,
                    &mut self.scratch,
                )
                .unwrap();
            black_box(&self.re);
        });
        let inv_ns = median_of_batches(calls, || {
            self.engine
                .inverse(
                    self.size,
                    black_box(&self.re),
                    black_box(&self.im),
                    &mut self.out,
                    &mut self.scratch,
                )
                .unwrap();
            black_box(&self.out);
        });
        Sample { fwd_ns, inv_ns }
    }
}

fn host_cpu() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name") || l.starts_with("Hardware"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        })
        .or_else(|| std::env::var("PROCESSOR_IDENTIFIER").ok())
        .unwrap_or_else(|| "unknown".to_string())
}

fn parse_rounds() -> usize {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--rounds"
            && i + 1 < args.len()
            && let Ok(v) = args[i + 1].parse::<usize>()
        {
            return v.max(1);
        }
        i += 1;
    }
    15
}

fn main() {
    let rounds = parse_rounds();
    let auto = Backend::auto();
    let zl_level = zldsp_fft::detect_level();
    println!(
        "arch={} cpu=\"{}\" rtfft_backend={} zldsp_level={:?} rounds={} rom={}B",
        std::env::consts::ARCH,
        host_cpu(),
        auto.name(),
        zl_level,
        rounds,
        rtfft::RtFft::rom_bytes()
    );

    let cases_sample: Vec<Box<dyn BenchCase>> = build_cases(FftSize::N64, auto);
    let headers: Vec<&'static str> = cases_sample.iter().map(|c| c.label()).collect();
    print!("| N |");
    for h in &headers {
        print!(" {h} min / med (ns) |");
    }
    println!();
    print!("|---:|");
    for _ in &headers {
        print!("---:|");
    }
    println!();

    for size in FftSize::ALL {
        let n = size.len();
        let x = make_signal(n, 0x5EED ^ (n as u64));
        let calls = (65_536 / n).max(2);
        let mut cases = build_cases(size, auto);
        for c in &mut cases {
            let snr = c.verify(&x);
            assert!(
                snr > 100.0,
                "{} N={n}: roundtrip SNR too low ({snr:.1} dB)",
                c.label()
            );
        }

        let k_len = cases.len();
        let mut results: Vec<Vec<Sample>> = vec![Vec::with_capacity(rounds); k_len];
        for r in 0..rounds {
            for off in 0..k_len {
                let idx = (r + off) % k_len;
                let s = cases[idx].run_round(&x, calls);
                results[idx].push(s);
            }
        }

        print!("| {n} |");
        for res in &results {
            let mut totals: Vec<f64> = res.iter().map(|s| s.fwd_ns + s.inv_ns).collect();
            totals.sort_by(f64::total_cmp);
            let min_t = totals[0];
            let med_t = totals[totals.len() / 2];
            print!(" {min_t:.1} / {med_t:.1} |");
        }
        println!();
    }
}

fn build_cases(size: FftSize, auto: Backend) -> Vec<Box<dyn BenchCase>> {
    let mut v: Vec<Box<dyn BenchCase>> =
        vec![Box::new(RtPlanBench::new("RtFftPlan (auto)", size, auto))];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Ok(sse42) = Backend::try_sse4_2() {
        v.push(Box::new(RtPlanBench::new(
            "RtFftPlan (SSE4.2)",
            size,
            sse42,
        )));
    }
    v.push(Box::new(ZldspBench::new(size)));
    v.push(Box::new(RealfftBench::new(size)));
    v.push(Box::new(RtPlanBench::new(
        "RtFftPlan (scalar)",
        size,
        Backend::scalar(),
    )));
    v.push(Box::new(MicrofftBench::new(size)));
    v
}
