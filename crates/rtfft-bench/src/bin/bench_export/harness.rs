// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Shared roundtrip harness: element formats, SNR pre-verification, interleaved timing rounds.
//!
//! Every case times one full `forward + normalized 1/N inverse` roundtrip returning `y ~= x`.

use rtfft::q15::{Q15_SCALE_F64, f64_to_q15};
use rtfft::q31::{Q31_SCALE_F64, f64_to_q31};
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

/// Peak amplitude of every generated test signal (headroom for the BFP formats).
const AMP: f64 = 0.9;
/// Target wall time of one timing batch.
const BATCH_NS: f64 = 2.0e6;

/// Sample format adapter (`f32`, `f64`, `Q1.31` as `i32`, `Q1.15` as `i16`).
pub trait Elem: Copy + Default + 'static {
    const DOMAIN: &'static str;
    /// Minimum roundtrip SNR accepted by the unified contract.
    const MIN_SNR_DB: f64;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Elem for f32 {
    const DOMAIN: &'static str = "f32";
    const MIN_SNR_DB: f64 = 100.0;
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Elem for f64 {
    const DOMAIN: &'static str = "f64";
    const MIN_SNR_DB: f64 = 260.0;
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
}

impl Elem for i32 {
    const DOMAIN: &'static str = "q31";
    const MIN_SNR_DB: f64 = 140.0;
    fn from_f64(v: f64) -> Self {
        f64_to_q31(v)
    }
    fn to_f64(self) -> f64 {
        f64::from(self) / Q31_SCALE_F64
    }
}

impl Elem for i16 {
    const DOMAIN: &'static str = "q15";
    // Contract is `>= 72 dB`; checked as `> MIN - 1e-9` below.
    const MIN_SNR_DB: f64 = 72.0;
    fn from_f64(v: f64) -> Self {
        f64_to_q15(v)
    }
    fn to_f64(self) -> f64 {
        f64::from(self) / Q15_SCALE_F64
    }
}

/// Deterministic uniform `[-AMP, AMP)` signal (xorshift64).
pub fn signal<T: Elem>(len: usize, seed: u64) -> Vec<T> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            T::from_f64(AMP * (2.0 * u - 1.0))
        })
        .collect()
}

/// `10 log10(sum |x|^2 / sum |y - x|^2)` over paired slices.
pub fn snr_db<T: Elem>(pairs: &[(&[T], &[T])]) -> f64 {
    let (mut sig, mut err) = (0.0f64, 0.0f64);
    for (x, y) in pairs {
        for (&a, &b) in x.iter().zip(y.iter()) {
            let (a, b) = (a.to_f64(), b.to_f64());
            sig += a * a;
            err += (b - a) * (b - a);
        }
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

/// Row metadata of one CSV record.
pub struct Meta {
    pub engine: String,
    pub lang: &'static str,
    pub domain: &'static str,
    pub kind: &'static str,
    pub layout: &'static str,
    pub n: usize,
    /// FLOPs per roundtrip (`5 N log2 N` real, `10 N log2 N` complex).
    pub flops: f64,
}

/// FLOPs of one roundtrip; `complex` selects the CFFT (`10 N log2 N`) convention.
pub fn roundtrip_flops(n: usize, complex: bool) -> f64 {
    let base = (n as f64) * (n as f64).log2();
    if complex { 10.0 * base } else { 5.0 * base }
}

/// One verified benchmark case: `run(check)` executes one roundtrip and, when `check`,
/// returns its SNR (or `NaN` on saturation).
pub struct Case {
    pub meta: Meta,
    pub snr_db: f64,
    run: Box<dyn FnMut(bool) -> f64>,
}

impl Case {
    /// Builds and pre-verifies a case; returns `Err` with a diagnostic when the contract fails.
    pub fn verified<T: Elem>(
        meta: Meta,
        mut run: Box<dyn FnMut(bool) -> f64>,
    ) -> Result<Self, String> {
        let snr = run(true);
        if snr.is_nan() || snr <= T::MIN_SNR_DB - 1e-9 {
            return Err(format!(
                "{} {} {} N={}: roundtrip SNR {snr:.2} dB below {} dB (or saturated)",
                meta.engine,
                meta.domain,
                meta.kind,
                meta.n,
                T::MIN_SNR_DB
            ));
        }
        Ok(Self {
            meta,
            snr_db: snr,
            run,
        })
    }

    fn calls_per_batch(&mut self) -> usize {
        for _ in 0..3 {
            black_box((self.run)(false));
        }
        let t0 = Instant::now();
        black_box((self.run)(false));
        let one = t0.elapsed().as_nanos().max(1) as f64;
        ((BATCH_NS / one) as usize).clamp(2, 200_000)
    }

    fn batch_ns(&mut self, calls: usize) -> f64 {
        let t0 = Instant::now();
        for _ in 0..calls {
            black_box((self.run)(false));
        }
        t0.elapsed().as_nanos() as f64 / calls as f64
    }
}

/// Runtime context shared by every CSV row.
pub struct Ctx {
    pub arch: String,
    pub cpu: String,
    pub evidence: String,
    pub rounds: usize,
}

/// Times a group of cases with `rounds` interleaved (rotated-order) rounds and appends CSV rows.
pub fn run_group(ctx: &Ctx, cases: &mut [Case], csv: &mut String) {
    if cases.is_empty() {
        return;
    }
    let calls: Vec<usize> = cases.iter_mut().map(Case::calls_per_batch).collect();
    let k = cases.len();
    let mut samples = vec![Vec::with_capacity(ctx.rounds); k];
    for r in 0..ctx.rounds {
        for off in 0..k {
            let i = (r + off) % k;
            samples[i].push(cases[i].batch_ns(calls[i]));
        }
    }
    for (c, s) in cases.iter().zip(samples.iter_mut()) {
        s.sort_by(f64::total_cmp);
        let (min, med) = (s[0], s[s.len() / 2]);
        let p95 = s[((s.len() - 1) * 95).div_ceil(100)];
        let m = &c.meta;
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{},{},{},{},{min:.3},{med:.3},{p95:.3},{:.4},{:.3}",
            m.engine,
            m.lang,
            m.domain,
            m.kind,
            m.layout,
            ctx.arch,
            ctx.cpu,
            ctx.evidence,
            m.n,
            m.flops / min,
            c.snr_db
        );
        eprintln!(
            "  {:<34} {:>4} N={:<6} min {min:>12.1} ns  SNR {:.1} dB",
            m.engine, m.domain, m.n, c.snr_db
        );
    }
}

pub const CSV_HEADER: &str = "engine,lang,domain,kind,layout,arch,cpu,evidence_status,n,min_ns,median_ns,p95_ns,gflops,snr_db\n";
