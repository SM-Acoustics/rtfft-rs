// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-8 A/B benchmark (`.github/workflows/avx2-aosoa8-ab.yml`):
//! - AVX2 level: AoSoA-4 + FMA vs AoSoA-8.
//! - AVX-512 level (when the host has it): wide SoA vs AoSoA-8, i.e. the kernels on either side of
//!   `AVX512_AOSOA8_MIN_M`, plus `auto()` (which switches between them).

#[cfg(target_arch = "x86_64")]
use rtfft::__internal_bench::{
    CoreBackend, Isa, Kernel, aosoa4_forward, aosoa4_inverse, aosoa8_forward, aosoa8_inverse,
    soa_wide_forward, soa_wide_inverse,
};
#[cfg(target_arch = "x86_64")]
use rtfft::{Backend, FftSize, RtFftPlan};
#[cfg(target_arch = "x86_64")]
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
fn signal(n: usize, mut x: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn main() {
    #[cfg(not(target_arch = "x86_64"))]
    {
        println!("AoSoA-8 AVX2 A/B requires x86_64 host; skipped.");
    }
    #[cfg(target_arch = "x86_64")]
    {
        let Ok(avx2) = CoreBackend::try_avx2() else {
            println!("AVX2 unavailable: skipped");
            return;
        };
        let cpu = std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("model name"))
                    .and_then(|l| l.split(':').nth(1))
                    .map(|v| v.trim().to_string())
            })
            .or_else(|| std::env::var("PROCESSOR_IDENTIFIER").ok())
            .unwrap_or_else(|| "unknown".to_string());
        let rounds = 21;
        let v = vec![(0.0f64, 0.0f64); rounds];
        let mut t = vec![[v.clone(), v.clone(), v.clone()]; 9];
        avx2.dispatch(BenchRounds::<false> { t: &mut t });
        let best = Backend::auto().name();
        println!("CPU: {cpu}; AoSoA-4/8 at Avx2 (forced), auto() = {best}; {rounds} rounds");
        print_table("AoSoA-4", &t, rounds);
        if let Ok(avx512) = CoreBackend::try_avx512() {
            let mut t = vec![[v.clone(), v.clone(), v]; 9];
            avx512.dispatch(BenchRounds::<true> { t: &mut t });
            println!("\nCPU: {cpu}; wide SoA vs AoSoA-8 at Avx512 (forced); {rounds} rounds");
            print_table("SoA-16", &t, rounds);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn print_table(base: &str, t: &[[Vec<(f64, f64)>; 3]], rounds: usize) {
    println!(
        "     N | {base} fwd/inv ns (min) | AoSoA-8 fwd/inv ns (min) | W8 vs base min | median per-round | auto() fwd+inv | W8 vs auto()"
    );
    for (i, row) in t.iter().enumerate() {
        let min = |v: &[(f64, f64)]| {
            v.iter().fold((f64::INFINITY, f64::INFINITY), |a, b| {
                (a.0.min(b.0), a.1.min(b.1))
            })
        };
        let (a, b) = (min(&row[0]), min(&row[1]));
        let mut d: Vec<f64> = row[0]
            .iter()
            .zip(&row[1])
            .map(|(x, y)| ((y.0 + y.1) / (x.0 + x.1) - 1.0) * 100.0)
            .collect();
        d.sort_by(f64::total_cmp);
        let c = min(&row[2]);
        println!(
            "{:>6} | {:>10.1} / {:>10.1} | {:>10.1} / {:>10.1} | {:>+13.1}% | {:>+15.1}% | {:>14.1} | {:>+12.1}%",
            64usize << i,
            a.0,
            a.1,
            b.0,
            b.1,
            ((b.0 + b.1) / (a.0 + a.1) - 1.0) * 100.0,
            d[rounds / 2],
            c.0 + c.1,
            ((b.0 + b.1) / (c.0 + c.1) - 1.0) * 100.0
        );
    }
}

/// Timing table filled on the dispatched instruction set: slot 0 is AoSoA-4 (`SOA_BASE = false`)
/// or wide SoA (`SOA_BASE = true`), slot 1 AoSoA-8, slot 2 `auto()`.
#[cfg(target_arch = "x86_64")]
struct BenchRounds<'a, const SOA_BASE: bool> {
    t: &'a mut [[Vec<(f64, f64)>; 3]],
}

#[cfg(target_arch = "x86_64")]
impl<const SOA_BASE: bool> Kernel for BenchRounds<'_, SOA_BASE> {
    type Output = ();
    #[inline(always)]
    fn run<I: Isa>(self, simd: I) {
        bench_rounds::<I, SOA_BASE>(simd, self.t);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn bench_rounds<I: Isa, const SOA_BASE: bool>(simd: I, t: &mut [[Vec<(f64, f64)>; 3]]) {
    let auto = Backend::auto();
    macro_rules! median_ns {
        ($calls:expr, $body:expr) => {{
            let mut v = [0.0f64; 31];
            for b in &mut v {
                let t0 = Instant::now();
                for _ in 0..$calls {
                    $body;
                }
                *b = t0.elapsed().as_nanos() as f64 / $calls as f64;
            }
            v.sort_by(f64::total_cmp);
            v[15]
        }};
    }
    for r in 0..t[0][0].len() {
        for (i, cell) in t.iter_mut().enumerate() {
            let n = 64usize << i;
            let m = n / 2;
            let calls = (65536 / n).max(2);
            let x = signal(n, 0x5EED ^ n as u64);
            let (mut sr, mut si, mut y, mut sc) = (
                vec![0.0f32; m + 1],
                vec![0.0f32; m + 1],
                vec![0.0f32; n],
                vec![0.0f32; n],
            );
            for k in [r % 3, (r + 1) % 3, (r + 2) % 3] {
                cell[k][r] = if k == 0 && SOA_BASE {
                    let f = median_ns!(calls, {
                        soa_wide_forward(simd, &x, &mut sr, &mut si, &mut sc, m);
                        std::hint::black_box(&sr);
                    });
                    let i = median_ns!(calls, {
                        soa_wide_inverse(simd, &sr, &si, &mut y, &mut sc, m);
                        std::hint::black_box(&y);
                    });
                    (f, i)
                } else if k == 0 {
                    let f = median_ns!(calls, {
                        aosoa4_forward(simd, &x, &mut sr, &mut si, &mut sc, m);
                        std::hint::black_box(&sr);
                    });
                    let i = median_ns!(calls, {
                        aosoa4_inverse(simd, &sr, &si, &mut y, &mut sc, m);
                        std::hint::black_box(&y);
                    });
                    (f, i)
                } else if k == 2 {
                    let plan = RtFftPlan::with_backend(FftSize::ALL[i], auto);
                    let f = median_ns!(calls, {
                        plan.forward(&x, &mut sr, &mut si, &mut sc).unwrap();
                        std::hint::black_box(&sr);
                    });
                    let i = median_ns!(calls, {
                        plan.inverse(&sr, &si, &mut y, &mut sc).unwrap();
                        std::hint::black_box(&y);
                    });
                    (f, i)
                } else {
                    let f = median_ns!(calls, {
                        aosoa8_forward(simd, &x, &mut sr, &mut si, &mut sc, m);
                        std::hint::black_box(&sr);
                    });
                    let i = median_ns!(calls, {
                        aosoa8_inverse(simd, &sr, &si, &mut y, &mut sc, m);
                        std::hint::black_box(&y);
                    });
                    (f, i)
                };
            }
        }
    }
}
