// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! AoSoA-4 + FMA vs AoSoA-8 AVX2 A/B benchmark test (`.github/workflows/avx2-aosoa8-ab.yml`).

extern crate std;

use super::tests::signal;
use super::{rfft_forward_aosoa4, rfft_forward_aosoa8, rfft_inverse_aosoa4, rfft_inverse_aosoa8};
use crate::{FftBackend, FftSize, SimdBackend, SimdFft};
use fearless_simd::{Level, Simd, dispatch};
use std::{println, time::Instant, vec, vec::Vec};

/// AoSoA-4 + FMA vs AoSoA-8 at the AVX2 level (forced even on AVX-512 hosts), plus the path
/// `SimdBackend::detect()` dispatches on this host (AVX-512: SoA Stockham). Rounds rotate the
/// variant order; each cell is the median of 31 batches.
/// `cargo test --release --features std --lib aosoa8_vs_aosoa4_avx2 -- --ignored --nocapture`
/// (needs `std` for `SimdBackend::detect()`).
#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn aosoa8_vs_aosoa4_avx2() {
    let Some(tok) = Level::try_detect().and_then(|l| l.as_avx2()) else {
        println!("AVX2 unavailable: skipped");
        return;
    };
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().into())
        })
        .or_else(|| std::env::var("PROCESSOR_IDENTIFIER").ok())
        .unwrap_or_else(|| "unknown".into());
    let rounds = 21;
    // [log2n - 6][variant: AoSoA-4, AoSoA-8, detect()][round] = (fwd_ns, inv_ns)
    let v = vec![(0.0f64, 0.0f64); rounds];
    let mut t = vec![[v.clone(), v.clone(), v]; 9];
    dispatch!(Level::Avx2(tok), simd => bench_rounds(simd, &mut t));
    let best = SimdBackend::detect().name();
    println!("CPU: {cpu}; AoSoA-4/8 at Avx2 (forced), detect() = {best}; {rounds} rounds");
    println!(
        "     N | AoSoA-4 fwd/inv ns (min) | AoSoA-8 fwd/inv ns (min) | W8 vs W4 min | median per-round | detect() fwd+inv | W8 vs detect()"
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
            "{:>6} | {:>10.1} / {:>10.1} | {:>10.1} / {:>10.1} | {:>+11.1}% | {:>+15.1}% | {:>16.1} | {:>+13.1}%",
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

/// Fills `t` (see `aosoa8_vs_aosoa4_avx2`); no closures, so every kernel inlines into the
/// `vectorize` context of `S` (an outlined closure would lose `avx2,fma`).
#[inline(always)]
fn bench_rounds<S: Simd>(simd: S, t: &mut [[Vec<(f64, f64)>; 3]]) {
    let fft = SimdFft::new(SimdBackend::detect());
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
                cell[k][r] = if k == 0 {
                    let f = median_ns!(calls, {
                        rfft_forward_aosoa4(simd, &x, &mut sr, &mut si, &mut sc, m);
                        core::hint::black_box(&sr);
                    });
                    let i = median_ns!(calls, {
                        rfft_inverse_aosoa4(simd, &sr, &si, &mut y, &mut sc, m);
                        core::hint::black_box(&y);
                    });
                    (f, i)
                } else if k == 2 {
                    let size = FftSize::ALL[i];
                    let f = median_ns!(calls, {
                        fft.rfft_forward(size, &x, &mut sr, &mut si, &mut sc)
                            .unwrap();
                        core::hint::black_box(&sr);
                    });
                    let i = median_ns!(calls, {
                        fft.rfft_inverse(size, &sr, &si, &mut y, &mut sc).unwrap();
                        core::hint::black_box(&y);
                    });
                    (f, i)
                } else {
                    let f = median_ns!(calls, {
                        rfft_forward_aosoa8(simd, &x, &mut sr, &mut si, &mut sc, m);
                        core::hint::black_box(&sr);
                    });
                    let i = median_ns!(calls, {
                        rfft_inverse_aosoa8(simd, &sr, &si, &mut y, &mut sc, m);
                        core::hint::black_box(&y);
                    });
                    (f, i)
                };
            }
        }
    }
}
