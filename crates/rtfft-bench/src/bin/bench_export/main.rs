// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Structured CSV exporter for the multi-platform benchmark suite.
//!
//! Schema (shared with `native/pffft_bench.c` and `native/kfr_bench.cpp`):
//! `engine,lang,domain,kind,layout,arch,cpu,evidence_status,n,min_ns,median_ns,p95_ns,gflops,snr_db`.
//! Every row times `forward + normalized 1/N inverse` (`y ~= x`) after SNR pre-verification;
//! `gflops = 5 N log2 N / min_ns` (RFFT) or `10 N log2 N / min_ns` (CFFT, mixed, Bluestein, 2D).
//! Raw values are kept at full precision; rounding is a presentation concern.

mod cases;
mod fft2d;
mod harness;
mod spectrum;

use cases::Built;
use harness::{CSV_HEADER, Case, Ctx, run_group};
use rtfft::FftSize;
use std::path::Path;

const SUITES: [&str; 5] = [
    "rfft_pow2",
    "cfft_pow2",
    "mixed_radix",
    "bluestein_prime",
    "fft_2d",
];
const MIXED_N: [usize; 5] = [480, 960, 1000, 1920, 3072];
const PRIME_N: [usize; 4] = [127, 499, 1009, 2003];
const SIDES_2D: [usize; 4] = [32, 64, 128, 256];

struct Cli {
    rounds: usize,
    bench_csv: Option<String>,
    spectrum_csv: Option<String>,
    cpu: String,
    evidence: String,
    suites: Vec<String>,
}

fn usage() -> ! {
    eprintln!(
        "usage: bench_export [--rounds R] [--bench-csv PATH] [--spectrum-csv PATH]\n\
         \x20      [--cpu LABEL] [--evidence HOST_TESTED|DEVICE_VERIFIED|CI_VERIFIED] [--suites a,b]\n\
         suites: {}",
        SUITES.join(",")
    );
    std::process::exit(2)
}

/// CSV-safe label: commas would break the schema.
fn csv_field(s: &str) -> String {
    s.replace(',', ";").trim().to_string()
}

fn parse_args() -> Cli {
    let mut cli = Cli {
        rounds: 21,
        bench_csv: None,
        spectrum_csv: None,
        cpu: "unspecified".into(),
        evidence: "HOST_TESTED".into(),
        suites: SUITES.iter().map(|s| s.to_string()).collect(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let Some(val) = it.next() else { usage() };
        match flag.as_str() {
            "--rounds" => cli.rounds = val.parse::<usize>().unwrap_or_else(|_| usage()).max(1),
            "--bench-csv" => cli.bench_csv = Some(val),
            "--spectrum-csv" => cli.spectrum_csv = Some(val),
            "--cpu" => cli.cpu = csv_field(&val),
            "--evidence" => cli.evidence = csv_field(&val),
            "--suites" => cli.suites = val.split(',').map(str::to_string).collect(),
            _ => usage(),
        }
    }
    if let Some(bad) = cli.suites.iter().find(|s| !SUITES.contains(&s.as_str())) {
        eprintln!("unknown suite: {bad}");
        usage()
    }
    cli
}

fn ensure_parent(path: &str) {
    if let Some(p) = Path::new(path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        std::fs::create_dir_all(p).expect("failed to create output directory");
    }
}

/// Splits built cases into verified ones and contract failures.
fn verified(built: Vec<Built>, failures: &mut Vec<String>) -> Vec<Case> {
    built
        .into_iter()
        .filter_map(|b| b.map_err(|e| failures.push(e)).ok())
        .collect()
}

fn groups(suite: &str) -> Vec<Vec<Built>> {
    match suite {
        "rfft_pow2" => FftSize::ALL.iter().map(|&s| cases::rfft_pow2(s)).collect(),
        "cfft_pow2" => (6..=16).map(|p| cases::cfft_pow2(1 << p)).collect(),
        "mixed_radix" => MIXED_N.iter().map(|&n| cases::mixed_radix(n)).collect(),
        "bluestein_prime" => PRIME_N.iter().map(|&n| cases::bluestein_prime(n)).collect(),
        "fft_2d" => SIDES_2D.iter().map(|&s| fft2d::fft_2d(s)).collect(),
        _ => unreachable!("suite validated in parse_args"),
    }
}

fn main() {
    let cli = parse_args();
    let ctx = Ctx {
        arch: std::env::consts::ARCH.to_string(),
        cpu: cli.cpu.clone(),
        evidence: cli.evidence.clone(),
        rounds: cli.rounds,
    };
    let mut failures = Vec::new();
    let tuned = rtfft::Backend::auto_tuned();
    eprintln!(
        "backend auto: {}; auto_tuned: {} (avx2_wide = {}, i.e. {})",
        rtfft::Backend::auto().name(),
        tuned.name(),
        tuned.is_avx2_wide(),
        if tuned.is_avx2_wide() {
            "AVX2 AoSoA-8"
        } else {
            "no AoSoA-8: AVX2 uses AoSoA-4, AVX-512 its 16-lane kernel"
        }
    );

    if let Some(path) = &cli.bench_csv {
        let mut csv = String::from(CSV_HEADER);
        for suite in &cli.suites {
            eprintln!("== {suite}");
            // One group per size: each group is built, verified, timed, then dropped.
            for group in groups(suite) {
                run_group(&ctx, &mut verified(group, &mut failures), &mut csv);
            }
        }
        ensure_parent(path);
        std::fs::write(path, csv).expect("failed to write bench CSV");
        eprintln!("wrote {path}");
    }
    if let Some(path) = &cli.spectrum_csv {
        ensure_parent(path);
        match spectrum::export(path) {
            Ok(summary) => eprintln!("wrote {path}\n{summary}"),
            Err(e) => failures.push(format!("spectrum: {e}")),
        }
    }
    if cli.bench_csv.is_none() && cli.spectrum_csv.is_none() {
        usage()
    }
    if !failures.is_empty() {
        eprintln!("CONTRACT FAILURES (rows omitted from CSV):");
        failures.iter().for_each(|f| eprintln!("  {f}"));
        std::process::exit(3);
    }
}
