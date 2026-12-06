// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Q1.31 BFP-32 benchmark mode (`--q31`) for `rtfft-bench` (`N = 64 ..= 2048`).

use crate::{Sample, host_cpu, median_of_batches};
use rtfft::FftSize;
use rtfft::q31::{Q31FftPlan, f64_to_q31, q31_to_f64};
use std::hint::black_box;

const Q31_SIZES: [FftSize; 6] = [
    FftSize::N64,
    FftSize::N128,
    FftSize::N256,
    FftSize::N512,
    FftSize::N1024,
    FftSize::N2048,
];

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

fn roundtrip_snr_q31(expected: &[i32], got: &[i32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&a, &b) in expected.iter().zip(got.iter()) {
        let da = q31_to_f64(a);
        let db = q31_to_f64(b);
        sig += da * da;
        err += (db - da) * (db - da);
    }
    if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    }
}

pub(crate) fn run_q31_bench(rounds: usize) {
    println!(
        "arch={} cpu=\"{}\" mode=q31 rounds={} rom={}B",
        std::env::consts::ARCH,
        host_cpu(),
        rounds,
        Q31FftPlan::rom_bytes()
    );
    println!(
        "| N | steps | fwd min / med (ns) | inv min / med (ns) | total min / med (ns) | rt SNR (dB) |"
    );
    println!("|---:|---:|---:|---:|---:|---:|");

    for size in Q31_SIZES {
        let plan = Q31FftPlan::new(size).unwrap();
        let n = plan.len();
        let bins = plan.bins();
        let x = make_q31_signal(n, 0x5EED_0031 ^ (n as u64));
        let mut re = vec![0i32; bins];
        let mut im = vec![0i32; bins];
        let mut out = vec![0i32; n];
        let mut scratch = vec![0i32; plan.inverse_scratch_len()];

        let exp = plan.forward(&x, &mut re, &mut im, &mut scratch).unwrap();
        let sats = plan.inverse(&re, &im, exp, &mut out, &mut scratch).unwrap();
        assert_eq!(sats, 0, "N={n}: unexpected saturation");
        let snr = roundtrip_snr_q31(&x, &out);
        assert!(
            snr > 140.0,
            "N={n}: Q31 roundtrip SNR too low ({snr:.2} dB)"
        );

        let calls = (32_768 / n).max(2);
        let mut samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let mut last_exp = 0i32;
            let fwd_ns = median_of_batches(calls, || {
                last_exp = plan
                    .forward(black_box(&x), &mut re, &mut im, &mut scratch)
                    .unwrap();
                black_box(&re);
            });
            let inv_ns = median_of_batches(calls, || {
                let s = plan
                    .inverse(
                        black_box(&re),
                        black_box(&im),
                        black_box(last_exp),
                        &mut out,
                        &mut scratch,
                    )
                    .unwrap();
                black_box(s);
                black_box(&out);
            });
            samples.push(Sample { fwd_ns, inv_ns });
        }

        let mut fwds: Vec<f64> = samples.iter().map(|s| s.fwd_ns).collect();
        let mut invs: Vec<f64> = samples.iter().map(|s| s.inv_ns).collect();
        let mut totals: Vec<f64> = samples.iter().map(|s| s.fwd_ns + s.inv_ns).collect();
        fwds.sort_by(f64::total_cmp);
        invs.sort_by(f64::total_cmp);
        totals.sort_by(f64::total_cmp);
        let mid = rounds / 2;
        println!(
            "| {n} | {} | {:.1} / {:.1} | {:.1} / {:.1} | {:.1} / {:.1} | {:.2} |",
            plan.steps(),
            fwds[0],
            fwds[mid],
            invs[0],
            invs[mid],
            totals[0],
            totals[mid],
            snr
        );
    }
}
