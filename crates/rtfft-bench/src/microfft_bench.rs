// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `BenchCase` wrapper around the shared `microfft` `SoA + 1/N` adapter.

use crate::{BenchCase, Sample, median_of_batches, roundtrip_snr};
use rtfft::FftSize;
use rtfft_bench::microfft_soa::MicrofftSoa;
use std::hint::black_box;

pub(crate) struct MicrofftBench(MicrofftSoa);

impl MicrofftBench {
    pub(crate) fn new(size: FftSize) -> Self {
        Self(MicrofftSoa::new(size))
    }
}

impl BenchCase for MicrofftBench {
    fn label(&self) -> &'static str {
        "microfft (SoA+1/N)"
    }

    fn verify(&mut self, x: &[f32]) -> f64 {
        self.0.forward_soa(x);
        self.0.inverse_soa();
        roundtrip_snr(x, &self.0.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> Sample {
        let m = &mut self.0;
        let fwd_ns = median_of_batches(calls, || {
            m.forward_soa(black_box(x));
            black_box(&m.re);
        });
        let inv_ns = median_of_batches(calls, || {
            black_box(&m.re);
            black_box(&m.im);
            m.inverse_soa();
            black_box(&m.out);
        });
        Sample { fwd_ns, inv_ns }
    }
}
