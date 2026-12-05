// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Standalone real FFT benchmark for `rtfft` (`SimdFft` across available SIMD backends, plus
//! `MicroFft` when `--features microfft-fallback` is enabled).
//!
//! Run with:
//! `cargo bench --features std`
//! or with opt-in scalar `microfft` comparison:
//! `cargo bench --features "std,microfft-fallback"`

#[cfg(feature = "microfft-fallback")]
use rtfft::MicroFft;
use rtfft::{FftBackend, FftSize, SimdBackend, SimdFft};
use std::hint::black_box;
use std::time::Instant;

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

fn median_ns<F: FnMut()>(mut f: F, reps: usize, warmup: usize, iters: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
        }
        times.push(t0.elapsed().as_nanos() as f64 / reps as f64);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[iters / 2]
}

fn bench_backend<F: FftBackend>(label: &str, fft: &F, size: FftSize) -> f64 {
    let n = size.len();
    let bins = size.spectrum_bins();
    let x = make_signal(n, 42 + n as u64);
    let mut re = vec![0.0f32; bins];
    let mut im = vec![0.0f32; bins];
    let mut out = vec![0.0f32; n];
    let mut scratch = vec![0.0f32; fft.scratch_len_f32(size)];

    let reps = if n <= 512 {
        32usize
    } else if n <= 2048 {
        8usize
    } else {
        2usize
    };
    let warmup = if n <= 2048 { 100 } else { 32 };
    let iters = if n <= 2048 { 1000 } else { 256 };

    let fwd_ns = median_ns(
        || {
            fft.rfft_forward(size, black_box(&x), &mut re, &mut im, &mut scratch)
                .unwrap();
            black_box(&re);
        },
        reps,
        warmup,
        iters,
    );
    let inv_ns = median_ns(
        || {
            fft.rfft_inverse(size, black_box(&re), black_box(&im), &mut out, &mut scratch)
                .unwrap();
            black_box(&out);
        },
        reps,
        warmup,
        iters,
    );
    let total_ns = fwd_ns + inv_ns;
    println!(
        "{:<28} {:<6} {:>9.1} {:>9.1} {:>9.1}",
        label, n, fwd_ns, inv_ns, total_ns
    );
    total_ns
}

fn main() {
    let best = SimdBackend::detect();
    let simd_best = SimdFft::new(best);
    let simd_scalar = SimdFft::new(SimdBackend::scalar());

    println!("rtfft standalone benchmark (best backend: {})", best.name());
    println!(
        "Twiddle ROM footprint: {} bytes",
        SimdFft::rom_table_bytes()
    );
    println!(
        "{:<28} {:<6} {:>9} {:>9} {:>9}",
        "Backend", "N", "RFFT(ns)", "IFFT(ns)", "Total(ns)"
    );
    for size in FftSize::ALL {
        #[cfg(feature = "microfft-fallback")]
        bench_backend("MicroFft (opt-in scalar)", &MicroFft::new(), size);
        bench_backend("SimdFft (scalar)", &simd_scalar, size);
        bench_backend("SimdFft (best)", &simd_best, size);
        println!();
    }
}
