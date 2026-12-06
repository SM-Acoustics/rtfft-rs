// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! ESP32-C6 (RV32IMAC, 160 MHz) bare-metal roundtrip benchmark for the FPU-free `rtfft` plans.
//!
//! Prints `CSV,<row>` lines in the unified schema, `META,<key>,<value>` lines and `END`.
//! Timing: CPU cycle counter (see `cycles`) with interrupts masked (`critical_section`), 21
//! rounds per case after SNR pre-verification (Q31 > 140 dB, Q15 >= 72 dB). Stack: the region
//! below `sp` is painted before one roundtrip and the deepest overwritten word is reported.
//! `unsafe` is confined to CSR / `sp` reads and stack painting in this harness; the `rtfft`
//! crate itself stays `#![forbid(unsafe_code)]`.

#![no_std]
#![no_main]

extern crate alloc;

mod cycles;

use alloc::vec;
use alloc::vec::Vec;
use esp_hal::clock::CpuClock;
use esp_hal::main;
use esp_println::println;
use rtfft::q15::{Q15_SCALE_F64, f64_to_q15};
use rtfft::q31::{Q31_SCALE_F64, f64_to_q31};
use rtfft::{
    FftSize, OutputLayout, Q15FftPlan, Q31BluesteinPlan, Q31Fft2dPlan, Q31FftPlan, Q31MixedCfftPlan,
};

esp_bootloader_esp_idf::esp_app_desc!();

const ROUNDS: usize = 21;
const MHZ: u64 = 160;
const BATCH_CYCLES: u64 = 20 * 160_000; // ~20 ms
const CPU: &str = "ESP32-C6 RV32IMAC 160 MHz";

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    println!("PANIC,{info}");
    loop {}
}

/// Fixed-point sample (`Q1.31` in `i32`, `Q1.15` in `i16`).
trait Q: Copy + Default {
    const DOMAIN: &'static str;
    const MIN_SNR: f64;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
}
impl Q for i32 {
    const DOMAIN: &'static str = "q31";
    const MIN_SNR: f64 = 140.0;
    fn from_f64(v: f64) -> Self {
        f64_to_q31(v)
    }
    fn to_f64(self) -> f64 {
        f64::from(self) / Q31_SCALE_F64
    }
}
impl Q for i16 {
    const DOMAIN: &'static str = "q15";
    const MIN_SNR: f64 = 72.0 - 1e-9;
    fn from_f64(v: f64) -> Self {
        f64_to_q15(v)
    }
    fn to_f64(self) -> f64 {
        f64::from(self) / Q15_SCALE_F64
    }
}

/// Same xorshift64 uniform `[-0.9, 0.9)` generator as the host harness.
fn signal<T: Q>(len: usize, seed: u64) -> Vec<T> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            T::from_f64(0.9 * (2.0 * u - 1.0))
        })
        .collect()
}

fn snr_db<T: Q>(pairs: &[(&[T], &[T])]) -> f64 {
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
        10.0 * libm::log10(sig / err)
    }
}

struct Stats {
    peak_stack: usize,
    failures: usize,
}

/// Verifies, measures stack and times one case; `rt(check)` runs one roundtrip.
fn bench<T: Q>(
    st: &mut Stats,
    engine: &str,
    kind: &str,
    layout: &str,
    n: usize,
    mut rt: impl FnMut(bool) -> f64,
) {
    let snr = rt(true);
    if !(snr > T::MIN_SNR) {
        println!("FAIL,{engine},{},{kind},{n},snr={snr:.2}", T::DOMAIN);
        st.failures += 1;
        return;
    }
    let stack = cycles::stack_peak(|| {
        rt(false);
    });
    st.peak_stack = st.peak_stack.max(stack);
    let one = cycles::measure(|| {
        rt(false);
    });
    let calls = (BATCH_CYCLES / one.max(1)).clamp(1, 10_000) as u32;
    let mut samples = [0u64; ROUNDS];
    for s in samples.iter_mut() {
        let c = cycles::measure(|| {
            for _ in 0..calls {
                rt(false);
            }
        });
        *s = c / u64::from(calls);
    }
    samples.sort_unstable();
    let ns = |c: u64| c as f64 * 1000.0 / MHZ as f64;
    let (min, med, p95) = (
        ns(samples[0]),
        ns(samples[ROUNDS / 2]),
        ns(samples[((ROUNDS - 1) * 95).div_ceil(100)]),
    );
    let flops = (if kind == "rfft_pow2" { 5.0 } else { 10.0 }) * n as f64 * libm::log2(n as f64);
    println!(
        "CSV,{engine},rust,{},{kind},{layout},riscv32,{CPU},DEVICE_VERIFIED,{n},{min:.3},{med:.3},{p95:.3},{:.6},{snr:.3}",
        T::DOMAIN,
        flops / min
    );
    println!("STACK,{engine},{n},{stack}");
}

fn real_case<T: Q>(
    st: &mut Stats,
    engine: &str,
    layout: &str,
    n: usize,
    mut rt: impl FnMut(&[T], &mut [T]) -> u64,
) {
    let x: Vec<T> = signal(n, 0x5EED ^ n as u64);
    let mut y = vec![T::default(); n];
    bench::<T>(st, engine, "rfft_pow2", layout, n, |check| {
        let sats = rt(&x, &mut y);
        match (check, sats) {
            (false, _) => 0.0,
            (true, 0) => snr_db(&[(&x[..], &y[..])]),
            (true, _) => f64::NAN,
        }
    });
}

fn cplx_case<T: Q>(
    st: &mut Stats,
    engine: &str,
    kind: &str,
    layout: &str,
    n: usize,
    mut rt: impl FnMut(&mut [T], &mut [T]) -> u64,
) {
    let (xr, xi): (Vec<T>, Vec<T>) = (signal(n, 0xC0FE ^ n as u64), signal(n, 0xBEEF ^ n as u64));
    let (mut re, mut im) = (xr.clone(), xi.clone());
    bench::<T>(st, engine, kind, layout, n, |check| {
        re.copy_from_slice(&xr);
        im.copy_from_slice(&xi);
        let sats = rt(&mut re, &mut im);
        match (check, sats) {
            (false, _) => 0.0,
            (true, 0) => snr_db(&[(&xr[..], &re[..]), (&xi[..], &im[..])]),
            (true, _) => f64::NAN,
        }
    });
}

fn run_all(st: &mut Stats) {
    for size in [
        FftSize::N64,
        FftSize::N128,
        FftSize::N256,
        FftSize::N512,
        FftSize::N1024,
        FftSize::N2048,
    ] {
        let p = Q31FftPlan::new(size).unwrap();
        let (mut re, mut im) = (vec![0i32; p.bins()], vec![0i32; p.bins()]);
        let mut sc = vec![0i32; p.forward_scratch_len().max(p.inverse_scratch_len())];
        real_case::<i32>(st, "Q31FftPlan", "BFP-32", size.len(), |x, y| {
            let e = p.forward(x, &mut re, &mut im, &mut sc).unwrap();
            p.inverse(&re, &im, e, y, &mut sc).unwrap()
        });
        let p = Q15FftPlan::new(size).unwrap();
        let (mut re, mut im) = (vec![0i16; p.bins()], vec![0i16; p.bins()]);
        let mut sc = vec![0i32; p.scratch_len()];
        real_case::<i16>(st, "Q15FftPlan", "BFP-16", size.len(), |x, y| {
            let e = p.forward(x, &mut re, &mut im, &mut sc).unwrap();
            p.inverse(&re, &im, e, y, &mut sc).unwrap()
        });
    }
    let p = Q31MixedCfftPlan::new(480).unwrap();
    let mut sc = vec![0i32; p.scratch_len()];
    cplx_case::<i32>(
        st,
        "Q31MixedCfftPlan",
        "mixed_radix",
        "BFP-32",
        480,
        |re, im| {
            let e = p.forward_in_place(re, im, &mut sc).unwrap();
            p.inverse_in_place(re, im, e, &mut sc).unwrap()
        },
    );
    for n in [127, 499, 1009] {
        let p = Q31BluesteinPlan::new(n).unwrap();
        let (mut sc, mut pb) = (vec![0i32; p.scratch_len()], vec![0i32; p.plan_len()]);
        p.init_plan_buf(&mut pb, &mut sc).unwrap();
        cplx_case::<i32>(
            st,
            "Q31BluesteinPlan",
            "bluestein_prime",
            "BFP-32",
            n,
            |re, im| {
                let e = p.forward_in_place(re, im, &pb, &mut sc).unwrap();
                p.inverse_in_place(re, im, e, &pb, &mut sc).unwrap()
            },
        );
    }
    for side in [32, 64] {
        let p = Q31Fft2dPlan::with_layout(side, side, OutputLayout::Normal).unwrap();
        let (mut sc, mut ex) = (vec![0i32; p.scratch_len()], vec![0i32; p.exps_len()]);
        cplx_case::<i32>(
            st,
            "Q31Fft2dPlan",
            "fft_2d",
            "Normal",
            side * side,
            |re, im| {
                p.forward_in_place(re, im, &mut ex, &mut sc).unwrap();
                p.inverse_in_place(re, im, &ex, &mut sc).unwrap()
            },
        );
    }
}

#[main]
fn main() -> ! {
    let _p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    esp_alloc::heap_allocator!(size: 256 * 1024);
    let delay = esp_hal::delay::Delay::new();
    delay.delay_millis(1500); // let the host monitor attach
    println!("META,cycle_counter,{}", cycles::init());
    let (cyc, us) = cycles::calibrate();
    println!(
        "META,calibration_cycles_per_us,{:.3}",
        cyc as f64 / us as f64
    );
    println!("META,cpu_mhz,{MHZ}");
    println!(
        "CSV,engine,lang,domain,kind,layout,arch,cpu,evidence_status,n,min_ns,median_ns,p95_ns,gflops,snr_db"
    );
    let mut st = Stats {
        peak_stack: 0,
        failures: 0,
    };
    run_all(&mut st);
    println!("META,stack_peak_bytes,{}", st.peak_stack);
    println!("META,contract_failures,{}", st.failures);
    println!("END");
    loop {
        delay.delay_millis(1000);
    }
}
