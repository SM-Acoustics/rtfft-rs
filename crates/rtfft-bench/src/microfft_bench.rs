// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Local `microfft` adapter for `rtfft-bench` (`SoA + 1/N` contract parity).

use crate::{BenchCase, Sample, median_of_batches, roundtrip_snr};
use microfft::Complex32;
use rtfft::FftSize;
use std::hint::black_box;

pub(crate) struct MicrofftBench {
    size: FftSize,
    re: Vec<f32>,
    im: Vec<f32>,
    out: Vec<f32>,
    scratch: Vec<f32>,
}

impl MicrofftBench {
    pub(crate) fn new(size: FftSize) -> Self {
        Self {
            size,
            re: vec![0.0; size.bins()],
            im: vec![0.0; size.bins()],
            out: vec![0.0; size.len()],
            scratch: vec![0.0; size.scratch_len()],
        }
    }

    fn forward_soa(&mut self, x: &[f32]) {
        let n = self.size.len();
        self.scratch[..n].copy_from_slice(x);
        dispatch_microfft_forward!(
            self.size,
            self.scratch,
            self.re,
            self.im,
            N64 => (64, 32, rfft_64),
            N128 => (128, 64, rfft_128),
            N256 => (256, 128, rfft_256),
            N512 => (512, 256, rfft_512),
            N1024 => (1024, 512, rfft_1024),
            N2048 => (2048, 1024, rfft_2048),
            N4096 => (4096, 2048, rfft_4096),
            N8192 => (8192, 4096, rfft_8192),
            N16384 => (16384, 8192, rfft_16384),
        );
    }

    fn inverse_soa(&mut self) {
        let n = self.size.len();
        pack_hermitian_real(&self.re, &self.im, &mut self.scratch[..n], n);
        dispatch_microfft_inverse!(
            self.size,
            self.scratch,
            self.out,
            N64 => (64, 32, rfft_64),
            N128 => (128, 64, rfft_128),
            N256 => (256, 128, rfft_256),
            N512 => (512, 256, rfft_512),
            N1024 => (1024, 512, rfft_1024),
            N2048 => (2048, 1024, rfft_2048),
            N4096 => (4096, 2048, rfft_4096),
            N8192 => (8192, 4096, rfft_8192),
            N16384 => (16384, 8192, rfft_16384),
        );
    }
}

impl BenchCase for MicrofftBench {
    fn label(&self) -> &'static str {
        "microfft (SoA+1/N)"
    }

    fn verify(&mut self, x: &[f32]) -> f64 {
        self.forward_soa(x);
        self.inverse_soa();
        roundtrip_snr(x, &self.out)
    }

    fn run_round(&mut self, x: &[f32], calls: usize) -> Sample {
        let fwd_ns = median_of_batches(calls, || {
            self.forward_soa(black_box(x));
            black_box(&self.re);
        });
        let inv_ns = median_of_batches(calls, || {
            black_box(&self.re);
            black_box(&self.im);
            self.inverse_soa();
            black_box(&self.out);
        });
        Sample { fwd_ns, inv_ns }
    }
}

#[inline]
fn unpack_microfft_rfft<const HALF: usize>(
    packed: &[Complex32; HALF],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
) {
    spec_re[0] = packed[0].re;
    spec_im[0] = 0.0;
    spec_re[HALF] = packed[0].im;
    spec_im[HALF] = 0.0;

    let mut k = 1;
    while k < HALF {
        spec_re[k] = packed[k].re;
        spec_im[k] = packed[k].im;
        k += 1;
    }
}

#[inline]
fn pack_hermitian_real(spec_re: &[f32], spec_im: &[f32], buf: &mut [f32], n: usize) {
    let half = n / 2;
    buf[0] = spec_re[0];
    buf[half] = spec_re[half];
    let mut k = 1;
    while k < half {
        let re = spec_re[k];
        let im = spec_im[k];
        buf[k] = re + im;
        buf[n - k] = re - im;
        k += 1;
    }
}

#[inline]
fn unpack_inverse_from_rfft<const HALF: usize>(packed: &[Complex32; HALF], time_out: &mut [f32]) {
    let n = HALF * 2;
    let inv_n = 1.0 / (n as f32);
    time_out[0] = packed[0].re * inv_n;
    time_out[HALF] = packed[0].im * inv_n;
    let mut k = 1;
    while k < HALF {
        let re = packed[k].re;
        let im = packed[k].im;
        time_out[k] = (re + im) * inv_n;
        time_out[n - k] = (re - im) * inv_n;
        k += 1;
    }
}

macro_rules! dispatch_microfft_forward {
    ($size:expr, $scratch:expr, $spec_re:expr, $spec_im:expr, $( $var:ident => ($n:expr, $half:expr, $func:ident) ),+ $(,)?) => {
        match $size {
            $(
                FftSize::$var => {
                    let buf: &mut [f32; $n] = (&mut $scratch[..$n]).try_into().unwrap();
                    let packed = microfft::real::$func(buf);
                    unpack_microfft_rfft::<$half>(packed, &mut $spec_re, &mut $spec_im);
                }
            )+
        }
    };
}

macro_rules! dispatch_microfft_inverse {
    ($size:expr, $scratch:expr, $time_out:expr, $( $var:ident => ($n:expr, $half:expr, $func:ident) ),+ $(,)?) => {
        match $size {
            $(
                FftSize::$var => {
                    let buf: &mut [f32; $n] = (&mut $scratch[..$n]).try_into().unwrap();
                    let packed = microfft::real::$func(buf);
                    unpack_inverse_from_rfft::<$half>(packed, &mut $time_out);
                }
            )+
        }
    };
}

use dispatch_microfft_forward;
use dispatch_microfft_inverse;
