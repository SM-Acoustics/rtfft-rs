// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Direct AoSoA-8 (`I::F32x8`) verification on any host against an independent `f64` oracle,
//! so the AVX2 path is never untested dead code.

extern crate std;

use super::{cfft_aosoa_f32, cfft_aosoa_f32_in_place, rfft_forward_aosoa8, rfft_inverse_aosoa8};
use crate::simd::prelude::*;
use core::f64::consts::PI;
use std::{println, vec, vec::Vec};

/// Deterministic xorshift64 signal in `[-1, 1)`.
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

/// `f64` radix-2 DIT oracle (bins `0..=N/2`), cross-checked against direct DFT bins.
fn oracle(x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let bits = n.trailing_zeros();
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for (i, &v) in x.iter().enumerate() {
        re[i.reverse_bits() >> (usize::BITS - bits)] = f64::from(v);
    }
    let mut half = 1;
    while half < n {
        let ang = -PI / half as f64;
        for base in (0..n).step_by(2 * half) {
            for j in 0..half {
                let (si, co) = (ang * j as f64).sin_cos();
                let (i0, i1) = (base + j, base + j + half);
                let tr = re[i1] * co - im[i1] * si;
                let ti = re[i1] * si + im[i1] * co;
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
        half *= 2;
    }
    for k in [0, 1, n / 3, n / 2] {
        let (mut dr, mut di) = (0.0f64, 0.0f64);
        for (t, &v) in x.iter().enumerate() {
            let a = -2.0 * PI * ((k * t) % n) as f64 / n as f64;
            dr += f64::from(v) * a.cos();
            di += f64::from(v) * a.sin();
        }
        assert!(
            (re[k] - dr).abs() < 1e-9 && (im[k] - di).abs() < 1e-9,
            "f64 oracle diverged from direct DFT at N={n} k={k}"
        );
    }
    re.truncate(n / 2 + 1);
    im.truncate(n / 2 + 1);
    (re, im)
}

/// Returns `(min forward SNR, min inverse SNR, max Parseval error)` over `N = 64..=16384`.
fn check_w8<I: Isa>(isa: I) -> (f64, f64, f64) {
    let (mut fwd_min, mut inv_min, mut parseval_max) = (f64::INFINITY, f64::INFINITY, 0.0f64);
    for log2n in 6..=14 {
        let n = 1usize << log2n;
        let m = n / 2;
        let x = signal(n, 0x9E37_79B9_7F4A_7C15 ^ n as u64);
        let (xr, xi) = oracle(&x);

        // NaN-poisoned outputs/scratch: any element the kernel fails to write breaks the SNR.
        let mut sr = vec![f32::NAN; m + 1];
        let mut si = vec![f32::NAN; m + 1];
        let mut scratch = vec![f32::NAN; n];
        rfft_forward_aosoa8(isa, &x, &mut sr, &mut si, &mut scratch, m);
        assert!(si[0] == 0.0 && si[m] == 0.0, "N={n}: DC/Nyquist imag not 0");

        let (mut sig, mut err, mut e_f) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..=m {
            let w = if k == 0 || k == m { 1.0 } else { 2.0 };
            let (cr, ci) = (f64::from(sr[k]), f64::from(si[k]));
            sig += w * (xr[k] * xr[k] + xi[k] * xi[k]);
            err += w * ((cr - xr[k]).powi(2) + (ci - xi[k]).powi(2));
            e_f += w * (cr * cr + ci * ci);
        }
        let snr_fwd = 10.0 * (sig / err).log10();
        let e_t: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
        let parseval = (e_f / n as f64 - e_t).abs() / e_t;
        assert!(
            snr_fwd > 120.0,
            "N={n}: forward SNR {snr_fwd:.2} dB <= 120 dB"
        );
        assert!(
            parseval < 1e-5,
            "N={n}: Parseval error {parseval:e} >= 1e-5"
        );

        let spec_re: Vec<f32> = xr.iter().map(|&v| v as f32).collect();
        let mut spec_im: Vec<f32> = xi.iter().map(|&v| v as f32).collect();
        spec_im[0] = 0.0;
        spec_im[m] = 0.0;
        let mut y = vec![f32::NAN; n];
        scratch.fill(f32::NAN);
        rfft_inverse_aosoa8(isa, &spec_re, &spec_im, &mut y, &mut scratch, m);
        let (mut sig, mut err) = (0.0f64, 0.0f64);
        for (&a, &b) in x.iter().zip(&y) {
            sig += f64::from(a).powi(2);
            err += (f64::from(b) - f64::from(a)).powi(2);
        }
        let snr_inv = 10.0 * (sig / err).log10();
        assert!(
            snr_inv > 120.0,
            "N={n}: inverse SNR {snr_inv:.2} dB <= 120 dB"
        );

        fwd_min = fwd_min.min(snr_fwd);
        inv_min = inv_min.min(snr_inv);
        parseval_max = parseval_max.max(parseval);
    }
    (fwd_min, inv_min, parseval_max)
}

#[test]
fn aosoa8_matches_f64_oracle_all_sizes() {
    let rom = crate::RtFft::rom_bytes();
    println!("AoSoA-8 ROM {rom} B");
    crate::simd::for_each_isa!(|isa| {
        let lanes = <I::F32 as FloatVec<I>>::LANES;
        let best = check_w8(isa);
        println!("AoSoA-8 {lanes}-lane f32 (fwd_snr_min, inv_snr_min, parseval_max) = {best:?}");
    });
}

fn cfft_oracle_f64(re_in: &[f32], im_in: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let n = re_in.len();
    let bits = n.trailing_zeros();
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        re[j] = f64::from(re_in[i]);
        im[j] = f64::from(im_in[i]);
    }
    let mut half = 1;
    while half < n {
        let ang = -PI / half as f64;
        for base in (0..n).step_by(2 * half) {
            for j in 0..half {
                let (si, co) = (ang * j as f64).sin_cos();
                let (i0, i1) = (base + j, base + j + half);
                let tr = re[i1] * co - im[i1] * si;
                let ti = re[i1] * si + im[i1] * co;
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
        half *= 2;
    }
    (re, im)
}

#[test]
fn cfft_aosoa_f32_matches_oracle_w4_and_w8() {
    crate::simd::for_each_isa!(|isa| {
        for &use_w8 in &[false, true] {
            for log2n in 4..=14 {
                let n = 1usize << log2n;
                let in_re = signal(n, 0x1234_5678_u64 ^ n as u64);
                let in_im = signal(n, 0x9ABC_DEF0_u64 ^ n as u64);
                let (ref_re, ref_im) = cfft_oracle_f64(&in_re, &in_im);

                let mut out_re = vec![f32::NAN; n];
                let mut out_im = vec![f32::NAN; n];
                let mut sc_lo = vec![f32::NAN; n];
                let mut sc_hi = vec![f32::NAN; n];
                cfft_aosoa_f32::<I, false, false>(
                    isa,
                    use_w8,
                    &in_re,
                    &in_im,
                    &mut out_re,
                    &mut out_im,
                    &mut sc_lo,
                    &mut sc_hi,
                    n,
                    1.0,
                );
                let (mut sig, mut err) = (0.0f64, 0.0f64);
                for k in 0..n {
                    sig += ref_re[k].powi(2) + ref_im[k].powi(2);
                    err += (f64::from(out_re[k]) - ref_re[k]).powi(2)
                        + (f64::from(out_im[k]) - ref_im[k]).powi(2);
                }
                let snr = 10.0 * (sig / err).log10();
                assert!(
                    snr > 125.0,
                    "cfft_aosoa fwd W8={use_w8} N={n} SNR={snr:.2} dB"
                );

                let mut rec_re = vec![f32::NAN; n];
                let mut rec_im = vec![f32::NAN; n];
                sc_lo.fill(f32::NAN);
                sc_hi.fill(f32::NAN);
                cfft_aosoa_f32::<_, true, true>(
                    isa,
                    use_w8,
                    &out_re,
                    &out_im,
                    &mut rec_re,
                    &mut rec_im,
                    &mut sc_lo,
                    &mut sc_hi,
                    n,
                    1.0 / (n as f32),
                );
                let (mut rsig, mut rerr) = (0.0f64, 0.0f64);
                for k in 0..n {
                    let (ar, ai) = (f64::from(in_re[k]), f64::from(in_im[k]));
                    rsig += ar * ar + ai * ai;
                    rerr +=
                        (f64::from(rec_re[k]) - ar).powi(2) + (f64::from(rec_im[k]) - ai).powi(2);
                }
                let rsnr = 10.0 * (rsig / rerr).log10();
                assert!(
                    rsnr > 125.0,
                    "cfft_aosoa inv W8={use_w8} N={n} SNR={rsnr:.2} dB"
                );

                // Verify in-place forward + inverse parity (`N = 16..=16384`).
                let mut ip_re = in_re.clone();
                let mut ip_im = in_im.clone();
                sc_lo.fill(f32::NAN);
                sc_hi.fill(f32::NAN);
                cfft_aosoa_f32_in_place::<_, false, false>(
                    isa, use_w8, &mut ip_re, &mut ip_im, &mut sc_lo, &mut sc_hi, n, 1.0,
                );
                let (mut isig, mut ierr) = (0.0f64, 0.0f64);
                for k in 0..n {
                    isig += ref_re[k].powi(2) + ref_im[k].powi(2);
                    ierr += (f64::from(ip_re[k]) - ref_re[k]).powi(2)
                        + (f64::from(ip_im[k]) - ref_im[k]).powi(2);
                }
                let isnr = 10.0 * (isig / ierr).log10();
                assert!(
                    isnr > 125.0,
                    "cfft_aosoa_ip fwd W8={use_w8} N={n} SNR={isnr:.2} dB"
                );
                sc_lo.fill(f32::NAN);
                sc_hi.fill(f32::NAN);
                cfft_aosoa_f32_in_place::<_, true, true>(
                    isa,
                    use_w8,
                    &mut ip_re,
                    &mut ip_im,
                    &mut sc_lo,
                    &mut sc_hi,
                    n,
                    1.0 / (n as f32),
                );
                let (mut risig, mut rierr) = (0.0f64, 0.0f64);
                for k in 0..n {
                    let (ar, ai) = (f64::from(in_re[k]), f64::from(in_im[k]));
                    risig += ar * ar + ai * ai;
                    rierr +=
                        (f64::from(ip_re[k]) - ar).powi(2) + (f64::from(ip_im[k]) - ai).powi(2);
                }
                let risnr = 10.0 * (risig / rierr).log10();
                assert!(
                    risnr > 125.0,
                    "cfft_aosoa_ip inv W8={use_w8} N={n} SNR={risnr:.2} dB"
                );
            }
        }
    });
}
