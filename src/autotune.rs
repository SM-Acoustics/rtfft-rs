// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! One-time safe runtime micro-probe (`OnceLock`) selecting AoSoA-4 vs AoSoA-8 on AVX2 hosts.
//!
//! Grounded in FFTW3's empirical planning model (Frigo & Johnson, *Proc. IEEE* 2005):
//! `fearless_simd::Level::Avx2` covers both split-128-bit cores (AMD Zen 1, where AoSoA-8 loses
//! `8..28%`) and full-width 256-bit cores (EPYC Zen 3/4/5, Intel Xeon, where AoSoA-8 wins
//! `8..26%` at `N >= 256`), without exposing CPUID under `#![forbid(unsafe_code)]`.
//! A single cached `N = 1024` roundtrip micro-probe resolves the faster kernel at setup time.

extern crate std;

use fearless_simd::Level;

/// Returns `true` if the host runs at `Level::Avx2` (not `Avx512`) and AoSoA-8 beats AoSoA-4
/// by at least `3%` in a cached `N = 1024` roundtrip micro-probe.
pub(crate) fn probe_avx2_wide(level: Level) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        if level.as_avx512().is_some() {
            return false;
        }
        let Some(tok) = level.as_avx2() else {
            return false;
        };
        static AVX2_WIDE_WINNER: OnceLock<bool> = OnceLock::new();
        *AVX2_WIDE_WINNER.get_or_init(|| run_avx2_probe(tok))
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = level;
        false
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn run_avx2_probe(tok: fearless_simd::Avx2) -> bool {
    use fearless_simd::dispatch;
    dispatch!(Level::Avx2(tok), simd => measure_n1024(simd))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn measure_n1024<S: fearless_simd::Simd>(simd: S) -> bool {
    use crate::engines::aosoa::{
        rfft_forward_aosoa4, rfft_forward_aosoa8, rfft_inverse_aosoa4, rfft_inverse_aosoa8,
    };
    use std::hint::black_box;
    use std::time::Instant;
    use std::vec;

    const N: usize = 1024;
    const M: usize = N / 2;
    const WARMUP: usize = 8;
    const ROUNDS: usize = 9;
    const ITERS: usize = 64;

    let mut x = vec![0.0f32; N];
    let mut state: u64 = 0x5EED_1024_A050_A804;
    for slot in &mut x {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *slot = ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
    }

    let mut sr = vec![0.0f32; M + 1];
    let mut si = vec![0.0f32; M + 1];
    let mut y = vec![0.0f32; N];
    let mut sc = vec![0.0f32; N];

    for _ in 0..WARMUP {
        rfft_forward_aosoa4(simd, &x, &mut sr, &mut si, &mut sc, M);
        rfft_inverse_aosoa4(simd, &sr, &si, &mut y, &mut sc, M);
        black_box(&y);
        rfft_forward_aosoa8(simd, &x, &mut sr, &mut si, &mut sc, M);
        rfft_inverse_aosoa8(simd, &sr, &si, &mut y, &mut sc, M);
        black_box(&y);
    }

    let mut t4 = [0u128; ROUNDS];
    let mut t8 = [0u128; ROUNDS];
    for r in 0..ROUNDS {
        let measure_w4 = |sr: &mut [f32], si: &mut [f32], y: &mut [f32], sc: &mut [f32]| {
            let t0 = Instant::now();
            for _ in 0..ITERS {
                rfft_forward_aosoa4(simd, &x, sr, si, sc, M);
                rfft_inverse_aosoa4(simd, sr, si, y, sc, M);
                black_box(&*y);
            }
            t0.elapsed().as_nanos()
        };
        let measure_w8 = |sr: &mut [f32], si: &mut [f32], y: &mut [f32], sc: &mut [f32]| {
            let t0 = Instant::now();
            for _ in 0..ITERS {
                rfft_forward_aosoa8(simd, &x, sr, si, sc, M);
                rfft_inverse_aosoa8(simd, sr, si, y, sc, M);
                black_box(&*y);
            }
            t0.elapsed().as_nanos()
        };

        if (r & 1) == 0 {
            t4[r] = measure_w4(&mut sr, &mut si, &mut y, &mut sc);
            t8[r] = measure_w8(&mut sr, &mut si, &mut y, &mut sc);
        } else {
            t8[r] = measure_w8(&mut sr, &mut si, &mut y, &mut sc);
            t4[r] = measure_w4(&mut sr, &mut si, &mut y, &mut sc);
        }
    }

    t4.sort_unstable();
    t8.sort_unstable();
    let med4 = t4[ROUNDS / 2];
    let med8 = t8[ROUNDS / 2];
    // Require >= 3% speedup to opt into AoSoA-8 (Zen 1 measures +8..+15%, EPYC/Xeon -15..-22%).
    med8.saturating_mul(100) < med4.saturating_mul(97)
}
