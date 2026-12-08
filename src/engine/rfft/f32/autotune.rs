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

use crate::dsp::backend::Backend;
use fearless_simd::Level;
use rtcore_dsp::Backend as CoreBackend;

impl Backend {
    /// Selects the fastest SIMD backend available and, on AVX2 hosts (without AVX-512), runs a
    /// single process-cached (`OnceLock`) safe micro-probe at `N = 1024` comparing AoSoA-4 vs
    /// AoSoA-8 (no CPUID, no `unsafe`).
    #[must_use]
    #[inline]
    pub fn auto_tuned() -> Self {
        let core = CoreBackend::auto();
        Self::from_parts(core, probe_avx2_wide(core.level()))
    }
}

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
#[fearless_simd_macros::simd]
fn run_aosoa4_batch<S: fearless_simd::Simd>(
    simd: S,
    x: &[f32],
    sr: &mut [f32],
    si: &mut [f32],
    y: &mut [f32],
    sc: &mut [f32],
    iters: usize,
) {
    use crate::engine::rfft::f32::aosoa::{rfft_forward_aosoa4, rfft_inverse_aosoa4};
    use std::hint::black_box;
    const M: usize = 512;
    for _ in 0..iters {
        rfft_forward_aosoa4(simd, x, sr, si, sc, M);
        black_box(&*sr);
        rfft_inverse_aosoa4(simd, sr, si, y, sc, M);
        black_box(&*y);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[fearless_simd_macros::simd]
fn run_aosoa8_batch<S: fearless_simd::Simd>(
    simd: S,
    x: &[f32],
    sr: &mut [f32],
    si: &mut [f32],
    y: &mut [f32],
    sc: &mut [f32],
    iters: usize,
) {
    use crate::engine::rfft::f32::aosoa::{rfft_forward_aosoa8, rfft_inverse_aosoa8};
    use std::hint::black_box;
    const M: usize = 512;
    for _ in 0..iters {
        rfft_forward_aosoa8(simd, x, sr, si, sc, M);
        black_box(&*sr);
        rfft_inverse_aosoa8(simd, sr, si, y, sc, M);
        black_box(&*y);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn run_avx2_probe(tok: fearless_simd::Avx2) -> bool {
    use fearless_simd::dispatch;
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
    let level = Level::Avx2(tok);

    dispatch!(level, simd => run_aosoa4_batch(simd, &x, &mut sr, &mut si, &mut y, &mut sc, WARMUP));
    dispatch!(level, simd => run_aosoa8_batch(simd, &x, &mut sr, &mut si, &mut y, &mut sc, WARMUP));

    let mut t4 = [0u128; ROUNDS];
    let mut t8 = [0u128; ROUNDS];
    for r in 0..ROUNDS {
        if (r & 1) == 0 {
            let t0 = Instant::now();
            dispatch!(level, simd => run_aosoa4_batch(simd, &x, &mut sr, &mut si, &mut y, &mut sc, ITERS));
            t4[r] = t0.elapsed().as_nanos();
            let t1 = Instant::now();
            dispatch!(level, simd => run_aosoa8_batch(simd, &x, &mut sr, &mut si, &mut y, &mut sc, ITERS));
            t8[r] = t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            dispatch!(level, simd => run_aosoa8_batch(simd, &x, &mut sr, &mut si, &mut y, &mut sc, ITERS));
            t8[r] = t1.elapsed().as_nanos();
            let t0 = Instant::now();
            dispatch!(level, simd => run_aosoa4_batch(simd, &x, &mut sr, &mut si, &mut y, &mut sc, ITERS));
            t4[r] = t0.elapsed().as_nanos();
        }
    }

    t4.sort_unstable();
    t8.sort_unstable();
    let med4 = t4[ROUNDS / 2];
    let med8 = t8[ROUNDS / 2];
    // Require >= 3% speedup to opt into AoSoA-8 (Zen 1 measures +8..+15%, EPYC/Xeon -15..-22%).
    med8.saturating_mul(100) < med4.saturating_mul(97)
}

#[cfg(test)]
mod tests {
    use super::probe_avx2_wide;
    use fearless_simd::Level;

    #[test]
    fn forced_avx2_probe_executes_cleanly() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(tok) = Level::try_detect().and_then(Level::as_avx2) {
            let wide = probe_avx2_wide(Level::Avx2(tok));
            super::std::println!("avx2_probe_forced: winner_aosoa8={wide}");
        }
        let _ = probe_avx2_wide(Level::fallback());
    }
}
