// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! One-time safe runtime micro-probe (`OnceLock`) selecting AoSoA-4 vs AoSoA-8 on AVX2 hosts.
//!
//! Grounded in FFTW3's empirical planning model (Frigo & Johnson, *Proc. IEEE* 2005): an
//! 8-lane `f32` x86 instruction set (AVX2) covers both split-128-bit cores (AMD Zen 1, where
//! AoSoA-8 loses `8..28%`) and full-width 256-bit cores (EPYC Zen 3/4/5, Intel Xeon, where
//! AoSoA-8 wins `8..26%` at `N >= 256`), without exposing CPUID under `#![forbid(unsafe_code)]`.
//! A single cached `N = 1024` roundtrip micro-probe resolves the faster kernel at setup time.

extern crate std;

use rtcore_dsp::Backend as CoreBackend;

/// Returns `true` if `core` dispatches to an 8-lane `f32` x86 instruction set (AVX2, not
/// AVX-512) and AoSoA-8 beats AoSoA-4 by at least `3%` in a cached `N = 1024` roundtrip
/// micro-probe.
pub(crate) fn probe_avx2_wide(core: CoreBackend) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::sync::OnceLock;
        if core.is_scalar() || core.dispatch(crate::simd::NativeF32Lanes) != 8 {
            return false;
        }
        static AVX2_WIDE_WINNER: OnceLock<bool> = OnceLock::new();
        *AVX2_WIDE_WINNER.get_or_init(|| probe::run(core))
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = core;
        false
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod probe {
    use super::{CoreBackend, std};
    use crate::engines::aosoa::{
        rfft_forward_aosoa4, rfft_forward_aosoa8, rfft_inverse_aosoa4, rfft_inverse_aosoa8,
    };
    use crate::simd::prelude::*;
    use std::hint::black_box;
    use std::time::Instant;
    use std::vec;

    const N: usize = 1024;
    const M: usize = N / 2;
    const WARMUP: usize = 8;
    const ROUNDS: usize = 9;
    const ITERS: usize = 64;

    /// `iters` forward + inverse `N = 1024` roundtrips with AoSoA-8 (`W8`) or AoSoA-4.
    struct RoundtripBatch<'a, const W8: bool> {
        x: &'a [f32],
        sr: &'a mut [f32],
        si: &'a mut [f32],
        y: &'a mut [f32],
        sc: &'a mut [f32],
        iters: usize,
    }

    impl<const W8: bool> Kernel for RoundtripBatch<'_, W8> {
        type Output = ();
        #[inline(always)]
        fn run<I: Isa>(self, isa: I) {
            let Self {
                x,
                sr,
                si,
                y,
                sc,
                iters,
            } = self;
            isa.vectorize(
                #[inline(always)]
                || {
                    for _ in 0..iters {
                        if W8 {
                            rfft_forward_aosoa8(isa, x, sr, si, sc, M);
                        } else {
                            rfft_forward_aosoa4(isa, x, sr, si, sc, M);
                        }
                        black_box(&*sr);
                        if W8 {
                            rfft_inverse_aosoa8(isa, sr, si, y, sc, M);
                        } else {
                            rfft_inverse_aosoa4(isa, sr, si, y, sc, M);
                        }
                        black_box(&*y);
                    }
                },
            );
        }
    }

    /// Nanoseconds for `iters` roundtrips of AoSoA-8 (`W8`) or AoSoA-4 on `core`.
    #[allow(clippy::too_many_arguments)]
    fn time_batch<const W8: bool>(
        core: CoreBackend,
        x: &[f32],
        sr: &mut [f32],
        si: &mut [f32],
        y: &mut [f32],
        sc: &mut [f32],
        iters: usize,
    ) -> u128 {
        let t0 = Instant::now();
        core.dispatch(RoundtripBatch::<W8> {
            x,
            sr,
            si,
            y,
            sc,
            iters,
        });
        t0.elapsed().as_nanos()
    }

    /// Interleaved median-of-9 timing of AoSoA-4 vs AoSoA-8; `true` if AoSoA-8 wins by `>= 3%`.
    pub(super) fn run(core: CoreBackend) -> bool {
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

        time_batch::<false>(core, &x, &mut sr, &mut si, &mut y, &mut sc, WARMUP);
        time_batch::<true>(core, &x, &mut sr, &mut si, &mut y, &mut sc, WARMUP);

        let mut t4 = [0u128; ROUNDS];
        let mut t8 = [0u128; ROUNDS];
        for r in 0..ROUNDS {
            if (r & 1) == 0 {
                t4[r] = time_batch::<false>(core, &x, &mut sr, &mut si, &mut y, &mut sc, ITERS);
                t8[r] = time_batch::<true>(core, &x, &mut sr, &mut si, &mut y, &mut sc, ITERS);
            } else {
                t8[r] = time_batch::<true>(core, &x, &mut sr, &mut si, &mut y, &mut sc, ITERS);
                t4[r] = time_batch::<false>(core, &x, &mut sr, &mut si, &mut y, &mut sc, ITERS);
            }
        }

        t4.sort_unstable();
        t8.sort_unstable();
        let med4 = t4[ROUNDS / 2];
        let med8 = t8[ROUNDS / 2];
        // Require >= 3% speedup to opt into AoSoA-8 (Zen 1 measures +8..+15%, EPYC/Xeon -15..-22%).
        med8.saturating_mul(100) < med4.saturating_mul(97)
    }
}

#[cfg(test)]
mod tests {
    use super::probe_avx2_wide;
    use rtcore_dsp::Backend as CoreBackend;

    #[test]
    fn forced_avx2_probe_executes_cleanly() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Ok(core) = CoreBackend::try_avx2() {
            let wide = probe_avx2_wide(core);
            super::std::println!("avx2_probe_forced: winner_aosoa8={wide}");
        }
        assert!(!probe_avx2_wide(CoreBackend::scalar()));
        assert!(!probe_avx2_wide(CoreBackend::baseline()) || cfg!(target_feature = "avx2"));
    }
}
