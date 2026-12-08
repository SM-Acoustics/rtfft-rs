// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD backend selection (`fearless_simd::Level`) built on [`rtcore_dsp::Backend`],
//! adding FFT-specific AVX2 AoSoA-8 tuning (`avx2_wide` / `auto_tuned`).

use crate::error::FftError;
use fearless_simd::Level;
use rtcore_dsp::Backend as CoreBackend;

/// Pre-validated SIMD backend selection passed to `RtFftPlan::with_backend`,
/// `CfftF32Plan::with_backend`, `CfftF64Plan::with_backend`, or `RtFftF64Plan::with_backend`.
#[derive(Clone, Copy, Debug)]
pub struct Backend {
    core: CoreBackend,
    avx2_wide: bool,
}

impl Backend {
    /// Selects the fastest SIMD backend available via runtime CPU detection (`std` or `wasm32`),
    /// falling back to [`Self::baseline()`] on pure `#![no_std]` targets.
    #[must_use]
    #[inline]
    pub fn auto() -> Self {
        Self {
            core: CoreBackend::auto(),
            avx2_wide: cfg!(feature = "avx2-wide"),
        }
    }

    /// Selects the fastest SIMD backend available and, on AVX2 hosts (without AVX-512), runs a
    /// single process-cached (`OnceLock`) safe micro-probe at `N = 1024` comparing AoSoA-4 vs
    /// AoSoA-8 (no CPUID, no `unsafe`).
    #[cfg(all(feature = "f32", feature = "std"))]
    #[must_use]
    #[inline]
    pub fn auto_tuned() -> Self {
        let core = CoreBackend::auto();
        let avx2_wide = crate::engine::rfft::f32::autotune::probe_avx2_wide(core.level());
        Self { core, avx2_wide }
    }

    /// Selects AVX2 + FMA with the wide AoSoA-8 (`f32x8`) kernel for `N >= 256` explicitly.
    #[inline]
    pub fn avx2_wide() -> Result<Self, FftError> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let core = CoreBackend::try_avx2().map_err(|_| FftError::BackendUnavailable)?;
            Ok(Self {
                core,
                avx2_wide: true,
            })
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            Err(FftError::BackendUnavailable)
        }
    }

    /// Forces the pure scalar reference kernel (no SIMD dispatch).
    #[must_use]
    #[inline]
    pub const fn scalar() -> Self {
        Self {
            core: CoreBackend::scalar(),
            avx2_wide: false,
        }
    }

    /// Uses the compile-time target baseline (`Level::baseline()`), always available in `#![no_std]`.
    #[must_use]
    #[inline]
    pub const fn baseline() -> Self {
        Self {
            core: CoreBackend::baseline(),
            avx2_wide: cfg!(feature = "avx2-wide"),
        }
    }

    /// Uses a caller-supplied `fearless_simd::Level`.
    #[must_use]
    #[inline]
    pub const fn from_level(level: Level) -> Self {
        Self {
            core: CoreBackend::from_level(level),
            avx2_wide: cfg!(feature = "avx2-wide"),
        }
    }

    /// Wraps an existing [`rtcore_dsp::Backend`].
    #[must_use]
    #[inline]
    pub const fn from_core(core: CoreBackend) -> Self {
        Self {
            core,
            avx2_wide: !core.is_scalar() && cfg!(feature = "avx2-wide"),
        }
    }

    /// Returns the underlying [`rtcore_dsp::Backend`].
    #[must_use]
    #[inline]
    pub const fn as_core(&self) -> CoreBackend {
        self.core
    }

    /// Selects SSE2 explicitly on x86/x86-64 if available.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_sse2() -> Result<Self, FftError> {
        let core = CoreBackend::try_sse2().map_err(|_| FftError::BackendUnavailable)?;
        Ok(Self {
            core,
            avx2_wide: false,
        })
    }

    /// Selects SSE4.2 (x86-64-v2) explicitly if available.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_sse4_2() -> Result<Self, FftError> {
        let core = CoreBackend::try_sse4_2().map_err(|_| FftError::BackendUnavailable)?;
        Ok(Self {
            core,
            avx2_wide: false,
        })
    }

    /// Selects AVX2 + FMA (x86-64-v3) explicitly if available.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_avx2() -> Result<Self, FftError> {
        let core = CoreBackend::try_avx2().map_err(|_| FftError::BackendUnavailable)?;
        Ok(Self {
            core,
            avx2_wide: cfg!(feature = "avx2-wide"),
        })
    }

    /// Selects AVX-512 (Ice Lake+) explicitly if available.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_avx512() -> Result<Self, FftError> {
        let core = CoreBackend::try_avx512().map_err(|_| FftError::BackendUnavailable)?;
        Ok(Self {
            core,
            avx2_wide: false,
        })
    }

    /// Returns `true` if this backend executes the pure scalar reference path.
    #[must_use]
    #[inline]
    pub const fn is_scalar(&self) -> bool {
        self.core.is_scalar()
    }

    /// Returns `true` if vector SIMD instructions are actually active.
    #[must_use]
    #[inline]
    pub fn is_simd(&self) -> bool {
        self.core.is_simd()
    }

    /// Returns `true` if this backend dispatches the wide AVX2 AoSoA-8 (`f32x8`) kernel.
    #[must_use]
    #[inline]
    pub fn is_avx2_wide(&self) -> bool {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            !self.core.is_scalar()
                && self.avx2_wide
                && self.core.level().as_avx512().is_none()
                && self.core.level().as_avx2().is_some()
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            let _ = self.avx2_wide;
            false
        }
    }

    /// Returns the underlying `fearless_simd::Level`.
    #[must_use]
    #[inline]
    pub const fn level(&self) -> Level {
        self.core.level()
    }

    /// Human-readable backend name.
    #[must_use]
    #[inline]
    pub fn name(&self) -> &'static str {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if self.is_avx2_wide() {
                return "fearless_simd::Avx2+FMA(AoSoA-8)";
            }
        }
        self.core.name()
    }
}
