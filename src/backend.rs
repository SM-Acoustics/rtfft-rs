// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD backend selection (`fearless_simd::Level`), made once at initialization time.

use crate::error::FftError;
use fearless_simd::Level;

/// Pre-validated SIMD backend selection passed to `RtFftPlan::with_backend`,
/// `CfftF32Plan::with_backend`, `CfftF64Plan::with_backend`, or `RtFftF64Plan::with_backend`.
///
/// Selection happens strictly at initialization time — never inside a real-time callback.
#[derive(Clone, Copy, Debug)]
pub struct Backend {
    level: Level,
    scalar_override: bool,
    avx2_wide: bool,
}

impl Backend {
    /// Selects the fastest SIMD backend available via runtime CPU detection (`std` or `wasm32`),
    /// falling back to [`Self::baseline()`] on pure `#![no_std]` targets.
    ///
    /// On AVX2 hosts this defaults to AoSoA-4 + FMA (unless the opt-in `avx2-wide` feature is
    /// enabled). For automatic selection between AoSoA-4 and AoSoA-8 on AVX2 hosts, use
    /// `Backend::auto_tuned` under `f32` + `std`.
    ///
    /// Call once at setup — never inside a real-time audio callback.
    #[must_use]
    #[inline]
    pub fn auto() -> Self {
        match Level::try_detect() {
            Some(level) => Self {
                level,
                scalar_override: false,
                avx2_wide: cfg!(feature = "avx2-wide"),
            },
            None => Self::baseline(),
        }
    }

    /// Selects the fastest SIMD backend available and, on AVX2 hosts (without AVX-512), runs a
    /// single process-cached (`OnceLock`) safe micro-probe at `N = 1024` comparing AoSoA-4 vs
    /// AoSoA-8 (no CPUID, no `unsafe`).
    ///
    /// Split-128-bit cores (AMD Zen 1) select AoSoA-4 + FMA; full-width 256-bit cores (EPYC
    /// Zen 3/4/5, Intel Xeon) select AoSoA-8 (`N >= 256`). On non-AVX2 hosts (NEON, AVX-512,
    /// SSE4.2, WASM128) no probe runs.
    ///
    /// Call once at setup — never inside a real-time audio callback.
    #[cfg(all(feature = "f32", feature = "std"))]
    #[must_use]
    #[inline]
    pub fn auto_tuned() -> Self {
        let level = Level::try_detect().unwrap_or_else(Level::baseline);
        let avx2_wide = crate::autotune::probe_avx2_wide(level);
        Self {
            level,
            scalar_override: false,
            avx2_wide,
        }
    }

    /// Selects AVX2 + FMA with the wide AoSoA-8 (`f32x8`) kernel for `N >= 256` explicitly.
    ///
    /// Returns [`FftError::BackendUnavailable`] when AVX2 is not available on the current host
    /// or target architecture.
    #[inline]
    pub fn avx2_wide() -> Result<Self, FftError> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let lvl = Level::try_detect().unwrap_or_else(Level::baseline);
            match lvl.as_avx2() {
                Some(tok) => Ok(Self {
                    level: Level::Avx2(tok),
                    scalar_override: false,
                    avx2_wide: true,
                }),
                None => Err(FftError::BackendUnavailable),
            }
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
            level: Level::fallback(),
            scalar_override: true,
            avx2_wide: false,
        }
    }

    /// Uses the compile-time target baseline (`Level::baseline()`), always available in `#![no_std]`.
    #[must_use]
    #[inline]
    pub const fn baseline() -> Self {
        Self {
            level: Level::baseline(),
            scalar_override: false,
            avx2_wide: cfg!(feature = "avx2-wide"),
        }
    }

    /// Uses a caller-supplied `fearless_simd::Level` (e.g. detected externally on `#![no_std]`).
    #[must_use]
    #[inline]
    pub const fn from_level(level: Level) -> Self {
        Self {
            level,
            scalar_override: false,
            avx2_wide: cfg!(feature = "avx2-wide"),
        }
    }

    /// Selects SSE2 explicitly on x86/x86-64 if available (`std` runtime detection, or compile-time
    /// baseline under `#![no_std]`).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_sse2() -> Result<Self, FftError> {
        let lvl = Self::auto().level;
        match lvl.as_sse2() {
            Some(tok) => Ok(Self {
                level: Level::Sse2(tok),
                scalar_override: false,
                avx2_wide: false,
            }),
            None => Err(FftError::BackendUnavailable),
        }
    }

    /// Selects SSE4.2 (x86-64-v2) explicitly if available (`std` runtime detection, or compile-time
    /// baseline under `#![no_std]`).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_sse4_2() -> Result<Self, FftError> {
        let lvl = Self::auto().level;
        match lvl.as_sse4_2() {
            Some(tok) => Ok(Self {
                level: Level::Sse4_2(tok),
                scalar_override: false,
                avx2_wide: false,
            }),
            None => Err(FftError::BackendUnavailable),
        }
    }

    /// Selects AVX2 + FMA (x86-64-v3) explicitly if available (`std` runtime detection, or
    /// compile-time baseline under `#![no_std]`).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_avx2() -> Result<Self, FftError> {
        let lvl = Self::auto().level;
        match lvl.as_avx2() {
            Some(tok) => Ok(Self::from_level(Level::Avx2(tok))),
            None => Err(FftError::BackendUnavailable),
        }
    }

    /// Selects AVX-512 (Ice Lake+) explicitly if available (`std` runtime detection, or
    /// compile-time baseline under `#![no_std]`).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    pub fn try_avx512() -> Result<Self, FftError> {
        let lvl = Self::auto().level;
        match lvl.as_avx512() {
            Some(tok) => Ok(Self {
                level: Level::Avx512(tok),
                scalar_override: false,
                avx2_wide: false,
            }),
            None => Err(FftError::BackendUnavailable),
        }
    }

    /// Returns `true` if this backend executes the pure scalar reference path.
    #[must_use]
    #[inline]
    pub const fn is_scalar(&self) -> bool {
        self.scalar_override
    }

    /// Returns `true` if vector SIMD instructions are actually active
    /// (neither explicit scalar override nor `fearless_simd::Fallback`).
    #[must_use]
    #[inline]
    pub fn is_simd(&self) -> bool {
        !self.scalar_override && !self.level.is_fallback()
    }

    /// Returns `true` if this backend dispatches the wide AVX2 AoSoA-8 (`f32x8`) kernel.
    #[must_use]
    #[inline]
    pub fn is_avx2_wide(&self) -> bool {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            !self.scalar_override
                && self.avx2_wide
                && self.level.as_avx512().is_none()
                && self.level.as_avx2().is_some()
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
        self.level
    }

    /// Human-readable backend name.
    #[must_use]
    #[inline]
    pub fn name(&self) -> &'static str {
        if self.scalar_override {
            return "scalar-reference";
        }
        if self.level.is_fallback() {
            return "fearless_simd::Fallback";
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if self.level.as_avx512().is_some() {
                return "fearless_simd::Avx512";
            }
            if self.level.as_avx2().is_some() {
                return if self.avx2_wide {
                    "fearless_simd::Avx2+FMA(AoSoA-8)"
                } else {
                    "fearless_simd::Avx2+FMA"
                };
            }
            if self.level.as_sse4_2().is_some() {
                return "fearless_simd::Sse4_2";
            }
            if self.level.as_sse2().is_some() {
                return "fearless_simd::Sse2";
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if self.level.as_neon().is_some() {
                return "fearless_simd::Neon";
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if self.level.as_wasm_simd128().is_some() {
                return "fearless_simd::WasmSimd128";
            }
        }
        "fearless_simd::Fallback"
    }
}
