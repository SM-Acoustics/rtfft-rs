<!--
SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
SPDX-License-Identifier: MPL-2.0
-->

# Architecture (`docs/ARCHITECTURE.md`)

## 1. What this crate is

`rtfft` is an FFT **engine**: power-of-two, 5-smooth mixed-radix and Bluestein (any `N >= 2`) transforms, 1D real and complex plus separable 2D/3D, in `f32` and `f64` (SIMD through `fearless_simd`) and in FPU-free Q1.31 / Q1.15 block floating point. Every plan works on caller-owned slices; nothing allocates unless `feature = "alloc"` is enabled, and then only the `OwnedBluestein` convenience wrappers do.

In the SM-Acoustics layered model (`SM-ENG-001`, *Proposed v1*) the crate sits at **L1 (Portable DSP Algorithms)**, like `rtconv-simd`, its main consumer: no OS, HAL, RTOS, file or GUI dependency. The ESP32-C6 benchmark firmware lives in an independent package under `hardware/`.

## 2. Layers and dependency rules

```
       engine          algorithm x numeric domain
        /    \
     plan     \        sizes, layouts, factorization, Bluestein sizing
        \      \
          dsp          SIMD backend, microarchitecture policy, twiddle ROMs, transposition
           |
         error         FftError

   facade: lib.rs, f32.rs, f64.rs, q31.rs, q15.rs, compat.rs   (re-exports only)
```

An arrow means "may import". [`scripts/check-layering.py`](../scripts/check-layering.py) enforces the rules in CI (`hygiene` job, `check_layering: true`), and its `--self-test` proves that it rejects an upward import, a sideways `plan -> engine` import, imports through the root or a domain facade, and code placed after a `#[cfg(test)] mod tests;` declaration.

1. `error` imports nothing; `dsp` imports `error`; `plan` imports `dsp` and `error`; `engine` imports `plan`, `dsp` and `error`. The script lists no debts.
2. Internal code names the canonical layer path (`crate::engine::cfft::f32::...`), never the facade (`crate::RtFft`, `crate::f32::CfftPlan`). The facade contains no logic: `lib.rs` declares the four layers and re-exports, the domain modules re-export with the canonical names, and `compat.rs` holds deprecated aliases.
3. Nothing in the library reads a clock, spawns a thread, touches a file or allocates on the transform path. The one exception is opt-in and lives in `engine`: `Backend::auto_tuned()` (`std` + `f32`) runs a single cached `N = 1024` timing probe at setup.

### Why `autotune` is in `engine`, not `dsp`

The F2 plan placed `autotune.rs` in `dsp/`. It cannot live there: the probe times the AoSoA-4 and AoSoA-8 real-FFT kernels, which are `engine` code, so `dsp` would import `engine`. `Backend` (data: core backend plus the `avx2_wide` flag) stays in `dsp/backend.rs`, and `Backend::auto_tuned()` is an inherent `impl Backend` block in `engine/rfft/f32/autotune.rs`, built through the crate-private `Backend::from_parts`. The public path `rtfft::Backend::auto_tuned()` is unchanged.

## 3. Crate layout

```
src/
├── lib.rs        facade: crate docs, the four layers, root re-exports
├── f32.rs  f64.rs  q31.rs  q15.rs   domain facades (canonical names)
├── compat.rs     40 deprecated `0.1.0` aliases
├── error.rs      FftError
├── dsp/          backend.rs  arch_policy.rs  two_table.rs
│   ├── tables/   f32_rom/{mod,loaders}.rs (RtFft ROM)  r4_f64.rs (TW_R4_F64 rows)
│   └── transpose/ {mod,f32_impl,f64_impl}.rs
├── plan/         fft.rs (FftSize, FftEngine)  layout.rs (OutputLayout)  factor.rs (FactorPlan,
│                 FloatFactorPlan, is_smooth_235)  sizing.rs (Bluestein lengths)
└── engine/       ALGORITHM x NUMERIC DOMAIN
    ├── rfft/     f32/ (RtFft, RtFftPlan, aosoa/ scalar/ soa_wide/ staged/, autotune, bench_hooks)
    │             f64/  q31/ (plan, raw, conv)  q15/ (real, staged)
    ├── cfft/     f32/ (direct, simd, plan)  f64/ (aosoa, scalar, vec, plan)  four_step/
    │             q31/ (bfp, radix4, stages, tables)  q15/ (helpers, stages, tables)
    ├── mixed_radix/  f32/  f64/  q31.rs  q15.rs  bfp/ (shared BFP kernels)  trig/ (fixed, float)
    │                 simd_bands.rs  stockham_io.rs
    ├── bluestein/    f32.rs  f64.rs  q31.rs  q15.rs  bfp/ (shared BFP-32 kernel)  owned.rs  simd_ops.rs
    └── nd/           f32/  f64/  bfp/ (Q1.31 and Q1.15 2D/3D)
```

The two axes are the **algorithm** (the folder under `engine/`) and the **numeric domain** (`f32`, `f64`, `q31`, `q15`, and `bfp` for code shared by both fixed-point domains). The fixed-point real FFTs build on the complex BFP cores, so `engine/rfft/q31` imports `engine/cfft/q31`; both sit in `engine`, so this is allowed.

Generated tables are included with `include!(concat!(env!("OUT_DIR"), ...))` and do not depend on the module path; the ROM sizes are pinned by `const` assertions (`16,388 B` compact `f32` ROM, `393,024 B` `TW_R4_F64`).

## 4. Public API

### Naming

Every domain module offers the same names, so the precision is the module and never part of the type name (Rust API Guidelines, *C-WORD-ORDER*: the `0.1.0` names mixed `CfftF32Plan` with `Q31CfftPlan`):

| Plan | `f32` | `f64` | `q31` | `q15` |
|:---|:-:|:-:|:-:|:-:|
| `RfftPlan` | ✓ | ✓ | ✓ | ✓ |
| `CfftPlan` | ✓ | ✓ | ✓ | ✓ |
| `MixedRfftPlan`, `MixedCfftPlan` | ✓ | ✓ | ✓ | ✓ |
| `MixedCfftWithTwiddles<'a>` | ✓ | ✓ | | |
| `BluesteinPlan` | ✓ | ✓ | ✓ | ✓ |
| `Fft2dPlan`, `Fft3dPlan` | ✓ | ✓ | ✓ | ✓ |
| `Rfft2dPlan`, `Rfft3dPlan` | ✓ | ✓ | | |
| `StepState` | | | ✓ | ✓ |
| `OwnedBluestein` (`alloc`) | ✓ | ✓ | ✓ | ✓ |
| other | `RtFft`, `FftEngine`, `MAX_POW2_CFFT_LEN` | `MAX_POW2_CFFT_LEN` | `raw`, Q1.31 conversions and sizing | `helpers`, Q1.15 conversions and sizing |

The crate root holds what does not depend on a domain (`Backend`, `Level`, `FftError`, `FftSize`, `OutputLayout`, `is_smooth_235`, `MAX_MIXED_RADIX_SIZE`, `MAX_BLUESTEIN_SIZE`, `bluestein_conv_len`, `bluestein_fixed_plan_len`, `bluestein_float_plan_len`), the four domain modules, `compat`, and the `f32` defaults (`RfftPlan`, `CfftPlan`, `MixedRfftPlan`, `MixedCfftPlan`, `MixedCfftWithTwiddles`, `BluesteinPlan`, `Fft2dPlan`, `Rfft2dPlan`, `Fft3dPlan`, `Rfft3dPlan`, `RtFft`, `FftEngine`).

The domain modules re-export the engine structs under their canonical names (`pub use crate::engine::cfft::CfftF32Plan as CfftPlan`); the structs keep their internal names. This keeps every mangled symbol identical to `b888343`, so the assembly audits, the `nostd` symbol checks and the benchmark history refer to the same functions before and after F2. The visible consequence is that `{:?}` and `core::any::type_name` still print the internal name.

### Compatibility

The 40 `0.1.0` names are `#[deprecated(since = "0.1.0")]` type aliases in `rtfft::compat`, re-exported (hidden) at the crate root, and the `0.1.0` paths `rtfft::q31::{Q31FftPlan, Q31CfftPlan, Q31StepState}`, `rtfft::q31::cfft::Q31CfftPlan` and their `q15` counterparts still resolve. Code written for `0.1.0` compiles unchanged with deprecation warnings: `tests/compat_api.rs` checks every alias by `TypeId`; `rtconv-simd` and `crates/rtfft-bench` were compiled unmodified against this tree.

What does not survive is the `0.1.0` paths through the nine former public modules (`rtfft::cfft::...`, `rtfft::nd::...`, `rtfft::fft::...`, `rtfft::mixed_radix::...`, ...), which neither `rtconv-simd` nor `crates/rtfft-bench` uses; every item they exposed is reachable at the root or in a domain module (table 6.2). Deprecated shims for them would have to define aliases and wrapper functions rather than re-export (a `#[deprecated]` module deprecates its own items, not the ones it re-exports), and traits such as `FftEngine` cannot be aliased on stable Rust, so they were left out.

## 5. Features by layer

| Feature | Adds | Layers |
|:---|:---|:---|
| `f32` *(default)* | `rtfft::f32` and the root defaults; `Backend`, `Level` | `dsp`, `engine` |
| `f64` | `rtfft::f64`; `TW_R4_F64` rows unless `compact-fft-rom` | `dsp`, `engine` |
| `q31` | `rtfft::q31`; no `fearless_simd`, no `libm`, no float on the hot path | `engine` |
| `q15` | `rtfft::q15`; same guarantees as `q31` | `engine` |
| `alloc` | `OwnedBluestein` in each enabled domain | `engine` |
| `std` | runtime CPU detection in `Backend::auto()`; with `f32`, `Backend::auto_tuned()` | `dsp`, `engine` |
| `avx2-wide` | compile-time AoSoA-8 on AVX2 for `N >= 256` | `dsp` |
| `compact-fft-rom` | `16,388 B` quarter-wave `f32` ROM; `f64` uses the two-table twiddles only | `dsp` |
| `__internal_bench` | hidden `rtfft::__internal_bench` kernel hooks for `crates/rtfft-bench` | `engine` |

## 6. Migration from `0.1.0` (`b888343`)

### 6.1 Type names

| Legacy name (deprecated, `rtfft::…`) | Canonical path | Feature | Defined in |
|:---|:---|:---|:---|
| `RtFftPlan` | `rtfft::f32::RfftPlan` | `f32` | `src/engine/rfft/f32/plan.rs` |
| `CfftF32Plan` | `rtfft::f32::CfftPlan` | `f32` | `src/engine/cfft/f32/plan.rs` |
| `MixedRfftF32Plan` | `rtfft::f32::MixedRfftPlan` | `f32` | `src/engine/mixed_radix/f32/rfft.rs` |
| `MixedCfftF32Plan` | `rtfft::f32::MixedCfftPlan` | `f32` | `src/engine/mixed_radix/f32/plan.rs` |
| `MixedCfftF32WithTwiddles<'a>` | `rtfft::f32::MixedCfftWithTwiddles<'a>` | `f32` | `src/engine/mixed_radix/f32/plan.rs` |
| `BluesteinF32Plan` | `rtfft::f32::BluesteinPlan` | `f32` | `src/engine/bluestein/f32.rs` |
| `Fft2dF32Plan` | `rtfft::f32::Fft2dPlan` | `f32` | `src/engine/nd/f32/fft2d.rs` |
| `Rfft2dF32Plan` | `rtfft::f32::Rfft2dPlan` | `f32` | `src/engine/nd/f32/fft2d.rs` |
| `Fft3dF32Plan` | `rtfft::f32::Fft3dPlan` | `f32` | `src/engine/nd/f32/fft3d.rs` |
| `Rfft3dF32Plan` | `rtfft::f32::Rfft3dPlan` | `f32` | `src/engine/nd/f32/fft3d.rs` |
| `OwnedBluesteinF32` | `rtfft::f32::OwnedBluestein` | `f32` + `alloc` | `src/engine/bluestein/owned.rs` |
| `RtFftF64Plan` | `rtfft::f64::RfftPlan` | `f64` | `src/engine/rfft/f64/mod.rs` |
| `CfftF64Plan` | `rtfft::f64::CfftPlan` | `f64` | `src/engine/cfft/f64/plan.rs` |
| `MixedRfftF64Plan` | `rtfft::f64::MixedRfftPlan` | `f64` | `src/engine/mixed_radix/f64/rfft.rs` |
| `MixedCfftF64Plan` | `rtfft::f64::MixedCfftPlan` | `f64` | `src/engine/mixed_radix/f64/plan.rs` |
| `MixedCfftF64WithTwiddles<'a>` | `rtfft::f64::MixedCfftWithTwiddles<'a>` | `f64` | `src/engine/mixed_radix/f64/plan.rs` |
| `BluesteinF64Plan` | `rtfft::f64::BluesteinPlan` | `f64` | `src/engine/bluestein/f64.rs` |
| `Fft2dF64Plan` | `rtfft::f64::Fft2dPlan` | `f64` | `src/engine/nd/f64/fft2d.rs` |
| `Rfft2dF64Plan` | `rtfft::f64::Rfft2dPlan` | `f64` | `src/engine/nd/f64/fft2d.rs` |
| `Fft3dF64Plan` | `rtfft::f64::Fft3dPlan` | `f64` | `src/engine/nd/f64/fft3d.rs` |
| `Rfft3dF64Plan` | `rtfft::f64::Rfft3dPlan` | `f64` | `src/engine/nd/f64/fft3d.rs` |
| `OwnedBluesteinF64` | `rtfft::f64::OwnedBluestein` | `f64` + `alloc` | `src/engine/bluestein/owned.rs` |
| `Q31FftPlan` | `rtfft::q31::RfftPlan` | `q31` | `src/engine/rfft/q31/plan.rs` |
| `Q31CfftPlan` | `rtfft::q31::CfftPlan` | `q31` | `src/engine/cfft/q31/mod.rs` |
| `Q31MixedRfftPlan` | `rtfft::q31::MixedRfftPlan` | `q31` | `src/engine/mixed_radix/q31.rs` |
| `Q31MixedCfftPlan` | `rtfft::q31::MixedCfftPlan` | `q31` | `src/engine/mixed_radix/bfp/cfft.rs` |
| `Q31BluesteinPlan` | `rtfft::q31::BluesteinPlan` | `q31` | `src/engine/bluestein/q31.rs` |
| `Q31Fft2dPlan` | `rtfft::q31::Fft2dPlan` | `q31` | `src/engine/nd/bfp/fft2d.rs` |
| `Q31Fft3dPlan` | `rtfft::q31::Fft3dPlan` | `q31` | `src/engine/nd/bfp/fft3d.rs` |
| `Q31StepState` | `rtfft::q31::StepState` | `q31` | `src/engine/rfft/q31/mod.rs` |
| `OwnedQ31Bluestein` | `rtfft::q31::OwnedBluestein` | `q31` + `alloc` | `src/engine/bluestein/owned.rs` |
| `Q15FftPlan` | `rtfft::q15::RfftPlan` | `q15` | `src/engine/rfft/q15/mod.rs` |
| `Q15CfftPlan` | `rtfft::q15::CfftPlan` | `q15` | `src/engine/cfft/q15/mod.rs` |
| `Q15MixedRfftPlan` | `rtfft::q15::MixedRfftPlan` | `q15` | `src/engine/mixed_radix/q15.rs` |
| `Q15MixedCfftPlan` | `rtfft::q15::MixedCfftPlan` | `q15` | `src/engine/mixed_radix/bfp/cfft.rs` |
| `Q15BluesteinPlan` | `rtfft::q15::BluesteinPlan` | `q15` | `src/engine/bluestein/q15.rs` |
| `Q15Fft2dPlan` | `rtfft::q15::Fft2dPlan` | `q15` | `src/engine/nd/bfp/fft2d.rs` |
| `Q15Fft3dPlan` | `rtfft::q15::Fft3dPlan` | `q15` | `src/engine/nd/bfp/fft3d.rs` |
| `Q15StepState` | `rtfft::q15::StepState` | `q15` | `src/engine/rfft/q15/mod.rs` |
| `OwnedQ15Bluestein` | `rtfft::q15::OwnedBluestein` | `q15` + `alloc` | `src/engine/bluestein/owned.rs` |

### 6.2 Module paths

| `0.1.0` path | Now |
|:---|:---|
| `rtfft::backend::Backend`, `rtfft::error::FftError`, `rtfft::fft::FftSize` | `rtfft::Backend`, `rtfft::FftError`, `rtfft::FftSize` |
| `rtfft::fft::FftEngine` | `rtfft::f32::FftEngine` (also at the root) |
| `rtfft::rt_fft::{RtFft, RtFftPlan}` | `rtfft::f32::{RtFft, RfftPlan}` |
| `rtfft::cfft::{CfftF32Plan, MAX_POW2_CFFT_LEN}` | `rtfft::f32::{CfftPlan, MAX_POW2_CFFT_LEN}` (`MAX_POW2_CFFT_LEN` also in `rtfft::f64`) |
| `rtfft::f64_fft::{CfftF64Plan, RtFftF64Plan}` | `rtfft::f64::{CfftPlan, RfftPlan}` |
| `rtfft::mixed_radix::{MAX_MIXED_RADIX_SIZE, is_smooth_235}` | `rtfft::{MAX_MIXED_RADIX_SIZE, is_smooth_235}` |
| `rtfft::bluestein::{MAX_BLUESTEIN_SIZE, bluestein_conv_len, bluestein_fixed_plan_len, bluestein_float_plan_len}` | same names at the root |
| `rtfft::nd::OutputLayout` | `rtfft::OutputLayout` |
| `rtfft::{mixed_radix, bluestein, nd}::<plan>` | table 6.1 |
| `rtfft::q31::*`, `rtfft::q15::*` | unchanged; the plan and state names follow table 6.1 |

### 6.3 Source files

| `b888343` | Now |
|:---|:---|
| `src/backend.rs` | `src/dsp/backend.rs` |
| `src/arch_policy.rs` | `src/dsp/arch_policy.rs` |
| `src/two_table.rs` | `src/dsp/two_table.rs` |
| `src/transpose/mod.rs` | `src/dsp/transpose/mod.rs` |
| `src/transpose/f32_impl.rs` | `src/dsp/transpose/f32_impl.rs` |
| `src/transpose/f64_impl.rs` | `src/dsp/transpose/f64_impl.rs` |
| `src/tables/mod.rs` | `src/dsp/tables/f32_rom/mod.rs` |
| `src/tables/loaders.rs` | `src/dsp/tables/f32_rom/loaders.rs` |
| `src/f64_fft/rom.rs` | `src/dsp/tables/r4_f64.rs` |
| `src/fft.rs` | `src/plan/fft.rs` |
| `src/rt_fft/mod.rs` | `src/engine/rfft/f32/mod.rs` |
| `src/rt_fft/plan.rs` | `src/engine/rfft/f32/plan.rs` |
| `src/rt_fft/engine_trait.rs` | `src/engine/rfft/f32/engine_trait.rs` |
| `src/autotune.rs` | `src/engine/rfft/f32/autotune.rs` |
| `src/engines/mod.rs` | src/engine/rfft/f32/mod.rs (merged: kernel module declarations, `reverse_f32x4`) |
| `src/f64_fft/rfft_plan.rs` | `src/engine/rfft/f64/mod.rs` |
| `src/f64_fft/mod.rs` | `src/engine/cfft/f64/mod.rs` |
| `src/f64_fft/plan.rs` | `src/engine/cfft/f64/plan.rs` |
| `src/f64_fft/aosoa.rs` | `src/engine/cfft/f64/aosoa.rs` |
| `src/f64_fft/scalar.rs` | `src/engine/cfft/f64/scalar.rs` |
| `src/f64_fft/vec.rs` | `src/engine/cfft/f64/vec.rs` |
| `src/cfft/mod.rs` | `src/engine/cfft/mod.rs` |
| `src/cfft/f32_core.rs` | `src/engine/cfft/f32/direct.rs` |
| `src/cfft/f32_plan.rs` | `src/engine/cfft/f32/plan.rs` |
| `src/cfft/f32_simd.rs` | `src/engine/cfft/f32/simd.rs` |
| `src/cfft/four_step.rs` | `src/engine/cfft/four_step/mod.rs` |
| `src/cfft/four_step_col.rs` | `src/engine/cfft/four_step/col.rs` |
| `src/cfft/four_step_scalar.rs` | `src/engine/cfft/four_step/scalar.rs` |
| `src/q31/mod.rs` | `src/engine/rfft/q31/mod.rs` |
| `src/q31/plan.rs` | `src/engine/rfft/q31/plan.rs` |
| `src/q31/raw.rs` | `src/engine/rfft/q31/raw.rs` |
| `src/q31/conv.rs` | `src/engine/rfft/q31/conv.rs` |
| `src/q31/tests.rs` | `src/engine/rfft/q31/tests.rs` |
| `src/q31/cfft.rs` | `src/engine/cfft/q31/mod.rs` |
| `src/q31/radix4.rs` | `src/engine/cfft/q31/radix4.rs` |
| `src/q31/stages.rs` | `src/engine/cfft/q31/stages.rs` |
| `src/q31/bfp.rs` | `src/engine/cfft/q31/bfp.rs` |
| `src/q31/tables.rs` | `src/engine/cfft/q31/tables.rs` |
| `src/q15/mod.rs` | `src/engine/rfft/q15/mod.rs` |
| `src/q15/real.rs` | `src/engine/rfft/q15/real.rs` |
| `src/q15/staged.rs` | `src/engine/rfft/q15/staged.rs` |
| `src/q15/cfft.rs` | `src/engine/cfft/q15/mod.rs` |
| `src/q15/stages.rs` | `src/engine/cfft/q15/stages.rs` |
| `src/q15/helpers.rs` | `src/engine/cfft/q15/helpers.rs` |
| `src/q15/tables.rs` | `src/engine/cfft/q15/tables.rs` |
| `src/mixed_radix/mod.rs` | `src/engine/mixed_radix/mod.rs` |
| `src/mixed_radix/bfp_cfft.rs` | `src/engine/mixed_radix/bfp/cfft.rs` |
| `src/mixed_radix/bfp_core.rs` | `src/engine/mixed_radix/bfp/kernel.rs` |
| `src/mixed_radix/bfp_radix5.rs` | `src/engine/mixed_radix/bfp/radix5.rs` |
| `src/mixed_radix/q31_plan.rs` | `src/engine/mixed_radix/q31.rs` |
| `src/mixed_radix/q15_plan.rs` | `src/engine/mixed_radix/q15.rs` |
| `src/mixed_radix/simd_bands.rs` | `src/engine/mixed_radix/simd_bands.rs` |
| `src/mixed_radix/stockham_io.rs` | `src/engine/mixed_radix/stockham_io.rs` |
| `src/mixed_radix/trig_fixed.rs` | `src/engine/mixed_radix/trig/fixed.rs` |
| `src/mixed_radix/trig_float.rs` | `src/engine/mixed_radix/trig/float.rs` |
| `src/bluestein/mod.rs` | `src/engine/bluestein/mod.rs` |
| `src/bluestein/bfp_core.rs` | `src/engine/bluestein/bfp/kernel.rs` |
| `src/bluestein/bfp_plan.rs` | src/engine/bluestein/q31.rs, src/engine/bluestein/q15.rs (one file per domain; shared buffer checks in src/engine/bluestein/bfp/mod.rs) |
| `src/bluestein/f32_plan.rs` | `src/engine/bluestein/f32.rs` |
| `src/bluestein/f64_plan.rs` | `src/engine/bluestein/f64.rs` |
| `src/bluestein/owned.rs` | `src/engine/bluestein/owned.rs` |
| `src/bluestein/simd_ops.rs` | `src/engine/bluestein/simd_ops.rs` |
| `src/nd/mod.rs` | `src/engine/nd/mod.rs` |
| `src/nd/bfp_2d.rs` | `src/engine/nd/bfp/fft2d.rs` |
| `src/nd/bfp_2d_core.rs` | `src/engine/nd/bfp/fft2d_core.rs` |
| `src/nd/bfp_3d.rs` | `src/engine/nd/bfp/fft3d.rs` |
| `src/nd/bfp_3d_core.rs` | `src/engine/nd/bfp/fft3d_core.rs` |
| `src/nd/bfp_common.rs` | `src/engine/nd/bfp/common.rs` |
| `src/nd/f32_2d.rs` | `src/engine/nd/f32/fft2d.rs` |
| `src/nd/f32_3d.rs` | `src/engine/nd/f32/fft3d.rs` |
| `src/nd/f32_common.rs` | `src/engine/nd/f32/common.rs` |
| `src/nd/f64_2d.rs` | `src/engine/nd/f64/fft2d.rs` |
| `src/nd/f64_3d.rs` | `src/engine/nd/f64/fft3d.rs` |
| `src/nd/f64_common.rs` | `src/engine/nd/f64/common.rs` |
| `src/mixed_radix/f32_ct.rs` | `src/engine/mixed_radix/f32/ct.rs` |
| `src/mixed_radix/f32_ct_odd.rs` | `src/engine/mixed_radix/f32/ct_odd.rs` |
| `src/mixed_radix/f32_ct_small.rs` | `src/engine/mixed_radix/f32/ct_small.rs` |
| `src/mixed_radix/f32_kernels.rs` | `src/engine/mixed_radix/f32/kernels.rs` |
| `src/mixed_radix/f32_plan.rs` | `src/engine/mixed_radix/f32/plan.rs` |
| `src/mixed_radix/f32_rfft.rs` | `src/engine/mixed_radix/f32/rfft.rs` |
| `src/mixed_radix/f32_scalar.rs` | `src/engine/mixed_radix/f32/scalar.rs` |
| `src/mixed_radix/f32_simd.rs` | `src/engine/mixed_radix/f32/simd.rs` |
| `src/mixed_radix/f64_ct.rs` | `src/engine/mixed_radix/f64/ct.rs` |
| `src/mixed_radix/f64_ct_odd.rs` | `src/engine/mixed_radix/f64/ct_odd.rs` |
| `src/mixed_radix/f64_ct_small.rs` | `src/engine/mixed_radix/f64/ct_small.rs` |
| `src/mixed_radix/f64_kernels.rs` | `src/engine/mixed_radix/f64/kernels.rs` |
| `src/mixed_radix/f64_plan.rs` | `src/engine/mixed_radix/f64/plan.rs` |
| `src/mixed_radix/f64_rfft.rs` | `src/engine/mixed_radix/f64/rfft.rs` |
| `src/mixed_radix/f64_scalar.rs` | `src/engine/mixed_radix/f64/scalar.rs` |
| `src/mixed_radix/f64_simd.rs` | `src/engine/mixed_radix/f64/simd.rs` |
| `src/mixed_radix/f64_ct_odd_stage.rs` | `src/engine/mixed_radix/f64/ct_odd_stage.rs` |
| `src/fixed_round.rs` | removed: `rtcore_dsp::fixed::round::{round_shift_even_i32, round_shift_even_i64}` imported directly |
| `src/lib.rs `__internal_bench`` | src/engine/rfft/f32/bench_hooks.rs (re-exported as `rtfft::__internal_bench`) |
| ``Backend::auto_tuned` (src/backend.rs)` | src/engine/rfft/f32/autotune.rs (`impl Backend`), so `dsp` does not import `engine` |
| ``FactorPlan`, `is_smooth_235`, `MAX_MIXED_RADIX_SIZE` (src/mixed_radix/mod.rs)` | `src/plan/factor.rs` |
| ``MAX_BLUESTEIN_SIZE`, `bluestein_*_len` (src/bluestein/mod.rs)` | `src/plan/sizing.rs` |
| ``OutputLayout` (src/nd/mod.rs)` | `src/plan/layout.rs` |

## 7. How the restructuring was verified

- **Bit parity** (`tests/bit_parity.rs`): 271 cases (power-of-two RFFT monolithic and staged, CFFT up to `2^16`, mixed-radix with and without caller twiddles, Bluestein, 2D/3D, Q1.31/Q1.15 including staged) are hashed (FNV-1a over the output bits, SplitMix64 inputs with a fixed seed). The host-independent cases are pinned against `b888343` in `tests/golden/`; CI's `bit-parity` job builds `b888343` and this tree on the same runner (Linux x86-64, Linux AArch64, macOS, Windows) and diffs the scalar- and native-backend hashes of every case.
- **API**: `tests/compat_api.rs` (every alias, every `0.1.0` `q31`/`q15` path), README doctests through `ReadmeDoctests`.
- **Layering**: `scripts/check-layering.py`, 0 problems, 0 debts.
- **Assembly and embedded**: the SM-ENG-006 v3 `asm-audit` profiles and `scripts/check-embedded-asm.py` (stack `<= 512 B` on `riscv32imac` and `thumbv6m`, no soft-float).

## References

- SM-Acoustics, *SM-ENG-001 Layered Model* (Proposed v1) and *SM-ENG-006 v3* (reusable CI and assembly audit), `SM-Acoustics/.github`.
- `rtconv-simd`, `docs/ARCHITECTURE.md` and `scripts/check-layering.py`: the layer model and checker this crate mirrors.
- Rust API Guidelines, *Naming*: C-WORD-ORDER. <https://rust-lang.github.io/api-guidelines/naming.html>
- *The Rust Reference*, the `deprecated` attribute (RFC 1270). <https://doc.rust-lang.org/reference/attributes/diagnostics.html#the-deprecated-attribute>
