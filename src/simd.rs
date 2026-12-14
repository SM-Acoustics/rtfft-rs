// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Crate-private view of the vendor-neutral SIMD port of [`rtcore_dsp::simd`].
//!
//! Every kernel in this crate is written against [`Isa`] and [`FloatVec`] and dispatched through
//! [`Kernel`]; no SIMD library is named anywhere else. [`SliceIo`] adds whole-slice loads and
//! stores for kernels that address vectors by sub-slice.

use rtcore_dsp::simd::{FloatVec, Isa, Kernel};

#[cfg(test)]
extern crate std;

/// Everything a kernel module needs: `use crate::simd::prelude::*;`.
pub(crate) mod prelude {
    #[cfg(feature = "f32")]
    pub(crate) use super::Interleave4;
    pub(crate) use super::SliceIo;
    pub(crate) use rtcore_dsp::simd::{FloatVec, Isa, Kernel};
}

/// Loads and stores of a vector from and to a slice of exactly [`FloatVec::LANES`] elements.
///
/// A slice of any other length is a caller bug: it panics (out of line, `#[cold]`), the same
/// contract the kernels had before the port. Prefer [`FloatVec::load`]/[`FloatVec::store`] on
/// exact arrays or the `split_*` cursors where the length is not statically known.
pub(crate) trait SliceIo<I: Isa>: FloatVec<I> {
    /// Loads `src`, which must hold exactly [`FloatVec::LANES`] elements.
    fn from_slice(isa: I, src: &[Self::Elem]) -> Self;
    /// Stores into `dst`, which must hold exactly [`FloatVec::LANES`] elements.
    fn store_slice(self, dst: &mut [Self::Elem]);
}

impl<I: Isa, V: FloatVec<I>> SliceIo<I> for V {
    #[inline(always)]
    fn from_slice(isa: I, src: &[Self::Elem]) -> Self {
        match V::split_load(isa, src) {
            Some((v, [])) => v,
            _ => lane_count_mismatch(src.len(), V::LANES),
        }
    }

    #[inline(always)]
    fn store_slice(self, dst: &mut [Self::Elem]) {
        if dst.len() != V::LANES || self.split_store(dst).is_err() {
            lane_count_mismatch(dst.len(), V::LANES);
        }
    }
}

/// Reports the native `f32` lane count of the instruction set it is dispatched to.
pub(crate) struct NativeF32Lanes;

impl Kernel for NativeF32Lanes {
    type Output = usize;
    #[inline(always)]
    fn run<I: Isa>(self, _isa: I) -> usize {
        <I::F32 as FloatVec<I>>::LANES
    }
}

/// Four-way interleaved loads and stores of 4-lane `f32` vectors (a 4 x 4 transpose).
///
/// `[r0 g0 b0 a0  r1 g1 b1 a1  r2 g2 b2 a2  r3 g3 b3 a3]` <-> `[[r0..r3], [g0..g3], [b0..b3],
/// [a0..a3]]`, built from two rounds of [`FloatVec::interleave`]; the fixed array sizes make
/// both directions panic-free.
#[cfg(feature = "f32")]
pub(crate) trait Interleave4<I: Isa>: FloatVec<I, Elem = f32, Array = [f32; 4]> {
    /// Splits 16 interleaved elements into four stride-4 vectors.
    fn load_four_interleaved(isa: I, src: &[f32; 16]) -> [Self; 4];
    /// Interleaves four vectors into 16 elements; the inverse of
    /// [`Interleave4::load_four_interleaved`].
    fn store_four_interleaved(vectors: [Self; 4], dst: &mut [f32; 16]);
}

#[cfg(feature = "f32")]
impl<I: Isa, V: FloatVec<I, Elem = f32, Array = [f32; 4]>> Interleave4<I> for V {
    #[inline(always)]
    fn load_four_interleaved(isa: I, src: &[f32; 16]) -> [Self; 4] {
        let [
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            c0,
            c1,
            c2,
            c3,
            d0,
            d1,
            d2,
            d3,
        ] = *src;
        transpose4(
            V::load(isa, &[a0, a1, a2, a3]),
            V::load(isa, &[b0, b1, b2, b3]),
            V::load(isa, &[c0, c1, c2, c3]),
            V::load(isa, &[d0, d1, d2, d3]),
        )
    }

    #[inline(always)]
    fn store_four_interleaved(vectors: [Self; 4], dst: &mut [f32; 16]) {
        let [v0, v1, v2, v3] = vectors;
        let out = transpose4(v0, v1, v2, v3);
        for (row, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(out) {
            v.store(row);
        }
    }
}

/// 4 x 4 transpose of `f32` rows `v0..v3`: lane `j` of output `k` is lane `k` of `vj`.
#[cfg(feature = "f32")]
#[inline(always)]
fn transpose4<I: Isa, V: FloatVec<I, Elem = f32, Array = [f32; 4]>>(
    v0: V,
    v1: V,
    v2: V,
    v3: V,
) -> [V; 4] {
    let (t0, t2) = v0.interleave(v2);
    let (t1, t3) = v1.interleave(v3);
    let (o0, o1) = t0.interleave(t1);
    let (o2, o3) = t2.interleave(t3);
    [o0, o1, o2, o3]
}

#[cold]
#[inline(never)]
#[track_caller]
fn lane_count_mismatch(len: usize, lanes: usize) -> ! {
    panic!("SIMD slice of {len} elements for a {lanes}-lane vector")
}

/// Every instruction set this host can run, scalar baseline first (test-only).
#[cfg(test)]
pub(crate) fn test_backends() -> std::vec::Vec<rtcore_dsp::Backend> {
    use rtcore_dsp::Backend;
    let mut out = std::vec![Backend::baseline(), Backend::detect_or_baseline()];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    out.extend(
        [
            Backend::try_sse2(),
            Backend::try_sse4_2(),
            Backend::try_avx2(),
            Backend::try_avx512(),
        ]
        .into_iter()
        .flatten(),
    );
    out
}

/// Runs `$body` once per instruction set this host supports, with `$isa: I` bound to it
/// (test-only). The body is a generic function body: it cannot capture locals.
#[cfg(test)]
macro_rules! for_each_isa {
    (|$isa:ident| $body:block) => {{
        struct ForEachIsa;
        impl $crate::simd::prelude::Kernel for ForEachIsa {
            type Output = ();
            #[allow(unused_variables)]
            fn run<I: $crate::simd::prelude::Isa>(self, $isa: I) $body
        }
        for backend in $crate::simd::test_backends() {
            backend.dispatch(ForEachIsa);
        }
    }};
}
#[cfg(test)]
pub(crate) use for_each_isa;
