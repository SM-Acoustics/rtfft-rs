// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Panic-free Stockham DIT gather/scatter shared by the scalar mixed-radix stages.

/// For every `j < m`, gathers `x[k] = src[(k*m + j)*l + p]` (`k < R`), applies `bfly`, and
/// scatters `y[k]` to `dst[j*R*l + k*l + p]`.
///
/// Strided indices cannot be proven in bounds by LLVM, so plain indexing leaves a
/// `panic_bounds_check` edge in every hot loop (SM-ENG-006 asm audit). `get`/`get_mut` keep
/// the same access pattern without one; the plan guarantees `len >= R*m*l` (checked in debug).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stockham_column<T: Copy + Default, const R: usize>(
    src: (&[T], &[T]),
    dst: (&mut [T], &mut [T]),
    l: usize,
    m: usize,
    p: usize,
    mut bfly: impl FnMut([(T, T); R]) -> [(T, T); R],
) {
    let (sr, si) = src;
    let (dr, di) = dst;
    debug_assert!(p < l && sr.len().min(si.len()).min(dr.len()).min(di.len()) >= R * m * l);
    for j in 0..m {
        let mut x = [(T::default(), T::default()); R];
        for (k, xk) in x.iter_mut().enumerate() {
            let i = (k * m + j) * l + p;
            let (Some(&re), Some(&im)) = (sr.get(i), si.get(i)) else {
                return;
            };
            *xk = (re, im);
        }
        let base = j * R * l + p;
        for (k, (yr, yi)) in bfly(x).into_iter().enumerate() {
            let o = base + k * l;
            let (Some(d_re), Some(d_im)) = (dr.get_mut(o), di.get_mut(o)) else {
                return;
            };
            (*d_re, *d_im) = (yr, yi);
        }
    }
}
