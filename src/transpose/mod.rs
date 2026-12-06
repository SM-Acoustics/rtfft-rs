// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! L1d-tiled matrix transposition with in-register SIMD `W x W` micro-transposes
//! (`zip_low`/`zip_high`, Franchetti & Püschel, CC 2008) and fused Bailey Four-Step twiddle
//! multiplication.

#[cfg(feature = "f32")]
mod f32_impl;
#[cfg(feature = "f64")]
mod f64_impl;

#[cfg(feature = "f32")]
pub(crate) use f32_impl::{
    transpose_tiled_f32, transpose_tiled_f32_scalar, transpose_twiddle_f32,
    transpose_twiddle_f32_scalar,
};
#[cfg(feature = "f64")]
pub(crate) use f64_impl::{
    transpose_2x2_f64, transpose_tiled_f64, transpose_tiled_f64_scalar, transpose_twiddle_f64,
    transpose_twiddle_f64_scalar,
};

#[cfg(test)]
mod tests {
    use super::*;
    use fearless_simd::{Level, dispatch};
    extern crate std;
    use std::vec;

    #[test]
    fn transpose_tiled_matches_scalar_all_edge_shapes() {
        let level = Level::try_detect().unwrap_or(Level::baseline());
        dispatch!(level, simd => {
            for rows in 1usize..=19 {
                for cols in 1usize..=35 {
                    let n = rows * cols;
                    #[cfg(feature = "f32")]
                    {
                        let src: std::vec::Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 3.0).collect();
                        let mut exp = vec![f32::NAN; n];
                        let mut got = vec![f32::NAN; n];
                        transpose_tiled_f32_scalar(&src, &mut exp, rows, cols);
                        transpose_tiled_f32(simd, &src, &mut got, rows, cols);
                        assert_eq!(got, exp, "f32 transpose mismatch at {rows}x{cols}");
                    }
                    #[cfg(feature = "f64")]
                    {
                        let src: std::vec::Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 3.0).collect();
                        let mut exp = vec![f64::NAN; n];
                        let mut got = vec![f64::NAN; n];
                        transpose_tiled_f64_scalar(&src, &mut exp, rows, cols);
                        transpose_tiled_f64(simd, &src, &mut got, rows, cols);
                        assert_eq!(got, exp, "f64 transpose mismatch at {rows}x{cols}");
                    }
                }
            }
        });
    }
}
