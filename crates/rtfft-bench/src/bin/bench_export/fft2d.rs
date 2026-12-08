// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! `fft_2d` cases: square `C2C` 2D roundtrips in `Normal` and `Transposed` spectral layouts.

use crate::cases::{Built, cplx_case, meta};
use rtfft::{Backend, OutputLayout};

fn layout_label(layout: OutputLayout) -> &'static str {
    match layout {
        OutputLayout::Normal => "Normal",
        OutputLayout::Transposed => "Transposed",
    }
}

macro_rules! float_2d {
    ($ty:ty, $plan:ty, $name:expr, $side:expr, $layout:expr) => {{
        match <$plan>::with_options($side, $side, $layout, Backend::auto()) {
            Ok(p) => {
                let mut sc = vec![<$ty>::default(); p.scratch_len()];
                let m = meta::<$ty>($name, "fft_2d", layout_label($layout), $side * $side);
                cplx_case::<$ty>(m, move |re, im| {
                    p.forward_in_place(re, im, &mut sc).unwrap();
                    p.inverse_in_place(re, im, &mut sc).unwrap();
                    0
                })
            }
            Err(e) => Err(format!("{} {}x{}: {e:?}", $name, $side, $side)),
        }
    }};
}

fn q31_2d(side: usize, layout: OutputLayout) -> Built {
    let p = rtfft::q31::Fft2dPlan::with_layout(side, side, layout)
        .map_err(|e| format!("Q31Fft2dPlan {side}x{side}: {e:?}"))?;
    let mut sc = vec![0i32; p.scratch_len()];
    let mut exps = vec![0i32; p.exps_len()];
    let m = meta::<i32>("Q31Fft2dPlan", "fft_2d", layout_label(layout), side * side);
    cplx_case::<i32>(m, move |re, im| {
        p.forward_in_place(re, im, &mut exps, &mut sc).unwrap();
        p.inverse_in_place(re, im, &exps, &mut sc).unwrap()
    })
}

/// All 2D cases for a `side x side` grid (`n` column = `side * side`).
pub fn fft_2d(side: usize) -> Vec<Built> {
    let mut v = Vec::new();
    for layout in [OutputLayout::Normal, OutputLayout::Transposed] {
        v.push(float_2d!(
            f32,
            rtfft::f32::Fft2dPlan,
            "Fft2dF32Plan",
            side,
            layout
        ));
        v.push(float_2d!(
            f64,
            rtfft::f64::Fft2dPlan,
            "Fft2dF64Plan",
            side,
            layout
        ));
        v.push(q31_2d(side, layout));
    }
    v
}
