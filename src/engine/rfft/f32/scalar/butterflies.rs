// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Pure scalar Radix-4 and Radix-8 in-place butterflies for `engines::scalar`.

use crate::dsp::tables::{FRAC_1_SQRT_2_F32, twiddle_w1_scalar};

/// Scalar 4-point butterfly in-place with twiddles `[c1, s1, c2, s2, c3, s3]`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r4_butterfly_inplace<const INV: bool>(
    b0: &mut [f32; 2],
    b1: &mut [f32; 2],
    b2: &mut [f32; 2],
    b3: &mut [f32; 2],
    tw: [f32; 6],
) {
    let [c1, s1, c2, s2, c3, s3] = tw;
    let (a0r, a0i) = (b0[0], b0[1]);
    let (x1r, x1i) = (b1[0], b1[1]);
    let (x2r, x2i) = (b2[0], b2[1]);
    let (x3r, x3i) = (b3[0], b3[1]);

    let (a1r, a1i, a2r, a2i, a3r, a3i) = if INV {
        (
            x1r * c1 - x1i * s1,
            x1r * s1 + x1i * c1,
            x2r * c2 - x2i * s2,
            x2r * s2 + x2i * c2,
            x3r * c3 - x3i * s3,
            x3r * s3 + x3i * c3,
        )
    } else {
        (
            x1r * c1 + x1i * s1,
            x1i * c1 - x1r * s1,
            x2r * c2 + x2i * s2,
            x2i * c2 - x2r * s2,
            x3r * c3 + x3i * s3,
            x3i * c3 - x3r * s3,
        )
    };

    let (t0r, t0i) = (a0r + a2r, a0i + a2i);
    let (t1r, t1i) = (a0r - a2r, a0i - a2i);
    let (t2r, t2i) = (a1r + a3r, a1i + a3i);
    let (t3r, t3i) = (a1r - a3r, a1i - a3i);

    b0[0] = t0r + t2r;
    b0[1] = t0i + t2i;
    b2[0] = t0r - t2r;
    b2[1] = t0i - t2i;
    if INV {
        b1[0] = t1r - t3i;
        b1[1] = t1i + t3r;
        b3[0] = t1r + t3i;
        b3[1] = t1i - t3r;
    } else {
        b1[0] = t1r + t3i;
        b1[1] = t1i - t3r;
        b3[0] = t1r - t3i;
        b3[1] = t1i + t3r;
    }
}

/// Processes 4 adjacent Radix-4 butterflies matching a `TW_R4_PKT` `[c1(4), s1(4), c2(4), s2(4),
/// c3(4), s3(4)]` packet. Pure scalar array arithmetic with contiguous 4-element lanes so LLVM can
/// auto-vectorize on SIMD-capable CPUs while remaining 100% safe `no_std` scalar Rust.
#[cfg(not(feature = "compact-fft-rom"))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r4_butterfly_pkt4<const INV: bool>(
    c0: &mut [[f32; 2]; 4],
    c1: &mut [[f32; 2]; 4],
    c2: &mut [[f32; 2]; 4],
    c3: &mut [[f32; 2]; 4],
    pkt: &[f32; 24],
) {
    let a0r = [c0[0][0], c0[1][0], c0[2][0], c0[3][0]];
    let a0i = [c0[0][1], c0[1][1], c0[2][1], c0[3][1]];
    let x1r = [c1[0][0], c1[1][0], c1[2][0], c1[3][0]];
    let x1i = [c1[0][1], c1[1][1], c1[2][1], c1[3][1]];
    let x2r = [c2[0][0], c2[1][0], c2[2][0], c2[3][0]];
    let x2i = [c2[0][1], c2[1][1], c2[2][1], c2[3][1]];
    let x3r = [c3[0][0], c3[1][0], c3[2][0], c3[3][0]];
    let x3i = [c3[0][1], c3[1][1], c3[2][1], c3[3][1]];

    let mut y0r = [0.0f32; 4];
    let mut y0i = [0.0f32; 4];
    let mut y1r = [0.0f32; 4];
    let mut y1i = [0.0f32; 4];
    let mut y2r = [0.0f32; 4];
    let mut y2i = [0.0f32; 4];
    let mut y3r = [0.0f32; 4];
    let mut y3i = [0.0f32; 4];

    for i in 0..4 {
        let (w1c, w1s) = (pkt[i], pkt[4 + i]);
        let (w2c, w2s) = (pkt[8 + i], pkt[12 + i]);
        let (w3c, w3s) = (pkt[16 + i], pkt[20 + i]);

        let (a1r, a1i, a2r, a2i, a3r, a3i) = if INV {
            (
                x1r[i] * w1c - x1i[i] * w1s,
                x1r[i] * w1s + x1i[i] * w1c,
                x2r[i] * w2c - x2i[i] * w2s,
                x2r[i] * w2s + x2i[i] * w2c,
                x3r[i] * w3c - x3i[i] * w3s,
                x3r[i] * w3s + x3i[i] * w3c,
            )
        } else {
            (
                x1r[i] * w1c + x1i[i] * w1s,
                x1i[i] * w1c - x1r[i] * w1s,
                x2r[i] * w2c + x2i[i] * w2s,
                x2i[i] * w2c - x2r[i] * w2s,
                x3r[i] * w3c + x3i[i] * w3s,
                x3i[i] * w3c - x3r[i] * w3s,
            )
        };

        let (t0r, t0i) = (a0r[i] + a2r, a0i[i] + a2i);
        let (t1r, t1i) = (a0r[i] - a2r, a0i[i] - a2i);
        let (t2r, t2i) = (a1r + a3r, a1i + a3i);
        let (t3r, t3i) = (a1r - a3r, a1i - a3i);

        y0r[i] = t0r + t2r;
        y0i[i] = t0i + t2i;
        y2r[i] = t0r - t2r;
        y2i[i] = t0i - t2i;
        if INV {
            y1r[i] = t1r - t3i;
            y1i[i] = t1i + t3r;
            y3r[i] = t1r + t3i;
            y3i[i] = t1i - t3r;
        } else {
            y1r[i] = t1r + t3i;
            y1i[i] = t1i - t3r;
            y3r[i] = t1r - t3i;
            y3i[i] = t1i + t3r;
        }
    }

    for i in 0..4 {
        c0[i] = [y0r[i], y0i[i]];
        c1[i] = [y1r[i], y1i[i]];
        c2[i] = [y2r[i], y2i[i]];
        c3[i] = [y3r[i], y3i[i]];
    }
}

/// Core 4-point DFT (`W = 1`, 0 multiplications).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn dft4<const INV: bool>(
    x0: [f32; 2],
    x1: [f32; 2],
    x2: [f32; 2],
    x3: [f32; 2],
) -> [[f32; 2]; 4] {
    let (a0r, a0i) = (x0[0] + x2[0], x0[1] + x2[1]);
    let (a1r, a1i) = (x0[0] - x2[0], x0[1] - x2[1]);
    let (a2r, a2i) = (x1[0] + x3[0], x1[1] + x3[1]);
    let (a3r, a3i) = (x1[0] - x3[0], x1[1] - x3[1]);
    if INV {
        [
            [a0r + a2r, a0i + a2i],
            [a1r - a3i, a1i + a3r],
            [a0r - a2r, a0i - a2i],
            [a1r + a3i, a1i - a3r],
        ]
    } else {
        [
            [a0r + a2r, a0i + a2i],
            [a1r + a3i, a1i - a3r],
            [a0r - a2r, a0i - a2i],
            [a1r - a3i, a1i + a3r],
        ]
    }
}

/// Core 8-point DFT (2 multiplies by `FRAC_1_SQRT_2_F32` per complex half).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn dft8<const INV: bool>(x: [[f32; 2]; 8]) -> [[f32; 2]; 8] {
    let c = FRAC_1_SQRT_2_F32;
    let e = dft4::<INV>(x[0], x[2], x[4], x[6]);
    let o = dft4::<INV>(x[1], x[3], x[5], x[7]);

    let (t1r, t1i, t2r, t2i, t3r, t3i) = if INV {
        (
            (o[1][0] - o[1][1]) * c,
            (o[1][0] + o[1][1]) * c,
            -o[2][1],
            o[2][0],
            -(o[3][0] + o[3][1]) * c,
            (o[3][0] - o[3][1]) * c,
        )
    } else {
        (
            (o[1][0] + o[1][1]) * c,
            (o[1][1] - o[1][0]) * c,
            o[2][1],
            -o[2][0],
            (o[3][1] - o[3][0]) * c,
            -(o[3][0] + o[3][1]) * c,
        )
    };

    [
        [e[0][0] + o[0][0], e[0][1] + o[0][1]],
        [e[1][0] + t1r, e[1][1] + t1i],
        [e[2][0] + t2r, e[2][1] + t2i],
        [e[3][0] + t3r, e[3][1] + t3i],
        [e[0][0] - o[0][0], e[0][1] - o[0][1]],
        [e[1][0] - t1r, e[1][1] - t1i],
        [e[2][0] - t2r, e[2][1] - t2i],
        [e[3][0] - t3r, e[3][1] - t3i],
    ]
}

/// Twiddle lookup for Radix-4 stage `q = 4` (`k = 0..4`), `0 B` extra ROM.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn r4_tw_q4(k: usize) -> [f32; 6] {
    let (c1, s1) = twiddle_w1_scalar(4, k);
    let (c2, s2) = match k {
        0 => (1.0, 0.0),
        1 => (FRAC_1_SQRT_2_F32, FRAC_1_SQRT_2_F32),
        2 => (0.0, 1.0),
        _ => (-FRAC_1_SQRT_2_F32, FRAC_1_SQRT_2_F32),
    };
    [c1, s1, c2, s2, c1 * c2 - s1 * s2, c1 * s2 + s1 * c2]
}
