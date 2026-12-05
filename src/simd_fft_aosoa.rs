// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Experimental AoSoA-4 (`[re0..3, im0..3]`, 32 B / half cache line per 4 complex samples)
//! Stockham Radix-4 / Radix-8 kernel for 4-lane SIMD targets (AArch64 NEON, x86 SSE, WASM128).
//!
//! ## Zero-Extra-RAM Two-Half Representation
//! Every `M`-point complex buffer (`2 * M` floats = `M / 4` packets of 8 floats) is passed as
//! `(lo, hi)` of length `M` floats each (`0..M/2` and `M/2..M`). Both `scratch[..2*M]` and
//! `(spec_re[..M], spec_im[..M])` share this representation (`scratch_len_f32 == N`).
//!
//! ## Packed Radix-4 Twiddle ROM (`TW_R4_PKT`)
//! Under the default ROM profile (`not(feature = "compact-fft-rom")`), `W^1`, `W^2` (including
//! Q2 rotation), and `W^3` are precomputed in `f64` (IEEE 754 RNE) and packed per 4-lane packet
//! `[c1(4), s1(4), c2(4), s2(4), c3(4), s3(4)]` (96 B = 3x `ldp q` from 1 single pointer),
//! reducing active memory streams to **9** (4 in + 4 out + 1 twiddle), eliminating `W^3`
//! synthesis and `fneg` in all Stockham stages `s >= 16` and the final inverse interleave stage.

use crate::simd_fft_tables::{FRAC_1_SQRT_2_F32, load_w1_f32x4, twiddle_w1_scalar};
#[cfg(not(feature = "compact-fft-rom"))]
use crate::simd_fft_tables::{tw_r4_pkts, tw_w1_slices};
use fearless_simd::{Simd, f32x4, prelude::*};

/// Computes `W^3 = W^1 * W^2` with `fmls`-friendly FMA (zero `fneg` on NEON).
macro_rules! compute_w3_f32x4 {
    ($c1:expr, $s1:expr, $c2:expr, $s2:expr) => {{
        let c3 = (-$s1).mul_add($s2, $c1 * $c2);
        let s3 = $c1.mul_add($s2, $s1 * $c2);
        (c3, s3)
    }};
}

/// Radix-4 complex butterfly on `f32x4` with `fmls`-friendly FMA (`(-a).mul_add(b, acc)`).
macro_rules! r4_bfly_f32x4 {
    ($a0r:expr, $a0i:expr, $x1r:expr, $x1i:expr, $x2r:expr, $x2i:expr, $x3r:expr, $x3i:expr,
     $c1:expr, $s1:expr, $c2:expr, $s2:expr, $c3:expr, $s3:expr, $inverse:expr) => {{
        let (a1r, a1i, a2r, a2i, a3r, a3i) = if !$inverse {
            (
                $x1r.mul_add($c1, $x1i * $s1),
                (-$x1r).mul_add($s1, $x1i * $c1),
                $x2r.mul_add($c2, $x2i * $s2),
                (-$x2r).mul_add($s2, $x2i * $c2),
                $x3r.mul_add($c3, $x3i * $s3),
                (-$x3r).mul_add($s3, $x3i * $c3),
            )
        } else {
            (
                (-$x1i).mul_add($s1, $x1r * $c1),
                $x1r.mul_add($s1, $x1i * $c1),
                (-$x2i).mul_add($s2, $x2r * $c2),
                $x2r.mul_add($s2, $x2i * $c2),
                (-$x3i).mul_add($s3, $x3r * $c3),
                $x3r.mul_add($s3, $x3i * $c3),
            )
        };
        let t0r = $a0r + a2r;
        let t0i = $a0i + a2i;
        let t1r = $a0r - a2r;
        let t1i = $a0i - a2i;
        let t2r = a1r + a3r;
        let t2i = a1i + a3i;
        let t3r = a1r - a3r;
        let t3i = a1i - a3i;
        if !$inverse {
            (
                t0r + t2r,
                t0i + t2i,
                t1r + t3i,
                t1i - t3r,
                t0r - t2r,
                t0i - t2i,
                t1r - t3i,
                t1i + t3r,
            )
        } else {
            (
                t0r + t2r,
                t0i + t2i,
                t1r - t3i,
                t1i + t3r,
                t0r - t2r,
                t0i - t2i,
                t1r + t3i,
                t1i - t3r,
            )
        }
    }};
}

#[inline(always)]
fn load_pkt<S: Simd>(simd: S, pkt: &[f32; 8]) -> (f32x4<S>, f32x4<S>) {
    (
        f32x4::from_slice(simd, &pkt[0..4]),
        f32x4::from_slice(simd, &pkt[4..8]),
    )
}

#[inline(always)]
fn store_pkt<S: Simd>(re: f32x4<S>, im: f32x4<S>, dst: &mut [f32; 8]) {
    re.store_slice(&mut dst[0..4]);
    im.store_slice(&mut dst[4..8]);
}

#[cfg(not(feature = "compact-fft-rom"))]
#[allow(clippy::type_complexity)]
#[inline(always)]
fn load_tw_r4_pkt<S: Simd>(
    simd: S,
    pkt: &[f32; 24],
) -> (f32x4<S>, f32x4<S>, f32x4<S>, f32x4<S>, f32x4<S>, f32x4<S>) {
    (
        f32x4::from_slice(simd, &pkt[0..4]),
        f32x4::from_slice(simd, &pkt[4..8]),
        f32x4::from_slice(simd, &pkt[8..12]),
        f32x4::from_slice(simd, &pkt[12..16]),
        f32x4::from_slice(simd, &pkt[16..20]),
        f32x4::from_slice(simd, &pkt[20..24]),
    )
}

#[inline(always)]
fn transpose_4x4<S: Simd>(v: [f32x4<S>; 4]) -> [f32x4<S>; 4] {
    let a0 = v[0].zip_low(v[2]);
    let a1 = v[0].zip_high(v[2]);
    let b0 = v[1].zip_low(v[3]);
    let b1 = v[1].zip_high(v[3]);
    [
        a0.zip_low(b0),
        a0.zip_high(b0),
        a1.zip_low(b1),
        a1.zip_high(b1),
    ]
}

#[inline(always)]
fn reverse_f32x4<S: Simd>(simd: S, v: f32x4<S>) -> f32x4<S> {
    let a = *v;
    f32x4::from_slice(simd, &[a[3], a[2], a[1], a[0]])
}

/// Slides 2 `f32x4` vectors left by 1 lane: `[lo[1], lo[2], lo[3], hi[0]]` (NEON `ext #4`).
#[inline(always)]
fn ext1_f32x4<S: Simd>(simd: S, lo: f32x4<S>, hi: f32x4<S>) -> f32x4<S> {
    let a = *lo;
    let b = *hi;
    f32x4::from_slice(simd, &[a[1], a[2], a[3], b[0]])
}

/// Slides 2 `f32x4` vectors right by 1 lane: `[prev[3], cur[0], cur[1], cur[2]]` (NEON `ext #12`).
#[inline(always)]
fn ext3_f32x4<S: Simd>(simd: S, prev: f32x4<S>, cur: f32x4<S>) -> f32x4<S> {
    let a = *prev;
    let b = *cur;
    f32x4::from_slice(simd, &[a[3], b[0], b[1], b[2]])
}

#[inline(always)]
fn store_4_pkts<S: Simd>(r: [f32x4<S>; 4], i: [f32x4<S>; 4], dst: &mut [f32; 32]) {
    let tr = transpose_4x4(r);
    let ti = transpose_4x4(i);
    tr[0].store_slice(&mut dst[0..4]);
    ti[0].store_slice(&mut dst[4..8]);
    tr[1].store_slice(&mut dst[8..12]);
    ti[1].store_slice(&mut dst[12..16]);
    tr[2].store_slice(&mut dst[16..20]);
    ti[2].store_slice(&mut dst[20..24]);
    tr[3].store_slice(&mut dst[24..28]);
    ti[3].store_slice(&mut dst[28..32]);
}

#[inline(always)]
fn store_8_pkts<S: Simd>(r: [f32x4<S>; 8], i: [f32x4<S>; 8], dst: &mut [f32; 64]) {
    let tr_lo = transpose_4x4([r[0], r[1], r[2], r[3]]);
    let tr_hi = transpose_4x4([r[4], r[5], r[6], r[7]]);
    let ti_lo = transpose_4x4([i[0], i[1], i[2], i[3]]);
    let ti_hi = transpose_4x4([i[4], i[5], i[6], i[7]]);
    for k in 0..4 {
        let base = k * 16;
        tr_lo[k].store_slice(&mut dst[base..base + 4]);
        ti_lo[k].store_slice(&mut dst[base + 4..base + 8]);
        tr_hi[k].store_slice(&mut dst[base + 8..base + 12]);
        ti_hi[k].store_slice(&mut dst[base + 12..base + 16]);
    }
}

/// Pass 0 forward Stockham Radix-4 from interleaved `time_in[..2*m]` into AoSoA-4 `(dst_lo, dst_hi)`.
#[inline(always)]
fn pass0_r4_time_half<S: Simd>(
    simd: S,
    t0: &[f32],
    t1: &[f32],
    t2: &[f32],
    t3: &[f32],
    dst: &mut [f32],
) {
    for ((((c0, c1), (c2, c3)), out),) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0.iter())
        .zip(
            t2.as_chunks::<8>()
                .0
                .iter()
                .zip(t3.as_chunks::<8>().0.iter()),
        )
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
        .map(|x| (x,))
    {
        let (r0, i0) =
            f32x4::from_slice(simd, &c0[..4]).deinterleave(f32x4::from_slice(simd, &c0[4..8]));
        let (r1, i1) =
            f32x4::from_slice(simd, &c1[..4]).deinterleave(f32x4::from_slice(simd, &c1[4..8]));
        let (r2, i2) =
            f32x4::from_slice(simd, &c2[..4]).deinterleave(f32x4::from_slice(simd, &c2[4..8]));
        let (r3, i3) =
            f32x4::from_slice(simd, &c3[..4]).deinterleave(f32x4::from_slice(simd, &c3[4..8]));

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        store_4_pkts(
            [a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i],
            [a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r],
            out,
        );
    }
}

#[inline(always)]
fn stockham_r4_pass0_time_aosoa<S: Simd>(
    simd: S,
    time_in: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 2;
    let hq2 = q2 / 2;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, t3) = rest.split_at(q2);
    let (t0_a, t0_b) = t0.split_at(hq2);
    let (t1_a, t1_b) = t1.split_at(hq2);
    let (t2_a, t2_b) = t2.split_at(hq2);
    let (t3_a, t3_b) = t3.split_at(hq2);

    pass0_r4_time_half(simd, t0_a, t1_a, t2_a, t3_a, &mut dst_lo[..m]);
    pass0_r4_time_half(simd, t0_b, t1_b, t2_b, t3_b, &mut dst_hi[..m]);
}

/// Pass 0 forward Stockham Radix-8 from interleaved `time_in[..2*m]` into AoSoA-4 `(dst_lo, dst_hi)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn pass0_r8_time_half<S: Simd>(
    simd: S,
    t0: &[f32],
    t1: &[f32],
    t2: &[f32],
    t3: &[f32],
    t4: &[f32],
    t5: &[f32],
    t6: &[f32],
    t7: &[f32],
    dst: &mut [f32],
) {
    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    for ((((c0, c1), (c2, c3)), ((c4, c5), (c6, c7))), out) in t0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(t1.as_chunks::<8>().0.iter())
        .zip(
            t2.as_chunks::<8>()
                .0
                .iter()
                .zip(t3.as_chunks::<8>().0.iter()),
        )
        .zip(
            t4.as_chunks::<8>()
                .0
                .iter()
                .zip(t5.as_chunks::<8>().0.iter())
                .zip(
                    t6.as_chunks::<8>()
                        .0
                        .iter()
                        .zip(t7.as_chunks::<8>().0.iter()),
                ),
        )
        .zip(dst.as_chunks_mut::<64>().0.iter_mut())
    {
        let (r0, i0) =
            f32x4::from_slice(simd, &c0[..4]).deinterleave(f32x4::from_slice(simd, &c0[4..8]));
        let (r1, i1) =
            f32x4::from_slice(simd, &c1[..4]).deinterleave(f32x4::from_slice(simd, &c1[4..8]));
        let (r2, i2) =
            f32x4::from_slice(simd, &c2[..4]).deinterleave(f32x4::from_slice(simd, &c2[4..8]));
        let (r3, i3) =
            f32x4::from_slice(simd, &c3[..4]).deinterleave(f32x4::from_slice(simd, &c3[4..8]));
        let (r4, i4) =
            f32x4::from_slice(simd, &c4[..4]).deinterleave(f32x4::from_slice(simd, &c4[4..8]));
        let (r5, i5) =
            f32x4::from_slice(simd, &c5[..4]).deinterleave(f32x4::from_slice(simd, &c5[4..8]));
        let (r6, i6) =
            f32x4::from_slice(simd, &c6[..4]).deinterleave(f32x4::from_slice(simd, &c6[4..8]));
        let (r7, i7) =
            f32x4::from_slice(simd, &c7[..4]).deinterleave(f32x4::from_slice(simd, &c7[4..8]));

        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
        let a2r = r2 + r6;
        let a2i = i2 + i6;
        let a3r = r2 - r6;
        let a3i = i2 - i6;
        let e0r = a0r + a2r;
        let e0i = a0i + a2i;
        let e2r = a0r - a2r;
        let e2i = a0i - a2i;
        let e1r = a1r + a3i;
        let e1i = a1i - a3r;
        let e3r = a1r - a3i;
        let e3i = a1i + a3r;

        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
        let b2r = r3 + r7;
        let b2i = i3 + i7;
        let b3r = r3 - r7;
        let b3i = i3 - i7;
        let o0r = b0r + b2r;
        let o0i = b0i + b2i;
        let o2r = b0r - b2r;
        let o2i = b0i - b2i;
        let o1r = b1r + b3i;
        let o1i = b1i - b3r;
        let o3r = b1r - b3i;
        let o3i = b1i + b3r;

        let t1r = (o1r + o1i) * c;
        let t1i = (o1i - o1r) * c;
        let t2r = o2i;
        let t2i = -o2r;
        let t3r = (o3i - o3r) * c;
        let t3i = -(o3r + o3i) * c;

        store_8_pkts(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + t2r,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - t2r,
                e3r - t3r,
            ],
            [
                e0i + o0i,
                e1i + t1i,
                e2i + t2i,
                e3i + t3i,
                e0i - o0i,
                e1i - t1i,
                e2i - t2i,
                e3i - t3i,
            ],
            out,
        );
    }
}

#[inline(always)]
fn stockham_r8_pass0_time_aosoa<S: Simd>(
    simd: S,
    time_in: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 4;
    let (t0, rest) = time_in[..2 * m].split_at(q2);
    let (t1, rest) = rest.split_at(q2);
    let (t2, rest) = rest.split_at(q2);
    let (t3, rest) = rest.split_at(q2);
    let (t4, rest) = rest.split_at(q2);
    let (t5, rest) = rest.split_at(q2);
    let (t6, t7) = rest.split_at(q2);

    if m == 32 {
        let mut tmp = [0.0f32; 64];
        pass0_r8_time_half(simd, t0, t1, t2, t3, t4, t5, t6, t7, &mut tmp);
        dst_lo[..32].copy_from_slice(&tmp[..32]);
        dst_hi[..32].copy_from_slice(&tmp[32..64]);
        return;
    }

    let hq2 = q2 / 2;
    let (t0_a, t0_b) = t0.split_at(hq2);
    let (t1_a, t1_b) = t1.split_at(hq2);
    let (t2_a, t2_b) = t2.split_at(hq2);
    let (t3_a, t3_b) = t3.split_at(hq2);
    let (t4_a, t4_b) = t4.split_at(hq2);
    let (t5_a, t5_b) = t5.split_at(hq2);
    let (t6_a, t6_b) = t6.split_at(hq2);
    let (t7_a, t7_b) = t7.split_at(hq2);

    pass0_r8_time_half(
        simd,
        t0_a,
        t1_a,
        t2_a,
        t3_a,
        t4_a,
        t5_a,
        t6_a,
        t7_a,
        &mut dst_lo[..m],
    );
    pass0_r8_time_half(
        simd,
        t0_b,
        t1_b,
        t2_b,
        t3_b,
        t4_b,
        t5_b,
        t6_b,
        t7_b,
        &mut dst_hi[..m],
    );
}

/// Pass 0 inverse Stockham Radix-4 on AoSoA-4 `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[inline(always)]
fn pass0_r4_aosoa_inv_half<S: Simd>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
) {
    for ((((p0, p1), (p2, p3)), out),) in q0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(q1.as_chunks::<8>().0.iter())
        .zip(
            q2.as_chunks::<8>()
                .0
                .iter()
                .zip(q3.as_chunks::<8>().0.iter()),
        )
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
        .map(|x| (x,))
    {
        let (r0, i0) = load_pkt(simd, p0);
        let (r1, i1) = load_pkt(simd, p1);
        let (r2, i2) = load_pkt(simd, p2);
        let (r3, i3) = load_pkt(simd, p3);

        let a0r = r0 + r2;
        let a0i = i0 + i2;
        let a1r = r0 - r2;
        let a1i = i0 - i2;
        let a2r = r1 + r3;
        let a2i = i1 + i3;
        let a3r = r1 - r3;
        let a3i = i1 - i3;

        store_4_pkts(
            [a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i],
            [a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r],
            out,
        );
    }
}

#[inline(always)]
fn stockham_r4_pass0_aosoa_inv<S: Simd>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 2;
    let hq2 = q2 / 2;
    let (q0, q1) = src_lo[..m].split_at(q2);
    let (q2s, q3) = src_hi[..m].split_at(q2);
    let (q0_a, q0_b) = q0.split_at(hq2);
    let (q1_a, q1_b) = q1.split_at(hq2);
    let (q2_a, q2_b) = q2s.split_at(hq2);
    let (q3_a, q3_b) = q3.split_at(hq2);

    pass0_r4_aosoa_inv_half(simd, q0_a, q1_a, q2_a, q3_a, &mut dst_lo[..m]);
    pass0_r4_aosoa_inv_half(simd, q0_b, q1_b, q2_b, q3_b, &mut dst_hi[..m]);
}

/// Pass 0 inverse Stockham Radix-8 on AoSoA-4 `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn pass0_r8_aosoa_inv_half<S: Simd>(
    simd: S,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    s4: &[f32],
    s5: &[f32],
    s6: &[f32],
    s7: &[f32],
    dst: &mut [f32],
) {
    let c = f32x4::splat(simd, FRAC_1_SQRT_2_F32);
    for ((((p0, p1), (p2, p3)), ((p4, p5), (p6, p7))), out) in s0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(s1.as_chunks::<8>().0.iter())
        .zip(
            s2.as_chunks::<8>()
                .0
                .iter()
                .zip(s3.as_chunks::<8>().0.iter()),
        )
        .zip(
            s4.as_chunks::<8>()
                .0
                .iter()
                .zip(s5.as_chunks::<8>().0.iter())
                .zip(
                    s6.as_chunks::<8>()
                        .0
                        .iter()
                        .zip(s7.as_chunks::<8>().0.iter()),
                ),
        )
        .zip(dst.as_chunks_mut::<64>().0.iter_mut())
    {
        let (r0, i0) = load_pkt(simd, p0);
        let (r1, i1) = load_pkt(simd, p1);
        let (r2, i2) = load_pkt(simd, p2);
        let (r3, i3) = load_pkt(simd, p3);
        let (r4, i4) = load_pkt(simd, p4);
        let (r5, i5) = load_pkt(simd, p5);
        let (r6, i6) = load_pkt(simd, p6);
        let (r7, i7) = load_pkt(simd, p7);

        let a0r = r0 + r4;
        let a0i = i0 + i4;
        let a1r = r0 - r4;
        let a1i = i0 - i4;
        let a2r = r2 + r6;
        let a2i = i2 + i6;
        let a3r = r2 - r6;
        let a3i = i2 - i6;
        let e0r = a0r + a2r;
        let e0i = a0i + a2i;
        let e2r = a0r - a2r;
        let e2i = a0i - a2i;
        let e1r = a1r - a3i;
        let e1i = a1i + a3r;
        let e3r = a1r + a3i;
        let e3i = a1i - a3r;

        let b0r = r1 + r5;
        let b0i = i1 + i5;
        let b1r = r1 - r5;
        let b1i = i1 - i5;
        let b2r = r3 + r7;
        let b2i = i3 + i7;
        let b3r = r3 - r7;
        let b3i = i3 - i7;
        let o0r = b0r + b2r;
        let o0i = b0i + b2i;
        let o2r = b0r - b2r;
        let o2i = b0i - b2i;
        let o1r = b1r - b3i;
        let o1i = b1i + b3r;
        let o3r = b1r + b3i;
        let o3i = b1i - b3r;

        let t1r = (o1r - o1i) * c;
        let t1i = (o1r + o1i) * c;
        let t2r = -o2i;
        let t2i = o2r;
        let t3r = -(o3r + o3i) * c;
        let t3i = (o3r - o3i) * c;

        store_8_pkts(
            [
                e0r + o0r,
                e1r + t1r,
                e2r + t2r,
                e3r + t3r,
                e0r - o0r,
                e1r - t1r,
                e2r - t2r,
                e3r - t3r,
            ],
            [
                e0i + o0i,
                e1i + t1i,
                e2i + t2i,
                e3i + t3i,
                e0i - o0i,
                e1i - t1i,
                e2i - t2i,
                e3i - t3i,
            ],
            out,
        );
    }
}

#[inline(always)]
fn stockham_r8_pass0_aosoa_inv<S: Simd>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let q2 = m / 4;
    let (s0, rest) = src_lo[..m].split_at(q2);
    let (s1, rest) = rest.split_at(q2);
    let (s2, s3) = rest.split_at(q2);
    let (s4, rest) = src_hi[..m].split_at(q2);
    let (s5, rest) = rest.split_at(q2);
    let (s6, s7) = rest.split_at(q2);

    if m == 32 {
        let mut tmp = [0.0f32; 64];
        pass0_r8_aosoa_inv_half(simd, s0, s1, s2, s3, s4, s5, s6, s7, &mut tmp);
        dst_lo[..32].copy_from_slice(&tmp[..32]);
        dst_hi[..32].copy_from_slice(&tmp[32..64]);
        return;
    }

    let hq2 = q2 / 2;
    let (s0_a, s0_b) = s0.split_at(hq2);
    let (s1_a, s1_b) = s1.split_at(hq2);
    let (s2_a, s2_b) = s2.split_at(hq2);
    let (s3_a, s3_b) = s3.split_at(hq2);
    let (s4_a, s4_b) = s4.split_at(hq2);
    let (s5_a, s5_b) = s5.split_at(hq2);
    let (s6_a, s6_b) = s6.split_at(hq2);
    let (s7_a, s7_b) = s7.split_at(hq2);

    pass0_r8_aosoa_inv_half(
        simd,
        s0_a,
        s1_a,
        s2_a,
        s3_a,
        s4_a,
        s5_a,
        s6_a,
        s7_a,
        &mut dst_lo[..m],
    );
    pass0_r8_aosoa_inv_half(
        simd,
        s0_b,
        s1_b,
        s2_b,
        s3_b,
        s4_b,
        s5_b,
        s6_b,
        s7_b,
        &mut dst_hi[..m],
    );
}

/// Register-hoisted AoSoA-4 Stockham Radix-4 stage for `s == 4` (4 input streams + 1 output stream).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_s4_half_aosoa<S: Simd, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    c1: f32x4<S>,
    s1: f32x4<S>,
    c2: f32x4<S>,
    s2: f32x4<S>,
    c3: f32x4<S>,
    s3: f32x4<S>,
) {
    for ((((p0, p1), (p2, p3)), out),) in q0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(q1.as_chunks::<8>().0.iter())
        .zip(
            q2.as_chunks::<8>()
                .0
                .iter()
                .zip(q3.as_chunks::<8>().0.iter()),
        )
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
        .map(|x| (x,))
    {
        let (r0, i0) = load_pkt(simd, p0);
        let (r1, i1) = load_pkt(simd, p1);
        let (r2, i2) = load_pkt(simd, p2);
        let (r3, i3) = load_pkt(simd, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly_f32x4!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, INVERSE
        );
        y0r.store_slice(&mut out[0..4]);
        y0i.store_slice(&mut out[4..8]);
        y1r.store_slice(&mut out[8..12]);
        y1i.store_slice(&mut out[12..16]);
        y2r.store_slice(&mut out[16..20]);
        y2i.store_slice(&mut out[20..24]);
        y3r.store_slice(&mut out[24..28]);
        y3i.store_slice(&mut out[28..32]);
    }
}

/// Register-hoisted AoSoA-4 Stockham Radix-4 stage for `s == 8` (2 sequential passes: lo then hi).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_s8_half_aosoa<S: Simd, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    c1_lo: f32x4<S>,
    s1_lo: f32x4<S>,
    c2_lo: f32x4<S>,
    s2_lo: f32x4<S>,
    c3_lo: f32x4<S>,
    s3_lo: f32x4<S>,
    c1_hi: f32x4<S>,
    s1_hi: f32x4<S>,
    c2_hi: f32x4<S>,
    s2_hi: f32x4<S>,
    c3_hi: f32x4<S>,
    s3_hi: f32x4<S>,
) {
    for ((((p0, p1), (p2, p3)), out),) in q0
        .as_chunks::<16>()
        .0
        .iter()
        .zip(q1.as_chunks::<16>().0.iter())
        .zip(
            q2.as_chunks::<16>()
                .0
                .iter()
                .zip(q3.as_chunks::<16>().0.iter()),
        )
        .zip(dst.as_chunks_mut::<64>().0.iter_mut())
        .map(|x| (x,))
    {
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly_f32x4!(
            f32x4::from_slice(simd, &p0[0..4]),
            f32x4::from_slice(simd, &p0[4..8]),
            f32x4::from_slice(simd, &p1[0..4]),
            f32x4::from_slice(simd, &p1[4..8]),
            f32x4::from_slice(simd, &p2[0..4]),
            f32x4::from_slice(simd, &p2[4..8]),
            f32x4::from_slice(simd, &p3[0..4]),
            f32x4::from_slice(simd, &p3[4..8]),
            c1_lo,
            s1_lo,
            c2_lo,
            s2_lo,
            c3_lo,
            s3_lo,
            INVERSE
        );
        y0r.store_slice(&mut out[0..4]);
        y0i.store_slice(&mut out[4..8]);
        y1r.store_slice(&mut out[16..20]);
        y1i.store_slice(&mut out[20..24]);
        y2r.store_slice(&mut out[32..36]);
        y2i.store_slice(&mut out[36..40]);
        y3r.store_slice(&mut out[48..52]);
        y3i.store_slice(&mut out[52..56]);
    }
    for ((((p0, p1), (p2, p3)), out),) in q0
        .as_chunks::<16>()
        .0
        .iter()
        .zip(q1.as_chunks::<16>().0.iter())
        .zip(
            q2.as_chunks::<16>()
                .0
                .iter()
                .zip(q3.as_chunks::<16>().0.iter()),
        )
        .zip(dst.as_chunks_mut::<64>().0.iter_mut())
        .map(|x| (x,))
    {
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly_f32x4!(
            f32x4::from_slice(simd, &p0[8..12]),
            f32x4::from_slice(simd, &p0[12..16]),
            f32x4::from_slice(simd, &p1[8..12]),
            f32x4::from_slice(simd, &p1[12..16]),
            f32x4::from_slice(simd, &p2[8..12]),
            f32x4::from_slice(simd, &p2[12..16]),
            f32x4::from_slice(simd, &p3[8..12]),
            f32x4::from_slice(simd, &p3[12..16]),
            c1_hi,
            s1_hi,
            c2_hi,
            s2_hi,
            c3_hi,
            s3_hi,
            INVERSE
        );
        y0r.store_slice(&mut out[8..12]);
        y0i.store_slice(&mut out[12..16]);
        y1r.store_slice(&mut out[24..28]);
        y1i.store_slice(&mut out[28..32]);
        y2r.store_slice(&mut out[40..44]);
        y2i.store_slice(&mut out[44..48]);
        y3r.store_slice(&mut out[56..60]);
        y3i.store_slice(&mut out[60..64]);
    }
}

/// Unified single-loop AoSoA-4 Stockham Radix-4 block (`0..s`) using precomputed `TW_R4_PKT`.
///
/// Only **9 active memory streams** (4 in + 4 out + 1 packed twiddle), **0 `W^3` synthesis**,
/// **0 `fneg`**, **0 bounds checks**, and **0 stack spills**.
#[cfg(not(feature = "compact-fft-rom"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_full_packed_aosoa<S: Simd, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    d0: &mut [f32],
    d1: &mut [f32],
    d2: &mut [f32],
    d3: &mut [f32],
    tw: &[[f32; 24]],
) {
    let s2 = tw.len() * 8;
    let in_iter = q0[..s2]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(q1[..s2].as_chunks::<8>().0.iter())
        .zip(
            q2[..s2]
                .as_chunks::<8>()
                .0
                .iter()
                .zip(q3[..s2].as_chunks::<8>().0.iter()),
        );
    let out_iter = d0[..s2]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(d1[..s2].as_chunks_mut::<8>().0.iter_mut())
        .zip(
            d2[..s2]
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(d3[..s2].as_chunks_mut::<8>().0.iter_mut()),
        );

    for ((((p0, p1), (p2, p3)), ((o0, o1), (o2, o3))), tw_p) in in_iter.zip(out_iter).zip(tw.iter())
    {
        let (c1, s1, c2, s2v, c3, s3) = load_tw_r4_pkt(simd, tw_p);
        let (r0, i0) = load_pkt(simd, p0);
        let (r1, i1) = load_pkt(simd, p1);
        let (r2, i2) = load_pkt(simd, p2);
        let (r3, i3) = load_pkt(simd, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly_f32x4!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2v, c3, s3, INVERSE
        );
        store_pkt(y0r, y0i, o0);
        store_pkt(y1r, y1i, o1);
        store_pkt(y2r, y2i, o2);
        store_pkt(y3r, y3i, o3);
    }
}

/// Compact-ROM fallback: processes one half (`0..h` or `h..s`) computing `W^3` on the fly.
#[cfg(feature = "compact-fft-rom")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_half_compact_aosoa<S: Simd, const SECOND_HALF: bool, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    d0: &mut [f32],
    d1: &mut [f32],
    d2: &mut [f32],
    d3: &mut [f32],
    s: usize,
    h: usize,
) {
    let h2 = 2 * h;
    let in_iter = q0[..h2]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(q1[..h2].as_chunks::<8>().0.iter())
        .zip(
            q2[..h2]
                .as_chunks::<8>()
                .0
                .iter()
                .zip(q3[..h2].as_chunks::<8>().0.iter()),
        );
    let out_iter = d0[..h2]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(d1[..h2].as_chunks_mut::<8>().0.iter_mut())
        .zip(
            d2[..h2]
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(d3[..h2].as_chunks_mut::<8>().0.iter_mut()),
        );

    for (idx, (((p0, p1), (p2, p3)), ((o0, o1), (o2, o3)))) in in_iter.zip(out_iter).enumerate() {
        let off = idx * 4;
        let (c1, s1) = load_w1_f32x4(simd, s, if !SECOND_HALF { off } else { h + off });
        let (c2_base, s2_base) = load_w1_f32x4(simd, h, off);
        let (c2, s2) = if !SECOND_HALF {
            (c2_base, s2_base)
        } else {
            (-s2_base, c2_base)
        };
        let (c3, s3) = compute_w3_f32x4!(c1, s1, c2, s2);

        let (r0, i0) = load_pkt(simd, p0);
        let (r1, i1) = load_pkt(simd, p1);
        let (r2, i2) = load_pkt(simd, p2);
        let (r3, i3) = load_pkt(simd, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly_f32x4!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, INVERSE
        );
        store_pkt(y0r, y0i, o0);
        store_pkt(y1r, y1i, o1);
        store_pkt(y2r, y2i, o2);
        store_pkt(y3r, y3i, o3);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn stage_blocks_half_aosoa<S: Simd, const INVERSE: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    dst: &mut [f32],
    s: usize,
) {
    let s2 = 2 * s;
    #[cfg(not(feature = "compact-fft-rom"))]
    let tw = tw_r4_pkts(s);

    for ((((r0_k, r1_k), (r2_k, r3_k)), d_k),) in q0
        .chunks_exact(s2)
        .zip(q1.chunks_exact(s2))
        .zip(q2.chunks_exact(s2).zip(q3.chunks_exact(s2)))
        .zip(dst.chunks_exact_mut(4 * s2))
        .map(|x| (x,))
    {
        let (d0, rest) = d_k.split_at_mut(s2);
        let (d1, rest) = rest.split_at_mut(s2);
        let (d2, d3) = rest.split_at_mut(s2);

        #[cfg(not(feature = "compact-fft-rom"))]
        stage_full_packed_aosoa::<S, INVERSE>(simd, r0_k, r1_k, r2_k, r3_k, d0, d1, d2, d3, tw);

        #[cfg(feature = "compact-fft-rom")]
        {
            let h = s / 2;
            let h2 = s;
            stage_half_compact_aosoa::<S, false, INVERSE>(
                simd,
                &r0_k[..h2],
                &r1_k[..h2],
                &r2_k[..h2],
                &r3_k[..h2],
                &mut d0[..h2],
                &mut d1[..h2],
                &mut d2[..h2],
                &mut d3[..h2],
                s,
                h,
            );
            stage_half_compact_aosoa::<S, true, INVERSE>(
                simd,
                &r0_k[h2..s2],
                &r1_k[h2..s2],
                &r2_k[h2..s2],
                &r3_k[h2..s2],
                &mut d0[h2..s2],
                &mut d1[h2..s2],
                &mut d2[h2..s2],
                &mut d3[h2..s2],
                s,
                h,
            );
        }
    }
}

/// General AoSoA-4 Stockham Radix-4 stage (`s >= 4`) operating on `(src_lo, src_hi)` -> `(dst_lo, dst_hi)`.
#[inline(always)]
fn stockham_r4_stage_aosoa<S: Simd, const INVERSE: bool>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
    s: usize,
) {
    let q2 = m / 2;
    let (q0, q1) = src_lo[..m].split_at(q2);
    let (q2s, q3) = src_hi[..m].split_at(q2);
    let num_blocks = m / (4 * s);

    if num_blocks == 1 {
        let s2 = 2 * s;
        let (d0, d1) = dst_lo[..m].split_at_mut(s2);
        let (d2, d3) = dst_hi[..m].split_at_mut(s2);

        #[cfg(not(feature = "compact-fft-rom"))]
        stage_full_packed_aosoa::<S, INVERSE>(simd, q0, q1, q2s, q3, d0, d1, d2, d3, tw_r4_pkts(s));

        #[cfg(feature = "compact-fft-rom")]
        {
            let h = s / 2;
            let h2 = s;
            stage_half_compact_aosoa::<S, false, INVERSE>(
                simd,
                &q0[..h2],
                &q1[..h2],
                &q2s[..h2],
                &q3[..h2],
                &mut d0[..h2],
                &mut d1[..h2],
                &mut d2[..h2],
                &mut d3[..h2],
                s,
                h,
            );
            stage_half_compact_aosoa::<S, true, INVERSE>(
                simd,
                &q0[h2..s2],
                &q1[h2..s2],
                &q2s[h2..s2],
                &q3[h2..s2],
                &mut d0[h2..s2],
                &mut d1[h2..s2],
                &mut d2[h2..s2],
                &mut d3[h2..s2],
                s,
                h,
            );
        }
        return;
    }

    let hq2 = q2 / 2;
    let (q0_a, q0_b) = q0.split_at(hq2);
    let (q1_a, q1_b) = q1.split_at(hq2);
    let (q2_a, q2_b) = q2s.split_at(hq2);
    let (q3_a, q3_b) = q3.split_at(hq2);

    if s == 4 {
        let (c1, s1) = load_w1_f32x4(simd, 4, 0);
        let sq = FRAC_1_SQRT_2_F32;
        let c2 = f32x4::from_slice(simd, &[1.0f32, sq, 0.0, -sq]);
        let s2 = f32x4::from_slice(simd, &[0.0f32, sq, 1.0, sq]);
        let (c3, s3) = compute_w3_f32x4!(c1, s1, c2, s2);
        stage_s4_half_aosoa::<S, INVERSE>(
            simd,
            q0_a,
            q1_a,
            q2_a,
            q3_a,
            &mut dst_lo[..m],
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
        );
        stage_s4_half_aosoa::<S, INVERSE>(
            simd,
            q0_b,
            q1_b,
            q2_b,
            q3_b,
            &mut dst_hi[..m],
            c1,
            s1,
            c2,
            s2,
            c3,
            s3,
        );
        return;
    }

    if s == 8 {
        #[cfg(not(feature = "compact-fft-rom"))]
        let (
            (c1_lo, s1_lo, c2_lo, s2_lo, c3_lo, s3_lo),
            (c1_hi, s1_hi, c2_hi, s2_hi, c3_hi, s3_hi),
        ) = {
            let tw = tw_r4_pkts(8);
            (load_tw_r4_pkt(simd, &tw[0]), load_tw_r4_pkt(simd, &tw[1]))
        };
        #[cfg(feature = "compact-fft-rom")]
        let (
            (c1_lo, s1_lo, c2_lo, s2_lo, c3_lo, s3_lo),
            (c1_hi, s1_hi, c2_hi, s2_hi, c3_hi, s3_hi),
        ) = {
            let (c1_lo, s1_lo) = load_w1_f32x4(simd, 8, 0);
            let (c1_hi, s1_hi) = load_w1_f32x4(simd, 8, 4);
            let (c2_lo, s2_lo) = load_w1_f32x4(simd, 4, 0);
            let (c2_hi, s2_hi) = (-s2_lo, c2_lo);
            let (c3_lo, s3_lo) = compute_w3_f32x4!(c1_lo, s1_lo, c2_lo, s2_lo);
            let (c3_hi, s3_hi) = compute_w3_f32x4!(c1_hi, s1_hi, c2_hi, s2_hi);
            (
                (c1_lo, s1_lo, c2_lo, s2_lo, c3_lo, s3_lo),
                (c1_hi, s1_hi, c2_hi, s2_hi, c3_hi, s3_hi),
            )
        };
        stage_s8_half_aosoa::<S, INVERSE>(
            simd,
            q0_a,
            q1_a,
            q2_a,
            q3_a,
            &mut dst_lo[..m],
            c1_lo,
            s1_lo,
            c2_lo,
            s2_lo,
            c3_lo,
            s3_lo,
            c1_hi,
            s1_hi,
            c2_hi,
            s2_hi,
            c3_hi,
            s3_hi,
        );
        stage_s8_half_aosoa::<S, INVERSE>(
            simd,
            q0_b,
            q1_b,
            q2_b,
            q3_b,
            &mut dst_hi[..m],
            c1_lo,
            s1_lo,
            c2_lo,
            s2_lo,
            c3_lo,
            s3_lo,
            c1_hi,
            s1_hi,
            c2_hi,
            s2_hi,
            c3_hi,
            s3_hi,
        );
        return;
    }

    // Spill-free, unified `stage_blocks_half_aosoa` (`stack = 0`, `4x ldp q + 3x ldp q + 4x stp q`)
    stage_blocks_half_aosoa::<S, INVERSE>(simd, q0_a, q1_a, q2_a, q3_a, &mut dst_lo[..m], s);
    stage_blocks_half_aosoa::<S, INVERSE>(simd, q0_b, q1_b, q2_b, q3_b, &mut dst_hi[..m], s);
}

/// Final inverse Stockham Radix-4 stage from AoSoA-4 `(src_lo, src_hi)` -> interleaved `time_out`.
#[cfg(not(feature = "compact-fft-rom"))]
#[inline(always)]
fn stockham_r4_final_inv_interleave_aosoa<S: Simd>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let s2 = 2 * s;
    let tw = tw_r4_pkts(s);

    let (q0, q1) = src_lo[..m].split_at(s2);
    let (q2, q3) = src_hi[..m].split_at(s2);
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2);
    let (o1, rest) = rest.split_at_mut(s2);
    let (o2, o3) = rest.split_at_mut(s2);

    let in_iter = q0
        .as_chunks::<8>()
        .0
        .iter()
        .zip(q1.as_chunks::<8>().0.iter())
        .zip(
            q2.as_chunks::<8>()
                .0
                .iter()
                .zip(q3.as_chunks::<8>().0.iter()),
        );
    let out_iter = o0
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(o1.as_chunks_mut::<8>().0.iter_mut())
        .zip(
            o2.as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(o3.as_chunks_mut::<8>().0.iter_mut()),
        );

    for ((((p0, p1), (p2, p3)), ((d0, d1), (d2, d3))), tw_p) in in_iter.zip(out_iter).zip(tw.iter())
    {
        let (c1, s1, c2, s2v, c3, s3) = load_tw_r4_pkt(simd, tw_p);
        let (r0, i0) = load_pkt(simd, p0);
        let (r1, i1) = load_pkt(simd, p1);
        let (r2, i2) = load_pkt(simd, p2);
        let (r3, i3) = load_pkt(simd, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = r4_bfly_f32x4!(
            r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2v, c3, s3, true
        );
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2v) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut d0[0..4]);
        h0.store_slice(&mut d0[4..8]);
        l1.store_slice(&mut d1[0..4]);
        h1.store_slice(&mut d1[4..8]);
        l2.store_slice(&mut d2[0..4]);
        h2v.store_slice(&mut d2[4..8]);
        l3.store_slice(&mut d3[0..4]);
        h3.store_slice(&mut d3[4..8]);
    }
}

#[cfg(feature = "compact-fft-rom")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn final_inv_half_compact_aosoa<S: Simd, const SECOND_HALF: bool>(
    simd: S,
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    s: usize,
    h: usize,
) {
    let h2 = 2 * h;
    let in_iter = q0[..h2]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(q1[..h2].as_chunks::<8>().0.iter())
        .zip(
            q2[..h2]
                .as_chunks::<8>()
                .0
                .iter()
                .zip(q3[..h2].as_chunks::<8>().0.iter()),
        );
    let out_iter = o0[..h2]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(o1[..h2].as_chunks_mut::<8>().0.iter_mut())
        .zip(
            o2[..h2]
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(o3[..h2].as_chunks_mut::<8>().0.iter_mut()),
        );

    for (idx, (((p0, p1), (p2, p3)), ((d0, d1), (d2, d3)))) in in_iter.zip(out_iter).enumerate() {
        let off = idx * 4;
        let (c1, s1) = load_w1_f32x4(simd, s, if !SECOND_HALF { off } else { h + off });
        let (c2_base, s2_base) = load_w1_f32x4(simd, h, off);
        let (c2, s2) = if !SECOND_HALF {
            (c2_base, s2_base)
        } else {
            (-s2_base, c2_base)
        };
        let (c3, s3) = compute_w3_f32x4!(c1, s1, c2, s2);

        let (r0, i0) = load_pkt(simd, p0);
        let (r1, i1) = load_pkt(simd, p1);
        let (r2, i2) = load_pkt(simd, p2);
        let (r3, i3) = load_pkt(simd, p3);
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) =
            r4_bfly_f32x4!(r0, i0, r1, i1, r2, i2, r3, i3, c1, s1, c2, s2, c3, s3, true);
        let (l0, h0) = y0r.interleave(y0i);
        let (l1, h1) = y1r.interleave(y1i);
        let (l2, h2v) = y2r.interleave(y2i);
        let (l3, h3) = y3r.interleave(y3i);
        l0.store_slice(&mut d0[0..4]);
        h0.store_slice(&mut d0[4..8]);
        l1.store_slice(&mut d1[0..4]);
        h1.store_slice(&mut d1[4..8]);
        l2.store_slice(&mut d2[0..4]);
        h2v.store_slice(&mut d2[4..8]);
        l3.store_slice(&mut d3[0..4]);
        h3.store_slice(&mut d3[4..8]);
    }
}

#[cfg(feature = "compact-fft-rom")]
#[inline(always)]
fn stockham_r4_final_inv_interleave_aosoa<S: Simd>(
    simd: S,
    src_lo: &[f32],
    src_hi: &[f32],
    time_out: &mut [f32],
    m: usize,
) {
    let s = m / 4;
    let h = s / 2;
    let s2 = 2 * s;
    let h2 = s;

    let (q0, q1) = src_lo[..m].split_at(s2);
    let (q2, q3) = src_hi[..m].split_at(s2);
    let (o0, rest) = time_out[..2 * m].split_at_mut(s2);
    let (o1, rest) = rest.split_at_mut(s2);
    let (o2, o3) = rest.split_at_mut(s2);

    let (o0_a, o0_b) = o0.split_at_mut(h2);
    let (o1_a, o1_b) = o1.split_at_mut(h2);
    let (o2_a, o2_b) = o2.split_at_mut(h2);
    let (o3_a, o3_b) = o3.split_at_mut(h2);

    final_inv_half_compact_aosoa::<S, false>(
        simd,
        &q0[..h2],
        &q1[..h2],
        &q2[..h2],
        &q3[..h2],
        o0_a,
        o1_a,
        o2_a,
        o3_a,
        s,
        h,
    );
    final_inv_half_compact_aosoa::<S, true>(
        simd,
        &q0[h2..s2],
        &q1[h2..s2],
        &q2[h2..s2],
        &q3[h2..s2],
        o0_b,
        o1_b,
        o2_b,
        o3_b,
        s,
        h,
    );
}

/// R2C untangling directly from AoSoA-4 `(z_lo, z_hi)` into split-complex `(spec_re, spec_im)`.
#[inline(always)]
fn r2c_untangle_aosoa_simd<S: Simd>(
    simd: S,
    z_lo: &[f32],
    z_hi: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    m: usize,
) {
    let lo_pkts = z_lo[..m].as_chunks::<8>().0;
    let hi_pkts = z_hi[..m].as_chunks::<8>().0;
    let np = lo_pkts.len();
    let half_m = m / 2;

    spec_re[0] = lo_pkts[0][0] + lo_pkts[0][4];
    spec_im[0] = 0.0;
    spec_re[m] = lo_pkts[0][0] - lo_pkts[0][4];
    spec_im[m] = 0.0;

    spec_re[half_m] = hi_pkts[0][0];
    spec_im[half_m] = -hi_pkts[0][4];

    let half_v4 = f32x4::splat(simd, 0.5);
    let (sp_re_lo, sp_re_hi) = spec_re[..m].split_at_mut(half_m);
    let (sp_im_lo, sp_im_hi) = spec_im[..m].split_at_mut(half_m);

    let (mut cur_re, mut cur_im) = load_pkt(simd, &lo_pkts[0]);

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (tw_c, tw_s) = tw_w1_slices(half_m);
        for ((((nxt_p, hi_p), ((or_lo, oi_lo), (or_hi, oi_hi))), (wc_s, ws_s)),) in lo_pkts[1..]
            .iter()
            .zip(hi_pkts[1..].iter().rev())
            .zip(
                sp_re_lo[1..]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(sp_im_lo[1..].as_chunks_mut::<4>().0.iter_mut())
                    .zip(
                        sp_re_hi[4..]
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .rev()
                            .zip(sp_im_hi[4..].as_chunks_mut::<4>().0.iter_mut().rev()),
                    ),
            )
            .zip(
                tw_c[1..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(tw_s[1..].as_chunks::<4>().0.iter()),
            )
            .map(|x| (x,))
        {
            let (nxt_re, nxt_im) = load_pkt(simd, nxt_p);
            let a = ext1_f32x4(simd, cur_re, nxt_re);
            let b = ext1_f32x4(simd, cur_im, nxt_im);
            cur_re = nxt_re;
            cur_im = nxt_im;

            let (c_raw, d_raw) = load_pkt(simd, hi_p);
            let c = reverse_f32x4(simd, c_raw);
            let d = reverse_f32x4(simd, d_raw);

            let a_re = half_v4 * (a + c);
            let a_im = half_v4 * (b - d);
            let b_re = half_v4 * (b + d);
            let b_im = half_v4 * (c - a);

            let wc = f32x4::from_slice(simd, wc_s);
            let ws = f32x4::from_slice(simd, ws_s);
            let wb_re = wc.mul_add(b_re, ws * b_im);
            let wb_im = (-ws).mul_add(b_re, wc * b_im);

            (a_re + wb_re).store_slice(or_lo);
            (a_im + wb_im).store_slice(oi_lo);
            reverse_f32x4(simd, a_re - wb_re).store_slice(or_hi);
            reverse_f32x4(simd, wb_im - a_im).store_slice(oi_hi);
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (idx, ((nxt_p, hi_p), ((or_lo, oi_lo), (or_hi, oi_hi)))) in lo_pkts[1..]
            .iter()
            .zip(hi_pkts[1..].iter().rev())
            .zip(
                sp_re_lo[1..]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(sp_im_lo[1..].as_chunks_mut::<4>().0.iter_mut())
                    .zip(
                        sp_re_hi[4..]
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .rev()
                            .zip(sp_im_hi[4..].as_chunks_mut::<4>().0.iter_mut().rev()),
                    ),
            )
            .enumerate()
        {
            let k = 1 + idx * 4;
            let (nxt_re, nxt_im) = load_pkt(simd, nxt_p);
            let a = ext1_f32x4(simd, cur_re, nxt_re);
            let b = ext1_f32x4(simd, cur_im, nxt_im);
            cur_re = nxt_re;
            cur_im = nxt_im;

            let (c_raw, d_raw) = load_pkt(simd, hi_p);
            let c = reverse_f32x4(simd, c_raw);
            let d = reverse_f32x4(simd, d_raw);

            let a_re = half_v4 * (a + c);
            let a_im = half_v4 * (b - d);
            let b_re = half_v4 * (b + d);
            let b_im = half_v4 * (c - a);

            let (wc, ws) = load_w1_f32x4(simd, half_m, k);
            let wb_re = wc.mul_add(b_re, ws * b_im);
            let wb_im = (-ws).mul_add(b_re, wc * b_im);

            (a_re + wb_re).store_slice(or_lo);
            (a_im + wb_im).store_slice(oi_lo);
            reverse_f32x4(simd, a_re - wb_re).store_slice(or_hi);
            reverse_f32x4(simd, wb_im - a_im).store_slice(oi_hi);
        }
    }

    let last_lo = &lo_pkts[np - 1];
    let first_hi = &hi_pkts[0];
    let base_k = half_m - 4;
    for lane in 1..4 {
        let k = base_k + lane;
        let mk = m - k;
        let hi_lane = 4 - lane;
        let (a, b, c, d) = (
            last_lo[lane],
            last_lo[4 + lane],
            first_hi[hi_lane],
            first_hi[4 + hi_lane],
        );
        let a_re = 0.5 * (a + c);
        let a_im = 0.5 * (b - d);
        let b_re = 0.5 * (b + d);
        let b_im = 0.5 * (c - a);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let wb_re = wc * b_re + ws * b_im;
        let wb_im = wc * b_im - ws * b_re;
        spec_re[k] = a_re + wb_re;
        spec_im[k] = a_im + wb_im;
        spec_re[mk] = a_re - wb_re;
        spec_im[mk] = wb_im - a_im;
    }
}

/// C2R preprocess from split-complex `(spec_re, spec_im)` directly into AoSoA-4 `(dst_lo, dst_hi)`.
///
/// Vectorizes the 1-lane carry shift with `ext3_f32x4` (`ext #12` on NEON) + `stp q`,
/// eliminating scalar lane extraction inside the inner loop.
#[inline(always)]
fn c2r_preprocess_aosoa_simd<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    dst_lo: &mut [f32],
    dst_hi: &mut [f32],
    m: usize,
) {
    let inv_n = 0.5 / (m as f32);
    let inv_m = 1.0 / (m as f32);
    let half_m = m / 2;

    let lo_pkts = dst_lo[..m].as_chunks_mut::<8>().0;
    let hi_pkts = dst_hi[..m].as_chunks_mut::<8>().0;
    let np = lo_pkts.len();

    let dc_re = inv_n * (spec_re[0] + spec_re[m]);
    let dc_im = inv_n * (spec_re[0] - spec_re[m]);
    let mut prev_re = f32x4::from_slice(simd, &[0.0, 0.0, 0.0, dc_re]);
    let mut prev_im = f32x4::from_slice(simd, &[0.0, 0.0, 0.0, dc_im]);

    let inv_n_v4 = f32x4::splat(simd, inv_n);
    let sr_lo = &spec_re[1..half_m];
    let si_lo = &spec_im[1..half_m];
    let sr_hi = &spec_re[half_m + 1..m];
    let si_hi = &spec_im[half_m + 1..m];

    #[cfg(not(feature = "compact-fft-rom"))]
    {
        let (tw_c, tw_s) = tw_w1_slices(half_m);
        for (((((xr1_s, xi1_s), (xr2_s, xi2_s)), (lo_p, hi_p)), (wc_s, ws_s)),) in sr_lo
            .as_chunks::<4>()
            .0
            .iter()
            .zip(si_lo.as_chunks::<4>().0.iter())
            .zip(
                sr_hi
                    .as_rchunks::<4>()
                    .1
                    .iter()
                    .rev()
                    .zip(si_hi.as_rchunks::<4>().1.iter().rev()),
            )
            .zip(
                lo_pkts[..np - 1]
                    .iter_mut()
                    .zip(hi_pkts[1..].iter_mut().rev()),
            )
            .zip(
                tw_c[1..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(tw_s[1..].as_chunks::<4>().0.iter()),
            )
            .map(|x| (x,))
        {
            let xr1 = f32x4::from_slice(simd, xr1_s);
            let xi1 = f32x4::from_slice(simd, xi1_s);
            let xr2 = reverse_f32x4(simd, f32x4::from_slice(simd, xr2_s));
            let xi2 = reverse_f32x4(simd, f32x4::from_slice(simd, xi2_s));

            let e_re = inv_n_v4 * (xr1 + xr2);
            let e_im = inv_n_v4 * (xi1 - xi2);
            let d_re = inv_n_v4 * (xr1 - xr2);
            let d_im = inv_n_v4 * (xi1 + xi2);

            let wc = f32x4::from_slice(simd, wc_s);
            let ws = f32x4::from_slice(simd, ws_s);
            let o_re = (-ws).mul_add(d_im, wc * d_re);
            let o_im = wc.mul_add(d_im, ws * d_re);

            let cur_re = e_re - o_im;
            let cur_im = e_im + o_re;
            store_pkt(
                ext3_f32x4(simd, prev_re, cur_re),
                ext3_f32x4(simd, prev_im, cur_im),
                lo_p,
            );
            prev_re = cur_re;
            prev_im = cur_im;

            store_pkt(
                reverse_f32x4(simd, e_re + o_im),
                reverse_f32x4(simd, o_re - e_im),
                hi_p,
            );
        }
    }

    #[cfg(feature = "compact-fft-rom")]
    {
        for (idx, (((xr1_s, xi1_s), (xr2_s, xi2_s)), (lo_p, hi_p))) in sr_lo
            .as_chunks::<4>()
            .0
            .iter()
            .zip(si_lo.as_chunks::<4>().0.iter())
            .zip(
                sr_hi
                    .as_rchunks::<4>()
                    .1
                    .iter()
                    .rev()
                    .zip(si_hi.as_rchunks::<4>().1.iter().rev()),
            )
            .zip(
                lo_pkts[..np - 1]
                    .iter_mut()
                    .zip(hi_pkts[1..].iter_mut().rev()),
            )
            .enumerate()
        {
            let k = 1 + idx * 4;
            let xr1 = f32x4::from_slice(simd, xr1_s);
            let xi1 = f32x4::from_slice(simd, xi1_s);
            let xr2 = reverse_f32x4(simd, f32x4::from_slice(simd, xr2_s));
            let xi2 = reverse_f32x4(simd, f32x4::from_slice(simd, xi2_s));

            let e_re = inv_n_v4 * (xr1 + xr2);
            let e_im = inv_n_v4 * (xi1 - xi2);
            let d_re = inv_n_v4 * (xr1 - xr2);
            let d_im = inv_n_v4 * (xi1 + xi2);

            let (wc, ws) = load_w1_f32x4(simd, half_m, k);
            let o_re = (-ws).mul_add(d_im, wc * d_re);
            let o_im = wc.mul_add(d_im, ws * d_re);

            let cur_re = e_re - o_im;
            let cur_im = e_im + o_re;
            store_pkt(
                ext3_f32x4(simd, prev_re, cur_re),
                ext3_f32x4(simd, prev_im, cur_im),
                lo_p,
            );
            prev_re = cur_re;
            prev_im = cur_im;

            store_pkt(
                reverse_f32x4(simd, e_re + o_im),
                reverse_f32x4(simd, o_re - e_im),
                hi_p,
            );
        }
    }

    let last_lo = &mut lo_pkts[np - 1];
    let first_hi = &mut hi_pkts[0];
    last_lo[0] = (*prev_re)[3];
    last_lo[4] = (*prev_im)[3];
    first_hi[0] = inv_m * spec_re[half_m];
    first_hi[4] = -inv_m * spec_im[half_m];

    let base_k = half_m - 4;
    for lane in 1..4 {
        let k = base_k + lane;
        let mk = m - k;
        let hi_lane = 4 - lane;
        let (xr1, xi1, xr2, xi2) = (spec_re[k], spec_im[k], spec_re[mk], spec_im[mk]);
        let e_re = inv_n * (xr1 + xr2);
        let e_im = inv_n * (xi1 - xi2);
        let d_re = inv_n * (xr1 - xr2);
        let d_im = inv_n * (xi1 + xi2);
        let (wc, ws) = twiddle_w1_scalar(half_m, k);
        let o_re = wc * d_re - ws * d_im;
        let o_im = wc * d_im + ws * d_re;
        last_lo[lane] = e_re - o_im;
        last_lo[4 + lane] = e_im + o_re;
        first_hi[hi_lane] = e_re + o_im;
        first_hi[4 + hi_lane] = o_re - e_im;
    }
}

/// Complete AoSoA-4 forward real FFT (`time_in[..2*m]` -> split-complex `spec_re`, `spec_im`).
#[inline(always)]
pub(crate) fn rfft_forward_aosoa4<S: Simd>(
    simd: S,
    time_in: &[f32],
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_lo, sc_hi) = scratch[..2 * m].split_at_mut(m);
    {
        let (mut cur_lo, mut cur_hi): (&mut [f32], &mut [f32]) = (sc_lo, sc_hi);
        let (mut nxt_lo, mut nxt_hi): (&mut [f32], &mut [f32]) =
            (&mut spec_re[..m], &mut spec_im[..m]);

        if (num_passes & 1) == 0 {
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
        }

        let mut s = if first_is_r8 {
            stockham_r8_pass0_time_aosoa(simd, time_in, cur_lo, cur_hi, m);
            8
        } else {
            stockham_r4_pass0_time_aosoa(simd, time_in, cur_lo, cur_hi, m);
            4
        };

        while s < m {
            stockham_r4_stage_aosoa::<S, false>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m, s);
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
            s <<= 2;
        }
    }

    r2c_untangle_aosoa_simd(simd, sc_lo, sc_hi, spec_re, spec_im, m);
}

/// Complete AoSoA-4 normalized inverse real FFT (split-complex `spec_re`, `spec_im` -> `time_out`).
#[inline(always)]
pub(crate) fn rfft_inverse_aosoa4<S: Simd>(
    simd: S,
    spec_re: &[f32],
    spec_im: &[f32],
    time_out: &mut [f32],
    scratch: &mut [f32],
    m: usize,
) {
    let log2_m = m.trailing_zeros();
    let first_is_r8 = (log2_m & 1) == 1;
    let num_passes = (log2_m as usize) / 2;

    let (sc_lo, sc_hi) = scratch[..2 * m].split_at_mut(m);
    {
        let (to_lo, to_hi) = time_out[..2 * m].split_at_mut(m);
        let (mut cur_lo, mut cur_hi): (&mut [f32], &mut [f32]) = (sc_lo, sc_hi);
        let (mut nxt_lo, mut nxt_hi): (&mut [f32], &mut [f32]) = (to_lo, to_hi);

        if (num_passes & 1) == 0 {
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
        }

        c2r_preprocess_aosoa_simd(simd, spec_re, spec_im, cur_lo, cur_hi, m);

        let mut s = if first_is_r8 {
            stockham_r8_pass0_aosoa_inv(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m);
            8
        } else {
            stockham_r4_pass0_aosoa_inv(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m);
            4
        };
        core::mem::swap(&mut cur_lo, &mut nxt_lo);
        core::mem::swap(&mut cur_hi, &mut nxt_hi);

        while s * 4 < m {
            stockham_r4_stage_aosoa::<S, true>(simd, cur_lo, cur_hi, nxt_lo, nxt_hi, m, s);
            core::mem::swap(&mut cur_lo, &mut nxt_lo);
            core::mem::swap(&mut cur_hi, &mut nxt_hi);
            s <<= 2;
        }
    }

    stockham_r4_final_inv_interleave_aosoa(simd, sc_lo, sc_hi, time_out, m);
}
