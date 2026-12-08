// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SIMD DIT in-place stages for staged execution (`stage01`, `half == 4`, `half == 8`).

mod native;
mod real;

pub(super) use crate::engine::rfft::f32::staged::simd::native::stage_native_simd;
pub(super) use crate::engine::rfft::f32::staged::simd::real::{
    c2r_preprocess_in_place_bitrev_simd, r2c_untangle_in_place_simd,
};

use crate::dsp::tables::{FRAC_1_SQRT_2_F32, load_w1_f32x4};
use fearless_simd::{Simd, f32x4, f32x8, prelude::*};

/// Fused 4-wide SIMD radix-4 pass covering stages `half = 1` and `half = 2`
/// (4 independent butterflies in parallel via 4x4 register transpose, multiplication-free).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn radix4_stage01_simd<S: Simd>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
    inverse: bool,
) {
    if !inverse {
        for (rc, ic) in re[..m]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
        {
            let [r0, r1, r2, r3] = f32x4::load_four_interleaved(simd, rc);
            let [i0, i1, i2, i3] = f32x4::load_four_interleaved(simd, ic);

            let a0r = r0 + r1;
            let a0i = i0 + i1;
            let a1r = r0 - r1;
            let a1i = i0 - i1;
            let a2r = r2 + r3;
            let a2i = i2 + i3;
            let a3r = r2 - r3;
            let a3i = i2 - i3;

            f32x4::store_four_interleaved([a0r + a2r, a1r + a3i, a0r - a2r, a1r - a3i], rc);
            f32x4::store_four_interleaved([a0i + a2i, a1i - a3r, a0i - a2i, a1i + a3r], ic);
        }
    } else {
        for (rc, ic) in re[..m]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
        {
            let [r0, r1, r2, r3] = f32x4::load_four_interleaved(simd, rc);
            let [i0, i1, i2, i3] = f32x4::load_four_interleaved(simd, ic);

            let a0r = r0 + r1;
            let a0i = i0 + i1;
            let a1r = r0 - r1;
            let a1i = i0 - i1;
            let a2r = r2 + r3;
            let a2i = i2 + i3;
            let a3r = r2 - r3;
            let a3i = i2 - i3;

            f32x4::store_four_interleaved([a0r + a2r, a1r - a3i, a0r - a2r, a1r + a3i], rc);
            f32x4::store_four_interleaved([a0i + a2i, a1i + a3r, a0i - a2i, a1i - a3r], ic);
        }
    }
}

/// 4-wide SIMD butterfly stage (`half == 4`), bounds-check-free via `chunks_exact_mut`.
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stage_half4_simd<S: Simd>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
    inverse: bool,
) {
    let c1 = FRAC_1_SQRT_2_F32;
    let wr = f32x4::from_slice(simd, &[1.0f32, c1, 0.0f32, -c1]);
    let wi = f32x4::from_slice(simd, &[0.0f32, c1, 1.0f32, c1]);
    if !inverse {
        for (br, bi) in re[..m]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<8>().0.iter_mut())
        {
            let (u_r, v_r) = br.split_at_mut(4);
            let (u_i, v_i) = bi.split_at_mut(4);
            let ur = f32x4::from_slice(simd, u_r);
            let ui = f32x4::from_slice(simd, u_i);
            let vr = f32x4::from_slice(simd, v_r);
            let vi = f32x4::from_slice(simd, v_i);

            let tr = vr.mul_add(wr, vi * wi);
            let ti = (-vr).mul_add(wi, vi * wr);

            (ur + tr).store_slice(u_r);
            (ui + ti).store_slice(u_i);
            (ur - tr).store_slice(v_r);
            (ui - ti).store_slice(v_i);
        }
    } else {
        for (br, bi) in re[..m]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<8>().0.iter_mut())
        {
            let (u_r, v_r) = br.split_at_mut(4);
            let (u_i, v_i) = bi.split_at_mut(4);
            let ur = f32x4::from_slice(simd, u_r);
            let ui = f32x4::from_slice(simd, u_i);
            let vr = f32x4::from_slice(simd, v_r);
            let vi = f32x4::from_slice(simd, v_i);

            let tr = (-vi).mul_add(wi, vr * wr);
            let ti = vr.mul_add(wi, vi * wr);

            (ur + tr).store_slice(u_r);
            (ui + ti).store_slice(u_i);
            (ur - tr).store_slice(v_r);
            (ui - ti).store_slice(v_i);
        }
    }
}

/// Register-hoisted SIMD butterfly stage for `half == 8`: loads all 8 twiddles once outside the
/// sequential `base` loop (1 `f32x8` vector on AVX2/AVX-512, 2 `f32x4` vectors on 4-lane targets).
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn stage_half8_simd<S: Simd>(
    simd: S,
    re: &mut [f32],
    im: &mut [f32],
    m: usize,
    inverse: bool,
) {
    let (wr0, wi0) = load_w1_f32x4(simd, 4, 0);
    let wr1 = -wi0;
    let wi1 = wr0;

    if S::f32s::LEN >= 8 {
        let wr = wr0.combine(wr1);
        let wi = wi0.combine(wi1);
        if !inverse {
            for (br, bi) in re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
            {
                let (u_r, v_r) = br.split_at_mut(8);
                let (u_i, v_i) = bi.split_at_mut(8);
                let ur = f32x8::from_slice(simd, u_r);
                let ui = f32x8::from_slice(simd, u_i);
                let vr = f32x8::from_slice(simd, v_r);
                let vi = f32x8::from_slice(simd, v_i);

                let tr = vr.mul_add(wr, vi * wi);
                let ti = (-vr).mul_add(wi, vi * wr);

                (ur + tr).store_slice(u_r);
                (ui + ti).store_slice(u_i);
                (ur - tr).store_slice(v_r);
                (ui - ti).store_slice(v_i);
            }
        } else {
            for (br, bi) in re[..m]
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
            {
                let (u_r, v_r) = br.split_at_mut(8);
                let (u_i, v_i) = bi.split_at_mut(8);
                let ur = f32x8::from_slice(simd, u_r);
                let ui = f32x8::from_slice(simd, u_i);
                let vr = f32x8::from_slice(simd, v_r);
                let vi = f32x8::from_slice(simd, v_i);

                let tr = (-vi).mul_add(wi, vr * wr);
                let ti = vr.mul_add(wi, vi * wr);

                (ur + tr).store_slice(u_r);
                (ui + ti).store_slice(u_i);
                (ur - tr).store_slice(v_r);
                (ui - ti).store_slice(v_i);
            }
        }
        return;
    }

    if !inverse {
        for (br, bi) in re[..m]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
        {
            let (u_r, v_r) = br.split_at_mut(8);
            let (u_i, v_i) = bi.split_at_mut(8);
            let (ur0_s, ur1_s) = u_r.split_at_mut(4);
            let (vr0_s, vr1_s) = v_r.split_at_mut(4);
            let (ui0_s, ui1_s) = u_i.split_at_mut(4);
            let (vi0_s, vi1_s) = v_i.split_at_mut(4);

            let ur0 = f32x4::from_slice(simd, ur0_s);
            let ui0 = f32x4::from_slice(simd, ui0_s);
            let vr0 = f32x4::from_slice(simd, vr0_s);
            let vi0 = f32x4::from_slice(simd, vi0_s);
            let tr0 = vr0.mul_add(wr0, vi0 * wi0);
            let ti0 = (-vr0).mul_add(wi0, vi0 * wr0);
            (ur0 + tr0).store_slice(ur0_s);
            (ui0 + ti0).store_slice(ui0_s);
            (ur0 - tr0).store_slice(vr0_s);
            (ui0 - ti0).store_slice(vi0_s);

            let ur1 = f32x4::from_slice(simd, ur1_s);
            let ui1 = f32x4::from_slice(simd, ui1_s);
            let vr1 = f32x4::from_slice(simd, vr1_s);
            let vi1 = f32x4::from_slice(simd, vi1_s);
            let tr1 = vr1.mul_add(wr1, vi1 * wi1);
            let ti1 = (-vr1).mul_add(wi1, vi1 * wr1);
            (ur1 + tr1).store_slice(ur1_s);
            (ui1 + ti1).store_slice(ui1_s);
            (ur1 - tr1).store_slice(vr1_s);
            (ui1 - ti1).store_slice(vi1_s);
        }
    } else {
        for (br, bi) in re[..m]
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(im[..m].as_chunks_mut::<16>().0.iter_mut())
        {
            let (u_r, v_r) = br.split_at_mut(8);
            let (u_i, v_i) = bi.split_at_mut(8);
            let (ur0_s, ur1_s) = u_r.split_at_mut(4);
            let (vr0_s, vr1_s) = v_r.split_at_mut(4);
            let (ui0_s, ui1_s) = u_i.split_at_mut(4);
            let (vi0_s, vi1_s) = v_i.split_at_mut(4);

            let ur0 = f32x4::from_slice(simd, ur0_s);
            let ui0 = f32x4::from_slice(simd, ui0_s);
            let vr0 = f32x4::from_slice(simd, vr0_s);
            let vi0 = f32x4::from_slice(simd, vi0_s);
            let tr0 = (-vi0).mul_add(wi0, vr0 * wr0);
            let ti0 = vr0.mul_add(wi0, vi0 * wr0);
            (ur0 + tr0).store_slice(ur0_s);
            (ui0 + ti0).store_slice(ui0_s);
            (ur0 - tr0).store_slice(vr0_s);
            (ui0 - ti0).store_slice(vi0_s);

            let ur1 = f32x4::from_slice(simd, ur1_s);
            let ui1 = f32x4::from_slice(simd, ui1_s);
            let vr1 = f32x4::from_slice(simd, vr1_s);
            let vi1 = f32x4::from_slice(simd, vi1_s);
            let tr1 = (-vi1).mul_add(wi1, vr1 * wr1);
            let ti1 = vr1.mul_add(wi1, vi1 * wr1);
            (ur1 + tr1).store_slice(ur1_s);
            (ui1 + ti1).store_slice(ui1_s);
            (ur1 - tr1).store_slice(vr1_s);
            (ui1 - ti1).store_slice(vi1_s);
        }
    }
}
