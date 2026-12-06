// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Verification suite for PR 5: separable 2D & 3D FFTs (`C2C` and `R2C`/`C2R`) across
//! `f32`, `f64`, `q31`, and `q15`, including 50-digit `mpmath` 2D (`16x15`) & 3D (`8x6x5`)
//! golden vectors, `OutputLayout::Normal` vs `Transposed` equivalence, per-pencil BFP spatial
//! outlier SNR preservation (`> 140 dB`), and explicit G2 `q15` floors.

#![cfg(any(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]

use std::f64::consts::PI;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }
}

#[derive(Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }
    #[inline]
    fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

fn oracle_1d(in_re: &[f64], in_im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = in_re.len();
    let mut ore = vec![0.0f64; n];
    let mut oim = vec![0.0f64; n];
    let step = -2.0 * PI / (n as f64);
    for k in 0..n {
        let mut sr = NeumaierSum::default();
        let mut si = NeumaierSum::default();
        for t in 0..n {
            let ang = step * (((k * t) % n) as f64);
            let (s, c) = ang.sin_cos();
            sr.add(in_re[t] * c - in_im[t] * s);
            si.add(in_re[t] * s + in_im[t] * c);
        }
        ore[k] = sr.finish();
        oim[k] = si.finish();
    }
    (ore, oim)
}

fn oracle_2d(in_re: &[f64], in_im: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
    let mut re = in_re.to_vec();
    let mut im = in_im.to_vec();
    for r in 0..rows {
        let off = r * cols;
        let (rr, ri) = oracle_1d(&re[off..off + cols], &im[off..off + cols]);
        re[off..off + cols].copy_from_slice(&rr);
        im[off..off + cols].copy_from_slice(&ri);
    }
    for c in 0..cols {
        let cr: Vec<f64> = (0..rows).map(|r| re[r * cols + c]).collect();
        let ci: Vec<f64> = (0..rows).map(|r| im[r * cols + c]).collect();
        let (or, oi) = oracle_1d(&cr, &ci);
        for r in 0..rows {
            re[r * cols + c] = or[r];
            im[r * cols + c] = oi[r];
        }
    }
    (re, im)
}

#[cfg(any(feature = "f32", feature = "q31", feature = "q15"))]
fn oracle_3d(
    in_re: &[f64],
    in_im: &[f64],
    d0: usize,
    d1: usize,
    d2: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut re = in_re.to_vec();
    let mut im = in_im.to_vec();
    for p in 0..(d0 * d1) {
        let off = p * d2;
        let (rr, ri) = oracle_1d(&re[off..off + d2], &im[off..off + d2]);
        re[off..off + d2].copy_from_slice(&rr);
        im[off..off + d2].copy_from_slice(&ri);
    }
    let plane = d1 * d2;
    for z in 0..d0 {
        for x in 0..d2 {
            let lr: Vec<f64> = (0..d1).map(|y| re[z * plane + y * d2 + x]).collect();
            let li: Vec<f64> = (0..d1).map(|y| im[z * plane + y * d2 + x]).collect();
            let (or, oi) = oracle_1d(&lr, &li);
            for y in 0..d1 {
                re[z * plane + y * d2 + x] = or[y];
                im[z * plane + y * d2 + x] = oi[y];
            }
        }
    }
    for yx in 0..plane {
        let lr: Vec<f64> = (0..d0).map(|z| re[z * plane + yx]).collect();
        let li: Vec<f64> = (0..d0).map(|z| im[z * plane + yx]).collect();
        let (or, oi) = oracle_1d(&lr, &li);
        for z in 0..d0 {
            re[z * plane + yx] = or[z];
            im[z * plane + yx] = oi[z];
        }
    }
    (re, im)
}

fn cplx_snr_db(ref_re: &[f64], ref_im: &[f64], cand_re: &[f64], cand_im: &[f64]) -> f64 {
    let mut sig = NeumaierSum::default();
    let mut err = NeumaierSum::default();
    for i in 0..ref_re.len() {
        sig.add(ref_re[i] * ref_re[i] + ref_im[i] * ref_im[i]);
        let dr = ref_re[i] - cand_re[i];
        let di = ref_im[i] - cand_im[i];
        err.add(dr * dr + di * di);
    }
    let e = err.finish();
    if e == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig.finish() / e).log10()
    }
}

#[cfg(any(feature = "f32", feature = "f64"))]
fn real_snr_db(reference: &[f64], cand: &[f64]) -> f64 {
    let mut sig = NeumaierSum::default();
    let mut err = NeumaierSum::default();
    for (&r, &c) in reference.iter().zip(cand.iter()) {
        sig.add(r * r);
        let d = r - c;
        err.add(d * d);
    }
    let e = err.finish();
    if e == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig.finish() / e).log10()
    }
}

fn parseval_err_cplx(in_re: &[f64], in_im: &[f64], out_re: &[f64], out_im: &[f64]) -> f64 {
    let n = in_re.len() as f64;
    let mut et = NeumaierSum::default();
    let mut ef = NeumaierSum::default();
    for i in 0..in_re.len() {
        et.add(in_re[i] * in_re[i] + in_im[i] * in_im[i]);
        ef.add(out_re[i] * out_re[i] + out_im[i] * out_im[i]);
    }
    (ef.finish() / n - et.finish()).abs() / et.finish()
}

#[cfg(feature = "f64")]
fn load_golden(bytes: &[u8], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (chunks, rem) = bytes.as_chunks::<8>();
    assert!(rem.is_empty() && chunks.len() == 4 * n);
    let v: Vec<f64> = chunks.iter().map(|&c| f64::from_le_bytes(c)).collect();
    (
        v[0..n].to_vec(),
        v[n..2 * n].to_vec(),
        v[2 * n..3 * n].to_vec(),
        v[3 * n..4 * n].to_vec(),
    )
}

#[cfg(feature = "f64")]
#[test]
fn nd_f64_2d_and_3d_match_50_digit_mpmath_golden_and_r2c() {
    use rtfft::{Backend, Fft2dF64Plan, Fft3dF64Plan, OutputLayout, Rfft2dF64Plan, Rfft3dF64Plan};

    // 1. 2D 16x15 against 50-digit mpmath golden vector (Normal & Transposed, Scalar & SIMD)
    let (rows, cols) = (16, 15);
    let (in_re, in_im, ref_re, ref_im) =
        load_golden(include_bytes!("golden/cfft2d_f64_16x15.bin"), rows * cols);
    for backend in [Backend::scalar(), Backend::auto()] {
        for layout in [OutputLayout::Normal, OutputLayout::Transposed] {
            let plan = Fft2dF64Plan::with_options(rows, cols, layout, backend).unwrap();
            let mut re = in_re.clone();
            let mut im = in_im.clone();
            let mut scr = vec![0.0f64; plan.scratch_len()];
            plan.forward_in_place(&mut re, &mut im, &mut scr).unwrap();
            let (cand_re, cand_im) = match layout {
                OutputLayout::Normal => (re.clone(), im.clone()),
                OutputLayout::Transposed => {
                    let mut nr = vec![0.0; rows * cols];
                    let mut ni = vec![0.0; rows * cols];
                    for r in 0..rows {
                        for c in 0..cols {
                            nr[r * cols + c] = re[c * rows + r];
                            ni[r * cols + c] = im[c * rows + r];
                        }
                    }
                    (nr, ni)
                }
            };
            let snr = cplx_snr_db(&ref_re, &ref_im, &cand_re, &cand_im);
            let pe = parseval_err_cplx(&in_re, &in_im, &cand_re, &cand_im);
            assert!(
                snr > 290.0,
                "Fft2dF64 {backend:?} {layout:?} SNR={snr:.2} dB"
            );
            assert!(pe < 1e-13, "Fft2dF64 {backend:?} {layout:?} pe={pe:.2e}");

            plan.inverse_in_place(&mut re, &mut im, &mut scr).unwrap();
            let rt_snr = cplx_snr_db(&in_re, &in_im, &re, &im);
            assert!(rt_snr > 290.0, "Fft2dF64 RT {layout:?} SNR={rt_snr:.2} dB");
        }
    }

    // 2. 3D 8x6x5 against 50-digit mpmath golden vector
    let (d0, d1, d2) = (8, 6, 5);
    let (in3_re, in3_im, ref3_re, ref3_im) =
        load_golden(include_bytes!("golden/cfft3d_f64_8x6x5.bin"), d0 * d1 * d2);
    for backend in [Backend::scalar(), Backend::auto()] {
        let plan = Fft3dF64Plan::with_backend(d0, d1, d2, backend).unwrap();
        let mut re = in3_re.clone();
        let mut im = in3_im.clone();
        let mut scr = vec![0.0f64; plan.scratch_len()];
        plan.forward_in_place(&mut re, &mut im, &mut scr).unwrap();
        let snr = cplx_snr_db(&ref3_re, &ref3_im, &re, &im);
        let pe = parseval_err_cplx(&in3_re, &in3_im, &re, &im);
        assert!(snr > 290.0, "Fft3dF64 {backend:?} SNR={snr:.2} dB");
        assert!(pe < 1e-13, "Fft3dF64 {backend:?} pe={pe:.2e}");
        plan.inverse_in_place(&mut re, &mut im, &mut scr).unwrap();
        assert!(cplx_snr_db(&in3_re, &in3_im, &re, &im) > 290.0);
    }

    // 3. 2D & 3D R2C/C2R (both even and odd innermost dimensions)
    for &(r, c) in &[(16usize, 16usize), (12, 15)] {
        let mut rng = Rng::new(0x2D64 + (r * 100 + c) as u64);
        let time: Vec<f64> = (0..r * c).map(|_| rng.next_f64()).collect();
        let zeros = vec![0.0f64; r * c];
        let (ore, oim) = oracle_2d(&time, &zeros, r, c);
        let bins = c / 2 + 1;
        for layout in [OutputLayout::Normal, OutputLayout::Transposed] {
            let rp = Rfft2dF64Plan::with_options(r, c, layout, Backend::auto()).unwrap();
            let mut sre = vec![0.0; rp.spec_len()];
            let mut sim = vec![0.0; rp.spec_len()];
            let mut scr = vec![0.0; rp.scratch_len()];
            rp.forward(&time, &mut sre, &mut sim, &mut scr).unwrap();
            let mut ref_sre = Vec::with_capacity(r * bins);
            let mut ref_sim = Vec::with_capacity(r * bins);
            let mut got_sre = Vec::with_capacity(r * bins);
            let mut got_sim = Vec::with_capacity(r * bins);
            for row in 0..r {
                for b in 0..bins {
                    ref_sre.push(ore[row * c + b]);
                    ref_sim.push(oim[row * c + b]);
                    let idx = match layout {
                        OutputLayout::Normal => row * bins + b,
                        OutputLayout::Transposed => b * r + row,
                    };
                    got_sre.push(sre[idx]);
                    got_sim.push(sim[idx]);
                }
            }
            assert!(cplx_snr_db(&ref_sre, &ref_sim, &got_sre, &got_sim) > 290.0);
            let mut out = vec![0.0; r * c];
            rp.inverse(&sre, &sim, &mut out, &mut scr).unwrap();
            assert!(real_snr_db(&time, &out) > 290.0);
        }
    }

    let r3 = Rfft3dF64Plan::new(8, 6, 5).unwrap();
    let mut rng = Rng::new(0x3D64_0865);
    let vol: Vec<f64> = (0..240).map(|_| rng.next_f64()).collect();
    let mut sre = vec![0.0; r3.spec_len()];
    let mut sim = vec![0.0; r3.spec_len()];
    let mut scr = vec![0.0; r3.scratch_len()];
    r3.forward(&vol, &mut sre, &mut sim, &mut scr).unwrap();
    let mut out = vec![0.0; 240];
    r3.inverse(&sre, &sim, &mut out, &mut scr).unwrap();
    assert!(real_snr_db(&vol, &out) > 290.0);
}

#[cfg(feature = "f32")]
#[test]
fn nd_f32_2d_and_3d_c2c_and_r2c_exceed_120_db() {
    use rtfft::{Backend, Fft2dF32Plan, Fft3dF32Plan, OutputLayout, Rfft2dF32Plan, Rfft3dF32Plan};

    for &(rows, cols) in &[(16usize, 16usize), (16, 15)] {
        let mut rng = Rng::new(0x2D32 + (rows * 100 + cols) as u64);
        let in_re: Vec<f32> = (0..rows * cols).map(|_| rng.next_f64() as f32).collect();
        let in_im: Vec<f32> = (0..rows * cols).map(|_| rng.next_f64() as f32).collect();
        let re64: Vec<f64> = in_re.iter().map(|&v| v as f64).collect();
        let im64: Vec<f64> = in_im.iter().map(|&v| v as f64).collect();
        let (ore, oim) = oracle_2d(&re64, &im64, rows, cols);

        for layout in [OutputLayout::Normal, OutputLayout::Transposed] {
            let plan = Fft2dF32Plan::with_options(rows, cols, layout, Backend::auto()).unwrap();
            let mut re = in_re.clone();
            let mut im = in_im.clone();
            let mut scr = vec![0.0f32; plan.scratch_len()];
            plan.forward_in_place(&mut re, &mut im, &mut scr).unwrap();
            let mut cr = vec![0.0f64; rows * cols];
            let mut ci = vec![0.0f64; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let idx = match layout {
                        OutputLayout::Normal => r * cols + c,
                        OutputLayout::Transposed => c * rows + r,
                    };
                    cr[r * cols + c] = re[idx] as f64;
                    ci[r * cols + c] = im[idx] as f64;
                }
            }
            assert!(cplx_snr_db(&ore, &oim, &cr, &ci) > 120.0);
            assert!(parseval_err_cplx(&re64, &im64, &cr, &ci) < 1e-5);
            plan.inverse_in_place(&mut re, &mut im, &mut scr).unwrap();
            let rr: Vec<f64> = re.iter().map(|&v| v as f64).collect();
            let ri: Vec<f64> = im.iter().map(|&v| v as f64).collect();
            assert!(cplx_snr_db(&re64, &im64, &rr, &ri) > 120.0);
        }

        let rp = Rfft2dF32Plan::with_options(rows, cols, OutputLayout::Transposed, Backend::auto())
            .unwrap();
        let mut sre = vec![0.0f32; rp.spec_len()];
        let mut sim = vec![0.0f32; rp.spec_len()];
        let mut scr = vec![0.0f32; rp.scratch_len()];
        rp.forward(&in_re, &mut sre, &mut sim, &mut scr).unwrap();
        let mut out = vec![0.0f32; rows * cols];
        rp.inverse(&sre, &sim, &mut out, &mut scr).unwrap();
        let out64: Vec<f64> = out.iter().map(|&v| v as f64).collect();
        assert!(real_snr_db(&re64, &out64) > 120.0);
    }

    // 3D C2C & R2C
    let (d0, d1, d2) = (8, 6, 5);
    let mut rng = Rng::new(0x3D32_0865);
    let in_re: Vec<f32> = (0..240).map(|_| rng.next_f64() as f32).collect();
    let in_im: Vec<f32> = (0..240).map(|_| rng.next_f64() as f32).collect();
    let re64: Vec<f64> = in_re.iter().map(|&v| v as f64).collect();
    let im64: Vec<f64> = in_im.iter().map(|&v| v as f64).collect();
    let (ore, oim) = oracle_3d(&re64, &im64, d0, d1, d2);
    let p3 = Fft3dF32Plan::new(d0, d1, d2).unwrap();
    let mut re = in_re.clone();
    let mut im = in_im.clone();
    let mut scr = vec![0.0f32; p3.scratch_len()];
    p3.forward_in_place(&mut re, &mut im, &mut scr).unwrap();
    let cr: Vec<f64> = re.iter().map(|&v| v as f64).collect();
    let ci: Vec<f64> = im.iter().map(|&v| v as f64).collect();
    assert!(cplx_snr_db(&ore, &oim, &cr, &ci) > 120.0);
    assert!(parseval_err_cplx(&re64, &im64, &cr, &ci) < 1e-5);
    p3.inverse_in_place(&mut re, &mut im, &mut scr).unwrap();
    let rr: Vec<f64> = re.iter().map(|&v| v as f64).collect();
    let ri: Vec<f64> = im.iter().map(|&v| v as f64).collect();
    assert!(cplx_snr_db(&re64, &im64, &rr, &ri) > 120.0);

    let r3 = Rfft3dF32Plan::new(d0, d1, d2).unwrap();
    let mut sre = vec![0.0f32; r3.spec_len()];
    let mut sim = vec![0.0f32; r3.spec_len()];
    let mut rscr = vec![0.0f32; r3.scratch_len()];
    r3.forward(&in_re, &mut sre, &mut sim, &mut rscr).unwrap();
    let mut out = vec![0.0f32; 240];
    r3.inverse(&sre, &sim, &mut out, &mut rscr).unwrap();
    let out64: Vec<f64> = out.iter().map(|&v| v as f64).collect();
    assert!(real_snr_db(&re64, &out64) > 120.0);
}

#[cfg(feature = "q31")]
#[test]
fn nd_q31_2d_3d_and_spatial_outlier_per_pencil_snr_exceed_140_db() {
    use rtfft::q31::{Q31_SCALE_F64, f64_to_q31};
    use rtfft::{OutputLayout, Q31Fft2dPlan, Q31Fft3dPlan};

    // 1. 2D 16x15 at 0 dBFS & -60 dBFS (Normal & Transposed)
    let (rows, cols) = (16, 15);
    for layout in [OutputLayout::Normal, OutputLayout::Transposed] {
        let plan = Q31Fft2dPlan::with_layout(rows, cols, layout).unwrap();
        for &(label, amp) in &[("0dBFS", 0.9), ("-60dBFS", 1e-3)] {
            let mut rng = Rng::new(0x2D31 + if amp < 0.01 { 77 } else { 0 });
            let in_re: Vec<i32> = (0..rows * cols)
                .map(|_| f64_to_q31(amp * rng.next_f64()))
                .collect();
            let in_im: Vec<i32> = (0..rows * cols)
                .map(|_| f64_to_q31(amp * rng.next_f64()))
                .collect();
            let re64: Vec<f64> = in_re.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let im64: Vec<f64> = in_im.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let (ore, oim) = oracle_2d(&re64, &im64, rows, cols);

            let mut re = in_re.clone();
            let mut im = in_im.clone();
            let mut exps = vec![0i32; plan.exps_len()];
            let mut scr = vec![0i32; plan.scratch_len()];
            plan.forward_in_place(&mut re, &mut im, &mut exps, &mut scr)
                .unwrap();

            let mut cr = vec![0.0f64; rows * cols];
            let mut ci = vec![0.0f64; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let idx = match layout {
                        OutputLayout::Normal => r * cols + c,
                        OutputLayout::Transposed => c * rows + r,
                    };
                    let sc = 2.0f64.powi(exps[c]) / Q31_SCALE_F64;
                    cr[r * cols + c] = re[idx] as f64 * sc;
                    ci[r * cols + c] = im[idx] as f64 * sc;
                }
            }
            let snr = cplx_snr_db(&ore, &oim, &cr, &ci);
            assert!(snr > 140.0, "Q31Fft2d {layout:?} {label} SNR={snr:.2} dB");
            assert!(parseval_err_cplx(&re64, &im64, &cr, &ci) < 1e-8);

            let sat = plan
                .inverse_in_place(&mut re, &mut im, &exps, &mut scr)
                .unwrap();
            assert_eq!(sat, 0);
            let rr: Vec<f64> = re.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            let ri: Vec<f64> = im.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
            assert!(cplx_snr_db(&re64, &im64, &rr, &ri) > 140.0);
        }
    }

    // 2. Spatial-outlier per-pencil BFP test (Drumond et al., NeurIPS 2018):
    //    Row 0 contains a +0 dBFS constant spatial stripe (concentrated in k_x = 0), while
    //    rows 1..16 contain a -60 dBFS broadband 2D field. Under a global tensor exponent,
    //    quiet pencils k_x = 1..15 would lose ~60 dB of mantissa precision; with per-pencil
    //    BFP exponents, quiet pencils keep > 140 dB SNR independently!
    let (rows, cols) = (16, 16);
    let mut rng = Rng::new(0x0000_0051);
    let mut in_re = vec![0i32; rows * cols];
    let mut in_im = vec![0i32; rows * cols];
    for c in 0..cols {
        in_re[c] = f64_to_q31(0.85);
    }
    for r in 1..rows {
        for c in 0..cols {
            in_re[r * cols + c] = f64_to_q31(1e-3 * rng.next_f64());
            in_im[r * cols + c] = f64_to_q31(1e-3 * rng.next_f64());
        }
    }
    let re64: Vec<f64> = in_re.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
    let im64: Vec<f64> = in_im.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
    let (ore, oim) = oracle_2d(&re64, &im64, rows, cols);

    let plan = Q31Fft2dPlan::new(rows, cols).unwrap();
    let mut re = in_re.clone();
    let mut im = in_im.clone();
    let mut exps = vec![0i32; plan.exps_len()];
    let mut scr = vec![0i32; plan.scratch_len()];
    plan.forward_in_place(&mut re, &mut im, &mut exps, &mut scr)
        .unwrap();
    // Verify quiet pencils actually got much smaller exponents than the outlier pencil (k_x = 0)!
    assert!(
        exps[1] + 6 < exps[0],
        "expected per-pencil exponent separation: quiet exp={} vs outlier exp={}",
        exps[1],
        exps[0]
    );
    let mut q_ref_r = Vec::new();
    let mut q_ref_i = Vec::new();
    let mut q_got_r = Vec::new();
    let mut q_got_i = Vec::new();
    for c in 1..cols {
        let sc = 2.0f64.powi(exps[c]) / Q31_SCALE_F64;
        for r in 0..rows {
            q_ref_r.push(ore[r * cols + c]);
            q_ref_i.push(oim[r * cols + c]);
            q_got_r.push(re[r * cols + c] as f64 * sc);
            q_got_i.push(im[r * cols + c] as f64 * sc);
        }
    }
    let quiet_snr = cplx_snr_db(&q_ref_r, &q_ref_i, &q_got_r, &q_got_i);
    assert!(
        quiet_snr > 140.0,
        "Q31Fft2d quiet-pencil SNR collapsed under +60 dB outlier: {quiet_snr:.2} dB"
    );

    // 3. 3D 8x6x5 at 0 dBFS & -60 dBFS
    let (d0, d1, d2) = (8, 6, 5);
    let p3 = Q31Fft3dPlan::new(d0, d1, d2).unwrap();
    let mut rng = Rng::new(0x3D31_0865);
    let in3_re: Vec<i32> = (0..240).map(|_| f64_to_q31(0.9 * rng.next_f64())).collect();
    let in3_im: Vec<i32> = (0..240).map(|_| f64_to_q31(0.9 * rng.next_f64())).collect();
    let re3_64: Vec<f64> = in3_re.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
    let im3_64: Vec<f64> = in3_im.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
    let (o3r, o3i) = oracle_3d(&re3_64, &im3_64, d0, d1, d2);
    let mut re3 = in3_re.clone();
    let mut im3 = in3_im.clone();
    let mut exps3 = vec![0i32; p3.exps_len()];
    let mut scr3 = vec![0i32; p3.scratch_len()];
    p3.forward_in_place(&mut re3, &mut im3, &mut exps3, &mut scr3)
        .unwrap();
    let plane = d1 * d2;
    let mut c3r = vec![0.0; 240];
    let mut c3i = vec![0.0; 240];
    for z in 0..d0 {
        for yx in 0..plane {
            let sc = 2.0f64.powi(exps3[yx]) / Q31_SCALE_F64;
            c3r[z * plane + yx] = re3[z * plane + yx] as f64 * sc;
            c3i[z * plane + yx] = im3[z * plane + yx] as f64 * sc;
        }
    }
    assert!(cplx_snr_db(&o3r, &o3i, &c3r, &c3i) > 140.0);
    assert!(parseval_err_cplx(&re3_64, &im3_64, &c3r, &c3i) < 1e-8);
    assert_eq!(
        p3.inverse_in_place(&mut re3, &mut im3, &exps3, &mut scr3)
            .unwrap(),
        0
    );
    let r3r: Vec<f64> = re3.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
    let r3i: Vec<f64> = im3.iter().map(|&v| v as f64 / Q31_SCALE_F64).collect();
    assert!(cplx_snr_db(&re3_64, &im3_64, &r3r, &r3i) > 140.0);
}

#[cfg(feature = "q15")]
#[test]
fn nd_q15_2d_and_3d_meet_explicit_g2_floors() {
    use rtfft::q15::{Q15_SCALE_F64, f64_to_q15};
    use rtfft::{OutputLayout, Q15Fft2dPlan, Q15Fft3dPlan};

    let (rows, cols) = (16, 15);
    for layout in [OutputLayout::Normal, OutputLayout::Transposed] {
        let plan = Q15Fft2dPlan::with_layout(rows, cols, layout).unwrap();
        for &(label, amp, fwd_floor) in &[("0dBFS", 0.9, 75.0), ("-40dBFS", 0.01, 72.0)] {
            let mut rng = Rng::new(0x2D15 + if amp < 0.1 { 55 } else { 0 });
            let in_re: Vec<i16> = (0..rows * cols)
                .map(|_| f64_to_q15(amp * rng.next_f64()))
                .collect();
            let in_im: Vec<i16> = (0..rows * cols)
                .map(|_| f64_to_q15(amp * rng.next_f64()))
                .collect();
            let re64: Vec<f64> = in_re.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
            let im64: Vec<f64> = in_im.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
            let (ore, oim) = oracle_2d(&re64, &im64, rows, cols);

            let mut re = in_re.clone();
            let mut im = in_im.clone();
            let mut exps = vec![0i8; plan.exps_len()];
            let mut scr = vec![0i32; plan.scratch_len()];
            plan.forward_in_place(&mut re, &mut im, &mut exps, &mut scr)
                .unwrap();

            let mut cr = vec![0.0f64; rows * cols];
            let mut ci = vec![0.0f64; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let idx = match layout {
                        OutputLayout::Normal => r * cols + c,
                        OutputLayout::Transposed => c * rows + r,
                    };
                    let sc = 2.0f64.powi(exps[c] as i32) / Q15_SCALE_F64;
                    cr[r * cols + c] = re[idx] as f64 * sc;
                    ci[r * cols + c] = im[idx] as f64 * sc;
                }
            }
            let snr = cplx_snr_db(&ore, &oim, &cr, &ci);
            assert!(
                snr >= fwd_floor,
                "Q15Fft2d {layout:?} {label} SNR={snr:.2} dB < {fwd_floor}"
            );
            assert!(parseval_err_cplx(&re64, &im64, &cr, &ci) < 1e-3);

            let sat = plan
                .inverse_in_place(&mut re, &mut im, &exps, &mut scr)
                .unwrap();
            assert_eq!(sat, 0);
            if amp > 0.1 {
                let rr: Vec<f64> = re.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
                let ri: Vec<f64> = im.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
                assert!(cplx_snr_db(&re64, &im64, &rr, &ri) >= 72.0);
            } else {
                let mse: f64 = re
                    .iter()
                    .zip(&in_re)
                    .chain(im.iter().zip(&in_im))
                    .map(|(&a, &b)| {
                        let d = (a as i32 - b as i32) as f64;
                        d * d
                    })
                    .sum::<f64>()
                    / ((2 * rows * cols) as f64);
                assert!(mse.sqrt() <= 2.0, "Q15Fft2d -40dBFS RMS={} LSB", mse.sqrt());
            }
        }
    }

    // 3D 8x6x5 at 0 dBFS & -40 dBFS
    let (d0, d1, d2) = (8, 6, 5);
    let p3 = Q15Fft3dPlan::new(d0, d1, d2).unwrap();
    for &(label, amp, fwd_floor) in &[("0dBFS", 0.9, 75.0), ("-40dBFS", 0.01, 72.0)] {
        let mut rng = Rng::new(0x3D15 + if amp < 0.1 { 88 } else { 0 });
        let in3_re: Vec<i16> = (0..240).map(|_| f64_to_q15(amp * rng.next_f64())).collect();
        let in3_im: Vec<i16> = (0..240).map(|_| f64_to_q15(amp * rng.next_f64())).collect();
        let re64: Vec<f64> = in3_re.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
        let im64: Vec<f64> = in3_im.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
        let (o3r, o3i) = oracle_3d(&re64, &im64, d0, d1, d2);
        let mut re3 = in3_re.clone();
        let mut im3 = in3_im.clone();
        let mut exps3 = vec![0i8; p3.exps_len()];
        let mut scr3 = vec![0i32; p3.scratch_len()];
        p3.forward_in_place(&mut re3, &mut im3, &mut exps3, &mut scr3)
            .unwrap();
        let plane = d1 * d2;
        let mut c3r = vec![0.0; 240];
        let mut c3i = vec![0.0; 240];
        for z in 0..d0 {
            for yx in 0..plane {
                let sc = 2.0f64.powi(exps3[yx] as i32) / Q15_SCALE_F64;
                c3r[z * plane + yx] = re3[z * plane + yx] as f64 * sc;
                c3i[z * plane + yx] = im3[z * plane + yx] as f64 * sc;
            }
        }
        let snr = cplx_snr_db(&o3r, &o3i, &c3r, &c3i);
        assert!(snr >= fwd_floor, "Q15Fft3d {label} SNR={snr:.2} dB");
        assert!(parseval_err_cplx(&re64, &im64, &c3r, &c3i) < 1e-3);
        assert_eq!(
            p3.inverse_in_place(&mut re3, &mut im3, &exps3, &mut scr3)
                .unwrap(),
            0
        );
        if amp > 0.1 {
            let r3r: Vec<f64> = re3.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
            let r3i: Vec<f64> = im3.iter().map(|&v| v as f64 / Q15_SCALE_F64).collect();
            assert!(cplx_snr_db(&re64, &im64, &r3r, &r3i) >= 72.0);
        } else {
            let mse: f64 = re3
                .iter()
                .zip(&in3_re)
                .chain(im3.iter().zip(&in3_im))
                .map(|(&a, &b)| {
                    let d = (a as i32 - b as i32) as f64;
                    d * d
                })
                .sum::<f64>()
                / 480.0;
            assert!(mse.sqrt() <= 2.0);
        }
    }
}
