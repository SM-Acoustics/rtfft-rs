// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! 3D separable `f32` C2C (`Fft3dF32Plan`) and R2C/C2R (`Rfft3dF32Plan`) plans (`d0 x d1 x d2`).

use crate::dsp::backend::Backend;
use crate::engine::mixed_radix::MixedRfftF32Plan;
use crate::engine::nd::f32::common::{Axis1dF32, check_buf, check_scratch, max3};
use crate::error::FftError;

/// Allocation-free 3D `f32` split-complex FFT plan (`d0 x d1 x d2`, 5-smooth axes `>= 2`).
#[derive(Clone, Copy, Debug)]
pub struct Fft3dF32Plan {
    d0: usize,
    d1: usize,
    d2: usize,
    p0: Axis1dF32,
    p1: Axis1dF32,
    p2: Axis1dF32,
}

impl Fft3dF32Plan {
    /// Creates a 3D `f32` C2C plan using [`Backend::auto`].
    #[inline]
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, FftError> {
        Self::with_backend(d0, d1, d2, Backend::auto())
    }

    /// Creates a 3D `f32` C2C plan with an explicit [`Backend`].
    #[inline]
    pub fn with_backend(
        d0: usize,
        d1: usize,
        d2: usize,
        backend: Backend,
    ) -> Result<Self, FftError> {
        Ok(Self {
            d0,
            d1,
            d2,
            p0: Axis1dF32::new(d0, backend)?,
            p1: Axis1dF32::new(d1, backend)?,
            p2: Axis1dF32::new(d2, backend)?,
        })
    }

    /// Volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub const fn dims(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Total element count `d0 * d1 * d2`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Required `&mut [f32]` scratch length (`2 * max(d0, d1) + max_axis_scratch`).
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        let max_line = if self.d0 > self.d1 { self.d0 } else { self.d1 };
        let axis_scr = max3(
            self.p0.scratch_len(),
            self.p1.scratch_len(),
            self.p2.scratch_len(),
        );
        2 * max_line + axis_scr
    }

    fn exec_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
        inv: bool,
    ) -> Result<(), FftError> {
        let total = self.len();
        check_buf(re.len(), total)?;
        check_buf(im.len(), total)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let max_line = self.d0.max(self.d1);
        let (line_buf, axis_scr) = scratch[..self.scratch_len()].split_at_mut(2 * max_line);
        let (l_re, l_im) = line_buf.split_at_mut(max_line);

        // 1. Axis 2 (innermost, unit-stride contiguous)
        for p in 0..(self.d0 * self.d1) {
            let off = p * self.d2;
            if inv {
                self.p2.inverse_in_place(
                    &mut re[off..off + self.d2],
                    &mut im[off..off + self.d2],
                    axis_scr,
                )?;
            } else {
                self.p2.forward_in_place(
                    &mut re[off..off + self.d2],
                    &mut im[off..off + self.d2],
                    axis_scr,
                )?;
            }
        }

        // 2. Axis 1 (middle, stride `d2`)
        let plane = self.d1 * self.d2;
        for z in 0..self.d0 {
            let z_off = z * plane;
            for x in 0..self.d2 {
                for y in 0..self.d1 {
                    let idx = z_off + y * self.d2 + x;
                    l_re[y] = re[idx];
                    l_im[y] = im[idx];
                }
                if inv {
                    self.p1.inverse_in_place(
                        &mut l_re[..self.d1],
                        &mut l_im[..self.d1],
                        axis_scr,
                    )?;
                } else {
                    self.p1.forward_in_place(
                        &mut l_re[..self.d1],
                        &mut l_im[..self.d1],
                        axis_scr,
                    )?;
                }
                for y in 0..self.d1 {
                    let idx = z_off + y * self.d2 + x;
                    re[idx] = l_re[y];
                    im[idx] = l_im[y];
                }
            }
        }

        // 3. Axis 0 (outermost, stride `d1 * d2`)
        for yx in 0..plane {
            for z in 0..self.d0 {
                let idx = z * plane + yx;
                l_re[z] = re[idx];
                l_im[z] = im[idx];
            }
            if inv {
                self.p0
                    .inverse_in_place(&mut l_re[..self.d0], &mut l_im[..self.d0], axis_scr)?;
            } else {
                self.p0
                    .forward_in_place(&mut l_re[..self.d0], &mut l_im[..self.d0], axis_scr)?;
            }
            for z in 0..self.d0 {
                let idx = z * plane + yx;
                re[idx] = l_re[z];
                im[idx] = l_im[z];
            }
        }
        Ok(())
    }

    /// Forward unnormalized 3D complex FFT in-place.
    #[inline]
    pub fn forward_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.exec_in_place(re, im, scratch, false)
    }

    /// Inverse normalized (`1 / (d0 * d1 * d2)`) 3D complex FFT in-place.
    #[inline]
    pub fn inverse_in_place(
        &self,
        re: &mut [f32],
        im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        self.exec_in_place(re, im, scratch, true)
    }
}

/// Allocation-free 3D `f32` R2C/C2R FFT plan (`d0 x d1 x d2`, Hermitian along innermost `d2`).
#[derive(Clone, Copy, Debug)]
pub struct Rfft3dF32Plan {
    d0: usize,
    d1: usize,
    d2: usize,
    bins2: usize,
    p0: Axis1dF32,
    p1: Axis1dF32,
    p2_rfft: MixedRfftF32Plan,
}

impl Rfft3dF32Plan {
    /// Creates a 3D `f32` R2C/C2R plan using [`Backend::auto`].
    #[inline]
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, FftError> {
        Self::with_backend(d0, d1, d2, Backend::auto())
    }

    /// Creates a 3D `f32` R2C/C2R plan with an explicit [`Backend`].
    #[inline]
    pub fn with_backend(
        d0: usize,
        d1: usize,
        d2: usize,
        backend: Backend,
    ) -> Result<Self, FftError> {
        Ok(Self {
            d0,
            d1,
            d2,
            bins2: d2 / 2 + 1,
            p0: Axis1dF32::new(d0, backend)?,
            p1: Axis1dF32::new(d1, backend)?,
            p2_rfft: MixedRfftF32Plan::with_backend(d2, backend)?,
        })
    }

    /// Real volume length `d0 * d1 * d2`.
    #[must_use]
    #[inline]
    pub const fn time_len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Non-redundant complex spectrum length `d0 * d1 * (d2 / 2 + 1)`.
    #[must_use]
    #[inline]
    pub const fn spec_len(&self) -> usize {
        self.d0 * self.d1 * self.bins2
    }

    /// Required `&mut [f32]` scratch length.
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        let max_line = if self.d0 > self.d1 { self.d0 } else { self.d1 };
        let axis_scr = max3(
            self.p0.scratch_len(),
            self.p1.scratch_len(),
            self.p2_rfft.scratch_len(),
        );
        2 * self.spec_len() + 2 * max_line + axis_scr
    }

    /// Forward 3D R2C transform.
    pub fn forward(
        &self,
        time_in: &[f32],
        spec_re: &mut [f32],
        spec_im: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let slen = self.spec_len();
        check_buf(time_in.len(), self.time_len())?;
        check_buf(spec_re.len(), slen)?;
        check_buf(spec_im.len(), slen)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let max_line = self.d0.max(self.d1);
        let (_, rest) = scratch[..self.scratch_len()].split_at_mut(2 * slen);
        let (line_buf, axis_scr) = rest.split_at_mut(2 * max_line);
        let (l_re, l_im) = line_buf.split_at_mut(max_line);

        for p in 0..(self.d0 * self.d1) {
            let t_off = p * self.d2;
            let s_off = p * self.bins2;
            self.p2_rfft.forward(
                &time_in[t_off..t_off + self.d2],
                &mut spec_re[s_off..s_off + self.bins2],
                &mut spec_im[s_off..s_off + self.bins2],
                axis_scr,
            )?;
        }

        let plane = self.d1 * self.bins2;
        for z in 0..self.d0 {
            let z_off = z * plane;
            for x in 0..self.bins2 {
                for y in 0..self.d1 {
                    let idx = z_off + y * self.bins2 + x;
                    l_re[y] = spec_re[idx];
                    l_im[y] = spec_im[idx];
                }
                self.p1
                    .forward_in_place(&mut l_re[..self.d1], &mut l_im[..self.d1], axis_scr)?;
                for y in 0..self.d1 {
                    let idx = z_off + y * self.bins2 + x;
                    spec_re[idx] = l_re[y];
                    spec_im[idx] = l_im[y];
                }
            }
        }

        for yx in 0..plane {
            for z in 0..self.d0 {
                let idx = z * plane + yx;
                l_re[z] = spec_re[idx];
                l_im[z] = spec_im[idx];
            }
            self.p0
                .forward_in_place(&mut l_re[..self.d0], &mut l_im[..self.d0], axis_scr)?;
            for z in 0..self.d0 {
                let idx = z * plane + yx;
                spec_re[idx] = l_re[z];
                spec_im[idx] = l_im[z];
            }
        }
        Ok(())
    }

    /// Inverse normalized (`1 / (d0 * d1 * d2)`) 3D C2R transform.
    pub fn inverse(
        &self,
        spec_re: &[f32],
        spec_im: &[f32],
        time_out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), FftError> {
        let slen = self.spec_len();
        check_buf(spec_re.len(), slen)?;
        check_buf(spec_im.len(), slen)?;
        check_buf(time_out.len(), self.time_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let max_line = self.d0.max(self.d1);
        let (work, rest) = scratch[..self.scratch_len()].split_at_mut(2 * slen);
        let (w_re, w_im) = work.split_at_mut(slen);
        let (line_buf, axis_scr) = rest.split_at_mut(2 * max_line);
        let (l_re, l_im) = line_buf.split_at_mut(max_line);

        w_re.copy_from_slice(spec_re);
        w_im.copy_from_slice(spec_im);

        let plane = self.d1 * self.bins2;
        for yx in 0..plane {
            for z in 0..self.d0 {
                let idx = z * plane + yx;
                l_re[z] = w_re[idx];
                l_im[z] = w_im[idx];
            }
            self.p0
                .inverse_in_place(&mut l_re[..self.d0], &mut l_im[..self.d0], axis_scr)?;
            for z in 0..self.d0 {
                let idx = z * plane + yx;
                w_re[idx] = l_re[z];
                w_im[idx] = l_im[z];
            }
        }

        for z in 0..self.d0 {
            let z_off = z * plane;
            for x in 0..self.bins2 {
                for y in 0..self.d1 {
                    let idx = z_off + y * self.bins2 + x;
                    l_re[y] = w_re[idx];
                    l_im[y] = w_im[idx];
                }
                self.p1
                    .inverse_in_place(&mut l_re[..self.d1], &mut l_im[..self.d1], axis_scr)?;
                for y in 0..self.d1 {
                    let idx = z_off + y * self.bins2 + x;
                    w_re[idx] = l_re[y];
                    w_im[idx] = l_im[y];
                }
            }
        }

        for p in 0..(self.d0 * self.d1) {
            let t_off = p * self.d2;
            let s_off = p * self.bins2;
            self.p2_rfft.inverse(
                &w_re[s_off..s_off + self.bins2],
                &w_im[s_off..s_off + self.bins2],
                &mut time_out[t_off..t_off + self.d2],
                axis_scr,
            )?;
        }
        Ok(())
    }
}
