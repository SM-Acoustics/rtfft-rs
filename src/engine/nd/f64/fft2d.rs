// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! 2D separable `f64` C2C (`Fft2dF64Plan`) and R2C/C2R (`Rfft2dF64Plan`) plans using
//! L1d-tiled `W x W` SIMD transposes (`src/transpose/`) and `OutputLayout::Normal`/`Transposed`.

use crate::dsp::backend::Backend;
use crate::engine::mixed_radix::MixedRfftF64Plan;
use crate::engine::nd::f64::common::{Axis1dF64, check_buf, check_scratch, transpose_f64};
use crate::error::FftError;
use crate::plan::layout::OutputLayout;

/// Allocation-free 2D `f64` split-complex FFT plan (`rows x cols`, 5-smooth axes `>= 2`).
#[derive(Clone, Copy, Debug)]
pub struct Fft2dF64Plan {
    rows: usize,
    cols: usize,
    row_plan: Axis1dF64,
    col_plan: Axis1dF64,
    backend: Backend,
    layout: OutputLayout,
}

impl Fft2dF64Plan {
    /// Creates a 2D `f64` C2C plan with [`OutputLayout::Normal`] and [`Backend::auto`].
    #[inline]
    pub fn new(rows: usize, cols: usize) -> Result<Self, FftError> {
        Self::with_options(rows, cols, OutputLayout::Normal, Backend::auto())
    }

    /// Creates a 2D `f64` C2C plan with explicit [`OutputLayout`] and [`Backend`].
    #[inline]
    pub fn with_options(
        rows: usize,
        cols: usize,
        layout: OutputLayout,
        backend: Backend,
    ) -> Result<Self, FftError> {
        let row_plan = Axis1dF64::new(cols, backend)?;
        let col_plan = Axis1dF64::new(rows, backend)?;
        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
            backend,
            layout,
        })
    }

    /// Row count.
    #[must_use]
    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Column count.
    #[must_use]
    #[inline]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Total element count `rows * cols`.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Configured output layout.
    #[must_use]
    #[inline]
    pub const fn layout(&self) -> OutputLayout {
        self.layout
    }

    /// Required `&mut [f64]` scratch length.
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        let s1 = self.row_plan.scratch_len();
        let s2 = self.col_plan.scratch_len();
        let axis_scr = if s1 > s2 { s1 } else { s2 };
        2 * self.rows * self.cols + axis_scr
    }

    /// Forward unnormalized 2D complex FFT in-place.
    pub fn forward_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let total = self.len();
        check_buf(re.len(), total)?;
        check_buf(im.len(), total)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (tbuf, axis_scr) = scratch[..self.scratch_len()].split_at_mut(2 * total);
        let (t_re, t_im) = tbuf.split_at_mut(total);

        for r in 0..self.rows {
            let off = r * self.cols;
            self.row_plan.forward_in_place(
                &mut re[off..off + self.cols],
                &mut im[off..off + self.cols],
                axis_scr,
            )?;
        }

        transpose_f64(self.backend, re, t_re, self.rows, self.cols);
        transpose_f64(self.backend, im, t_im, self.rows, self.cols);

        for c in 0..self.cols {
            let off = c * self.rows;
            self.col_plan.forward_in_place(
                &mut t_re[off..off + self.rows],
                &mut t_im[off..off + self.rows],
                axis_scr,
            )?;
        }

        match self.layout {
            OutputLayout::Normal => {
                transpose_f64(self.backend, t_re, re, self.cols, self.rows);
                transpose_f64(self.backend, t_im, im, self.cols, self.rows);
            }
            OutputLayout::Transposed => {
                re.copy_from_slice(t_re);
                im.copy_from_slice(t_im);
            }
        }
        Ok(())
    }

    /// Inverse normalized (`1 / (rows * cols)`) 2D complex FFT in-place.
    pub fn inverse_in_place(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let total = self.len();
        check_buf(re.len(), total)?;
        check_buf(im.len(), total)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (tbuf, axis_scr) = scratch[..self.scratch_len()].split_at_mut(2 * total);
        let (t_re, t_im) = tbuf.split_at_mut(total);

        match self.layout {
            OutputLayout::Normal => {
                transpose_f64(self.backend, re, t_re, self.rows, self.cols);
                transpose_f64(self.backend, im, t_im, self.rows, self.cols);
            }
            OutputLayout::Transposed => {
                t_re.copy_from_slice(re);
                t_im.copy_from_slice(im);
            }
        }

        for c in 0..self.cols {
            let off = c * self.rows;
            self.col_plan.inverse_in_place(
                &mut t_re[off..off + self.rows],
                &mut t_im[off..off + self.rows],
                axis_scr,
            )?;
        }

        transpose_f64(self.backend, t_re, re, self.cols, self.rows);
        transpose_f64(self.backend, t_im, im, self.cols, self.rows);

        for r in 0..self.rows {
            let off = r * self.cols;
            self.row_plan.inverse_in_place(
                &mut re[off..off + self.cols],
                &mut im[off..off + self.cols],
                axis_scr,
            )?;
        }
        Ok(())
    }
}

/// Allocation-free 2D `f64` real-to-complex / complex-to-real FFT plan (`rows x cols`).
#[derive(Clone, Copy, Debug)]
pub struct Rfft2dF64Plan {
    rows: usize,
    cols: usize,
    bins_x: usize,
    row_rfft: MixedRfftF64Plan,
    col_cfft: Axis1dF64,
    backend: Backend,
    layout: OutputLayout,
}

impl Rfft2dF64Plan {
    /// Creates a 2D `f64` R2C/C2R plan with [`OutputLayout::Normal`] and [`Backend::auto`].
    #[inline]
    pub fn new(rows: usize, cols: usize) -> Result<Self, FftError> {
        Self::with_options(rows, cols, OutputLayout::Normal, Backend::auto())
    }

    /// Creates a 2D `f64` R2C/C2R plan with explicit [`OutputLayout`] and [`Backend`].
    #[inline]
    pub fn with_options(
        rows: usize,
        cols: usize,
        layout: OutputLayout,
        backend: Backend,
    ) -> Result<Self, FftError> {
        let row_rfft = MixedRfftF64Plan::with_backend(cols, backend)?;
        let col_cfft = Axis1dF64::new(rows, backend)?;
        Ok(Self {
            rows,
            cols,
            bins_x: cols / 2 + 1,
            row_rfft,
            col_cfft,
            backend,
            layout,
        })
    }

    /// Real input length `rows * cols`.
    #[must_use]
    #[inline]
    pub const fn time_len(&self) -> usize {
        self.rows * self.cols
    }

    /// Non-redundant complex spectrum length `rows * (cols / 2 + 1)`.
    #[must_use]
    #[inline]
    pub const fn spec_len(&self) -> usize {
        self.rows * self.bins_x
    }

    /// Required `&mut [f64]` scratch length.
    #[must_use]
    #[inline]
    pub const fn scratch_len(&self) -> usize {
        let s1 = self.row_rfft.scratch_len();
        let s2 = self.col_cfft.scratch_len();
        let axis_scr = if s1 > s2 { s1 } else { s2 };
        2 * self.rows * self.bins_x + 2 * self.bins_x + axis_scr
    }

    /// Forward 2D R2C transform.
    pub fn forward(
        &self,
        time_in: &[f64],
        spec_re: &mut [f64],
        spec_im: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let slen = self.spec_len();
        check_buf(time_in.len(), self.time_len())?;
        check_buf(spec_re.len(), slen)?;
        check_buf(spec_im.len(), slen)?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (tbuf, rest) = scratch[..self.scratch_len()].split_at_mut(2 * slen);
        let (t_re, t_im) = tbuf.split_at_mut(slen);
        let (_, axis_scr) = rest.split_at_mut(2 * self.bins_x);

        for r in 0..self.rows {
            let t_off = r * self.cols;
            let s_off = r * self.bins_x;
            self.row_rfft.forward(
                &time_in[t_off..t_off + self.cols],
                &mut spec_re[s_off..s_off + self.bins_x],
                &mut spec_im[s_off..s_off + self.bins_x],
                axis_scr,
            )?;
        }

        transpose_f64(self.backend, spec_re, t_re, self.rows, self.bins_x);
        transpose_f64(self.backend, spec_im, t_im, self.rows, self.bins_x);

        for c in 0..self.bins_x {
            let off = c * self.rows;
            self.col_cfft.forward_in_place(
                &mut t_re[off..off + self.rows],
                &mut t_im[off..off + self.rows],
                axis_scr,
            )?;
        }

        match self.layout {
            OutputLayout::Normal => {
                transpose_f64(self.backend, t_re, spec_re, self.bins_x, self.rows);
                transpose_f64(self.backend, t_im, spec_im, self.bins_x, self.rows);
            }
            OutputLayout::Transposed => {
                spec_re.copy_from_slice(t_re);
                spec_im.copy_from_slice(t_im);
            }
        }
        Ok(())
    }

    /// Inverse normalized (`1 / (rows * cols)`) 2D C2R transform.
    pub fn inverse(
        &self,
        spec_re: &[f64],
        spec_im: &[f64],
        time_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), FftError> {
        let slen = self.spec_len();
        check_buf(spec_re.len(), slen)?;
        check_buf(spec_im.len(), slen)?;
        check_buf(time_out.len(), self.time_len())?;
        check_scratch(scratch.len(), self.scratch_len())?;

        let (tbuf, rest) = scratch[..self.scratch_len()].split_at_mut(2 * slen);
        let (t_re, t_im) = tbuf.split_at_mut(slen);
        let (row_buf, axis_scr) = rest.split_at_mut(2 * self.bins_x);
        let (row_re, row_im) = row_buf.split_at_mut(self.bins_x);

        match self.layout {
            OutputLayout::Normal => {
                transpose_f64(self.backend, spec_re, t_re, self.rows, self.bins_x);
                transpose_f64(self.backend, spec_im, t_im, self.rows, self.bins_x);
            }
            OutputLayout::Transposed => {
                t_re.copy_from_slice(spec_re);
                t_im.copy_from_slice(spec_im);
            }
        }

        for c in 0..self.bins_x {
            let off = c * self.rows;
            self.col_cfft.inverse_in_place(
                &mut t_re[off..off + self.rows],
                &mut t_im[off..off + self.rows],
                axis_scr,
            )?;
        }

        for r in 0..self.rows {
            for c in 0..self.bins_x {
                row_re[c] = t_re[c * self.rows + r];
                row_im[c] = t_im[c * self.rows + r];
            }
            let t_off = r * self.cols;
            self.row_rfft.inverse(
                row_re,
                row_im,
                &mut time_out[t_off..t_off + self.cols],
                axis_scr,
            )?;
        }
        Ok(())
    }
}
