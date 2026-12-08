// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Panic-free radix-band slicing shared by the `f32` and `f64` vertical-SIMD Stockham stages:
//! `prep_bands` splits `src` into `R` bands of `m * l` and `for_each_group` walks `W`-wide
//! windows of every band and of the matching `R` output rows.

#[cfg_attr(not(debug_assertions), inline(always))]
fn split_bands<T, const R: usize>(mut s: &[T], stride: usize) -> Option<[&[T]; R]> {
    let mut out = [&[][..]; R];
    for slot in &mut out {
        let (head, tail) = s.split_at_checked(stride)?;
        *slot = head;
        s = tail;
    }
    Some(out)
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn split_win_mut<T, const R: usize, const W: usize>(
    mut s: &mut [T],
    l: usize,
    p_off: usize,
) -> Option<[&mut [T]; R]> {
    let mut out = core::array::from_fn(|_| &mut [][..]);
    for slot in &mut out {
        let (head, tail) = s.split_at_mut_checked(l)?;
        *slot = head
            .split_at_mut_checked(p_off)?
            .1
            .split_at_mut_checked(W)?
            .0;
        s = tail;
    }
    Some(out)
}

pub(super) struct Bands<'a, 'b, T, const R: usize> {
    /// `R * l`: output stride between radix groups.
    pub(super) rl: usize,
    sr: [&'a [T]; R],
    si: [&'a [T]; R],
    dr: &'b mut [T],
    di: &'b mut [T],
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn take_win<'a, T, const W: usize>(s: &mut &'a [T], l: usize, p_off: usize) -> Option<&'a [T]> {
    let (head, tail) = s.split_at_checked(l)?;
    *s = tail;
    head.split_at_checked(p_off)?
        .1
        .split_at_checked(W)
        .map(|x| x.0)
}

impl<T, const R: usize> Bands<'_, '_, T, R> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(super) fn for_each_group<const W: usize>(
        &mut self,
        l: usize,
        p_off: usize,
        mut f: impl FnMut([&[T]; R], [&[T]; R], [&mut [T]; R], [&mut [T]; R]),
    ) {
        let (mut s_re, mut s_im) = (self.sr, self.si);
        let (mut dr, mut di) = (&mut *self.dr, &mut *self.di);
        while let (Some((dor, dr_r)), Some((doi, di_r))) = (
            dr.split_at_mut_checked(self.rl),
            di.split_at_mut_checked(self.rl),
        ) {
            dr = dr_r;
            di = di_r;
            let (mut r_re, mut r_im) = ([&[][..]; R], [&[][..]; R]);
            for k in 0..R {
                let (Some(wr), Some(wi)) = (
                    take_win::<T, W>(&mut s_re[k], l, p_off),
                    take_win::<T, W>(&mut s_im[k], l, p_off),
                ) else {
                    return;
                };
                r_re[k] = wr;
                r_im[k] = wi;
            }
            let (Some(d_re), Some(d_im)) = (
                split_win_mut::<T, R, W>(dor, l, p_off),
                split_win_mut::<T, R, W>(doi, l, p_off),
            ) else {
                return;
            };
            f(r_re, r_im, d_re, d_im);
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn prep_bands<'a, 'b, T, const R: usize>(
    src_re: &'a [T],
    src_im: &'a [T],
    dst_re: &'b mut [T],
    dst_im: &'b mut [T],
    l: usize,
    m: usize,
) -> Option<Bands<'a, 'b, T, R>> {
    let (rl, ml) = (R.checked_mul(l)?, m.checked_mul(l)?);
    let total = (l != 0 && m != 0).then(|| R.checked_mul(ml))??;
    let (sr, si) = (
        src_re.split_at_checked(total)?.0,
        src_im.split_at_checked(total)?.0,
    );
    let (dr, di) = (
        dst_re.split_at_mut_checked(total)?.0,
        dst_im.split_at_mut_checked(total)?.0,
    );
    Some(Bands {
        rl,
        sr: split_bands(sr, ml)?,
        si: split_bands(si, ml)?,
        dr,
        di,
    })
}
