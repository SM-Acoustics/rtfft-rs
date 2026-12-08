// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Power-of-two real FFT/IFFT (`R2C`/`C2R`) plans per numeric domain.

#[cfg(feature = "f32")]
pub(crate) mod f32;
#[cfg(feature = "f64")]
pub(crate) mod f64;
#[cfg(feature = "q15")]
pub(crate) mod q15;
#[cfg(feature = "q31")]
pub(crate) mod q31;
