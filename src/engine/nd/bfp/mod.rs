// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! FPU-free per-pencil BFP 2D/3D transforms (`Q1.31`, `Q1.15`).

pub(crate) mod common;
pub(crate) mod fft2d;
pub(crate) mod fft2d_core;
pub(crate) mod fft3d;
pub(crate) mod fft3d_core;
