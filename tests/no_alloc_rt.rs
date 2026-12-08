// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Standalone zero-allocation real-time harness (`harness = false`) with positive control
//! covering `f32` RFFT/CFFT, `f64` CFFT, `Q1.31` BFP-32, and `Q1.15` BFP-16 plans.

#![cfg(all(feature = "f32", feature = "f64", feature = "q31", feature = "q15"))]

use core::alloc::{GlobalAlloc, Layout};
use core::hint::black_box;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() {
    // 1. Positive control
    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let probe = black_box(Box::new(99u64));
    drop(probe);
    TRACKING.store(false, Ordering::SeqCst);
    assert!(
        ALLOCS.load(Ordering::SeqCst) >= 2,
        "positive control failed: GlobalAlloc hook did not observe Box alloc/dealloc"
    );

    // 2. Real-time zero-allocation proof (setup + forward + inverse across all domains)
    let backend = rtfft::Backend::auto();
    let time_in = [0.25f32; 256];
    let mut time_out = [0.0f32; 256];
    let mut spec_re = [0.0f32; 129];
    let mut spec_im = [0.0f32; 129];
    let mut scratch32 = [0.0f32; 256];

    let cre_in = [0.1f32; 64];
    let cim_in = [-0.2f32; 64];
    let mut cre_out = [0.0f32; 64];
    let mut cim_out = [0.0f32; 64];
    let mut cscratch32 = [0.0f32; 256];

    let dre_in = [0.1f64; 64];
    let dim_in = [-0.2f64; 64];
    let mut dre_out = [0.0f64; 64];
    let mut dim_out = [0.0f64; 64];
    let mut cscratch64 = [0.0f64; 256];

    let q31_in = [1i32 << 28; 128];
    let mut q31_out = [0i32; 128];
    let mut q31_re = [0i32; 65];
    let mut q31_im = [0i32; 65];
    let mut q31_scratch = [0i32; 260];

    let q15_in = [1i16 << 12; 128];
    let mut q15_out = [0i16; 128];
    let mut q15_re = [0i16; 65];
    let mut q15_im = [0i16; 65];
    let mut q15_scratch = [0i32; 260];

    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    let rplan = rtfft::f32::RfftPlan::with_backend(rtfft::FftSize::N256, backend);
    rplan
        .forward(&time_in, &mut spec_re, &mut spec_im, &mut scratch32)
        .unwrap();
    rplan
        .inverse(&spec_re, &spec_im, &mut time_out, &mut scratch32)
        .unwrap();

    let cplan32 = rtfft::f32::CfftPlan::with_backend(64, backend).unwrap();
    cplan32
        .forward(
            &cre_in,
            &cim_in,
            &mut cre_out,
            &mut cim_out,
            &mut cscratch32,
        )
        .unwrap();
    let mut back32_re = [0.0f32; 64];
    let mut back32_im = [0.0f32; 64];
    cplan32
        .inverse(
            &cre_out,
            &cim_out,
            &mut back32_re,
            &mut back32_im,
            &mut cscratch32,
        )
        .unwrap();

    let cplan64 = rtfft::f64::CfftPlan::with_backend(64, backend).unwrap();
    cplan64
        .forward(
            &dre_in,
            &dim_in,
            &mut dre_out,
            &mut dim_out,
            &mut cscratch64,
        )
        .unwrap();
    let mut back64_re = [0.0f64; 64];
    let mut back64_im = [0.0f64; 64];
    cplan64
        .inverse(
            &dre_out,
            &dim_out,
            &mut back64_re,
            &mut back64_im,
            &mut cscratch64,
        )
        .unwrap();

    let q31_plan = rtfft::q31::RfftPlan::new(rtfft::FftSize::N128).unwrap();
    let exp31 = q31_plan
        .forward(&q31_in, &mut q31_re, &mut q31_im, &mut q31_scratch)
        .unwrap();
    let _ = black_box(
        q31_plan
            .inverse(&q31_re, &q31_im, exp31, &mut q31_out, &mut q31_scratch)
            .unwrap(),
    );

    let q15_plan = rtfft::q15::RfftPlan::new(rtfft::FftSize::N128).unwrap();
    let exp15 = q15_plan
        .forward(&q15_in, &mut q15_re, &mut q15_im, &mut q15_scratch)
        .unwrap();
    let _ = black_box(
        q15_plan
            .inverse(&q15_re, &q15_im, exp15, &mut q15_out, &mut q15_scratch)
            .unwrap(),
    );

    black_box((&time_out, &cre_out, &back64_re, &q31_out, &q15_out));

    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "rtfft performed {count} heap operations in RT path"
    );
    println!("rtfft no_alloc_rt: PASS (0 allocations; positive control verified)");
}
