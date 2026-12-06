// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Cycle counting, clock calibration and stack painting (the only `unsafe` in this harness).
//!
//! The ESP32-C6 HP core exposes Espressif's machine performance counter CSRs
//! (`mpcer` 0x7E0, `mpcmr` 0x7E1, `mpccr` 0x7E2; ESP-IDF reads cycles from `mpccr`). With the
//! `probe-mcycle` feature the standard `mcycle` CSR is read first instead, to check on silicon
//! whether it is implemented (a trap ends the run with a panic/reset).
//! Measured on chip revision v0.2: `csrr mcycle` raises `Illegal instruction` (mcause 2,
//! mtval 0xb0002573), so `mpccr` is the only usable cycle counter.

use core::arch::asm;

/// Enables cycle counting; returns the name of the counter used.
pub fn init() -> &'static str {
    #[cfg(feature = "probe-mcycle")]
    {
        let v: u32;
        // SAFETY: CSR read; traps (illegal instruction) if `mcycle` is unimplemented.
        unsafe { asm!("csrr {0}, mcycle", out(reg) v) };
        esp_println::println!("META,mcycle_probe,{v}");
    }
    // SAFETY: Espressif custom CSRs: count CPU cycles (mpcer = 1) and enable (mpcmr = 1).
    unsafe {
        asm!("csrw 0x7e0, {0}", in(reg) 1u32);
        asm!("csrw 0x7e1, {0}", in(reg) 1u32);
    }
    "mpccr (CSR 0x7E2)"
}

#[inline(always)]
fn read() -> u32 {
    let v: u32;
    // SAFETY: read-only CSR access, enabled in `init`.
    unsafe { asm!("csrr {0}, 0x7e2", out(reg) v) };
    v
}

/// Cycles spent in `f` with interrupts masked (32-bit counter: valid below ~26 s at 160 MHz).
pub fn measure(f: impl FnOnce()) -> u64 {
    critical_section::with(|_| {
        let t0 = read();
        f();
        u64::from(read().wrapping_sub(t0))
    })
}

/// Cycles vs microseconds of the independent system timer over ~100 ms.
pub fn calibrate() -> (u64, u64) {
    use esp_hal::time::{Duration, Instant};
    let t0 = Instant::now();
    let c = measure(|| while t0.elapsed() < Duration::from_millis(100) {});
    (c, t0.elapsed().as_micros())
}

const PAINT_BYTES: usize = 24 * 1024;
const GUARD_BYTES: usize = 256;
const MAGIC: u32 = 0xA5C3_5A3C;

#[inline(always)]
fn sp() -> usize {
    let v: usize;
    // SAFETY: reads the stack pointer register.
    unsafe { asm!("mv {0}, sp", out(reg) v) };
    v
}

/// Deepest stack use (bytes below the caller's `sp`) of one call of `f`.
#[inline(never)]
pub fn stack_peak(f: impl FnOnce()) -> usize {
    let top = sp() - GUARD_BYTES;
    let lo = top - PAINT_BYTES;
    // SAFETY: [lo, top) lies below the live stack (GUARD_BYTES leaves room for this frame) and
    // inside the 24 KiB headroom of the main stack; nothing else uses it while painting.
    for a in (lo..top).step_by(4) {
        unsafe { core::ptr::write_volatile(a as *mut u32, MAGIC) };
    }
    f();
    let mut a = lo;
    // SAFETY: same region, read back after `f` returned.
    while a < top && unsafe { core::ptr::read_volatile(a as *const u32) } == MAGIC {
        a += 4;
    }
    top + GUARD_BYTES - a
}
