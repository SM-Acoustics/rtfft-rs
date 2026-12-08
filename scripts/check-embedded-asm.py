#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Automated embedded assembly audit for SM-Acoustics/rtfft-rs (Gates G3 & G5).

Audits emitted `.s` assembly files and `llvm-nm` symbol tables for embedded targets:
1. Soft-float & FPU symbol isolation (`q31` / `q15` on FPU-less `riscv32imac` & `thumbv6m`):
   fails on any `__aeabi_f*`, `__aeabi_d*`, `__addsf3`, `__subsf3`, `__mulsf3`, `__divsf3`,
   `__adddf3`, `__subdf3`, `__muldf3`, `__divdf3`, `fearless_simd`, `RtFft`, `\bf32\b`, `\bf64\b`.
2. Hot-loop panic/bounds-check guard: fails if any FFT stage/butterfly kernel function contains
   a call/branch edge to `core::panicking` or `slice_index_fail` / `slice_end_index_len_fail`.
3. Real stack-frame measurement (`<= 512 B` by default): parses actual prologue stack allocations
   from emitted assembly (`addi sp, sp, -N` on RISC-V, `sub sp, #N` + `push {regs}` on Thumb,
   `sub sp, sp, #N` on AArch64) and fails if any function exceeds the limit.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

SOFTFLOAT_RE = re.compile(
    r"(__aeabi_[fd][A-Za-z0-9_]*"
    r"|__(add|sub|mul|div|neg|pow)[sd]f[23]"
    r"|__(eq|ne|lt|le|gt|ge|unord|cmp)[sd]f2"
    r"|__float(un)?(si|di|ti)[sd]f"
    r"|__fix(uns)?[sd]f(si|di|ti)"
    r"|__extendsfdf2|__truncdfsf2"
    r"|fearless_simd|RtFft|TW_COS_Q|TW_W1|TW_R4|\bf32\b|\bf64\b)"
)

PANIC_EDGE_RE = re.compile(
    r"(core::panicking|panic_bounds_check|slice_index_fail|slice_end_index_len_fail|slice_start_index_len_fail)"
)

HOT_KERNEL_NAME_RE = re.compile(
    r"(stage_radix|stage_r[2345]|radix4_pass|bfp_stage|butterfly|untangle|tangle"
    r"|gauss_3mul|exec_bluestein|forward_2d_bfp32_core|inverse_2d_bfp32_core)"
)

FUNC_LABEL_RE = re.compile(r"^\s*\.type\s+([A-Za-z0-9_$.@]+),\s*[%@]function")
LABEL_LINE_RE = re.compile(r"^([A-Za-z0-9_$.@]+):\s*$")
END_FUNC_RE = re.compile(r"^\s*\.size\s+")

# Documented legacy 2 KiB stack-backed convenience wrappers in `src/engine/rfft/q15/real.rs`
# (`rfft_q15_bfp` and `irfft_q15_bfp`, `[0i32; 512]` = 2048 B stack). Every other
# function in the crate must stay strictly <= `max_stack` (512 B).
LEGACY_2K_WRAPPER_RE = re.compile(r"(?:^|::|\d)(?:i?rfft_q15_bfp)(?:$|E)")
LEGACY_2K_CAP = 2304

# Architecture-specific stack frame allocation patterns
RV_ADDI_SP_RE = re.compile(r"\baddi\s+sp,\s*sp,\s*-(\d+)")
THUMB_SUB_SP_RE = re.compile(r"\bsub(?:\.w)?\s+sp,\s*(?:sp,\s*)?#(\d+)")
THUMB_PUSH_RE = re.compile(r"\bpush(?:\.w)?\s+\{([^}]+)\}")
AARCH64_SUB_SP_RE = re.compile(r"\bsub\s+sp,\s*sp,\s*#(\d+)")
AARCH64_STP_PRE_RE = re.compile(r"\bstp\s+[^,]+,\s*[^,]+,\s*\[sp,\s*#-(\d+)\]!")


def count_thumb_push_bytes(reg_list: str) -> int:
    total = 0
    for part in reg_list.split(","):
        tok = part.strip()
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            m_lo = re.search(r"(\d+)$", lo)
            m_hi = re.search(r"(\d+)$", hi)
            if m_lo and m_hi:
                total += (int(m_hi.group(1)) - int(m_lo.group(1)) + 1) * 4
        elif tok:
            total += 4
    return total


def parse_functions(asm_text: str) -> list[tuple[str, list[str]]]:
    funcs: list[tuple[str, list[str]]] = []
    cur_name: str | None = None
    cur_lines: list[str] = []
    pending_func: str | None = None

    for line in asm_text.splitlines():
        m_type = FUNC_LABEL_RE.match(line)
        if m_type:
            pending_func = m_type.group(1)
            continue
        m_lbl = LABEL_LINE_RE.match(line)
        if m_lbl:
            lbl = m_lbl.group(1)
            # Only start a new function on a symbol declared as a function (never on `.L*` blocks).
            if pending_func is not None and lbl == pending_func:
                if cur_name is not None:
                    funcs.append((cur_name, cur_lines))
                cur_name = lbl
                cur_lines = []
                pending_func = None
                continue
        if END_FUNC_RE.match(line) and cur_name is not None:
            funcs.append((cur_name, cur_lines))
            cur_name = None
            cur_lines = []
            continue
        if cur_name is not None:
            cur_lines.append(line)

    if cur_name is not None:
        funcs.append((cur_name, cur_lines))
    return funcs


def measure_stack_bytes(arch: str, lines: list[str]) -> int:
    total = 0
    if arch == "riscv":
        for line in lines:
            m = RV_ADDI_SP_RE.search(line)
            if m:
                total += int(m.group(1))
    elif arch == "thumb":
        for line in lines:
            m_sub = THUMB_SUB_SP_RE.search(line)
            if m_sub:
                total += int(m_sub.group(1))
            m_push = THUMB_PUSH_RE.search(line)
            if m_push:
                total += count_thumb_push_bytes(m_push.group(1))
    elif arch == "aarch64":
        for line in lines:
            m_sub = AARCH64_SUB_SP_RE.search(line)
            if m_sub:
                total += int(m_sub.group(1))
            m_stp = AARCH64_STP_PRE_RE.search(line)
            if m_stp:
                total += int(m_stp.group(1))
    return total


def audit_asm_files(
    asm_paths: list[Path],
    arch: str,
    max_stack: int,
    forbid_softfloat: bool,
    check_hot_panics: bool,
) -> tuple[list[str], int, str]:
    errors: list[str] = []
    peak_stack = 0
    peak_func = "<none>"

    for path in asm_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        if forbid_softfloat:
            for idx, line in enumerate(text.splitlines(), 1):
                if SOFTFLOAT_RE.search(line):
                    errors.append(f"{path.name}:{idx}: forbidden soft-float/FPU reference: {line.strip()}")
                    break

        for name, body in parse_functions(text):
            frame = measure_stack_bytes(arch, body)
            is_legacy_2k = bool(LEGACY_2K_WRAPPER_RE.search(name)) and "with_scratch" not in name
            limit = LEGACY_2K_CAP if is_legacy_2k else max_stack
            if not is_legacy_2k and frame > peak_stack:
                peak_stack = frame
                peak_func = name
            if frame > limit:
                errors.append(
                    f"{path.name}: function `{name}` stack frame {frame} B > {limit} B limit"
                )
            if check_hot_panics and HOT_KERNEL_NAME_RE.search(name):
                for line in body:
                    if PANIC_EDGE_RE.search(line):
                        errors.append(
                            f"{path.name}: hot kernel `{name}` has panic/bounds edge: {line.strip()}"
                        )
                        break

    return errors, peak_stack, peak_func


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. Clean RISC-V hot kernel with internal `.LBB` block (128 B stack, no soft-float, no panic)
        clean_rv = tmp / "clean_rv.s"
        clean_rv.write_text(
            "\t.type stage_radix5_bfp32,@function\n"
            "stage_radix5_bfp32:\n"
            "\taddi sp, sp, -128\n"
            ".LBB0_1:\n"
            "\taddi sp, sp, 128\n"
            "\tret\n"
            "\t.size stage_radix5_bfp32, .-stage_radix5_bfp32\n",
            encoding="utf-8",
        )
        errs, peak, peak_fn = audit_asm_files([clean_rv], "riscv", 512, True, True)
        assert not errs and peak == 128 and peak_fn == "stage_radix5_bfp32", (
            f"clean rv failed: {errs}, peak={peak}, fn={peak_fn}"
        )

        # 2. Oversized Thumb stack (> 512 B) must fail
        big_thumb = tmp / "big_thumb.s"
        big_thumb.write_text(
            "\t.type big_fn,%function\n"
            "big_fn:\n"
            "\tpush {r4-r7, lr}\n"
            "\tsub sp, #500\n"
            "\t.size big_fn, .-big_fn\n",
            encoding="utf-8",
        )
        errs, peak, _ = audit_asm_files([big_thumb], "thumb", 512, True, True)
        assert errs and peak == 520, f"big thumb should fail: {errs}, peak={peak}"

        # 3. Soft-float symbol must fail
        sf = tmp / "sf.s"
        sf.write_text(
            "\t.type foo,%function\n"
            "foo:\n"
            "\tbl __aeabi_fmul\n"
            "\t.size foo, .-foo\n",
            encoding="utf-8",
        )
        errs, _, _ = audit_asm_files([sf], "thumb", 512, True, True)
        assert errs, "soft-float check should fail"

        # 4. Panic edge in hot kernel must fail (radix, Bluestein, and 2D BFP cores)
        for hot_name in (
            "stage_radix3_bfp32",
            "exec_bluestein_bfp32_forward",
            "forward_2d_bfp32_core",
            "inverse_2d_bfp32_core",
        ):
            panic_fn = tmp / f"{hot_name}.s"
            panic_fn.write_text(
                f"\t.type {hot_name},@function\n"
                f"{hot_name}:\n"
                "\taddi sp, sp, -64\n"
                "\tcall core::panicking::panic_bounds_check\n"
                f"\t.size {hot_name}, .-{hot_name}\n",
                encoding="utf-8",
            )
            errs, _, _ = audit_asm_files([panic_fn], "riscv", 512, True, True)
            assert errs, f"hot-loop panic edge should fail for {hot_name}"

    print("check-embedded-asm: self-test PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit embedded assembly for rtfft-rs.")
    ap.add_argument("--self-test", action="store_true", help="Run internal unit tests and exit.")
    ap.add_argument("--arch", choices=("riscv", "thumb", "aarch64"), help="Target architecture.")
    ap.add_argument("--max-stack", type=int, default=512, help="Max allowed stack frame in bytes.")
    ap.add_argument("--forbid-softfloat", action="store_true", help="Fail on any soft-float/FPU reference.")
    ap.add_argument("--check-hot-panics", action="store_true", help="Fail on panic edges in hot FFT kernels.")
    ap.add_argument("asm_files", nargs="*", help="Emitted `.s` files to audit.")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.arch or not args.asm_files:
        ap.error("--arch and at least one `.s` file are required unless --self-test is given")

    paths = [Path(p) for p in args.asm_files]
    errs, peak_stack, peak_func = audit_asm_files(
        paths, args.arch, args.max_stack, args.forbid_softfloat, args.check_hot_panics
    )
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"check-embedded-asm: PASS ({len(paths)} file(s), arch={args.arch}, "
        f"peak_stack={peak_stack} B <= {args.max_stack} B in `{peak_func}`)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
