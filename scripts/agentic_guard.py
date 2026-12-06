# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""SM Acoustics institutional guard for tracked repository hygiene and code standards.

Checks:
1. Anti-monolith limit for `.rs` files under `src/` and `crates/*/src/` (>500 LoC error, >450 warn).
2. Forbidden tracked files (agent prompts, local handoffs, audit scratchpads, `.env*`).
3. Personal local paths, private device/host identifiers, and API keys/private keys.
4. Stubs, test hacks, unresolved markers, non-test `dead_code` allows, and `continue-on-error`.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LOC_WARN = 450
LOC_ERROR = 500

FORBIDDEN_EXACT = {
    "CLAUDE.md",
    "AGENTS.md",
    "GEMINI.md",
    "RT_AUDIT.md",
    "VALIDATION.md",
    ".env",
}
FORBIDDEN_GLOBS = ("*.local.md", "WO-*.md", "HANDOFF-*.md", ".env.*")

# Build sensitive patterns without embedding literal forbidden tokens in source.
_US = "Us" + "ers"
_LO_US = "us" + "ers"
_WIN_PATH_RE = re.compile(rf"(?i)[a-z]:\\+{_LO_US}\\+")
_MNT_PATH_RE = re.compile(rf"(?i)/mnt/[a-z]/{_LO_US}/")
_MAC_PATH_RE = re.compile(rf"/{_US}/[A-Za-z0-9._-]+")
_LINUX_PATH_RE = re.compile(r"/ho" + r"me/[A-Za-z0-9._-]+")

_DEVICE_UUID_RE = re.compile(
    r"(?i)device" + r"Id\s*[:=]\s*[\"']?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
)
_DESK_CMD_RE = re.compile(r"(?i)\bdesk" + r"top[- ]comma" + r"nder\b")
_PERSONAL_HOST_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_-]*[a-z][A-Za-z0-9_-]*PC)\b|(?i:\b[A-Za-z0-9]+-NH" + r"PR[0-9]+\b)"
)
_ALLOWED_PC_WORDS = {"NUPC", "HPC", "IPC", "RPC", "LPC", "DPC"}

_SECRET_RE = re.compile(
    r"("
    + r"gh" + r"p_[A-Za-z0-9]{20,}"
    + r"|gh" + r"o_[A-Za-z0-9]{20,}"
    + r"|git" + r"hub_pat_[A-Za-z0-9_]{20,}"
    + r"|\bsk" + r"-[A-Za-z0-9]{20,}"
    + r"|\bAI" + r"za[0-9A-Za-z_-]{20,}"
    + r"|BEGIN [A-Z ]*PRIV" + r"ATE KEY"
    + r")"
)

_TODO_MAC = "to" + "do!"
_UNIMPL_MAC = "unimp" + "lemented!"
_ASSERT_TRUE = "assert!" + "(true)"
_TO_DO_WORD = "TO" + "DO"
_FIX_ME_WORD = "FIX" + "ME"
_XXX_WORD = "XX" + "X"
_IGNORE_ATTR = "#[" + "ignore"
_DEAD_CODE_ATTR_RE = re.compile(r"#\[allow\([^)]*\bdead" + r"_code\b[^)]*\)\]")
_CONT_ON_ERR_RE = re.compile(r"continue-on" + r"-error:\s*true\b")


def is_forbidden_path(rel_path: str) -> bool:
    name = Path(rel_path).name
    if name in FORBIDDEN_EXACT or rel_path in FORBIDDEN_EXACT:
        return True
    return any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_path, pat) for pat in FORBIDDEN_GLOBS)


def is_rust_kernel_source(rel_path: str) -> bool:
    if not rel_path.endswith(".rs"):
        return False
    parts = Path(rel_path).parts
    if len(parts) >= 2 and parts[0] == "src":
        return True
    if len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src":
        return True
    return False


def is_primary_src(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    return rel_path.endswith(".rs") and len(parts) >= 2 and parts[0] == "src"


def scan_file(rel_path: str, text: str, errors: list[str], warnings: list[str]) -> None:
    lines = text.splitlines()
    if is_rust_kernel_source(rel_path):
        loc = len(lines)
        if loc > LOC_ERROR:
            errors.append(f"{rel_path}: {loc} lines exceeds {LOC_ERROR}-line monolith limit")
        elif loc > LOC_WARN:
            warnings.append(f"{rel_path}: {loc} lines approaches {LOC_ERROR}-line limit (> {LOC_WARN})")

    in_primary_src = is_primary_src(rel_path)
    in_any_crate_src = is_rust_kernel_source(rel_path)
    is_test_file = Path(rel_path).name in {"tests.rs", "test.rs"}
    cfg_test_line = next(
        (idx for idx, line in enumerate(lines, 1) if line.strip().startswith("#[cfg(test)]")),
        None,
    )
    in_workflow = rel_path.startswith(".github/workflows/") and rel_path.endswith((".yml", ".yaml"))

    for lineno, line in enumerate(lines, 1):
        for pat, label in (
            (_WIN_PATH_RE, "Windows local user path"),
            (_MNT_PATH_RE, "WSL local user path"),
            (_MAC_PATH_RE, "macOS local user path"),
            (_LINUX_PATH_RE, "Linux local user path"),
            (_DEVICE_UUID_RE, "private device UUID"),
            (_DESK_CMD_RE, "local MCP tool reference"),
            (_SECRET_RE, "credential/secret pattern"),
        ):
            if pat.search(line):
                errors.append(f"{rel_path}:{lineno}: forbidden {label}")

        for m in _PERSONAL_HOST_RE.finditer(line):
            token = m.group(0)
            if token not in _ALLOWED_PC_WORDS:
                errors.append(f"{rel_path}:{lineno}: private workstation identifier '{token}'")

        if in_any_crate_src:
            if f"{_TODO_MAC}(" in line or f"{_UNIMPL_MAC}(" in line:
                errors.append(f"{rel_path}:{lineno}: stub macro in source")
            if _ASSERT_TRUE in line.replace(" ", ""):
                errors.append(f"{rel_path}:{lineno}: trivial {_ASSERT_TRUE} test hack")
            if re.search(rf"\b({_TO_DO_WORD}|{_FIX_ME_WORD}|{_XXX_WORD})\b", line):
                errors.append(f"{rel_path}:{lineno}: unresolved marker comment in source")

        if in_primary_src:
            if _IGNORE_ATTR in line:
                errors.append(f"{rel_path}:{lineno}: #{chr(91)}ignore] is forbidden inside src/")
            if _DEAD_CODE_ATTR_RE.search(line) and not is_test_file:
                if cfg_test_line is None or lineno < cfg_test_line:
                    errors.append(f"{rel_path}:{lineno}: dead_code allowance outside #[cfg(test)]")

        if in_workflow and _CONT_ON_ERR_RE.search(line):
            errors.append(f"{rel_path}:{lineno}: continue-on-error: true is forbidden in CI")


def git_tracked_files(repo_root: Path) -> list[str]:
    out = subprocess.check_output(["git", "-C", str(repo_root), "ls-files", "-z"])
    return [p for p in out.decode("utf-8", errors="replace").split("\0") if p]


def git_changed_files(repo_root: Path, base_ref: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "diff", "--name-only", "--diff-filter=ACMR", f"{base_ref}...HEAD"]
    )
    return [p for p in out.decode("utf-8", errors="replace").splitlines() if p]


def check_repo(repo_root: Path, paths: list[str], all_tracked: list[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    for rel in all_tracked:
        if is_forbidden_path(rel):
            errors.append(f"{rel}: forbidden tracked file")
    for rel in paths:
        full = repo_root / rel
        if not full.is_file():
            continue
        raw = full.read_bytes()
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        scan_file(rel, text, errors, warnings)
    return errors, warnings


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cases = [
            ("CLAUDE.md", "", True, True),
            ("src/big.rs", "fn a() {}\n" * 505, False, True),
            ("src/leak.rs", 'let p = "' + "C:\\\\" + _US + "\\\\dev\";\n", False, True),
            ("src/host.rs", 'let h = "Test' + "User" + 'PC";\n', False, True),
            ("src/stub.rs", f"fn f() {{ {_TODO_MAC}() }}\n", False, True),
            ("src/ign.rs", f"{_IGNORE_ATTR}]\n#[test]\nfn t() {{}}\n", False, True),
            ("src/dc.rs", "#[allow(dead_" + "code)]\nfn x() {}\n", False, True),
            ("src/dc_test.rs", "fn ok() {}\n#[cfg(test)]\nmod tests {\n#[allow(dead_" + "code)]\nfn helper() {}\n}\n", False, False),
            (".github/workflows/bad.yml", "continue-on" + "-error: true\n", False, True),
            ("crates/bench/src/main.rs", "fn bench() {}\n", False, False),
        ]
        for rel, body, tracked_bad, expect_err in cases:
            full = root / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(body, encoding="utf-8")
            errs, _ = check_repo(root, [rel], [rel])
            got_err = len(errs) > 0
            if got_err != expect_err:
                print(f"SELF-TEST FAIL on {rel}: expected_err={expect_err}, errs={errs}", file=sys.stderr)
                return 1
            if tracked_bad and not any("forbidden tracked file" in e for e in errs):
                print(f"SELF-TEST FAIL on tracked check {rel}: {errs}", file=sys.stderr)
                return 1
    print("agentic_guard --self-test: OK (10/10 synthetic cases passed)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SM Acoustics institutional policy guard")
    parser.add_argument("--self-test", action="store_true", help="Run built-in rule self-tests")
    parser.add_argument("--check-all", action="store_true", help="Scan all tracked repository files")
    parser.add_argument("--base", metavar="REF", help="Scan tracked files changed since git REF")
    args = parser.parse_args(argv)

    if args.self_test:
        rc = run_self_test()
        if rc != 0 or (not args.check_all and not args.base):
            return rc

    repo_root = Path(
        subprocess.check_output(["git", "rev-parse", "--show-toplevel"]).decode("utf-8").strip()
    )
    all_tracked = git_tracked_files(repo_root)
    target_paths = git_changed_files(repo_root, args.base) if args.base else all_tracked

    errors, warnings = check_repo(repo_root, target_paths, all_tracked)
    for w in warnings:
        print(f"WARN: {w}", file=sys.stderr)
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)

    if errors:
        print(f"agentic_guard: FAILED ({len(errors)} error(s), {len(warnings)} warning(s))", file=sys.stderr)
        return 1
    print(f"agentic_guard: PASS ({len(target_paths)} file(s) scanned, {len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
