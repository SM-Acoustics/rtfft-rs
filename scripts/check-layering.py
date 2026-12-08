#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Fails when `src/` breaks the layering rules of docs/ARCHITECTURE.md.

Layers (an arrow means "may import"):

    engine -> plan, dsp, error
    plan   -> dsp, error
    dsp    -> error
    error  -> (nothing)

The facade (lib.rs, f32.rs, f64.rs, q31.rs, q15.rs, compat.rs) may import any layer, and no
layer may import the facade: internal code names `crate::engine::...`, never `crate::RtFft` or
`crate::f32::CfftPlan`, so "who depends on whom" stays visible. Real code is checked, not
comments, `#[cfg(test)]` items or files that are `#[cfg(test)]` modules. Known debts are listed
in DEBT and must be removed, not extended.

Usage (from the repository root):
    python3 scripts/check-layering.py              check src/
    python3 scripts/check-layering.py --self-test  check the checker itself
"""
import glob
import os
import re
import sys

LAYERS = ("engine", "plan", "dsp", "error")
FACADE = ("lib", "f32", "f64", "q31", "q15", "compat")
ALLOWED = {
    "engine": {"plan", "dsp", "error"},
    "plan": {"dsp", "error"},
    "dsp": {"error"},
    "error": set(),
}
DEBT = {}  # (from, to): reason


def layer_of(path):
    rel = path.replace("\\", "/").split("src/", 1)[1]
    for name in LAYERS:
        if rel.startswith(name + "/") or rel == name + ".rs":
            return name
    return None  # the facade


def strip_test_items(text):
    """Drops each `#[cfg(test)]` item: a `mod x;` line, a braced block, or one line."""
    out, i = [], 0
    for m in re.finditer(r"#\[cfg\(test\)\]", text):
        if m.start() < i:
            continue
        out.append(text[i : m.start()])
        j = m.end()
        nl, brace = text.find("\n", j), text.find("{", j)
        semi = text.find(";", j)
        if brace != -1 and (semi == -1 or brace < semi):
            depth, k = 0, brace
            while k < len(text):
                depth += {"{": 1, "}": -1}.get(text[k], 0)
                if depth == 0:
                    break
                k += 1
            i = k + 1
        else:
            i = (semi if semi != -1 else nl) + 1
    out.append(text[i:])
    return "".join(out)


def code_of(text):
    lines = (l for l in text.splitlines() if not l.strip().startswith("//"))
    return strip_test_items("\n".join(lines))


def test_only_files(sources):
    """Files declared as `#[cfg(test)] mod x;` (and everything below them)."""
    out = set()
    for path, text in sources.items():
        base = path[: -len("mod.rs")] if path.endswith("/mod.rs") else path[: -len(".rs")] + "/"
        if path.endswith("/lib.rs"):
            base = path[: -len("lib.rs")]
        for m in re.finditer(r"#\[cfg\(test\)\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", text):
            out.add(base + m.group(1))
    return {p for p in sources if any(p == t + ".rs" or p.startswith(t + "/") for t in out)}


def scan(sources):
    """`sources` maps a path such as `src/dsp/backend.rs` to its text. Returns (problems, debts)."""
    problems, debts_seen = [], set()
    skip = test_only_files(sources)
    for path in sorted(sources):
        src = layer_of(path)
        if src is None or path in skip:
            continue
        for m in re.finditer(r"crate::(\w+)", code_of(sources[path])):
            dst = m.group(1)
            if dst in LAYERS:
                if dst != src and dst not in ALLOWED[src]:
                    if (src, dst) in DEBT:
                        debts_seen.add((src, dst))
                    else:
                        problems.append(f"{path}: layer '{src}' must not import '{dst}'")
            else:
                problems.append(
                    f"{path}: `crate::{dst}` goes through the root facade; "
                    "import from the canonical layer module"
                )
    return problems, debts_seen


def self_test():
    """The checker must accept a valid tree and reject each kind of violation."""
    ok = {"src/engine/cfft/f32/plan.rs": "use crate::plan::fft::FftSize;\nuse crate::error::FftError;"}
    assert scan(ok) == ([], set()), "valid imports rejected"
    bad_up = {"src/dsp/backend.rs": "use crate::engine::rfft::f32::autotune::probe;"}
    assert scan(bad_up)[0], "upward import (dsp -> engine) not rejected"
    bad_side = {"src/plan/factor.rs": "fn f() { crate::engine::cfft::x(); }"}
    assert scan(bad_side)[0], "plan -> engine not rejected"
    bad_root = {"src/engine/nd/mod.rs": "use crate::RtFft;"}
    assert scan(bad_root)[0], "root-facade import not rejected"
    bad_domain = {"src/engine/nd/mod.rs": "use crate::f32::CfftPlan;"}
    assert scan(bad_domain)[0], "domain-facade import not rejected"
    hidden = {"src/dsp/x.rs": "// use crate::engine::a;\n#[cfg(test)]\nmod t { use crate::engine::b; }"}
    assert scan(hidden)[0] == [], "comments and test modules must be ignored"
    after = {"src/dsp/x.rs": "#[cfg(test)]\nmod tests;\nuse crate::engine::c;"}
    assert scan(after)[0], "code after a `#[cfg(test)] mod tests;` declaration must be checked"
    test_file = {"src/dsp/x/mod.rs": "#[cfg(test)]\nmod tests;", "src/dsp/x/tests.rs": "use crate::RtFft;"}
    assert scan(test_file)[0] == [], "a file that is a `#[cfg(test)]` module must be skipped"
    facade = {"src/f32.rs": "pub use crate::engine::cfft::CfftF32Plan as CfftPlan;"}
    assert scan(facade)[0] == [], "the facade may import any layer"
    print("check-layering self-test: 9 PASS")


def main():
    if "--self-test" in sys.argv:
        self_test()
        return 0
    paths = glob.glob("src/**/*.rs", recursive=True)
    sources = {p.replace(os.sep, "/"): open(p, encoding="utf-8").read() for p in paths}
    problems, debts_seen = scan(sources)
    for edge in sorted(debts_seen):
        print(f"debt (allowed for now): {edge[0]} -> {edge[1]}: {DEBT[edge]}")
    for edge in sorted(set(DEBT) - debts_seen):
        problems.append(f"DEBT entry {edge} no longer occurs; remove it from the script")
    for p in problems:
        print("ERROR:", p)
    print(f"check-layering: {len(problems)} problem(s), {len(debts_seen)} known debt(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
