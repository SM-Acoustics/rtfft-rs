#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Dark-theme benchmark figures for rtfft-rs (PNG 300 DPI + SVG, legible at 1080p/4K).

Reads every unified-schema CSV in --csv-dir (`engine,lang,domain,kind,layout,arch,cpu,
evidence_status,n,min_ns,median_ns,p95_ns,gflops,snr_db`), the spectrum CSV
(`bin,freq_norm,...`) and the optional `esp32c6_meta.csv` (`key,value`), and writes:

  01_f32_rfft_pow2      f32 RFFT latency (min..p95 band, L1d marker) + GFLOP/s per platform
  02_f64_and_fourstep   f64 RFFT and CFFT (up to N = 65536) latency per platform
  03_arbitrary_n_and_2d mixed-radix, Bluestein and 2D f32 latency per platform
  04_spectral_noise_floor coherent two-tone spectrum + residual error floor per format
  05_esp32c6_embedded   ESP32-C6 latency vs the 48 kHz / 64-sample real-time budget

Raw CSV values are plotted unrounded; only on-figure labels use ABNT NBR 5891 (half-even).
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

# Dark theme (validated categorical palette, dark steps, surface #191919).
SURFACE, FIG_BG, GRID = "#191919", "#111111", "#2c2c2c"
TEXT, MUTED = "#efefef", "#9c9c9c"
SERIES = {  # entity -> (slot color, marker); fixed order, never cycled
    "rtfft": ("#338ced", "o"),
    "KFR": ("#e76624", "s"),
    "PFFFT (Ordered+1/N)": ("#00a888", "^"),
    "realfft/rustfft": ("#d28e05", "v"),
    "zldsp-fft": ("#e24d8b", "D"),
    "microfft": ("#0aac23", "P"),
    "PFFFT (Unordered raw)": ("#9887ef", "X"),
}
KNOWN_CPUS = [
    "ARM Cortex-A78 (cpu7)",
    "Snapdragon SM4350 Kryo 460 Gold",
    "AMD Ryzen 3 PRO 2300U (Zen 1)",
]
L1D_KIB = {"ARM Cortex-A78 (cpu7)": 64, "Snapdragon SM4350 Kryo 460 Gold": 64,
           "AMD Ryzen 3 PRO 2300U (Zen 1)": 32}
RTFFT_ENGINES = {"RtFftPlan (auto_tuned)", "RtFftF64Plan", "CfftF32Plan", "CfftF64Plan",
                 "MixedCfftF32Plan", "MixedCfftF64Plan", "BluesteinF32Plan", "BluesteinF64Plan",
                 "Fft2dF32Plan", "Fft2dF64Plan"}
BUDGET_US = 64 / 48_000 * 1e6  # 1333.3 us


def abnt(x: float, nd: int) -> str:
    """ABNT NBR 5891:2014 round-half-even for presentation labels only."""
    return str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_EVEN))


def family(engine: str) -> str | None:
    if engine in RTFFT_ENGINES:
        return "rtfft"
    if engine in ("realfft", "rustfft"):
        return "realfft/rustfft"
    return engine if engine in SERIES else None


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": FIG_BG, "axes.facecolor": SURFACE, "savefig.facecolor": FIG_BG,
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
        "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 13, "axes.titlesize": 15,
        "axes.labelsize": 13, "legend.fontsize": 12, "lines.linewidth": 2.0,
        "lines.markersize": 8, "svg.fonttype": "none",
    })


def load(csv_dir: Path):
    rows, spectrum, meta = [], [], {}
    for path in sorted(csv_dir.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            if "engine" in fields:
                for r in reader:
                    for k in ("n", "min_ns", "median_ns", "p95_ns", "gflops", "snr_db"):
                        r[k] = float(r[k])
                    rows.append(r)
            elif "bin" in fields:
                spectrum = [{k: float(v) for k, v in r.items()} for r in reader]
            elif fields == ["key", "value"]:
                meta.update({r["key"]: r["value"] for r in reader})
    return rows, spectrum, meta


def platforms(rows, kind: str) -> list[str]:
    cpus = {r["cpu"] for r in rows if r["kind"] == kind and r["arch"] != "riscv32"}
    return [c for c in KNOWN_CPUS if c in cpus] + sorted(cpus - set(KNOWN_CPUS))


def series(rows, cpu: str, kind: str, domain: str):
    """{family: sorted rows} for one platform panel."""
    out = defaultdict(list)
    for r in rows:
        fam = family(r["engine"])
        if fam and r["cpu"] == cpu and r["kind"] == kind and r["domain"] == domain:
            if r["kind"] == "fft_2d" and r["layout"] != "Normal":
                continue
            out[fam].append(r)
    return {f: sorted(v, key=lambda r: r["n"]) for f, v in out.items()}


def evidence(rows, cpu: str) -> str:
    return "/".join(sorted({r["evidence_status"] for r in rows if r["cpu"] == cpu}))


def pow2_axis(ax, ns) -> None:
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(int(n)) for n in ns], rotation=45)
    ax.grid(True, which="major", linestyle="--")


def line_panel(ax, data, ykey: str, band: bool) -> None:
    for fam in SERIES:
        if fam not in data:
            continue
        color, marker = SERIES[fam]
        xs = [r["n"] for r in data[fam]]
        ax.plot(xs, [r[ykey] for r in data[fam]], color=color, marker=marker, label=fam,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        if band:
            ax.fill_between(xs, [r["min_ns"] for r in data[fam]], [r["p95_ns"] for r in data[fam]],
                            color=color, alpha=0.18, linewidth=0)


def l1d_marker(ax, cpu: str, l1d: dict[str, int], bytes_per_point: int) -> None:
    kib = l1d.get(cpu)
    if kib:
        n = kib * 1024 / bytes_per_point
        ax.axvline(n, color=MUTED, linestyle=":", linewidth=1.5)
        ax.text(n, 0.03, f" L1d {kib} KiB", transform=ax.get_xaxis_transform(), color=MUTED,
                va="bottom", fontsize=11)


def finish(fig, out_dir: Path, name: str, handles_from=None) -> None:
    if handles_from is not None:
        seen = {}
        for ax in handles_from:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(lab, h)
        order = [f for f in SERIES if f in seen]
        fig.legend([seen[f] for f in order], order, loc="upper center", ncol=min(len(order), 7),
                   frameon=False, bbox_to_anchor=(0.5, 1.0))
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / name}.{{png,svg}}")


def fig_rfft_f32(rows, out_dir: Path, l1d) -> None:
    cpus = platforms(rows, "rfft_pow2")
    if not cpus:
        return
    fig, axes = plt.subplots(len(cpus), 2, figsize=(17, 4.6 * len(cpus) + 1), squeeze=False)
    for (lat, gf), cpu in zip(axes, cpus):
        data = series(rows, cpu, "rfft_pow2", "f32")
        line_panel(lat, data, "median_ns", band=True)
        line_panel(gf, data, "gflops", band=False)
        ns = sorted({r["n"] for v in data.values() for r in v})
        for ax in (lat, gf):
            pow2_axis(ax, ns)
            l1d_marker(ax, cpu, l1d, 12)  # x + spectrum + scratch, f32
        lat.set_yscale("log")
        lat.set_ylabel("roundtrip latency (ns)\nmedian, band = min..p95")
        gf.set_ylabel("GFLOP/s (5 N log2 N / min)")
        lat.set_title(f"{cpu}  [{evidence(rows, cpu)}]", loc="left")
        gf.set_title("throughput", loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("N (real samples)")
    fig.suptitle("f32 RFFT roundtrip (forward + 1/N inverse), lower latency is better",
                 y=1.03, fontsize=17)
    fig.tight_layout()
    finish(fig, out_dir, "01_f32_rfft_pow2", handles_from=axes.flat)


def fig_f64(rows, out_dir: Path) -> None:
    cpus = platforms(rows, "cfft_pow2")
    if not cpus:
        return
    fig, axes = plt.subplots(len(cpus), 2, figsize=(17, 4.6 * len(cpus) + 1), squeeze=False)
    for (rax, cax), cpu in zip(axes, cpus):
        for ax, kind, label in ((rax, "rfft_pow2", "RFFT"), (cax, "cfft_pow2", "CFFT")):
            data = series(rows, cpu, kind, "f64")
            line_panel(ax, data, "median_ns", band=True)
            pow2_axis(ax, sorted({r["n"] for v in data.values() for r in v}))
            ax.set_yscale("log")
            ax.set_title(f"{cpu}  f64 {label}  [{evidence(rows, cpu)}]", loc="left")
        rax.set_ylabel("roundtrip latency (ns)")
    for ax in axes[-1]:
        ax.set_xlabel("N")
    fig.suptitle("f64 roundtrip latency, CFFT up to N = 65536 (Four-Step region >= 32768)",
                 y=1.03, fontsize=17)
    fig.tight_layout()
    finish(fig, out_dir, "02_f64_and_fourstep", handles_from=axes.flat)


def bar_panel(ax, data, xlabels_fmt) -> None:
    fams = [f for f in SERIES if f in data]
    ns = sorted({r["n"] for v in data.values() for r in v})
    width = 0.8 / max(len(fams), 1)
    for i, fam in enumerate(fams):
        by_n = {r["n"]: r for r in data[fam]}
        xs = [j + (i - (len(fams) - 1) / 2) * width for j, n in enumerate(ns) if n in by_n]
        ys = [by_n[n]["median_ns"] / 1e3 for n in ns if n in by_n]
        ax.bar(xs, ys, width * 0.9, color=SERIES[fam][0], label=fam, edgecolor=SURFACE,
               linewidth=1.0)
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([xlabels_fmt(n) for n in ns])
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())  # narrow decades otherwise label minors
    ax.grid(True, axis="y", linestyle="--")


def fig_arbitrary(rows, out_dir: Path) -> None:
    cpus = platforms(rows, "mixed_radix")
    if not cpus:
        return
    fig, axes = plt.subplots(len(cpus), 3, figsize=(20, 4.6 * len(cpus) + 1), squeeze=False)
    side = lambda n: f"{int(round(n ** 0.5))}x{int(round(n ** 0.5))}"  # noqa: E731
    for row, cpu in zip(axes, cpus):
        for ax, kind, fmt, title in ((row[0], "mixed_radix", lambda n: str(int(n)), "mixed radix"),
                                     (row[1], "bluestein_prime", lambda n: str(int(n)), "Bluestein (prime N)"),
                                     (row[2], "fft_2d", side, "2D C2C (Normal)")):
            bar_panel(ax, series(rows, cpu, kind, "f32"), fmt)
            ax.set_title(f"{cpu}  f32 {title}", loc="left", fontsize=13)
        row[0].set_ylabel("roundtrip latency (us, median)")
    fig.suptitle("Arbitrary-N and 2D f32 roundtrip latency (lower is better)", y=1.03, fontsize=17)
    fig.tight_layout()
    finish(fig, out_dir, "03_arbitrary_n_and_2d", handles_from=axes.flat)


def fig_spectrum(spec, out_dir: Path) -> None:
    if not spec:
        return
    if "f64_err_dbfs" not in spec[0]:
        raise SystemExit("spectrum CSV has no *_err_dbfs columns: run "
                         "`python3 scripts/gen_f64_golden.py --spectrum <csv>` first")
    fig, (top, bot) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    x = [r["freq_norm"] for r in spec]
    top.plot(x, [r["f64_mag_dbfs"] for r in spec], color=SERIES["rtfft"][0], linewidth=1.5)
    top.set_ylabel("magnitude (dBFS)")
    top.set_title("Coherent two-tone input: -1 dBFS @ k = 137, -60 dBFS @ k = 409 (N = 2048, f64)",
                  loc="left")
    top.set_ylim(-420, 10)
    fmts = (("f64", "f64 (RtFftF64Plan)", "#338ced"), ("q31", "Q1.31 BFP-32", "#e76624"),
            ("f32", "f32 (RtFftPlan)", "#00a888"), ("q15", "Q1.15 BFP-16", "#d28e05"))
    # Coherent tones put the quantization error on harmonic / intermodulation bins only, so many
    # bins carry an exactly-zero residual: plot power-averaged RMS (16-bin window), not per bin.
    win = 16
    for key, label, color in fmts:
        pw = [10 ** (r[f"{key}_err_dbfs"] / 10) for r in spec]
        rms = [10 * math.log10(max(sum(pw[i:i + win]) / win, 1e-40))
               for i in range(0, len(pw) - win + 1, win)]
        xs = [x[i + win // 2] for i in range(0, len(pw) - win + 1, win)]
        total = 10 * math.log10(max(sum(pw) / len(pw), 1e-40))
        bot.plot(xs, rms, color=color, linewidth=2.0, label=label)
        bot.text(0.498, rms[-1] + 6, f"{label}: RMS {abnt(total, 1)} dBFS", color=TEXT,
                 ha="right", va="bottom", fontsize=12)
    bot.set_ylabel("|X - X_ref| (dBFS)")
    bot.set_xlabel("normalized frequency (cycles/sample)")
    bot.set_title("Residual RMS (16-bin windows) vs mpmath 50-digit (~166-bit) DFT of each format's "
                  "own input, |X - X_ref| formed at 50 digits", loc="left")
    bot.set_xlim(0, 0.5)
    for ax in (top, bot):
        ax.grid(True, linestyle="--")
    fig.tight_layout()
    finish(fig, out_dir, "04_spectral_noise_floor")


def fig_esp32(rows, meta, out_dir: Path) -> None:
    esp = [r for r in rows if r["arch"] == "riscv32"]
    if not esp:
        return
    kinds = ["rfft_pow2", "mixed_radix", "bluestein_prime", "fft_2d"]
    esp.sort(key=lambda r: (kinds.index(r["kind"]) if r["kind"] in kinds else 9, r["engine"], r["n"]))
    labels, med, lo, hi = [], [], [], []
    for r in esp:
        n = int(r["n"])
        size = f"{int(round(n ** 0.5))}x{int(round(n ** 0.5))}" if r["kind"] == "fft_2d" else str(n)
        labels.append(f"{r['engine']}  N={size}")
        med.append(r["median_ns"] / 1e3)
        lo.append((r["median_ns"] - r["min_ns"]) / 1e3)
        hi.append((r["p95_ns"] - r["median_ns"]) / 1e3)
    fig, ax = plt.subplots(figsize=(16, 0.55 * len(esp) + 2.5))
    ys = range(len(esp))
    # Identity = format (Q1.31 slot 1, Q1.15 slot 3); budget state is carried by the label text.
    colors = ["#00a888" if r["domain"] == "q15" else "#338ced" for r in esp]
    ax.barh(ys, med, xerr=[lo, hi], color=colors, edgecolor=SURFACE, height=0.7,
            error_kw={"ecolor": MUTED, "capsize": 3})
    for y, m in zip(ys, med):
        x = m * 1.08 if m > BUDGET_US or m * 1.6 < BUDGET_US else BUDGET_US * 1.06
        over = "  (over budget)" if m > BUDGET_US else ""
        ax.text(x, y, f"{abnt(m, 1)} us{over}", va="center", color=TEXT, fontsize=11)
    ax.axvline(BUDGET_US, color="#eb6263", linestyle="--", linewidth=2)
    ax.text(BUDGET_US * 1.04, len(esp) - 0.4, f"budget 48 kHz / 64 = {abnt(BUDGET_US, 1)} us",
            color=TEXT, fontsize=12, va="top")
    ax.set_yticks(list(ys))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("roundtrip latency (us), median, whiskers = min..p95; blue = Q1.31, aqua = Q1.15")
    ax.grid(True, axis="x", linestyle="--")
    note = (f"stack peak (painted): {meta.get('stack_peak_bytes', 'not measured')} B  |  "
            f"timer: {meta.get('cycle_counter', 'n/a')} @ {meta.get('cpu_mhz', '160')} MHz\n"
            f"soft-float: {meta.get('soft_float_calls', 'not measured')}")
    ax.set_title(f"ESP32-C6 RV32IMAC, fixed-point roundtrip [{esp[0]['evidence_status']}]\n{note}",
                 loc="left")
    fig.tight_layout()
    finish(fig, out_dir, "05_esp32c6_embedded")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv-dir", type=Path, default=Path("docs/benchmarks/csv"))
    p.add_argument("--out-dir", type=Path, default=Path("target/plots"))
    p.add_argument("--l1d", action="append", default=[], metavar="CPU=KIB",
                   help="L1d size for a CPU label (repeatable), e.g. for CI runners")
    a = p.parse_args()
    l1d = dict(L1D_KIB)
    for item in a.l1d:
        cpu, kib = item.rsplit("=", 1)
        l1d[cpu] = int(kib)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    rows, spectrum, meta = load(a.csv_dir)
    fig_rfft_f32(rows, a.out_dir, l1d)
    fig_f64(rows, a.out_dir)
    fig_arbitrary(rows, a.out_dir)
    fig_spectrum(spectrum, a.out_dir)
    fig_esp32(rows, meta, a.out_dir)


if __name__ == "__main__":
    assert abnt(2.25, 1) == "2.2" and abnt(2.35, 1) == "2.4" and abnt(-0.5, 0) == "-0"
    main()
