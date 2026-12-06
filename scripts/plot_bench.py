#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Generate dark-theme benchmark & spectral noise-floor charts for rtfft-rs.

Reads CSV files produced by `cargo run --release -p rtfft-bench --bin bench_export`
and emits high-DPI PNG + SVG artifacts suitable for README, videos, and CI artifacts.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "RtFftPlan (auto)": "#38BDF8",
    "RtFftPlan (scalar)": "#A78BFA",
    "zldsp-fft (SoA+1/N)": "#F59E0B",
    "realfft (AoS+1/N)": "#F43F5E",
    "Q31FftPlan (BFP-32)": "#34D399",
}

BG = "#0B1020"
PANEL = "#11182C"
GRID = "#23304D"
TEXT = "#E5EDF8"
MUTED = "#94A3B8"


def style_axes(ax):
    ax.set_facecolor(PANEL)
    ax.grid(True, which="both", color=GRID, linestyle="--", linewidth=0.6, alpha=0.8)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def plot_bench(bench_csv: Path, out_dir: Path) -> None:
    rows_by_engine = defaultdict(list)
    arch, cpu = "unknown", "unknown"
    with bench_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            arch = row["arch"]
            cpu = row["cpu"]
            rows_by_engine[row["engine"]].append(
                {
                    "n": int(row["n"]),
                    "min_ns": float(row["min_ns"]),
                    "median_ns": float(row["median_ns"]),
                    "p95_ns": float(row["p95_ns"]),
                    "gflops": float(row["gflops"]),
                    "snr_db": float(row["snr_db"]),
                }
            )

    fig, (ax_lat, ax_gfl) = plt.subplots(1, 2, figsize=(14, 5.6), facecolor=BG)
    style_axes(ax_lat)
    style_axes(ax_gfl)

    for engine, pts in rows_by_engine.items():
        pts.sort(key=lambda r: r["n"])
        ns = [p["n"] for p in pts]
        mins = [p["min_ns"] for p in pts]
        p95s = [p["p95_ns"] for p in pts]
        gflops = [p["gflops"] for p in pts]
        color = PALETTE.get(engine, "#CBD5E1")
        lw = 2.6 if engine.startswith("RtFftPlan (auto)") else 1.8

        ax_lat.plot(ns, mins, marker="o", markersize=4.5, linewidth=lw, color=color, label=engine)
        ax_lat.fill_between(ns, mins, p95s, color=color, alpha=0.14)

        ax_gfl.plot(ns, gflops, marker="o", markersize=4.5, linewidth=lw, color=color, label=engine)

    for ax in (ax_lat, ax_gfl):
        ax.set_xscale("log", base=2)
        ax.axvline(2048, color="#64748B", linestyle=":", linewidth=1.1)
        ax.set_xlabel("FFT Size N (power of two)", color=TEXT, fontsize=10)

    ax_lat.set_yscale("log")
    ax_lat.set_ylabel("Roundtrip Latency (ns/call, fwd + 1/N inv)", color=TEXT, fontsize=10)
    ax_lat.set_title("Latency vs N (solid = min, band = min..p95)", color=TEXT, fontsize=11, pad=10)
    ax_lat.text(2048 * 1.08, ax_lat.get_ylim()[0] * 1.6, "L1d (~32 KiB)", color=MUTED, fontsize=8.5)

    ax_gfl.set_ylabel("Effective Throughput (GFLOP/s, 5N log2 N)", color=TEXT, fontsize=10)
    ax_gfl.set_title("Throughput vs N (higher is better)", color=TEXT, fontsize=11, pad=10)

    handles, labels = ax_lat.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(len(labels), 5),
        frameon=False,
        labelcolor=TEXT,
        fontsize=9,
    )
    fig.suptitle(
        f"rtfft-rs Benchmark — {arch} ({cpu})",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"bench_latency_gflops.{ext}", dpi=300, facecolor=BG)
    plt.close(fig)


def plot_spectrum(spectrum_csv: Path, out_dir: Path) -> None:
    bins, f32_mag, q31_mag, f32_err, q31_err = [], [], [], [], []
    with spectrum_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bins.append(int(row["bin"]))
            f32_mag.append(float(row["f32_mag_dbfs"]))
            q31_mag.append(float(row["q31_mag_dbfs"]))
            f32_err.append(float(row["f32_err_dbfs"]))
            q31_err.append(float(row["q31_err_dbfs"]))

    fig, (ax_mag, ax_err) = plt.subplots(2, 1, figsize=(13, 6.8), sharex=True, facecolor=BG)
    style_axes(ax_mag)
    style_axes(ax_err)

    ax_mag.plot(bins, f32_mag, color="#38BDF8", linewidth=1.1, alpha=0.9, label="RtFftPlan (f32)")
    ax_mag.plot(bins, q31_mag, color="#34D399", linewidth=1.0, alpha=0.85, label="Q31FftPlan (BFP-32)")
    ax_mag.set_ylabel("Magnitude (dBFS)", color=TEXT, fontsize=10)
    ax_mag.set_ylim(-210, 5)
    ax_mag.set_title("Coherent Two-Tone Spectrum (N=2048, -1 dBFS @ k=137 & -60 dBFS @ k=409)", color=TEXT, fontsize=11)
    ax_mag.legend(loc="upper right", frameon=False, labelcolor=TEXT, fontsize=9)

    ax_err.plot(bins, f32_err, color="#38BDF8", linewidth=1.0, alpha=0.9, label="f32 error vs f64 DFT oracle")
    ax_err.plot(bins, q31_err, color="#34D399", linewidth=1.0, alpha=0.9, label="Q1.31 BFP-32 error vs f64 DFT oracle")
    ax_err.axhline(-120.0, color="#F43F5E", linestyle="--", linewidth=0.9, label="-120 dBFS contract floor")
    ax_err.set_xlabel("Frequency Bin k (0..=N/2)", color=TEXT, fontsize=10)
    ax_err.set_ylabel("Residual Error (dBFS)", color=TEXT, fontsize=10)
    ax_err.set_ylim(-215, -100)
    ax_err.legend(loc="upper right", frameon=False, labelcolor=TEXT, fontsize=9)

    fig.suptitle("rtfft-rs Spectral Precision & Quantization Noise Floor", color=TEXT, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"bench_noise_floor.{ext}", dpi=300, facecolor=BG)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot rtfft-bench CSV outputs.")
    parser.add_argument("--bench", type=Path, required=True, help="Path to bench_results.csv")
    parser.add_argument("--spectrum", type=Path, default=None, help="Optional path to spectrum_noise_floor.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("target/plots"), help="Output directory for PNG/SVG")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_bench(args.bench, args.out_dir)
    if args.spectrum is not None and args.spectrum.exists():
        plot_spectrum(args.spectrum, args.out_dir)
    print(f"Generated plots in {args.out_dir}")


if __name__ == "__main__":
    main()
