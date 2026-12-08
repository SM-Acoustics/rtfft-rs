#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: MPL-2.0

"""Generate 50-digit (~166-bit) arbitrary-precision mpmath golden vectors for f64 FFT validation.

Canonical sizes generated under `tests/golden/`:
- 1D CFFT: N = 64, 480, 1009, 1024, 4096
- 2D CFFT: 16x15 (even x odd)
- 3D CFFT: 8x6x5

Each `.bin` file stores packed little-endian IEEE 754 `f64` arrays:
  [in_re (N), in_im (N), out_re (N), out_im (N)]

`--spectrum CSV` instead adds the `{fmt}_err_dbfs` columns of the `04_spectral_noise_floor`
figure to a `bench_export --spectrum-csv` file: `X_ref` is this 50-digit DFT of each format's
own quantized input (`<stem>_input.csv`), and `|X_impl - X_ref|` is formed at `mp.dps = 50`
before the conversion to dBFS, so the reference adds no `f64` rounding of its own.
"""

from __future__ import annotations

import argparse
import csv
import struct
from pathlib import Path

from mpmath import mp

mp.dps = 50


def xorshift64(seed: int):
    x = seed & ((1 << 64) - 1)
    while True:
        x ^= (x << 13) & ((1 << 64) - 1)
        x ^= (x >> 7) & ((1 << 64) - 1)
        x ^= (x << 17) & ((1 << 64) - 1)
        yield ((x >> 11) / float(1 << 53)) * 2.0 - 1.0


def dft_direct_mp(x: list[mp.mpc]) -> list[mp.mpc]:
    """Direct O(N^2) DFT at mp.dps = 50 for small sizes and cross-checks."""
    n = len(x)
    out: list[mp.mpc] = []
    two_pi_n = -2 * mp.pi / n
    for k in range(n):
        acc = mp.mpc(0)
        for t in range(n):
            ang = two_pi_n * ((k * t) % n)
            acc += x[t] * mp.mpc(mp.cos(ang), mp.sin(ang))
        out.append(acc)
    return out


def fft_pow2_mp(x: list[mp.mpc], inverse: bool = False) -> list[mp.mpc]:
    """Radix-2 Cooley-Tukey FFT at mp.dps = 50 (~166 bits)."""
    n = len(x)
    a = list(x)
    bits = n.bit_length() - 1
    for i in range(n):
        j = int(f"{i:0{bits}b}"[::-1], 2)
        if i < j:
            a[i], a[j] = a[j], a[i]
    sign = 1 if inverse else -1
    length = 2
    while length <= n:
        half = length // 2
        ang_step = sign * 2 * mp.pi / length
        tw = [mp.mpc(mp.cos(ang_step * k), mp.sin(ang_step * k)) for k in range(half)]
        for start in range(0, n, length):
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * tw[k]
                a[start + k] = u + v
                a[start + k + half] = u - v
        length *= 2
    if inverse:
        inv_n = mp.mpf(1) / n
        a = [v * inv_n for v in a]
    return a


def fft_arbitrary_mp(x: list[mp.mpc]) -> list[mp.mpc]:
    """Exact 50-digit DFT for arbitrary N via radix-2 (pow2) or Bluestein (general N)."""
    n = len(x)
    if n & (n - 1) == 0:
        return fft_pow2_mp(x, inverse=False)
    l = 1 << (2 * n - 1).bit_length()
    chirp = []
    for k in range(n):
        idx = (k * k) % (2 * n)
        ang = -mp.pi * idx / n
        chirp.append(mp.mpc(mp.cos(ang), mp.sin(ang)))
    a = [mp.mpc(0)] * l
    b = [mp.mpc(0)] * l
    for k in range(n):
        a[k] = x[k] * chirp[k]
        b[k] = mp.conj(chirp[k])
        if k > 0:
            b[l - k] = mp.conj(chirp[k])
    fa = fft_pow2_mp(a, inverse=False)
    fb = fft_pow2_mp(b, inverse=False)
    fc = [fa[i] * fb[i] for i in range(l)]
    conv = fft_pow2_mp(fc, inverse=True)
    return [conv[k] * chirp[k] for k in range(n)]


def write_golden(path: Path, in_re: list[float], in_im: list[float], out_mp: list[mp.mpc]) -> None:
    out_re = [float(v.real) for v in out_mp]
    out_im = [float(v.imag) for v in out_mp]
    n = len(in_re)
    data = struct.pack(f"<{4 * n}d", *(in_re + in_im + out_re + out_im))
    path.write_bytes(data)
    print(f"wrote {path.name}: N={n}, {len(data)} bytes")


SPECTRUM_FORMATS = ("f64", "q31", "f32", "q15")
# Floor for exact-zero residuals (-400 dBFS), as in bench_export.
DB_FLOOR = mp.mpf("1e-20")


def spectrum_errors(spectrum_csv: Path) -> None:
    """Writes `{fmt}_err_dbfs = 20 log10(2 |X_impl - X_ref| / N)` (X_ref at mp.dps = 50)."""
    input_csv = spectrum_csv.with_name(f"{spectrum_csv.stem}_input.csv")
    with input_csv.open(newline="", encoding="utf-8") as f:
        inputs = list(csv.DictReader(f))
    with spectrum_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = [c for c in reader.fieldnames or [] if not c.endswith("_err_dbfs")]
        rows = list(reader)
    n = len(inputs)
    assert n & (n - 1) == 0 and len(rows) == n // 2 + 1, (n, len(rows))
    rms = {}
    for fmt in SPECTRUM_FORMATS:
        # float(str) is exact: bench_export prints the shortest round-trip representation.
        x = [mp.mpc(mp.mpf(float(r[fmt])), 0) for r in inputs]
        ref = fft_pow2_mp(x)
        for k in (0, 1, 137, 409, n // 2):  # spot-check the radix-2 oracle against direct sums
            direct = mp.fsum(v * mp.expjpi(mp.mpf(-2 * ((k * t) % n)) / n) for t, v in enumerate(x))
            assert abs(direct - ref[k]) < mp.mpf("1e-40"), (fmt, k, abs(direct - ref[k]))
        power = mp.mpf(0)
        for k, row in enumerate(rows):
            got = mp.mpc(mp.mpf(float(row[f"{fmt}_re"])), mp.mpf(float(row[f"{fmt}_im"])))
            amp = 2 * abs(got - ref[k]) / n
            power += amp**2
            row[f"{fmt}_err_dbfs"] = f"{float(20 * mp.log10(max(amp, DB_FLOOR))):.4f}"
        rms[fmt] = float(10 * mp.log10(max(power / len(rows), DB_FLOOR**2)))
    fields += [f"{fmt}_err_dbfs" for fmt in SPECTRUM_FORMATS]
    with spectrum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("RMS residual floor vs mpmath 50 dps (dBFS): "
          + ", ".join(f"{k} {v:.2f}" for k, v in rms.items()))


def check_stage_rom(gen_rs: Path) -> None:
    """Asserts every `TW_R4_F64` entry (`OUT_DIR/f64_stage_tw_gen.rs`) is the RNE `f64` value."""
    import math
    import re

    bits = re.findall(r"from_bits\(0x([0-9a-f]{16})\)", gen_rs.read_text(encoding="utf-8"))
    vals = [struct.unpack("<d", int(h, 16).to_bytes(8, "little"))[0] for h in bits]
    i, s, worst, bad = 0, 4, 0.0, 0
    while s <= 4096:
        for m, part in ((1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)):
            for k in range(s):
                ang = 2 * mp.pi * m * k / (4 * s)
                t = mp.cos(ang) if part == 0 else mp.sin(ang)
                v = vals[i]
                i += 1
                if abs(t) < mp.mpf("1e-30"):
                    bad += v != 0.0
                    continue
                worst = max(worst, float(abs(mp.mpf(v) - t) / math.ulp(float(t))))
                bad += v != float(t)
        s *= 2
    assert i == len(vals), (i, len(vals))
    print(f"TW_R4_F64: {i} entries, max error {worst:.4f} ulp, {bad} not correctly rounded")
    assert bad == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", type=Path, metavar="CSV",
                    help="add mpmath residual columns to a bench_export spectrum CSV")
    ap.add_argument("--check-stage-rom", type=Path, metavar="GEN_RS",
                    help="verify OUT_DIR/f64_stage_tw_gen.rs is correctly rounded")
    args = ap.parse_args()
    if args.check_stage_rom:
        check_stage_rom(args.check_stage_rom)
        return
    if args.spectrum:
        spectrum_errors(args.spectrum)
        return
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "tests" / "golden"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cross-check fast 50-digit FFT against direct O(N^2) DFT on N = 64 and N = 15
    for check_n in (15, 64):
        rng = xorshift64(0xCAFE_0000 + check_n)
        x = [mp.mpc(next(rng), next(rng)) for _ in range(check_n)]
        ref = dft_direct_mp(x)
        fast = fft_arbitrary_mp(x)
        max_diff = max(abs(a - b) for a, b in zip(ref, fast))
        assert max_diff < mp.mpf("1e-45"), f"mpmath oracle mismatch at N={check_n}: {max_diff}"

    # 1D canonical vectors
    for n in (64, 480, 1009, 1024, 4096):
        rng = xorshift64(0xF640_0000 + n)
        in_re = [next(rng) for _ in range(n)]
        in_im = [next(rng) for _ in range(n)]
        x = [mp.mpc(r, i) for r, i in zip(in_re, in_im)]
        out = fft_arbitrary_mp(x)
        write_golden(out_dir / f"cfft_f64_{n}.bin", in_re, in_im, out)

    # 2D canonical vector: 16 x 15 (even x odd mixed-radix)
    rows, cols = 16, 15
    n2 = rows * cols
    rng = xorshift64(0x2D16_0015)
    in_re = [next(rng) for _ in range(n2)]
    in_im = [next(rng) for _ in range(n2)]
    grid = [mp.mpc(r, i) for r, i in zip(in_re, in_im)]
    for r in range(rows):
        row = fft_arbitrary_mp(grid[r * cols : (r + 1) * cols])
        grid[r * cols : (r + 1) * cols] = row
    for c in range(cols):
        col = fft_arbitrary_mp([grid[r * cols + c] for r in range(rows)])
        for r in range(rows):
            grid[r * cols + c] = col[r]
    write_golden(out_dir / "cfft2d_f64_16x15.bin", in_re, in_im, grid)

    # 3D canonical vector: 8 x 6 x 5
    d0, d1, d2 = 8, 6, 5
    n3 = d0 * d1 * d2
    rng = xorshift64(0x3D08_0605)
    in_re = [next(rng) for _ in range(n3)]
    in_im = [next(rng) for _ in range(n3)]
    vol = [mp.mpc(r, i) for r, i in zip(in_re, in_im)]
    # Axis 2 (innermost, len d2)
    for z in range(d0):
        for y in range(d1):
            base = (z * d1 + y) * d2
            vol[base : base + d2] = fft_arbitrary_mp(vol[base : base + d2])
    # Axis 1 (len d1)
    for z in range(d0):
        for x_i in range(d2):
            line = fft_arbitrary_mp([vol[(z * d1 + y) * d2 + x_i] for y in range(d1)])
            for y in range(d1):
                vol[(z * d1 + y) * d2 + x_i] = line[y]
    # Axis 0 (outermost, len d0)
    for y in range(d1):
        for x_i in range(d2):
            line = fft_arbitrary_mp([vol[(z * d1 + y) * d2 + x_i] for z in range(d0)])
            for z in range(d0):
                vol[(z * d1 + y) * d2 + x_i] = line[z]
    write_golden(out_dir / "cfft3d_f64_8x6x5.bin", in_re, in_im, vol)


if __name__ == "__main__":
    main()
