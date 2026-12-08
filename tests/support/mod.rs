// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! SM-ENG-006 v3 oracle-residual report (`*_oracle_residuals.json`), seeded PRNG and the
//! double-double DFT oracle shared by the oracle and property tests. Test-only. The report,
//! PRNG and ABNT NBR 5891 rounding are copied from `rtcore-dsp` `tests/support/mod.rs` so both
//! crates emit the same schema.
#![allow(dead_code)] // each test binary uses a different subset

use std::fmt::Write as _;
use std::string::String;

/// Deterministic SplitMix64 (Steele, Lea & Flood 2014): fixed seed, no external dependency.
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0, 1)` with 53 random bits.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform integer in `lo..=hi`.
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
    }
}

/// Rounds `x` to `sig` significant digits by ABNT NBR 5891:2014, applied to the shortest decimal
/// that round-trips `x` (the raw value stored next to it): a dropped part above half rounds up,
/// below half rounds down, and an exact half rounds the kept digit to even.
pub fn abnt_nbr_5891(x: f64, sig: usize) -> String {
    assert!(x.is_finite() && sig >= 1, "abnt_nbr_5891({x}, {sig})");
    if x == 0.0 {
        return format!("{:.*e}", sig - 1, 0.0);
    }
    let shortest = format!("{:e}", x.abs());
    let (mantissa, exp) = shortest.split_once('e').expect("{:e} has an exponent");
    let mut exp: i32 = exp.parse().expect("integer exponent");
    let digits: Vec<u8> = mantissa
        .bytes()
        .filter(u8::is_ascii_digit)
        .map(|b| b - b'0')
        .collect();
    let mut kept: Vec<u8> = digits
        .iter()
        .copied()
        .chain(std::iter::repeat(0))
        .take(sig)
        .collect();
    let dropped = digits.get(sig..).unwrap_or(&[]);
    let round_up = match dropped.first() {
        None => false,
        Some(&d) if d != 5 => d > 5,
        Some(_) => dropped[1..].iter().any(|&d| d != 0) || kept[sig - 1] % 2 == 1,
    };
    if round_up {
        let mut i = sig;
        loop {
            if i == 0 {
                kept.insert(0, 1);
                kept.pop();
                exp += 1;
                break;
            }
            i -= 1;
            if kept[i] == 9 {
                kept[i] = 0;
            } else {
                kept[i] += 1;
                break;
            }
        }
    }
    let sign = if x < 0.0 { "-" } else { "" };
    let tail: String = kept[1..].iter().map(|&d| char::from(b'0' + d)).collect();
    if tail.is_empty() {
        format!("{sign}{}e{exp}", kept[0])
    } else {
        format!("{sign}{}.{tail}e{exp}", kept[0])
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn commit_sha() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .or_else(|| std::env::var("GITHUB_SHA").ok())
        .unwrap_or_else(|| "unknown".to_owned())
}

/// One residual family: name, asserted tolerance, and raw maximum (`None` = not built).
pub struct Family<'a> {
    pub name: &'a str,
    pub tolerance: f64,
    pub max: Option<f64>,
}

/// Writes the SM-ENG-006 v3 oracle-residual JSON to `$SM_ORACLE_RESIDUALS_OUT`, if set.
/// Call only after every assertion passed: the file is evidence of a passing run.
pub fn write_report(
    crate_name: &str,
    oracle: &str,
    families: &[Family<'_>],
    extra: &[(&str, String)],
) {
    let Ok(path) = std::env::var("SM_ORACLE_RESIDUALS_OUT") else {
        return;
    };
    let profile = std::env::var("SM_BMOA_PROFILE").unwrap_or_else(|_| "unset".to_owned());
    let obj = |f: &dyn Fn(&Family<'_>) -> String| {
        let body: Vec<String> = families
            .iter()
            .map(|fam| format!("    {}: {}", json_str(fam.name), f(fam)))
            .collect();
        format!("{{\n{}\n  }}", body.join(",\n"))
    };
    let mut json = String::from("{\n");
    writeln!(json, "  \"schema\": \"sm-eng-006/oracle-residuals/v1\",").unwrap();
    writeln!(json, "  \"crate\": {},", json_str(crate_name)).unwrap();
    writeln!(json, "  \"commit\": {},", json_str(&commit_sha())).unwrap();
    writeln!(json, "  \"profile\": {},", json_str(&profile)).unwrap();
    writeln!(json, "  \"oracle\": {},", json_str(oracle)).unwrap();
    // `{:e}` is the shortest round-trip decimal: the raw f64, not a rounded one.
    writeln!(
        json,
        "  \"tolerances\": {},",
        obj(&|f| format!("{:e}", f.tolerance))
    )
    .unwrap();
    let raw = |f: &Family<'_>| f.max.map_or("null".to_owned(), |m| format!("{m:e}"));
    writeln!(json, "  \"max_residuals\": {},", obj(&raw)).unwrap();
    let abnt =
        |f: &Family<'_>| json_str(&f.max.map_or("NOT_RUN".to_owned(), |m| abnt_nbr_5891(m, 2)));
    writeln!(json, "  \"summary_abnt_nbr_5891\": {},", obj(&abnt)).unwrap();
    for (key, value) in extra {
        writeln!(json, "  {}: {value},", json_str(key)).unwrap();
    }
    json.push_str("  \"status\": \"PASS\"\n}\n");
    let path = std::path::Path::new(&path);
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).expect("create oracle residual directory");
    }
    std::fs::write(path, json).expect("write oracle residual JSON");
}

/// Exact forward DFT `X[k] = sum x[n] e^{-2 pi i k n / N}` in double-double (~106-bit significand,
/// `rtcore_dsp::double64`), rounded to `f64` at the end. Twiddles come from the exact integer
/// index `(k n) mod N`, so the oracle error is far below even the `f64` plans' (~`2^-53 log2 N`).
pub fn dft_dd(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    use rtcore_dsp::double64::Double64 as D;
    let n = re.len();
    assert_eq!(im.len(), n);
    let tw: Vec<(D, D)> = (0..n)
        .map(|j| {
            // Reduce the angle to [-pi, pi] before sin_cos.
            let j = if 2 * j > n {
                j as f64 - n as f64
            } else {
                j as f64
            };
            let (s, c) = (D::TAU * D::from_f64(j) / D::from_f64(n as f64)).sin_cos();
            (c, -s)
        })
        .collect();
    let mut out_re = vec![0.0; n];
    let mut out_im = vec![0.0; n];
    for k in 0..n {
        let (mut acc_re, mut acc_im) = (D::ZERO, D::ZERO);
        for t in 0..n {
            let (c, s) = tw[(k * t) % n];
            let (xr, xi) = (D::from_f64(re[t]), D::from_f64(im[t]));
            acc_re += xr * c - xi * s;
            acc_im += xr * s + xi * c;
        }
        out_re[k] = acc_re.to_f64();
        out_im[k] = acc_im.to_f64();
    }
    (out_re, out_im)
}

/// Relative 2-norm error `||got - want|| / ||want||` over the real and imaginary parts.
pub fn rel_l2(want: (&[f64], &[f64]), got: (&[f64], &[f64])) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (w, g) in [(want.0, got.0), (want.1, got.1)] {
        assert_eq!(w.len(), g.len());
        for (a, b) in w.iter().zip(g) {
            num += (a - b) * (a - b);
            den += a * a;
        }
    }
    (num / den).sqrt()
}

/// `n` values on the Q1.15 grid in `[-amp, amp]`: exact in `f32`, `f64`, Q1.31 and Q1.15, so
/// every domain transforms the same numbers.
pub fn q15_grid(rng: &mut SplitMix64, n: usize, amp: f64) -> Vec<f64> {
    let m = (amp * 32768.0) as i64;
    (0..n).map(|_| rng.range(-m, m) as f64 / 32768.0).collect()
}

#[test]
fn abnt_nbr_5891_rounding_rules() {
    // The four rules of ABNT NBR 5891:2014, section 2, with its own examples.
    assert_eq!(abnt_nbr_5891(1.3333, 2), "1.3e0");
    assert_eq!(abnt_nbr_5891(1.6666, 2), "1.7e0");
    assert_eq!(abnt_nbr_5891(4.8505, 2), "4.9e0");
    assert_eq!(abnt_nbr_5891(4.55, 2), "4.6e0");
    assert_eq!(abnt_nbr_5891(4.85, 2), "4.8e0");
    // Ties on the stored decimal, carries across the exponent, signs, short inputs, zero.
    assert_eq!(abnt_nbr_5891(0.125, 2), "1.2e-1");
    assert_eq!(abnt_nbr_5891(0.375, 2), "3.8e-1");
    assert_eq!(abnt_nbr_5891(9.96, 2), "1.0e1");
    assert_eq!(abnt_nbr_5891(-4.55e-32, 2), "-4.6e-32");
    assert_eq!(abnt_nbr_5891(2.0, 2), "2.0e0");
    assert_eq!(abnt_nbr_5891(0.0, 2), "0.0e0");
    assert_eq!(abnt_nbr_5891(7.0, 1), "7e0");
}

#[test]
fn splitmix64_reference_sequence() {
    // First outputs for seed 0 from the reference implementation (Vigna, splitmix64.c).
    let mut rng = SplitMix64(0);
    assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
    assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
}
