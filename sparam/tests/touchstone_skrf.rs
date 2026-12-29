//! Differential check against scikit-rf using the repository's
//! `SPARAM_ORACLE_PYTHON` and `SPARAM_REQUIRE_SKRF` settings.

mod common;

use std::path::{Path, PathBuf};

use common::c;
use common::oracle::{python, skipped};
use sparam::touchstone::{
    read_file, write_file, Format, FrequencyUnit, Touchstone, Version, WriteOptions,
};

/// Prints `port_count` and the references, then per sample the frequency in
/// hertz and S row-major.
const SCRIPT: &str = "
import sys, skrf
n = skrf.Network(sys.argv[1])
print(n.nports)
print(*[repr(float(z.real)) for z in n.z0[0]])
for f, s in zip(n.f, n.s):
    print(repr(float(f)), *[repr(float(x)) for v in s.flatten() for x in (v.real, v.imag)])
";

fn fixtures(version: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(version)
}

/// Checks that scikit-rf reads the file at `path` as `ours`.
fn compare(path: &Path, ours: &Touchstone, what: &str) {
    let output = python().args(["-c", SCRIPT]).arg(path).output().unwrap();
    assert!(
        output.status.success(),
        "{what}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let mut lines = text.lines();
    let ports: usize = lines.next().unwrap().parse().unwrap();
    assert_eq!(ports, ours.network.port_count(), "{what}");
    let numbers =
        |line: &str| -> Vec<f64> { line.split(' ').map(|t| t.parse().unwrap()).collect() };
    let references = numbers(lines.next().unwrap());
    assert_eq!(references, ours.network.reference_impedances(), "{what}");
    let lines: Vec<_> = lines.collect();
    assert_eq!(lines.len(), ours.network.sample_count(), "{what}");
    for (k, line) in lines.iter().enumerate() {
        let v = numbers(line);
        let frequency = ours.network.frequencies()[k];
        assert!((v[0] - frequency).abs() <= 1e-9 * frequency, "{what}");
        let s = &ours.network.matrices()[k];
        for i in 0..ports {
            for j in 0..ports {
                let at = 1 + 2 * (i * ports + j);
                let error = (c(v[at], v[at + 1]) - s[(i, j)]).norm();
                assert!(error <= 1e-9, "{what} S({i},{j}): {error:e}");
            }
        }
    }
}

#[test]
fn scikit_rf_reads_the_same_networks() {
    if skipped("scikit_rf_reads_the_same_networks") {
        return;
    }
    let v1 = fixtures("touchstone_v1");
    let dir = std::env::temp_dir().join(format!("sparam-skrf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // Uniform references only: per-port `R` lists are a 1.1 extension.
    for name in [
        "load.s1p",
        "amplifier.s2p",
        "circulator.s3p",
        "noise_ri.s2p",
        "normalized_z.s2p",
        "normalized_y.s2p",
    ] {
        let ours = read_file(v1.join(name), None).unwrap();
        for format in [Format::Ri, Format::Ma, Format::Db] {
            let path = dir.join(name);
            let options = WriteOptions {
                format,
                unit: FrequencyUnit::MHz,
                ..Default::default()
            };
            write_file(&path, &ours, options).unwrap();
            compare(&path, &ours, &format!("{name} {format:?}"));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// scikit-rf 2.3.0 reads only part of 2.0: it needs each 1-port record on one
/// line, does not accept dashed keywords or an information block, and reads
/// noise data differently. So this compares the two fixtures it reads as
/// written, and its reading of 2.0 files from our writer, without noise.
#[test]
fn scikit_rf_reads_the_same_2_0_networks() {
    if skipped("scikit_rf_reads_the_same_2_0_networks") {
        return;
    }
    let v2 = fixtures("touchstone_v2");
    for name in ["order_12_21.s2p", "noise_21_12.s2p"] {
        let ours = read_file(v2.join(name), None).unwrap();
        compare(&v2.join(name), &ours, name);
    }

    let dir = std::env::temp_dir().join(format!("sparam-skrf-v2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in [
        "load.s1p",
        "order_12_21.s2p",
        "noise_21_12.s2p",
        "admittance.s3p",
        "declared.ts",
        "impedance.s4p",
    ] {
        let mut ours = read_file(v2.join(name), None).unwrap();
        ours.noise.clear();
        for format in [Format::Ri, Format::Ma, Format::Db] {
            let path = dir.join(name);
            let options = WriteOptions {
                format,
                unit: FrequencyUnit::MHz,
                version: Version::V2,
            };
            write_file(&path, &ours, options).unwrap();
            compare(&path, &ours, &format!("{name} {format:?}"));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
