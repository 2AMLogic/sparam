//! Optional differential check against scikit-rf, run as a black box. It is
//! skipped, with a message, unless the interpreter can import `skrf`. Set
//! `SPARAM_SKRF_PYTHON` to choose the interpreter (default `python3`).

mod common;

use std::path::PathBuf;
use std::process::Command;

use common::c;
use sparam::touchstone::{read_file, write_file, Format, FrequencyUnit, WriteOptions};

/// Prints `port_count`, then per sample the frequency in hertz and S row-major.
const SCRIPT: &str = "
import sys, skrf
n = skrf.Network(sys.argv[1])
print(n.nports)
for f, s in zip(n.f, n.s):
    print(repr(float(f)), *[repr(float(x)) for v in s.flatten() for x in (v.real, v.imag)])
";

#[test]
fn scikit_rf_reads_the_same_networks() {
    let python = std::env::var("SPARAM_SKRF_PYTHON").unwrap_or_else(|_| "python3".into());
    let available = Command::new(&python)
        .args(["-I", "-c", "import skrf"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !available {
        eprintln!("skipped: {python} cannot import skrf");
        return;
    }
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/touchstone_v1");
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
        let ours = read_file(fixtures.join(name), None).unwrap();
        for format in [Format::Ri, Format::Ma, Format::Db] {
            let path = dir.join(name);
            let options = WriteOptions {
                format,
                unit: FrequencyUnit::MHz,
            };
            write_file(&path, &ours, options).unwrap();
            let output = Command::new(&python)
                .args(["-I", "-c", SCRIPT])
                .arg(&path)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{name}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let text = String::from_utf8(output.stdout).unwrap();
            let mut lines = text.lines();
            let ports: usize = lines.next().unwrap().parse().unwrap();
            assert_eq!(ports, ours.network.port_count(), "{name}");
            let lines: Vec<_> = lines.collect();
            assert_eq!(lines.len(), ours.network.sample_count(), "{name}");
            for (k, line) in lines.iter().enumerate() {
                let v: Vec<f64> = line.split(' ').map(|t| t.parse().unwrap()).collect();
                let frequency = ours.network.frequencies()[k];
                assert!((v[0] - frequency).abs() <= 1e-9 * frequency, "{name}");
                let s = &ours.network.matrices()[k];
                for i in 0..ports {
                    for j in 0..ports {
                        let at = 1 + 2 * (i * ports + j);
                        let error = (c(v[at], v[at + 1]) - s[(i, j)]).norm();
                        assert!(error <= 1e-9, "{name} {format:?} S({i},{j}): {error:e}");
                    }
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
