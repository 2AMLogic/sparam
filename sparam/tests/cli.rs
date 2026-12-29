//! The `sparam` binary: its reports, bounds and exit status.

use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::{json, Value};

/// Writes a fixture of hertz, real/imaginary, 50 Ω data.
fn fixture(name: &str, records: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, format!("# Hz S RI R 50\n{records}")).unwrap();
    path
}

fn sparam(args: &[&str], file: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sparam"))
        .args(args)
        .arg(file)
        .output()
        .unwrap()
}

fn report(args: &[&str], file: &PathBuf, status: i32) -> Value {
    let output = sparam(args, file);
    assert_eq!(output.status.code(), Some(status), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Active and non-reciprocal at every sample.
const AMPLIFIER: &str = "1e9 0.5 0 3 0 0.1 0 0.4 0\n2e9 0.5 0 2.5 0 0.1 0 0.4 0\n";

#[test]
fn output_is_byte_identical_across_runs() {
    let file = fixture("determinism.s2p", AMPLIFIER);
    for command in ["check", "inductor"] {
        let first = sparam(&[command], &file);
        assert!(first.status.success(), "{first:?}");
        assert_eq!(first.stdout, sparam(&[command], &file).stdout);
    }
}

#[test]
fn check_report() {
    let report = report(&["check"], &fixture("check.s2p", AMPLIFIER), 0);
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["max_violations"], 20);
    assert_eq!(report["passivity"]["passive"], false);
    assert_eq!(report["passivity"]["tolerance"], 1e-8);
    assert_eq!(report["passivity"]["intervals"]["total"], 1);
    assert_eq!(report["reciprocity"]["reciprocal"], false);
    assert_eq!(report["reciprocity"]["worst"]["ports"], json!([1, 2]));
    assert_eq!(report["stability"]["points"]["total"], 2);
    assert_eq!(report["stability"]["points"]["truncated"], false);
}

#[test]
fn lists_are_truncated_and_say_so() {
    let file = fixture("truncate.s2p", AMPLIFIER);
    let report = report(
        &["check", "--max-violations", "1", "--max-points", "1"],
        &file,
        0,
    );
    let violations = &report["reciprocity"]["violations"];
    assert_eq!(violations["total"], 2);
    assert_eq!(violations["truncated"], true);
    assert_eq!(violations["items"].as_array().unwrap().len(), 1);
    assert_eq!(report["stability"]["points"]["truncated"], true);
    assert_eq!(report["passivity"]["violating_samples"], 2);

    // A singular vector of a large network is bounded too.
    let n = 70;
    let mut record = "1e9".to_owned();
    for row in 0..n {
        record.push_str(&" 0.1 0".repeat(n));
        if row + 1 < n {
            record.push('\n');
        }
    }
    // Four pairs to a line.
    let wrapped: Vec<_> = record
        .lines()
        .enumerate()
        .flat_map(|(row, line)| {
            let values: Vec<_> = line
                .split_whitespace()
                .skip(usize::from(row == 0))
                .collect();
            values.chunks(8).map(|c| c.join(" ")).collect::<Vec<_>>()
        })
        .collect();
    let file = fixture("large.s70p", &format!("1e9 {}\n", wrapped.join("\n")));
    let report = self::report(&["check"], &file, 0);
    let input = &report["passivity"]["worst_violation"]["input"];
    assert_eq!(input["total"], 70);
    assert_eq!(input["truncated"], true);
    assert_eq!(input["items"].as_array().unwrap().len(), 64);
    assert!(report["stability"].is_null());
}

#[test]
fn undefined_values_are_parseable() {
    // DC, then an open circuit, then a lossless 50 Ω inductive reactance.
    let file = fixture("open.s1p", "0 0 0\n1e9 1 0\n2e9 0 1\n");
    let report = self::report(&["inductor"], &file, 0);
    let points = &report["points"]["items"];
    assert!(points[0]["l_h"].is_null());
    assert!(points[1]["z_re_ohm"].is_null() && points[1]["q"].is_null());
    assert_eq!(points[2]["q"], "inf");
    assert_eq!(report["q_max"]["q"], "inf");
    assert!(report["srf_hz"].is_null());

    // S12 = 0: infinite K and MSG, and no MAG when |S22| > 1.
    let file = fixture("unilateral.s2p", "1e9 0.5 0 3 0 0 0 1.5 0\n");
    let report = self::report(&["check"], &file, 0);
    let point = &report["stability"]["points"]["items"][0];
    assert_eq!(point["msg"], "inf");
    assert!(point["mag"].is_null());
}

#[test]
fn strict_sets_the_exit_status() {
    let active = fixture("active.s2p", AMPLIFIER);
    for args in [
        &["check", "--strict"][..],
        &["check", "--strict=passivity"],
        &["check", "--strict=reciprocity"],
        &["inductor", "--strict"],
    ] {
        report(args, &active, 1);
    }
    report(&["check"], &active, 0);

    // Passive but not reciprocal.
    let isolator = fixture("isolator.s2p", "1e9 0 0 0.9 0 0 0 0 0\n");
    report(&["check", "--strict=passivity"], &isolator, 0);
    report(&["check", "--strict"], &isolator, 1);
}

#[test]
fn inductor_modes() {
    // A series element between the ports.
    let file = fixture("series.s2p", "1e9 0.5 0 0.5 0 0.5 0 0.5 0\n");
    for (mode, ohms) in [("se", 100.0), ("diff", 100.0)] {
        let report = report(&["inductor", "--mode", mode, "--strict"], &file, 0);
        assert_eq!(report["mode"], mode);
        let z = report["points"]["items"][0]["z_re_ohm"].as_f64().unwrap();
        assert!((z - ohms).abs() < 1e-9, "{z}");
    }
}

#[test]
fn bad_input_and_usage_exit_2() {
    let missing = PathBuf::from("does-not-exist.s2p");
    let garbage = fixture("garbage.s1p", "not data\n");
    let three = fixture("three.s3p", "1e9 0 0 0 0 0 0\n0 0 0 0 0 0\n0 0 0 0 0 0\n");
    let good = fixture("good.s1p", "1e9 0 0\n");
    for (args, file) in [
        (&["check"][..], &missing),
        (&["check"], &garbage),
        (&["check", "--strict"], &garbage),
        (&["inductor"], &three),
        (&["inductor", "--mode", "diff"], &good),
        (&["check", "--mode", "se"], &good),
        (&["check", "--strict=stability"], &good),
        (&["check", "--passivity-tol", "-1"], &good),
        (&["frobnicate"], &good),
    ] {
        let output = sparam(args, file);
        assert_eq!(output.status.code(), Some(2), "{args:?} {output:?}");
        assert!(output.stdout.is_empty() && !output.stderr.is_empty());
    }
}

// Linux filenames are arbitrary bytes; macOS rejects ones that are not UTF-8.
#[cfg(target_os = "linux")]
#[test]
fn a_file_name_need_not_be_utf8() {
    use std::os::unix::ffi::OsStrExt as _;
    let name = std::ffi::OsStr::from_bytes(b"non-utf8-\xff.s1p");
    let file = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&file, "# Hz S RI R 50\n1e9 0 0\n").unwrap();
    assert_eq!(report(&["check"], &file, 0)["ports"], json!(1));
    assert_eq!(report(&["inductor"], &file, 0)["samples"], json!(1));
}
