//! The `sparam` binary: its reports, bounds and exit status.

use std::path::PathBuf;
use std::process::{Command, Output};

use num_rational::BigRational;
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
    for command in ["check", "inductor", "transformer"] {
        let first = sparam(&[command], &file);
        assert!(first.status.success(), "{first:?}");
        assert_eq!(first.stdout, sparam(&[command], &file).stdout);
    }
}

/// A coupled-inductor pair (3 nH, 7 nH, 2 Ω, 5 Ω, k = −0.85) as an .s2p at
/// `frequencies`, written at full precision.
fn transformer_file(name: &str, frequencies: &[f64]) -> PathBuf {
    use sparam::network::{Complex, ComplexMatrix, ZParameters};
    use sparam::touchstone::{write_string, WriteOptions};
    let (l1, l2, r1, r2, k): (f64, f64, f64, f64, f64) = (3e-9, 7e-9, 2.0, 5.0, -0.85);
    let m = k * (l1 * l2).sqrt();
    let impedance = frequencies
        .iter()
        .map(|&f| {
            let w = 2.0 * std::f64::consts::PI * f;
            ComplexMatrix::from_row_slice(
                2,
                2,
                &[
                    Complex::new(r1, w * l1),
                    Complex::new(0.0, w * m),
                    Complex::new(0.0, w * m),
                    Complex::new(r2, w * l2),
                ],
            )
        })
        .collect();
    let network = ZParameters::new(frequencies.to_vec(), impedance)
        .unwrap()
        .to_scattering(&[50.0, 50.0])
        .unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(
        &path,
        write_string(&network.into(), WriteOptions::default()).unwrap(),
    )
    .unwrap();
    path
}

#[test]
fn transformer_report() {
    let report = report(
        &["transformer"],
        &transformer_file("transformer.s2p", &[1e9, 2e9, 3e9]),
        0,
    );
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["command"], "transformer");
    assert_eq!(report["ports"], 2);
    assert_eq!(report["samples"], 3);
    assert_eq!(report["max_points"], 1000);
    assert_eq!(report["undefined_samples"], 0);
    assert_eq!(report["undefined_g_max_samples"], 0);
    assert_eq!(report["passivity"]["passive"], true);
    assert_eq!(report["reciprocity"]["reciprocal"], true);

    let points = &report["points"];
    assert_eq!(points["total"], 3);
    assert_eq!(points["truncated"], false);
    let items = points["items"].as_array().unwrap();
    let frequencies: Vec<_> = items
        .iter()
        .map(|p| p["frequency_hz"].as_f64().unwrap())
        .collect();
    assert_eq!(frequencies, vec![1e9, 2e9, 3e9]);

    // Objects list their keys in sorted order.
    let expected: serde_json::Map<String, Value> = [
        "frequency_hz",
        "z11_re_ohm",
        "z11_im_ohm",
        "z12_re_ohm",
        "z12_im_ohm",
        "z21_re_ohm",
        "z21_im_ohm",
        "z22_re_ohm",
        "z22_im_ohm",
        "l1_h",
        "l2_h",
        "r1_ohm",
        "r2_ohm",
        "m_h",
        "k",
        "n",
        "q1",
        "q2",
        "g_max",
    ]
    .iter()
    .map(|key| (key.to_string(), Value::Null))
    .collect();
    let keys: Vec<_> = items[0].as_object().unwrap().keys().collect();
    assert_eq!(keys, expected.keys().collect::<Vec<_>>());
    let close = |actual: f64, expected: f64| {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs(),
            "{actual} != {expected}"
        );
    };
    for p in items {
        let hertz = p["frequency_hz"].as_f64().unwrap();
        let w = 2.0 * std::f64::consts::PI * hertz;
        let (q1, q2) = (w * 3e-9 / 2.0, w * 7e-9 / 5.0);
        close(p["z11_re_ohm"].as_f64().unwrap(), 2.0);
        close(p["z11_im_ohm"].as_f64().unwrap(), w * 3e-9);
        assert!(
            p["z12_re_ohm"].as_f64().unwrap().abs() <= 1e-12 * w * 0.85 * (3e-9_f64 * 7e-9).sqrt()
        );
        close(p["z22_im_ohm"].as_f64().unwrap(), w * 7e-9);
        close(p["l1_h"].as_f64().unwrap(), 3e-9);
        close(p["l2_h"].as_f64().unwrap(), 7e-9);
        close(p["r1_ohm"].as_f64().unwrap(), 2.0);
        close(p["r2_ohm"].as_f64().unwrap(), 5.0);
        let m = p["m_h"].as_f64().unwrap();
        assert!(m < 0.0, "M follows the winding polarity");
        close(m, -0.85 * (3e-9_f64 * 7e-9).sqrt());
        close(p["k"].as_f64().unwrap(), -0.85);
        close(p["n"].as_f64().unwrap(), m / 3e-9);
        close(p["q1"].as_f64().unwrap(), q1);
        close(p["q2"].as_f64().unwrap(), q2);
        let g_max = p["g_max"].as_f64().unwrap();
        let x = 0.85 * 0.85 * q1 * q2;
        close(g_max, x / (1.0 + (1.0 + x).sqrt()).powi(2));
    }

    // The list is bounded; the summaries cover every sample.
    let truncated = self::report(
        &["transformer", "--max-points", "1"],
        &transformer_file("transformer-truncated.s2p", &[1e9, 2e9, 3e9]),
        0,
    );
    let points = &truncated["points"];
    assert_eq!(
        (
            points["total"].as_u64().unwrap(),
            points["truncated"].as_bool().unwrap()
        ),
        (3, true)
    );
    assert_eq!(points["items"].as_array().unwrap().len(), 1);
    assert_eq!(truncated["samples"], 3);
}

#[test]
fn transformer_undefined_values_are_parseable() {
    use sparam::network::{z_to_s, Complex, ComplexMatrix, Network};
    use sparam::touchstone::{write_string, WriteOptions};
    // The lossy pair at DC, exactly lossless uncoupled windings (S = jI), and
    // an open-circuit mode.
    let lossy = ComplexMatrix::from_row_slice(
        2,
        2,
        &[
            Complex::new(2.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(5.0, 0.0),
        ],
    );
    let network = Network::new(
        vec![0.0, 1e9, 2e9],
        vec![50.0; 2],
        vec![
            z_to_s(&lossy, &[50.0, 50.0]).unwrap(),
            ComplexMatrix::from_row_slice(
                2,
                2,
                &[
                    Complex::new(0.0, 1.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(0.0, 0.0),
                    Complex::new(0.0, 1.0),
                ],
            ),
            ComplexMatrix::from_row_slice(
                2,
                2,
                &[
                    Complex::new(0.5, 0.0),
                    Complex::new(0.5, 0.0),
                    Complex::new(0.5, 0.0),
                    Complex::new(0.5, 0.0),
                ],
            ),
        ],
    )
    .unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("transformer-undefined.s2p");
    std::fs::write(
        &path,
        write_string(&network.into(), WriteOptions::default()).unwrap(),
    )
    .unwrap();
    let report = self::report(&["transformer"], &path, 0);
    assert_eq!(report["undefined_samples"], 1);
    assert_eq!(report["undefined_g_max_samples"], 2);
    let items = report["points"]["items"].as_array().unwrap();
    // DC keeps the losses and Q = 0, but has no inductances.
    let close = |actual: f64, expected: f64| {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs(),
            "{actual} != {expected}"
        );
    };
    close(items[0]["r1_ohm"].as_f64().unwrap(), 2.0);
    close(items[0]["r2_ohm"].as_f64().unwrap(), 5.0);
    assert_eq!(
        (
            items[0]["q1"].as_f64().unwrap(),
            items[0]["g_max"].as_f64().unwrap()
        ),
        (0.0, 0.0)
    );
    for key in ["l1_h", "l2_h", "m_h", "k", "n"] {
        assert!(items[0][key].is_null(), "{key}");
    }
    // Zero winding resistance: infinite Q and no G_max.
    assert_eq!(
        (&items[1]["q1"], &items[1]["q2"]),
        (&json!("inf"), &json!("inf"))
    );
    assert_eq!(items[1]["z11_im_ohm"], 50.0);
    assert_eq!(items[1]["k"], 0.0);
    assert!(items[1]["g_max"].is_null());
    // The singular sample has no impedance matrix.
    for key in [
        "z11_re_ohm",
        "z11_im_ohm",
        "z21_re_ohm",
        "z21_im_ohm",
        "l1_h",
        "r1_ohm",
        "m_h",
        "k",
        "n",
        "q1",
        "q2",
    ] {
        assert!(items[2][key].is_null(), "{key}");
    }
    assert!(items[2]["g_max"].is_null());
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
fn zero_list_limits_keep_the_full_sweep_summaries() {
    // The first two-port is matched, with no feedback. The second is active,
    // unstable and nonreciprocal, so all three summaries must include it.
    let file = fixture(
        "zero-limits.s2p",
        "1 0 0 0.5 0 0 0 0 0\n2 0 0 2 0 0 0 1.5 0\n",
    );
    let json = report(
        &[
            "check",
            "--strict",
            "--max-violations",
            "0",
            "--max-points",
            "0",
        ],
        &file,
        1,
    );
    for (list, total) in [
        (&json["passivity"]["intervals"], 1),
        (&json["reciprocity"]["violations"], 2),
        (&json["stability"]["points"], 2),
    ] {
        assert_eq!(
            *list,
            json!({"total": total, "truncated": true, "items": []})
        );
    }
    assert_eq!(json["passivity"]["worst_violation"]["frequency_hz"], 2.0);
    assert_eq!(json["reciprocity"]["worst"]["frequency_hz"], 2.0);
    assert_eq!(json["stability"]["min_mu"]["frequency_hz"], 2.0);
    assert_eq!(json["stability"]["samples_not_unconditionally_stable"], 1);

    let inductor = fixture("zero-point-inductor.s1p", "1 0 1\n3 0 -1\n");
    let json = report(&["inductor", "--max-points", "0"], &inductor, 0);
    assert_eq!(
        json["points"],
        json!({"total": 2, "truncated": true, "items": []})
    );
    assert_eq!(json["q_max"]["q"], "inf");
    assert_eq!(json["srf_hz"], 2.0);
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
        &["transformer", "--strict"],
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
fn strict_passivity_resolves_both_sides_of_the_tolerance() {
    let limit = 1.0 + sparam::checks::DEFAULT_PASSIVITY_TOLERANCE;
    for (n, expected, status) in [(4, limit.next_up(), 1), (3, limit, 0)] {
        // The uniform 4-port has σ = 4x. The 3-port is x(2I − 11ᵀ)
        // with eigenvalues 2x, 2x and −x.
        let mut record = String::from("1e9");
        for i in 0..n {
            for j in 0..n {
                let entry = if n == 4 {
                    expected / 4.0
                } else if i == j {
                    expected / 2.0
                } else {
                    -expected / 2.0
                };
                record.push_str(&format!(" {entry} 0"));
            }
            record.push('\n');
        }
        let file = fixture(&format!("threshold.s{n}p"), &record);
        let json = report(&["check", "--strict=passivity"], &file, status);
        assert_eq!(json["passivity"]["passive"], status == 0);
        assert_eq!(json["passivity"]["max_sigma"]["sigma_max"], expected);
    }
}

#[test]
fn strict_passivity_reports_an_excitation_above_the_limit() {
    let limit = 1.0 + sparam::checks::DEFAULT_PASSIVITY_TOLERANCE;
    let imaginary = 2.0_f64.powi(-26);
    let file = fixture(
        "threshold-excitation.s2p",
        &format!("1e9 {limit} 0 0 0 0 0 {limit} {imaginary}\n"),
    );
    let json = report(&["check", "--strict=passivity"], &file, 1);
    let worst = &json["passivity"]["worst_violation"];
    assert_eq!(worst["sigma_max"], limit.next_up());
    let input = &worst["input"]["items"];
    assert_eq!(
        input,
        &json!([
            {"port": 1, "re": 0.0, "im": 0.0},
            {"port": 2, "re": 1.0, "im": 0.0}
        ])
    );
    // Compute the gain of the reported direction before taking a rounded norm.
    let rational = |value| BigRational::from_float(value).unwrap();
    let incident = rational(input[1]["re"].as_f64().unwrap());
    let reflected_power =
        (&incident * rational(limit)).pow(2) + (&incident * rational(imaginary)).pow(2);
    assert!(reflected_power > rational(limit).pow(2));
}

#[test]
fn strict_reciprocity_distinguishes_equality_from_a_sub_ulp_excess() {
    for (imaginary, status) in [(0.0, 0), (1e-15, 1)] {
        // The earlier pair is exactly at the limit. Both pairs round to the
        // same norm unless the excess in the second pair is resolved.
        let file = fixture(
            "reciprocity-threshold.s3p",
            &format!("1e9 0 0 1e-6 0 1e-6 {imaginary}\n0 0 0 0 0 0\n0 0 0 0 0 0\n"),
        );
        let json = report(&["check", "--strict=reciprocity"], &file, status);
        let reciprocity = &json["reciprocity"];
        assert_eq!(reciprocity["reciprocal"], status == 0);
        assert_eq!(reciprocity["violations"]["total"], status);
        let expected_ports = if status == 0 { [1, 2] } else { [1, 3] };
        assert_eq!(reciprocity["worst"]["ports"], json!(expected_ports));
    }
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
    let pair = fixture("pair.s2p", "1e9 0 0 0 0 0 0 0\n");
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
        (&["transformer"], &three),
        (&["transformer"], &good),
        (&["transformer", "--mode", "se"], &pair),
    ] {
        let output = sparam(args, file);
        assert_eq!(output.status.code(), Some(2), "{args:?} {output:?}");
        assert!(output.stdout.is_empty() && !output.stderr.is_empty());
    }
    // The port count is named.
    let output = sparam(&["transformer"], &three);
    assert!(String::from_utf8_lossy(&output.stderr).contains("2 ports, but received 3"));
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
