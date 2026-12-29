//! The `sparam` binary: its reports, outputs, bounds and exit status.

mod common;
#[path = "common/deembed_fixture.rs"]
mod deembed_fixture;

use std::path::PathBuf;
use std::process::{Command, Output};

use common::deck::scratch_directory;
use num_rational::BigRational;
use serde_json::{json, Value};
use sparam::network::Network;
use sparam::touchstone::{read_file, write_file, WriteOptions};

/// Writes a fixture of hertz, real/imaginary, 50 Ω data.
fn fixture(name: &str, records: &str) -> PathBuf {
    write_fixture(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name),
        records,
    )
}

fn write_fixture(path: PathBuf, records: &str) -> PathBuf {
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

/// Runs `sparam deembed`; flags come with their paths.
fn deembed(method: &str, flags: &[(&str, &PathBuf)]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sparam"));
    command.args(["deembed", "--method", method]);
    for (flag, path) in flags {
        command.arg(flag).arg(path);
    }
    command.output().unwrap()
}

fn save(path: PathBuf, network: &Network) -> PathBuf {
    write_file(&path, &network.clone().into(), WriteOptions::default()).unwrap();
    path
}

#[test]
fn deembed_writes_the_dut_and_an_optional_report() {
    let directory = scratch_directory("deembed_cli");
    // A sweep writes several independent output pairs into one directory.
    std::thread::scope(|scope| {
        for fixture in deembed_fixture::fixtures() {
            let directory = &directory;
            scope.spawn(move || check_deembed_outputs(directory, fixture));
        }
    });
    std::fs::remove_dir_all(directory).unwrap();
}

fn check_deembed_outputs(directory: &std::path::Path, fixture: deembed_fixture::Fixture) {
    let method = fixture.method;
    let dut = save(
        directory.join(format!("{method}-meas.s2p")),
        &fixture.measured,
    );
    // One standard is re-encoded at other references.
    let open = fixture.open.as_ref().map(|open| {
        let open = open.renormalize(&[25.0, 110.0]).unwrap();
        save(directory.join(format!("{method}-open.s2p")), &open)
    });
    let short = fixture
        .short
        .as_ref()
        .map(|short| save(directory.join(format!("{method}-short.s2p")), short));
    let output = directory.join(format!("{method}-dut.s2p"));
    let report = directory.join(format!("{method}-report.json"));
    let mut flags = vec![("--dut", &dut), ("-o", &output)];
    flags.extend(open.as_ref().map(|path| ("--open", path)));
    flags.extend(short.as_ref().map(|path| ("--short", path)));

    let run = deembed(method, &flags);
    assert_eq!(run.status.code(), Some(0), "{run:?}");
    assert!(run.stdout.is_empty() && !report.exists());

    // Both files may already contain a longer result.
    let previous = vec![b'x'; std::fs::metadata(&output).unwrap().len() as usize + 512];
    std::fs::write(&output, &previous).unwrap();
    std::fs::write(&report, &previous).unwrap();
    flags.push(("--json", &report));
    let run = deembed(method, &flags);
    assert_eq!(run.status.code(), Some(0), "{run:?}");
    let json: Value = serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
    assert_eq!(
        json,
        json!({
            "schema_version": 1,
            "command": "deembed",
            "method": method,
            "ports": 2,
            "samples": 5,
        })
    );

    let corrected = read_file(&output, None).unwrap().network;
    assert_eq!(
        corrected.reference_impedances(),
        deembed_fixture::REFERENCES
    );
    assert_eq!(corrected.frequencies(), deembed_fixture::FREQUENCIES);
    let y = corrected.to_admittance().unwrap();
    for (y, &f) in y.matrices().iter().zip(&deembed_fixture::FREQUENCIES) {
        let expected = deembed_fixture::dut_y(f);
        for (a, e) in y.iter().zip(expected.iter()) {
            assert!((*a - *e).norm() <= 1e-10 * e.norm(), "{method}: {a} {e}");
        }
    }
}

#[test]
fn deembed_drops_noise() {
    let directory = scratch_directory("deembed_cli");
    let records = "1e9 0.5 0 3 0 0.1 0 0.4 0\n2e9 0.5 0 2.5 0 0.1 0 0.4 0\n";
    let noisy = write_fixture(
        directory.join("noisy.s2p"),
        &format!("{records}1e9 1.0 0.3 20 0.2\n2e9 1.2 0.3 30 0.2\n"),
    );
    assert!(!read_file(&noisy, None).unwrap().noise.is_empty());
    let open = write_fixture(
        directory.join("thin-open.s2p"),
        "1e9 1 0 0 0 0 0 1 0\n2e9 1 0 0 0 0 0 1 0\n",
    );
    let output = directory.join("quiet.s2p");
    let run = deembed(
        "open",
        &[("--dut", &noisy), ("--open", &open), ("-o", &output)],
    );
    assert_eq!(run.status.code(), Some(0), "{run:?}");
    assert!(read_file(&output, None).unwrap().noise.is_empty());
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn deembed_failures_write_nothing_and_say_why() {
    let directory = scratch_directory("deembed_cli");
    let dut = write_fixture(directory.join("bad-dut.s2p"), AMPLIFIER);
    let missing = directory.join("does-not-exist.s2p");
    let grid = write_fixture(directory.join("bad-grid.s2p"), "1e9 0 0 0 0 0 0 0 0\n");
    let output = directory.join("never-written.s2p");
    let base = [("--dut", &dut), ("-o", &output)];
    let fails = |method: &str, extra: &[(&str, &PathBuf)], message: &str| {
        let run = deembed(method, &[&base[..], extra].concat());
        assert_eq!(run.status.code(), Some(2), "{run:?}");
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(stderr.contains(message), "{method}: {stderr}");
        assert!(!output.exists());
    };
    let (open, short) = (("--open", &dut), ("--short", &dut));
    fails("open", &[], "needs --open");
    fails("short", &[], "needs --short");
    for method in ["open-short", "short-open"] {
        fails(method, &[open], "needs --short");
        fails(method, &[short], "needs --open");
        fails(method, &[("--open", &missing), short], "does-not-exist.s2p");
        fails(method, &[open, ("--short", &missing)], "does-not-exist.s2p");
    }
    fails("open", &[open, short], "does not use --short");
    fails("short", &[open, short], "does not use --open");
    fails("open", &[("--open", &missing)], "does-not-exist.s2p");
    fails("short", &[("--short", &missing)], "does-not-exist.s2p");
    fails(
        "open",
        &[("--open", &grid)],
        "frequencies of the open standard",
    );
    fails(
        "open-short",
        &[open, short],
        "corrected measurement at frequency sample 0",
    );
    fails("thru", &[], "unknown method");
    fails("open", &[open, open], "more than once");
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn deembed_output_must_be_named_s2p() {
    let directory = scratch_directory("deembed_cli");
    let open = write_fixture(
        directory.join("named-open.s2p"),
        "1e9 1 0 0 0 0 0 1 0\n2e9 1 0 0 0 0 0 1 0\n",
    );
    let dut = write_fixture(directory.join("named-dut.s2p"), AMPLIFIER);
    let run = |output: &PathBuf| {
        deembed(
            "open",
            &[("--dut", &dut), ("--open", &open), ("-o", output)],
        )
    };
    for name in [
        "corrected.ts",
        "corrected.s3p",
        "corrected.s02p",
        "corrected",
    ] {
        let output = directory.join(name);
        let run = run(&output);
        assert_eq!(run.status.code(), Some(2), "{name}: {run:?}");
        assert!(String::from_utf8_lossy(&run.stderr).contains("end in .s2p"));
        assert!(!output.exists());
    }
    let output = directory.join("corrected-upper.S2P");
    let run = run(&output);
    assert_eq!(run.status.code(), Some(0), "{run:?}");
    assert_eq!(read_file(&output, None).unwrap().network.port_count(), 2);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn deembed_rejects_one_file_for_both_outputs() {
    let directory = scratch_directory("deembed_cli");
    std::fs::create_dir_all(directory.join("sub")).unwrap();
    let dut = write_fixture(directory.join("alias-dut.s2p"), AMPLIFIER);
    let open = write_fixture(
        directory.join("alias-open.s2p"),
        "1e9 1 0 0 0 0 0 1 0\n2e9 1 0 0 0 0 0 1 0\n",
    );
    let run = |output: &PathBuf, json: &PathBuf| {
        deembed(
            "open",
            &[
                ("--dut", &dut),
                ("--open", &open),
                ("-o", output),
                ("--json", json),
            ],
        )
    };
    let fails = |output: &PathBuf, json: &PathBuf| {
        let run = run(output, json);
        assert_eq!(run.status.code(), Some(2), "{json:?}: {run:?}");
        assert!(String::from_utf8_lossy(&run.stderr).contains("same file"));
    };

    // Other spellings of a file that does not exist yet.
    let new = directory.join("new.s2p");
    for json in [
        new.clone(),
        directory.join("./new.s2p"),
        directory.join("sub/../new.s2p"),
    ] {
        fails(&new, &json);
        assert!(!new.exists());
    }

    // Aliases of an existing file, which keeps its contents.
    let kept = directory.join("kept.s2p");
    std::fs::write(&kept, "kept").unwrap();
    let hard = directory.join("hard.json");
    std::fs::hard_link(&kept, &hard).unwrap();
    for json in [directory.join("./kept.s2p"), hard] {
        fails(&kept, &json);
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), "kept");
    }

    // Check the rules of the actual volume. Both names start out absent.
    let upper = directory.join("NEW.S2P");
    if directory.join("KEPT.S2P").try_exists().unwrap() {
        fails(&new, &upper);
        assert!(!new.exists());
    } else {
        let run = run(&new, &upper);
        assert_eq!(run.status.code(), Some(0), "{run:?}");
        assert_eq!(read_file(&new, None).unwrap().network.port_count(), 2);
        let report: Value = serde_json::from_slice(&std::fs::read(&upper).unwrap()).unwrap();
        assert_eq!(report["command"], "deembed");
        std::fs::remove_file(&new).unwrap();
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let soft = directory.join("soft.json");
        symlink(&kept, &soft).unwrap();
        fails(&kept, &soft);
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), "kept");

        let dangling = directory.join("dangling.s2p");
        symlink("new.s2p", &dangling).unwrap();
        fails(&new, &dangling);
        fails(&dangling, &new);
        assert!(!new.exists());
        assert!(dangling.is_symlink());
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn deembed_preserves_outputs_when_the_report_cannot_be_opened() {
    let directory = scratch_directory("deembed_cli");
    let dut = write_fixture(directory.join("report-error-dut.s2p"), AMPLIFIER);
    let output = directory.join("network.s2p");
    let report = directory.join("absent-dir/report.json");
    let run = || {
        deembed(
            "open",
            &[
                ("--dut", &dut),
                ("--open", &dut),
                ("-o", &output),
                ("--json", &report),
            ],
        )
    };

    let failed = run();
    assert_eq!(failed.status.code(), Some(2), "{failed:?}");
    assert!(String::from_utf8_lossy(&failed.stderr).contains("report.json"));
    assert!(!output.exists());

    let previous = std::fs::read(&dut).unwrap();
    std::fs::write(&output, &previous).unwrap();
    let failed = run();
    assert_eq!(failed.status.code(), Some(2), "{failed:?}");
    assert_eq!(std::fs::read(&output).unwrap(), previous);
    assert!(!report.exists());
    std::fs::remove_dir_all(directory).unwrap();
}

/// A file size limit fails a write after its destination has been opened.
#[cfg(unix)]
#[test]
fn deembed_preserves_outputs_when_a_write_fails() {
    let directory = scratch_directory("deembed_cli");
    let dut = write_fixture(directory.join("write-error-dut.s2p"), AMPLIFIER);
    let output = directory.join("network.s2p");
    let report = directory.join("report.json");
    let run = |json: &std::path::Path, limit: &str| {
        Command::new("sh")
            .args(["-c", &format!("trap '' XFSZ; {limit} exec \"$@\""), "sh"])
            .arg(env!("CARGO_BIN_EXE_sparam"))
            .args(["deembed", "--method", "open", "--dut"])
            .arg(&dut)
            .arg("--open")
            .arg(&dut)
            .arg("-o")
            .arg(&output)
            .arg("--json")
            .arg(json)
            .output()
            .unwrap()
    };
    let fails = |json: &std::path::Path, limit: &str, files: usize| {
        let failed = run(json, limit);
        assert_eq!(failed.status.code(), Some(2), "{failed:?}");
        assert!(String::from_utf8_lossy(&failed.stderr).contains("cannot write"));
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), files);
    };

    fails(&report, "ulimit -f 0;", 1);
    std::fs::write(&output, "old network").unwrap();
    std::fs::write(&report, "old report").unwrap();
    let kept = || {
        assert_eq!(std::fs::read(&output).unwrap(), b"old network");
        assert_eq!(std::fs::read(&report).unwrap(), b"old report");
    };
    fails(&report, "ulimit -f 0;", 3);
    kept();
    // The report fails after the network has been written in full.
    #[cfg(target_os = "linux")]
    {
        fails(std::path::Path::new("/dev/full"), "", 3);
        kept();
        let piped = run(std::path::Path::new("/dev/stdout"), "");
        assert_eq!(piped.status.code(), Some(0), "{piped:?}");
        let json: Value = serde_json::from_slice(&piped.stdout).unwrap();
        assert_eq!(json["command"], "deembed");
    }

    // A device still takes the report, and a success leaves nothing behind.
    let done = run(std::path::Path::new("/dev/null"), "");
    assert_eq!(done.status.code(), Some(0), "{done:?}");
    assert_eq!(read_file(&output, None).unwrap().network.port_count(), 2);
    assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 3);
    std::fs::remove_dir_all(directory).unwrap();
}

/// `sparam deembed --method open` with `dut` as its own standard.
#[cfg(unix)]
fn deembed_to(dut: &PathBuf, output: &PathBuf, json: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sparam"));
    command
        .args(["deembed", "--method", "open", "--dut"])
        .arg(dut)
        .arg("--open")
        .arg(dut)
        .arg("-o")
        .arg(output)
        .args(["--json", json]);
    command
}

#[cfg(unix)]
#[test]
fn deembed_writes_inherited_descriptors_through_the_callers_handle() {
    use std::io::{Read as _, Seek as _, Write as _};
    use std::process::Stdio;

    let directory = scratch_directory("deembed_cli");
    let dut = write_fixture(directory.join("stream-dut.s2p"), AMPLIFIER);
    let output = directory.join("network.s2p");
    let command_of = |report: &str| {
        let json: Value = serde_json::from_str(report).unwrap();
        assert_eq!(json["command"], "deembed", "{report}");
    };

    let piped = deembed_to(&dut, &output, "/dev/stdout").output().unwrap();
    assert_eq!(piped.status.code(), Some(0), "{piped:?}");
    command_of(std::str::from_utf8(&piped.stdout).unwrap());

    // A regular file, read back through the handle the command inherited, both
    // named and already unlinked.
    let captured = directory.join("captured");
    for unlinked in [false, true] {
        for stream in ["/dev/stdout", "/dev/fd/1"] {
            let mut file = std::fs::File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&captured)
                .unwrap();
            file.write_all(b"before\n").unwrap();
            if unlinked {
                std::fs::remove_file(&captured).unwrap();
            }
            let run = deembed_to(&dut, &output, stream)
                .stdout(Stdio::from(file.try_clone().unwrap()))
                .output()
                .unwrap();
            assert_eq!(run.status.code(), Some(0), "{run:?}");
            file.write_all(b"after\n").unwrap();
            file.rewind().unwrap();
            let mut text = String::new();
            file.read_to_string(&mut text).unwrap();
            let report = text.strip_prefix("before\n").unwrap();
            command_of(report.strip_suffix("after\n").unwrap());
        }
    }

    // A descriptor above 2, in append mode.
    std::fs::write(&captured, "before\n").unwrap();
    let run = Command::new("sh")
        .args(["-c", "exec \"$@\" 3>>captured", "sh"])
        .arg(env!("CARGO_BIN_EXE_sparam"))
        .args(["deembed", "--method", "open", "--dut"])
        .arg(&dut)
        .arg("--open")
        .arg(&dut)
        .args(["-o", "network.s2p", "--json", "/dev/fd/3"])
        .current_dir(&directory)
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(0), "{run:?}");
    let text = std::fs::read_to_string(&captured).unwrap();
    command_of(text.strip_prefix("before\n").unwrap());

    // The stream and the network are still refused as one file.
    std::fs::write(&output, "kept").unwrap();
    let file = std::fs::File::options().append(true).open(&output).unwrap();
    let run = deembed_to(&dut, &output, "/dev/stdout")
        .stdout(Stdio::from(file))
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(2), "{run:?}");
    assert!(String::from_utf8_lossy(&run.stderr).contains("same file"));
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "kept");
    std::fs::remove_dir_all(directory).unwrap();
}

/// A report FIFO with no reader yet holds the command in preparation.
#[cfg(unix)]
#[test]
fn deembed_leaves_the_output_path_alone_until_publication() {
    use std::os::unix::fs::PermissionsExt as _;
    use std::process::Stdio;

    let directory = scratch_directory("deembed_cli");
    let dut = write_fixture(directory.join("wait-dut.s2p"), AMPLIFIER);
    let output = directory.join("network.s2p");
    let lock = directory.join(".sparam-publish.network.s2p");
    // A shared staging root another user created would not be writable.
    let foreign = directory.join(".sparam-publish");
    std::fs::create_dir(&foreign).unwrap();
    std::fs::set_permissions(&foreign, std::fs::Permissions::from_mode(0o555)).unwrap();

    for (fifo, previous) in [("new.fifo", None), ("existing.fifo", Some("previous"))] {
        // A FIFO each: a process another test is spawning can briefly hold the
        // last one's read end, and the command would then not wait.
        let fifo = directory.join(fifo);
        assert!(Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success());
        match previous {
            Some(text) => std::fs::write(&output, text).unwrap(),
            None => assert!(!output.exists()),
        }
        let mut child = deembed_to(&dut, &output, fifo.to_str().unwrap())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        while !lock.exists() {
            assert!(child.try_wait().unwrap().is_none(), "exited early");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(std::fs::read_to_string(&output).ok().as_deref(), previous);
        let report: Value = serde_json::from_slice(&std::fs::read(&fifo).unwrap()).unwrap();
        assert_eq!(report["command"], "deembed");
        let run = child.wait_with_output().unwrap();
        assert_eq!(run.status.code(), Some(0), "{run:?}");
        assert_eq!(read_file(&output, None).unwrap().network.port_count(), 2);
        assert!(!lock.exists());
    }
    std::fs::remove_dir_all(directory).unwrap();
}
