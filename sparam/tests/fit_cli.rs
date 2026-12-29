//! `sparam fit`: the binary on the fixtures of `tests/fixtures/fit`, its
//! report, its failures and, with a simulator, its decks in `ngspice`.
//!
//! The fixtures are lumped circuits sampled at 100 linearly spaced
//! frequencies, so that `.ac lin` visits exactly the sample frequencies.
//!
//! * `rlc.s1p`: 2 mS, 0.2 pF and a series 10 Ω + 5 nH + 2 pF branch in
//!   parallel, 0.1 to 10 GHz.
//! * `skin.s1p`: `2·sqrt(1 + jf/200 MHz)` Ω (skin effect) in series with 3 nH,
//!   0.2 pF across the port, 0.1 to 10 GHz.
//! * `spiral.s2p`: 3 Ω + 4 nH with 20 fF across it, and oxide capacitor plus
//!   substrate resistor at each port, 0.1 to 20 GHz.
//! * `spiral_refs.ts`: Touchstone 2.0, the same with series resistance
//!   `3·sqrt(1 + jf/1 GHz)` Ω, referenced to 50 Ω and 75 Ω.
//!
//! The direct scattering cases generate a matched one-way low-pass and an
//! ideal through at 40 frequencies from 10 to 400 MHz.
//!
//! Step runs: a 0 to 1 V, 20 ps source behind the driven port's reference and
//! every other port terminated in its own.

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::deck::{scratch_directory, simulate, skip, solve};
use common::{c, real};
use serde_json::{json, Value};
use sparam::network::{ComplexMatrix, Network};
use sparam::touchstone::{read_file, write_file, Version, WriteOptions};

struct Fixture {
    file: &'static str,
    references: &'static [f64],
    /// Stop time and time step of the step runs.
    stop: f64,
    max_step: f64,
    /// Bounds on every port voltage of the step runs.
    minimum: f64,
    maximum: f64,
}

const FIXTURES: [Fixture; 4] = [
    Fixture {
        file: "rlc.s1p",
        references: &[50.0],
        stop: 5.0e-9,
        max_step: 5.0e-12,
        minimum: -0.1,
        maximum: 1.5,
    },
    Fixture {
        file: "skin.s1p",
        references: &[50.0],
        stop: 5.0e-9,
        max_step: 5.0e-12,
        minimum: -0.3,
        maximum: 1.5,
    },
    Fixture {
        file: "spiral.s2p",
        references: &[50.0, 50.0],
        stop: 3.0e-9,
        max_step: 2.0e-12,
        minimum: -0.3,
        maximum: 1.2,
    },
    Fixture {
        file: "spiral_refs.ts",
        references: &[50.0, 75.0],
        stop: 3.0e-9,
        max_step: 2.0e-12,
        minimum: -0.3,
        maximum: 1.3,
    },
];

fn fixture_path(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fit")
        .join(file)
}

/// Two analytic networks for matched-port measurements. Also return their
/// exact DC scattering matrices for checking step settling.
fn scattering_fixtures(directory: &Path) -> [(Fixture, ComplexMatrix); 2] {
    let write = |file, references: &'static [f64], response: fn(f64) -> ComplexMatrix| {
        let frequencies: Vec<_> = (1..=40).map(|i| f64::from(i) * 1.0e7).collect();
        let matrices = frequencies.iter().copied().map(response).collect();
        let network = Network::new(frequencies, references.to_vec(), matrices).unwrap();
        write_file(
            directory.join(file),
            &network.into(),
            WriteOptions {
                version: Version::V2,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        let fixture = Fixture {
            file,
            references,
            stop: 25.0e-9,
            max_step: 20.0e-12,
            minimum: -0.001,
            maximum: 0.501,
        };
        (fixture, response(0.0))
    };
    [
        write("one_way.ts", &[25.0, 100.0], |f| {
            let mut s = ComplexMatrix::zeros(2, 2);
            s[(1, 0)] = 0.5 / c(1.0, f / 1.0e8);
            s
        }),
        write("through.ts", &[50.0, 50.0], |_| {
            ComplexMatrix::from_row_slice(2, 2, &[real(0.0), real(1.0), real(1.0), real(0.0)])
        }),
    ]
}

fn sparam(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sparam"))
        .args(arguments)
        .output()
        .unwrap()
}

fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// Runs `fit` on `input`, writing into `directory`.
fn fit_into(directory: &Path, input: &Path, options: &[&str]) -> (Output, PathBuf, PathBuf) {
    let deck = directory.join("out.sp");
    let report = directory.join("fit.json");
    let mut arguments = vec![
        "fit",
        text(input),
        "-o",
        text(&deck),
        "--report",
        text(&report),
    ];
    arguments.extend(options);
    (sparam(&arguments), deck, report)
}

/// A successful fit: the deck and the report text.
fn fit(directory: &Path, input: &Path, options: &[&str]) -> (String, String) {
    let (output, deck, report) = fit_into(directory, input, options);
    assert!(output.status.success(), "{output:?}");
    (
        std::fs::read_to_string(deck).unwrap(),
        std::fs::read_to_string(report).unwrap(),
    )
}

/// `S = (I − A)(I + A)⁻¹` with `A = √z0 · Y · √z0`.
fn scattering(admittance: &ComplexMatrix, references: &[f64]) -> ComplexMatrix {
    let ports = references.len();
    let a = ComplexMatrix::from_fn(ports, ports, |row, column| {
        admittance[(row, column)] * (references[row] * references[column]).sqrt()
    });
    let identity = ComplexMatrix::identity(ports, ports);
    (&identity - &a) * (identity + a).try_inverse().unwrap()
}

/// The error metrics of the report, computed here from the samples and the
/// model's S matrices: `[rms, max]` of the linear, dB and phase errors, and the
/// number of entries without dB and phase.
fn metrics(samples: &Network, model: &[ComplexMatrix]) -> ([[f64; 2]; 3], usize) {
    let mut errors: [Vec<f64>; 3] = Default::default();
    let mut excluded = 0;
    for (sample, model) in samples.matrices().iter().zip(model) {
        for (&s, &m) in sample.iter().zip(model.iter()) {
            errors[0].push((m - s).norm());
            if s.norm() < 1.0e-3 || m.norm() < 1.0e-3 {
                excluded += 1;
                continue;
            }
            errors[1].push((20.0 * (m.norm() / s.norm()).log10()).abs());
            // The argument of the quotient is the wrapped difference.
            errors[2].push((m / s).arg().to_degrees().abs());
        }
    }
    let statistics = errors.map(|values| {
        let squares: f64 = values.iter().map(|e| e * e).sum();
        let max = values.iter().copied().fold(0.0, f64::max);
        [(squares / values.len() as f64).sqrt(), max]
    });
    (statistics, excluded)
}

#[test]
fn every_fixture_fits_and_the_report_agrees_with_the_deck() {
    let directory = scratch_directory("fit_cli");
    for fixture in FIXTURES {
        let input = fixture_path(fixture.file);
        let (deck, report) = fit(&directory, &input, &[]);
        let report: Value = serde_json::from_str(&report).unwrap();
        let samples = read_file(&input, None).unwrap().network;
        assert_eq!(samples.reference_impedances(), fixture.references);
        let ports = fixture.references.len();

        assert_eq!(report["schema_version"], 1);
        assert_eq!(report["command"], "fit");
        assert_eq!(report["formulation"], "admittance");
        assert_eq!(report["ports"], ports);
        assert_eq!(report["samples"], samples.sample_count());
        assert_eq!(
            report["references_ohm"],
            json!({"total": ports, "truncated": false, "items": fixture.references})
        );
        let order = &report["order"];
        assert_eq!(order["selection"], "automatic");
        assert_eq!(
            order["order"].as_u64().unwrap(),
            order["real_poles"].as_u64().unwrap() + 2 * order["conjugate_pairs"].as_u64().unwrap()
        );
        assert_eq!(report["passivity"]["verdict"], "passive");
        assert!(report["enforcement"]["iterations"].is_u64());

        assert_deck_metrics(fixture.file, &deck, &samples, &report);
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

fn assert_deck_metrics(label: &str, deck: &str, samples: &Network, report: &Value) -> f64 {
    let ports = samples.port_count();
    let pins = &["p1", "p2"][..ports];
    let model: Vec<ComplexMatrix> = samples
        .frequencies()
        .iter()
        .map(|&f| scattering(&solve(deck, f, pins), samples.reference_impedances()))
        .collect();
    assert_metrics(label, samples, &model, report)
}

fn assert_metrics(label: &str, samples: &Network, model: &[ComplexMatrix], report: &Value) -> f64 {
    assert_eq!(model.len(), samples.sample_count());
    let ([linear, db, phase], excluded) = metrics(samples, model);
    assert!(linear[0] <= 0.01, "{label}: RMS {}", linear[0]);

    let errors = &report["errors"];
    for (name, reported, computed, tolerance) in [
        ("rms_s", &errors["rms_s"], linear[0], 1.0e-7),
        ("max_s", &errors["max_s"], linear[1], 1.0e-7),
        ("db rms", &errors["magnitude_db"]["rms"], db[0], 1.0e-4),
        ("db max", &errors["magnitude_db"]["max"], db[1], 1.0e-4),
        ("deg rms", &errors["phase_deg"]["rms"], phase[0], 1.0e-3),
        ("deg max", &errors["phase_deg"]["max"], phase[1], 1.0e-3),
    ] {
        let reported = reported.as_f64().unwrap();
        assert!(
            (reported - computed).abs() <= tolerance,
            "{label} {name}: reported {reported:e}, computed {computed:e}"
        );
    }
    assert_eq!(errors["excluded_entries"], excluded);
    assert_eq!(
        errors["compared_entries"],
        samples.sample_count() * samples.port_count().pow(2) - excluded
    );
    linear[0]
}

#[test]
fn capacitor_omission_is_included_in_the_deck_error() {
    let directory = scratch_directory("fit_cli");
    let input = directory.join("small_capacitor.ts");
    let references = [0.1, 1.0e9];
    // A positive off-diagonal E requires a negative branch that is small
    // enough to omit in Y. The 1 GΩ reference makes that omission visible in S.
    let write_samples = |coupling| {
        let frequencies: Vec<_> = (1..=20).map(|index| f64::from(index) * 50.0e3).collect();
        let matrices = frequencies
            .iter()
            .map(|&frequency| {
                let s = c(0.0, std::f64::consts::TAU * frequency);
                let y = ComplexMatrix::from_row_slice(
                    2,
                    2,
                    &[
                        real(10.0) + s * 1.0e-6,
                        s * coupling,
                        s * coupling,
                        real(1.0e-9) + s * 1.0e-15,
                    ],
                );
                scattering(&y, &references)
            })
            .collect();
        let network = Network::new(frequencies, references.to_vec(), matrices).unwrap();
        write_file(
            &input,
            &network.into(),
            WriteOptions {
                version: Version::V2,
                ..WriteOptions::default()
            },
        )
        .unwrap();
    };

    let one_pole = ["--real-poles", "1"];
    // On the reviewed head this wrote a deck with 0.07555 RMS S error and
    // reported a near-zero error. The explicit order exercises that candidate
    // directly without running the entire automatic search.
    write_samples(5.0e-16);
    refused(&directory, &input, &one_pole, 1, "final RMS S error");

    write_samples(2.0e-17);
    let (deck, report) = fit(&directory, &input, &one_pole);
    let samples = read_file(&input, None).unwrap().network;
    let report = serde_json::from_str(&report).unwrap();
    let rms = assert_deck_metrics("small capacitor", &deck, &samples, &report);
    assert!((0.003..0.005).contains(&rms), "{rms:e}");
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn two_runs_give_identical_outputs_and_an_order_can_be_requested() {
    let directory = scratch_directory("fit_cli");
    let input = fixture_path("spiral_refs.ts");
    let first = fit(&directory, &input, &[]);
    // The second run replaces the files of the first.
    assert_eq!(first, fit(&directory, &input, &[]));
    assert_eq!(
        first,
        fit(&directory, &input, &["--formulation", "admittance"])
    );
    assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 2);

    let (deck, report) = fit(&directory, &input, &["--real-poles", "4", "--name", "coil"]);
    assert!(deck.starts_with(".SUBCKT coil p1 p2 ref\n"));
    let report: Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["subcircuit"], "coil");
    assert_eq!(report["order"]["selection"], "requested");
    assert_eq!(report["order"]["candidates_tried"], 1);
    assert_eq!(report["order"]["real_poles"], 4);
    assert_eq!(report["order"]["conjugate_pairs"], 0);
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn scattering_accepts_directional_and_ideal_networks_at_their_own_references() {
    let directory = scratch_directory("fit_cli");
    let [(one_way, _), (through, _)] = scattering_fixtures(&directory);
    for (fixture, pole_option, cause) in [
        (one_way, "--real-poles", "not reciprocal"),
        (through, "--pole-pairs", "no admittance"),
    ] {
        let input = directory.join(fixture.file);
        refused(
            &directory,
            &input,
            &["--formulation", "admittance"],
            2,
            cause,
        );
        let requested = [
            "--formulation",
            "scattering",
            "--name",
            "device",
            pole_option,
            "1",
        ];
        for (options, selection) in [
            (&requested[..4], "automatic"),
            (&requested[..], "requested"),
        ] {
            let first = fit(&directory, &input, options);
            assert_eq!(first, fit(&directory, &input, options));
            let (deck, report) = first;
            assert!(deck.starts_with(".SUBCKT device p1 p2 ref\n"));
            let report: Value = serde_json::from_str(&report).unwrap();
            assert_eq!(report["schema_version"], 1);
            assert_eq!(report["formulation"], "scattering");
            assert_eq!(report["subcircuit"], "device");
            assert_eq!(report["references_ohm"]["items"], json!(fixture.references));
            assert_eq!(report["order"]["selection"], selection);
            assert_eq!(report["order"]["candidates_tried"], 1);
            let pair = selection == "requested" && pole_option == "--pole-pairs";
            assert_eq!(report["order"]["real_poles"], u8::from(!pair));
            assert_eq!(report["order"]["conjugate_pairs"], u8::from(pair));
            assert_eq!(report["order"]["order"], if pair { 2 } else { 1 });
            assert!(report["order"]["fit_iterations"].as_u64().unwrap() >= 1);
            assert_eq!(report["passivity"]["verdict"], "passive");
            assert_eq!(report["passivity"]["tolerance"], 1e-9);
            assert_eq!(report["enforcement"]["iterations"], 0);
            assert!(report["errors"]["rms_s"].as_f64().unwrap() <= 0.001);
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn scattering_reports_the_error_before_and_after_repair() {
    let directory = scratch_directory("fit_cli");
    let input = directory.join("gain.s1p");
    let options = ["--formulation", "scattering"];
    // The first order fits the constant exactly. Repair brings the gain down
    // to one. Order two cannot be identified with only two samples.
    std::fs::write(&input, "# Hz S RI R 50\n1e8 1.005 0\n2e8 1.005 0\n").unwrap();
    let (_, report) = fit(&directory, &input, &options);
    let report: Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["order"]["candidates_tried"], 2);
    assert_eq!(report["order"]["order"], 1);
    assert!(report["enforcement"]["iterations"].as_u64().unwrap() > 0);
    assert!(report["enforcement"]["rms_s_before"].as_f64().unwrap() < 1e-9);
    assert!((report["errors"]["rms_s"].as_f64().unwrap() - 0.005).abs() < 1e-9);

    std::fs::write(&input, "# Hz S RI R 50\n1e8 1.1 0\n2e8 1.1 0\n").unwrap();
    refused(&directory, &input, &options, 1, "final RMS S error");
    std::fs::remove_dir_all(directory).unwrap();
}

/// A Touchstone file of hertz, real/imaginary, 50 Ω data from an admittance.
fn samples_of(directory: &Path, name: &str, admittance: impl Fn(f64) -> ComplexMatrix) -> PathBuf {
    let mut records = "# Hz S RI R 50\n".to_owned();
    for k in 1..=40 {
        let hertz = 2.5e8 * f64::from(k);
        let y = admittance(2.0 * std::f64::consts::PI * hertz);
        let s = scattering(&y, &vec![50.0; y.nrows()]);
        records.push_str(&format!("{hertz}"));
        // Symmetric in every use but the non-reciprocal one, which is written
        // in the S11 S21 S12 S22 order of a 1.x two-port.
        for value in s.iter() {
            records.push_str(&format!(" {:e} {:e}", value.re, value.im));
        }
        records.push('\n');
    }
    let path = directory.join(name);
    std::fs::write(&path, records).unwrap();
    path
}

/// Asserts that `fit` fails naming `cause`, and leaves both outputs as they were.
fn refused(directory: &Path, input: &Path, options: &[&str], status: i32, cause: &str) {
    for existing in [false, true] {
        let outputs = directory.join(format!("outputs_{existing}"));
        std::fs::create_dir(&outputs).unwrap();
        if existing {
            std::fs::write(outputs.join("out.sp"), "old deck").unwrap();
            std::fs::write(outputs.join("fit.json"), "old report").unwrap();
        }
        let (output, deck, report) = fit_into(&outputs, input, options);
        assert_eq!(output.status.code(), Some(status), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(cause), "no {cause:?} in {stderr}");
        if existing {
            assert_eq!(std::fs::read(deck).unwrap(), b"old deck");
            assert_eq!(std::fs::read(report).unwrap(), b"old report");
        }
        let files = if existing { 2 } else { 0 };
        assert_eq!(std::fs::read_dir(&outputs).unwrap().count(), files);
        std::fs::remove_dir_all(&outputs).unwrap();
    }
}

#[test]
fn every_failure_is_named_and_writes_nothing() {
    let directory = scratch_directory("fit_cli");
    let good = fixture_path("spiral.s2p");

    let malformed = directory.join("malformed.s1p");
    std::fs::write(&malformed, "# Hz S RI R 50\n1e9 nonsense 0\n").unwrap();
    refused(&directory, &malformed, &[], 2, "nonsense");
    refused(&directory, &directory.join("absent.s1p"), &[], 2, "absent");

    let one_way = samples_of(&directory, "one_way.s2p", |_| {
        ComplexMatrix::from_row_slice(2, 2, &[real(0.02), real(0.0), real(0.01), real(0.02)])
    });
    refused(&directory, &one_way, &[], 2, "not reciprocal");

    let short = directory.join("short.s1p");
    std::fs::write(&short, "# Hz S RI R 50\n1e9 -1 0\n2e9 -1 0\n").unwrap();
    refused(&directory, &short, &[], 2, "no admittance");

    let single = directory.join("single.s1p");
    std::fs::write(&single, "# Hz S RI R 50\n1e9 0.5 0\n").unwrap();
    refused(&directory, &single, &[], 1, "sample(s) cannot identify");

    refused(
        &directory,
        &good,
        &["--real-poles", "1"],
        1,
        "final RMS S error",
    );

    let active = samples_of(&directory, "active.s1p", |_| {
        ComplexMatrix::from_element(1, 1, real(-0.01))
    });
    refused(
        &directory,
        &active,
        &["--real-poles", "1"],
        1,
        "passivity enforcement failed: the direct term D",
    );

    // Passive, but E = [[2, 1], [1, 2]] pF needs a negative capacitor.
    let coupled = samples_of(&directory, "coupled.s2p", |omega| {
        let e = |farad: f64| c(0.0, omega * farad);
        ComplexMatrix::from_row_slice(
            2,
            2,
            &[e(2.0e-12) + 0.02, e(1.0e-12), e(1.0e-12), e(2.0e-12) + 0.02],
        )
    });
    refused(
        &directory,
        &coupled,
        &["--real-poles", "1"],
        1,
        "unsupported synthesis",
    );
    refused(&directory, &good, &["--name", "1x"], 2, "subcircuit name");
    refused(&directory, &good, &["--real-poles", "x"], 2, "integer");
    refused(
        &directory,
        &good,
        &["--formulation"],
        2,
        "--formulation needs a value",
    );
    refused(
        &directory,
        &good,
        &["--formulation", "impedance"],
        2,
        "--formulation must be",
    );
    refused(
        &directory,
        &malformed,
        &["--formulation", "scattering"],
        2,
        "nonsense",
    );
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn outputs_that_cannot_both_be_written_leave_everything_alone() {
    let directory = scratch_directory("fit_cli");
    let input = directory.join("in.s2p");
    std::fs::copy(fixture_path("spiral.s2p"), &input).unwrap();
    let original = std::fs::read(&input).unwrap();
    let deck = directory.join("out.sp");
    std::fs::write(&deck, "old deck").unwrap();
    let report = directory.join("fit.json");
    // Another spelling of the input, and of the deck.
    let input_again = directory.join(".").join("in.s2p");
    let deck_again = directory.join(".").join("out.sp");
    // The deck can be written, the report cannot.
    let unwritable = directory.join("absent").join("fit.json");

    let mut cases = vec![
        (&deck, &unwritable, "cannot write"),
        (&deck, &directory, "not a regular file"),
        (&input_again, &report, "overwrite the input"),
        (&deck, &input_again, "overwrite the input"),
        (&deck, &deck_again, "same file"),
        (&report, &report, "same file"),
    ];
    let link = directory.join("linked.sp");
    std::fs::hard_link(&input, &link).unwrap();
    if cfg!(unix) {
        cases.push((&link, &report, "overwrite the input"));
    }
    for (out, json, cause) in cases {
        let output = sparam(&["fit", text(&input), "-o", text(out), "--report", text(json)]);
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(cause), "no {cause:?} in {stderr}");
        assert_eq!(std::fs::read(&input).unwrap(), original);
        assert_eq!(std::fs::read(&deck).unwrap(), b"old deck");
        assert!(!report.exists());
        // The input, its link and the old deck: nothing staged is left.
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 3);
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn oversized_orders_return_an_error_without_writing() {
    let directory = scratch_directory("fit_cli");
    let input = fixture_path("spiral.s2p");
    for (real, pairs) in [
        (0, usize::MAX),     // 2 * pairs
        (usize::MAX - 1, 1), // real + 2 * pairs
        (usize::MAX, 0),     // per-response coefficients
        (usize::MAX / 2, 0), // coefficients for all responses
        (usize::MAX / 4, 0), // plus the relocation coefficients
    ] {
        refused(
            &directory,
            &input,
            &[
                "--real-poles",
                &real.to_string(),
                "--pole-pairs",
                &pairs.to_string(),
            ],
            1,
            "fit dimensions are too large",
        );
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn fresh_output_names_follow_the_filesystems_case_rules() {
    let directory = scratch_directory("fit_cli");
    let input = fixture_path("rlc.s1p");
    let deck = directory.join("result.sp");
    let report = directory.join("RESULT.SP");
    std::fs::write(&deck, b"probe").unwrap();
    let case_insensitive = report.exists();
    std::fs::remove_file(&deck).unwrap();

    let output = sparam(&[
        "fit",
        text(&input),
        "-o",
        text(&deck),
        "--report",
        text(&report),
    ]);
    if case_insensitive {
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 0);
    } else {
        assert!(output.status.success(), "{output:?}");
        assert!(std::fs::read_to_string(deck)
            .unwrap()
            .starts_with(".SUBCKT "));
        assert!(serde_json::from_slice::<Value>(&std::fs::read(report).unwrap()).is_ok());
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(unix)]
#[test]
fn replacing_outputs_preserves_their_modes() {
    use std::os::unix::fs::PermissionsExt as _;

    let directory = scratch_directory("fit_cli");
    let input = fixture_path("rlc.s1p");
    let deck = directory.join("out.sp");
    let report = directory.join("fit.json");
    for (path, mode) in [(&deck, 0o600), (&report, 0o640)] {
        std::fs::write(path, b"before").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }
    let output = Command::new("sh")
        .args([
            "-c",
            r#"umask 022; exec "$@""#,
            "sh",
            env!("CARGO_BIN_EXE_sparam"),
        ])
        .args([
            "fit",
            text(&input),
            "-o",
            text(&deck),
            "--report",
            text(&report),
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    for (path, mode) in [(&deck, 0o600), (&report, 0o640)] {
        assert_eq!(
            std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
            mode
        );
        assert_ne!(std::fs::read(path).unwrap(), b"before");
    }
    assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 2);
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn usage_errors_and_help() {
    for arguments in [
        &["fit"][..],
        &["fit", "a.s1p", "-o", "a.sp"],
        &["fit", "a.s1p", "--report", "a.json"],
        &["fit", "a.s1p", "--frobnicate"],
    ] {
        let output = sparam(arguments);
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("usage:"));
    }
    let help = sparam(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("sparam fit"));
}

/// AC and step runs of the deck of one fixture; `false` when the simulator is
/// absent.
fn check_simulator(
    fixture: &Fixture,
    program: &str,
    input: &Path,
    formulation: &str,
    dc: Option<&ComplexMatrix>,
) -> bool {
    let directory = scratch_directory("fit_cli");
    let (subcircuit, report) = fit(&directory, input, &["--formulation", formulation]);
    let report = serde_json::from_str(&report).unwrap();
    let samples = read_file(input, None).unwrap().network;
    let frequencies = samples.frequencies();
    let ports = fixture.references.len();
    let nodes: Vec<String> = (1..=ports).map(|port| format!("n{port}")).collect();
    let instance = format!("X1 {} 0 sparam_fit", nodes.join(" "));
    let run = |label: &str, deck: &str| simulate(program, &["-n"], &directory, label, deck);

    let mut measured = vec![ComplexMatrix::zeros(ports, ports); frequencies.len()];
    for (driven, &z_drive) in fixture.references.iter().enumerate() {
        let terminations: String = nodes
            .iter()
            .zip(fixture.references)
            .enumerate()
            .map(|(port, (node, z))| {
                let other = if port == driven { "src" } else { "0" };
                format!("RT{port} {node} {other} {z}\n")
            })
            .collect();
        let circuit = format!("{subcircuit}{instance}\n{terminations}");
        let deck = format!(
            "* AC\n{circuit}VS src 0 DC 0 AC 1\n.ac lin {} {:e} {:e}\n.end\n",
            frequencies.len(),
            frequencies[0],
            frequencies[frequencies.len() - 1]
        );
        let Some(vectors) = run(&format!("ac{}", driven + 1), &deck) else {
            std::fs::remove_dir_all(&directory).unwrap();
            return false;
        };
        assert_eq!(vectors["frequency"].len(), frequencies.len());
        for (point, &f) in frequencies.iter().enumerate() {
            assert!((vectors["frequency"][point].re / f - 1.0).abs() < 1.0e-9);
            for (row, node) in nodes.iter().enumerate() {
                // With a 1 V matched source, a_drive = 1/(2√Z_drive).
                let v = vectors[&format!("v({node})")][point];
                measured[point][(row, driven)] = v
                    * (2.0 * (z_drive / fixture.references[row]).sqrt())
                    - f64::from(row == driven);
            }
        }
        let deck = format!(
            "* step\n{circuit}VS src 0 PULSE(0 1 0 20p 20p 1 2)\n.tran {:e} {:e} 0 {:e}\n.end\n",
            fixture.max_step, fixture.stop, fixture.max_step
        );
        let vectors = run(&format!("step{}", driven + 1), &deck).unwrap();
        assert!((vectors["time"].last().unwrap().re / fixture.stop - 1.0).abs() < 1.0e-6);
        for (row, node) in nodes.iter().enumerate() {
            let voltage = &vectors[&format!("v({node})")];
            for sample in voltage {
                let v = sample.re;
                assert!(
                    v.is_finite() && v >= fixture.minimum && v <= fixture.maximum,
                    "{}, port {}: v({node}) = {v}",
                    fixture.file,
                    driven + 1
                );
            }
            if let Some(dc) = dc {
                let expected = 0.5
                    * (f64::from(row == driven)
                        + dc[(row, driven)].re * (fixture.references[row] / z_drive).sqrt());
                for (t, v) in vectors["time"]
                    .iter()
                    .zip(voltage)
                    .rev()
                    .take_while(|(t, _)| t.re >= 0.9 * fixture.stop)
                {
                    assert!(
                        (v.re - expected).abs() <= 1e-3,
                        "{} drive {} at {} s: v({node}) = {}, expected {expected}",
                        fixture.file,
                        driven + 1,
                        t.re,
                        v.re
                    );
                }
            }
        }
    }
    assert_metrics(fixture.file, &samples, &measured, &report);
    std::fs::remove_dir_all(&directory).unwrap();
    true
}

#[test]
fn ngspice_confirms_the_fitted_decks() {
    let program = std::env::var("SPARAM_NGSPICE").unwrap_or_else(|_| "ngspice".into());
    let directory = scratch_directory("fit_cli");
    let admittance = FIXTURES
        .into_iter()
        .map(|f| (fixture_path(f.file), f, "admittance", None));
    let scattering = scattering_fixtures(&directory)
        .into_iter()
        .map(|(f, dc)| (directory.join(f.file), f, "scattering", Some(dc)));
    for (input, fixture, formulation, dc) in admittance.chain(scattering) {
        if !check_simulator(&fixture, &program, &input, formulation, dc.as_ref()) {
            assert!(
                std::env::var_os("SPARAM_REQUIRE_NGSPICE").is_none(),
                "SPARAM_REQUIRE_NGSPICE is set but {program} was not found"
            );
            skip("ngspice_confirms_the_fitted_decks: ngspice is not available");
            break;
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}
