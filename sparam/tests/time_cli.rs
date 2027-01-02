//! `sparam time`: the binary on delay lines and stepped lines with analytic
//! answers, its bounds and its exit status.

mod common;

use std::f64::consts::TAU;
use std::path::PathBuf;
use std::process::{Command, Output};

use common::c;
use serde_json::{json, Value};
use sparam::network::{Complex, ComplexMatrix, Network};
use sparam::touchstone::{write_string, WriteOptions};

/// A .sNp of `response(row, column, hertz)` at 50 Ω, at full precision.
fn file(
    name: &str,
    ports: usize,
    frequencies: &[f64],
    response: impl Fn(usize, usize, f64) -> Complex<f64>,
) -> PathBuf {
    let matrices = frequencies
        .iter()
        .map(|&f| ComplexMatrix::from_fn(ports, ports, |i, j| response(i, j, f)))
        .collect();
    let network = Network::new(frequencies.to_vec(), vec![50.0; ports], matrices).unwrap();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let text = write_string(&network.into(), WriteOptions::default()).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

/// `samples` frequencies from `first` steps of `step` above DC.
fn grid(first: usize, samples: usize, step: f64) -> Vec<f64> {
    (first..first + samples).map(|m| m as f64 * step).collect()
}

/// A matched lossless two-port line.
fn line(tau: f64) -> impl Fn(usize, usize, f64) -> Complex<f64> {
    move |i, j, f| {
        if i == j {
            c(0.0, 0.0)
        } else {
            Complex::from_polar(1.0, -TAU * f * tau)
        }
    }
}

/// `S11` of a 75 Ω line, 1 ns one way, into a 30 Ω line that returns nothing.
fn stepped_line(_: usize, _: usize, f: f64) -> Complex<f64> {
    let (first, second) = (25.0 / 125.0, -45.0 / 105.0);
    let back = Complex::from_polar(second, -TAU * f * 2.0e-9);
    (back + first) / (back * first + 1.0)
}

fn run(args: &[&str], file: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sparam"))
        .arg("time")
        .args(args)
        .arg(file)
        .output()
        .unwrap()
}

fn report(args: &[&str], file: &PathBuf) -> Value {
    let output = run(args, file);
    assert_eq!(output.status.code(), Some(0), "{args:?} {output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

fn fails(args: &[&str], file: &PathBuf, message: &str) {
    let output = run(args, file);
    assert_eq!(output.status.code(), Some(2), "{args:?} {output:?}");
    assert!(output.stdout.is_empty(), "{args:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let first = stderr.lines().next().unwrap();
    assert!(first.contains(message), "{args:?}: {first}");
}

/// `(time, value)` of every listed item of a response or profile.
fn series(response: &Value, field: &str) -> Vec<(f64, f64)> {
    response["points"]["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p["time_s"].as_f64().unwrap(), p[field].as_f64().unwrap()))
        .collect()
}

/// The time of the first crossing of ½, interpolated.
fn half_crossing(step: &[(f64, f64)]) -> f64 {
    let pair = step
        .windows(2)
        .find(|p| p[0].1 < 0.5 && p[1].1 >= 0.5)
        .expect("no edge in the kept samples");
    let ((t0, a), (t1, b)) = (pair[0], pair[1]);
    t0 + (t1 - t0) * (0.5 - a) / (b - a)
}

const DELAY: f64 = 1e-9;

#[test]
fn a_delay_line_reports_its_delay() {
    let file = file("time-line.s2p", 2, &grid(0, 101, 1e8), line(DELAY));
    let json = report(&[], &file);
    assert_eq!(json["schema_version"], 1);
    assert_eq!(json["command"], "time");
    assert_eq!(json["ports"], 2);
    assert_eq!(json["samples"], 101);
    assert_eq!(json["max_points"], 1000);
    assert_eq!(json["entry"], json!([2, 1]));
    assert_eq!(json["window"], "hamming");
    assert_eq!(json["kaiser_beta"], Value::Null);
    assert_eq!(json["dc"], "require");
    assert_eq!(json["undefined_phase_samples"], 0);
    assert_eq!(json["undefined_group_delay_samples"], 0);
    assert_eq!(json["time_unavailable"], Value::Null);
    assert_eq!(json["tdr"], Value::Null);

    assert_eq!(json["points"]["total"], 101);
    assert_eq!(json["points"]["truncated"], false);
    for p in json["points"]["items"].as_array().unwrap() {
        let hertz = p["frequency_hz"].as_f64().unwrap();
        assert!((p["phase_rad"].as_f64().unwrap() + TAU * hertz * DELAY).abs() < 1e-9);
        let delay = p["group_delay_s"].as_f64().unwrap();
        assert!((delay / DELAY - 1.0).abs() < 1e-9, "{delay:e}");
    }

    let response = &json["time_response"];
    assert_eq!(response["extrapolation"], Value::Null);
    assert_eq!(response["discarded_dc_imaginary"], 0.0);
    let time_step = response["time_step_s"].as_f64().unwrap();
    assert!((time_step * 201.0 * 1e8 - 1.0).abs() < 1e-12);
    let points = &response["points"];
    assert_eq!(points["total"], 201);
    assert_eq!(points["truncated"], false);
    assert_eq!(points["first_sample"], 0);
    let step = series(response, "step");
    assert_eq!(step.len(), 201);
    assert_eq!(points["first_time_s"], json!(step[0].0));
    assert_eq!(points["last_time_s"], json!(step[200].0));
    assert!((half_crossing(&step) - DELAY).abs() <= time_step);
    let peak = series(response, "impulse")
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!((peak.0 - DELAY).abs() <= time_step);
}

#[test]
fn a_zero_entry_has_null_phase_and_delay() {
    let file = file("time-zero.s2p", 2, &grid(0, 5, 1e8), line(DELAY));
    let json = report(&["--entry", "1,1"], &file);
    assert_eq!(json["entry"], json!([1, 1]));
    assert_eq!(json["undefined_phase_samples"], 5);
    assert_eq!(json["undefined_group_delay_samples"], 5);
    for p in json["points"]["items"].as_array().unwrap() {
        let fields = p.as_object().unwrap();
        assert!(fields["phase_rad"].is_null() && fields["group_delay_s"].is_null());
    }
    assert!(series(&json["time_response"], "step")
        .iter()
        .all(|p| p.1 == 0.0));
}

#[test]
fn entry_is_response_then_excitation() {
    // S_ij is a delay of i·10 + j picoseconds.
    let file = file("time-entry.s3p", 3, &grid(0, 11, 1e8), |i, j, f| {
        Complex::from_polar(0.3, -TAU * f * ((i + 1) * 10 + j + 1) as f64 * 1e-12)
    });
    for (args, picoseconds) in [
        (&[][..], 21.0),
        (&["--entry", "3,1"], 31.0),
        (&["--entry", "1,3"], 13.0),
    ] {
        let json = report(args, &file);
        let delay = json["points"]["items"][5]["group_delay_s"]
            .as_f64()
            .unwrap();
        assert!((delay / (picoseconds * 1e-12) - 1.0).abs() < 1e-9);
    }
}

#[test]
fn tdr_reads_the_impedance_of_a_stepped_line() {
    let file = file("time-stepped.s1p", 1, &grid(0, 2001, 2e7), stepped_line);
    let json = report(&["--tdr", "1"], &file);
    // A one-port has one entry.
    assert_eq!(json["entry"], json!([1, 1]));
    let tdr = &json["tdr"];
    assert_eq!(tdr["port"], 1);
    assert_eq!(tdr["reference_ohm"], 50.0);
    assert_eq!(tdr["near_open"], Value::Null);
    assert_eq!(tdr["extrapolation"], Value::Null);
    assert_eq!(tdr["discarded_dc_imaginary"], 0.0);
    // The default limit cuts the 4001 samples to 12.5 ns from t = 0.
    assert_eq!(tdr["points"]["total"], 4001);
    assert_eq!(tdr["points"]["truncated"], true);
    assert_eq!(tdr["points"]["first_sample"], 2000);
    let impedance = series(tdr, "impedance_ohm");
    assert_eq!(impedance.len(), 1000);
    let at = |time: f64| impedance[impedance.partition_point(|p| p.0 < time)].1;
    let rho = 0.2 - 0.96 * 3.0 / 7.0;
    let second = 50.0 * (1.0 + rho) / (1.0 - rho);
    for (time, expected) in [(0.5e-9, 75.0), (1.5e-9, 75.0), (3.0e-9, second)] {
        assert!((at(time) - expected).abs() < 0.1, "{time:e}: {}", at(time));
    }
    // The whole response, once the bounces have died out.
    let json = report(&["--tdr", "1", "--max-points", "4001"], &file);
    let impedance = series(&json["tdr"], "impedance_ohm");
    let at = |time: f64| impedance[impedance.partition_point(|p| p.0 < time)].1;
    assert!((at(-1.0e-9) - 50.0).abs() < 0.1);
    assert!((at(20.0e-9) - 30.0).abs() < 0.1);
}

#[test]
fn tdr_takes_the_named_port_and_reports_an_open() {
    let file = file("time-open.s2p", 2, &grid(0, 21, 5e7), |i, j, _| {
        c(if (i, j) == (1, 1) { 1.0 } else { 0.0 }, 0.0)
    });
    let json = report(&["--tdr", "2", "--window", "none"], &file);
    let tdr = &json["tdr"];
    // ρ is 0 before t = 0, ½ at it and 1 afterwards.
    let items = tdr["points"]["items"].as_array().unwrap();
    assert!((items[20]["impedance_ohm"].as_f64().unwrap() - 150.0).abs() < 1e-9);
    assert!(items[21..]
        .iter()
        .all(|p| p.get("impedance_ohm") == Some(&Value::Null)));
    assert_eq!(
        tdr["near_open"],
        json!({"first_sample": 21, "first_time_s": items[21]["time_s"], "count": 20})
    );
    assert_eq!(
        report(&["--tdr", "1"], &file)["tdr"]["near_open"],
        json!(null)
    );
}

#[test]
fn a_cut_response_keeps_zero_and_the_edge_after_it() {
    let file = file("time-cut.s2p", 2, &grid(0, 101, 1e8), line(DELAY));
    let whole = report(&["--tdr", "1"], &file);
    for (limit, first) in [(0, 100), (1, 100), (60, 100), (101, 100), (150, 51)] {
        let text = limit.to_string();
        let json = report(&["--tdr", "1", "--max-points", &text], &file);
        assert_eq!(json["max_points"], limit);
        for name in ["time_response", "tdr"] {
            let points = &json[name]["points"];
            assert_eq!(points["total"], 201);
            assert_eq!(points["truncated"], true);
            assert_eq!(points["first_sample"], first);
            let items = points["items"].as_array().unwrap();
            let all = whole[name]["points"]["items"].as_array().unwrap();
            assert_eq!(items[..], all[first..first + limit]);
            let time = |p: Option<&Value>| p.map_or(Value::Null, |p| p["time_s"].clone());
            assert_eq!(points["first_time_s"], time(items.first()));
            assert_eq!(points["last_time_s"], time(items.last()));
            assert!(limit == 0 || items.iter().any(|p| p["time_s"] == 0.0));
        }
        if limit >= 60 {
            let response = &json["time_response"];
            let time_step = response["time_step_s"].as_f64().unwrap();
            let edge = half_crossing(&series(response, "step"));
            assert!((edge - DELAY).abs() <= time_step);
        }
        // The frequency list keeps its first samples.
        let points = &json["points"];
        assert_eq!(points["truncated"], limit < 101);
        assert_eq!(
            points["items"].as_array().unwrap()[..],
            whole["points"]["items"].as_array().unwrap()[..limit.min(101)]
        );
    }
}

#[test]
fn output_is_byte_identical_across_runs() {
    let file = file("time-determinism.s2p", 2, &grid(0, 101, 1e8), line(DELAY));
    let args = ["--tdr", "2", "--window", "kaiser:6", "--max-points", "50"];
    let first = run(&args, &file);
    assert!(first.status.success(), "{first:?}");
    assert_eq!(first.stdout, run(&args, &file).stdout);
}

#[test]
fn windows_reach_the_library() {
    use sparam::time_domain::{TimeOptions, Window};
    let file = file("time-window.s1p", 1, &grid(0, 21, 1e8), |_, _, f| {
        Complex::from_polar(0.5, -TAU * f * DELAY)
    });
    let network = sparam::touchstone::read_file(&file, None).unwrap().network;
    for (text, name, beta, window) in [
        ("none", "none", Value::Null, Window::None),
        ("hann", "hann", Value::Null, Window::Hann),
        ("hamming", "hamming", Value::Null, Window::Hamming),
        ("kaiser:4.5", "kaiser", json!(4.5), Window::Kaiser(4.5)),
    ] {
        let json = report(&["--window", text], &file);
        assert_eq!(json["window"], name);
        assert_eq!(json["kaiser_beta"], beta);
        let options = TimeOptions {
            window,
            ..TimeOptions::default()
        };
        let expected = network.impulse_response(0, 0, &options).unwrap();
        let actual: Vec<_> = series(&json["time_response"], "impulse")
            .into_iter()
            .map(|p| p.1)
            .collect();
        assert_eq!(actual, expected.values);
    }
}

#[test]
fn a_grid_above_dc_needs_extrapolation() {
    let file = file("time-no-dc.s2p", 2, &grid(3, 98, 1e8), line(1e-10));
    // Phase and delay do not need DC and are reported.
    let json = report(&[], &file);
    assert_eq!(json["time_response"], Value::Null);
    let reason = json["time_unavailable"].as_str().unwrap();
    assert!(reason.contains("starts at 300000000 Hz"), "{reason}");
    assert!(reason.contains("--dc extrapolate"), "{reason}");
    let delay = json["points"]["items"][0]["group_delay_s"]
        .as_f64()
        .unwrap();
    assert!((delay / 1e-10 - 1.0).abs() < 1e-9);
    // A TDR profile that was asked for cannot be left out.
    fails(&["--tdr", "1"], &file, "--dc extrapolate");

    let json = report(&["--dc", "extrapolate", "--tdr", "1"], &file);
    assert_eq!(json["dc"], "extrapolate");
    assert_eq!(json["time_unavailable"], Value::Null);
    let filled = &json["time_response"]["extrapolation"];
    assert_eq!(filled["samples"], 3);
    assert!((filled["dc_value"].as_f64().unwrap() - 1.0).abs() < 1e-3);
    assert_eq!(
        json["tdr"]["extrapolation"],
        json!({"samples": 3, "dc_value": 0.0})
    );
    let response = &json["time_response"];
    let edge = half_crossing(&series(response, "step"));
    assert!((edge - 1e-10).abs() <= response["time_step_s"].as_f64().unwrap());
}

#[test]
fn other_unusable_grids_still_report_phase_and_delay() {
    let uneven = file("time-uneven.s1p", 1, &[0.0, 1e8, 2.5e8], |_, _, f| {
        Complex::from_polar(1.0, -TAU * f * DELAY)
    });
    let gap = file("time-gap.s1p", 1, &[2.5e8, 3.5e8, 4.5e8], |_, _, f| {
        Complex::from_polar(1.0, -TAU * f * DELAY)
    });
    for (args, file, message) in [
        (&[][..], &uneven, "not uniform at 100000000 Hz"),
        (&["--dc", "extrapolate"], &gap, "not a whole number of"),
    ] {
        let json = report(args, file);
        assert_eq!(json["points"]["total"], 3);
        assert_eq!(json["time_response"], Value::Null);
        let reason = json["time_unavailable"].as_str().unwrap();
        assert!(reason.contains(message), "{reason}");
        fails(&[args, &["--tdr", "1"]].concat(), file, message);
    }
}

#[test]
fn a_dropped_imaginary_part_at_dc_is_reported() {
    let file = file("time-dc-imaginary.s1p", 1, &grid(0, 4, 1e8), |_, _, _| {
        c(0.5, 0.25)
    });
    let json = report(&["--tdr", "1"], &file);
    assert_eq!(json["time_response"]["discarded_dc_imaginary"], 0.25);
    assert_eq!(json["tdr"]["discarded_dc_imaginary"], 0.25);
}

#[test]
fn bad_input_and_usage_exit_2() {
    let good = file("time-good.s2p", 2, &grid(0, 5, 1e8), line(DELAY));
    let above_dc = file("time-above-dc.s1p", 1, &grid(1, 5, 1e8), |_, _, _| {
        c(0.5, 0.0)
    });
    let single = file("time-single.s1p", 1, &[0.0], |_, _, _| c(0.5, 0.0));
    let missing = PathBuf::from("no-such-file.s1p");
    for (args, file, message) in [
        // Ports count from 1.
        (
            &["--entry", "3,1"][..],
            &good,
            "--entry: port 3 is out of range for 2 port(s)",
        ),
        (
            &["--entry", "1,3"],
            &good,
            "--entry: port 3 is out of range for 2 port(s)",
        ),
        (
            &["--tdr", "3"],
            &good,
            "--tdr: port 3 is out of range for 2 port(s)",
        ),
        (&["--entry", "0,1"], &good, "`0` is not a port number"),
        (&["--entry", "1,0"], &good, "`0` is not a port number"),
        (&["--tdr", "0"], &good, "`0` is not a port number"),
        (&["--tdr", "-1"], &good, "`-1` is not a port number"),
        (&["--entry", "1"], &good, "not a pair of ports"),
        (&["--entry", "1,2,3"], &good, "`2,3` is not a port number"),
        (&["--window", "hanning"], &good, "unknown window"),
        (&["--window", "kaiser"], &good, "kaiser:BETA"),
        (&["--window", "kaiser:-1"], &good, "from 0 to 700"),
        (&["--window", "kaiser:701"], &good, "from 0 to 700"),
        (&["--window", "kaiser:NaN"], &good, "from 0 to 700"),
        // Also where the grid would hide it.
        (&["--window", "kaiser:701"], &above_dc, "from 0 to 700"),
        (&["--dc", "guess"], &good, "unknown DC handling"),
        (&["--max-points", "-1"], &good, "non-negative integer"),
        (&[], &single, "at least two frequency samples"),
        (&[], &missing, "no-such-file.s1p"),
        // Options of other subcommands.
        (&["--strict"], &good, "unknown option `--strict`"),
        (&["--strict=passivity"], &good, "unknown option"),
        (&["--passivity-tol", "1"], &good, "unknown option"),
        (&["--reciprocity-tol", "1"], &good, "unknown option"),
        (&["--max-violations", "1"], &good, "unknown option"),
        (&["--subtractions", "4"], &good, "unknown option"),
        (&["--magnitude-bound", "1"], &good, "unknown option"),
        (&["--mode", "se"], &good, "unknown option"),
        (&["--report", "x"], &good, "unknown option"),
        (&["other.s2p"], &good, "more than one input file"),
    ] {
        fails(args, file, message);
    }
    // The file is the last argument here, so it is taken as the value.
    fails(&["--tdr"], &good, "is not a port number");
    // The time options belong to that command alone.
    for option in ["--entry", "--tdr", "--window", "--dc"] {
        let output = Command::new(env!("CARGO_BIN_EXE_sparam"))
            .args(["check", option, "1"])
            .arg(&good)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{option} {output:?}");
    }
}
