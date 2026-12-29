//! Π-model extraction against analytic lossy Π networks.

mod common;

use std::f64::consts::PI;
use std::path::PathBuf;
use std::process::{Command, Output};

use common::c;
use serde_json::{json, Value};
use sparam::network::{Complex, ComplexMatrix, Network, NetworkError, YParameters};
use sparam::passives::{
    extract_pi_model, extract_pi_model_from_admittance, extract_pi_model_with_limit, PiModel,
    PiPoint,
};

/// Largest relative error of a recovered branch value, Q or resonance.
const TOLERANCE: f64 = 1e-9;

#[derive(Clone, Copy)]
struct Pi {
    l: f64,
    r: f64,
    c1: f64,
    g1: f64,
    c2: f64,
    g2: f64,
}

const SPIRAL: Pi = Pi {
    l: 2e-9,
    r: 3.0,
    c1: 40e-15,
    g1: 2e-4,
    c2: 70e-15,
    g2: 5e-4,
};

impl Pi {
    fn series(&self, f: f64) -> Complex<f64> {
        c(1.0, 0.0) / c(self.r, 2.0 * PI * f * self.l)
    }

    /// `[Y11, Y22]`, and the series admittance.
    fn diagonal(&self, f: f64) -> ([Complex<f64>; 2], Complex<f64>) {
        let ys = self.series(f);
        let w = 2.0 * PI * f;
        (
            [ys + c(self.g1, w * self.c1), ys + c(self.g2, w * self.c2)],
            ys,
        )
    }

    fn y(&self, f: f64) -> ComplexMatrix {
        let ([y11, y22], ys) = self.diagonal(f);
        ComplexMatrix::from_row_slice(2, 2, &[y11, -ys, -ys, y22])
    }
}

/// `S = (I − y)(I + y)⁻¹` of the normalized admittance, written out for a
/// two-port so that it shares nothing with the library's conversions.
fn scattering(y: &ComplexMatrix, z: [f64; 2]) -> ComplexMatrix {
    let a = y[(0, 0)] * z[0];
    let d = y[(1, 1)] * z[1];
    let b = y[(0, 1)] * (z[0] * z[1]).sqrt();
    let e = y[(1, 0)] * (z[0] * z[1]).sqrt();
    let one = c(1.0, 0.0);
    let det = (one + a) * (one + d) - b * e;
    ComplexMatrix::from_row_slice(
        2,
        2,
        &[
            ((one - a) * (one + d) + b * e) / det,
            -b * 2.0 / det,
            -e * 2.0 / det,
            ((one + a) * (one - d) + b * e) / det,
        ],
    )
}

/// 0.1 to 40 GHz: 0.1 GHz, then every gigahertz.
const SAMPLES: usize = 41;

fn sweep() -> Vec<f64> {
    std::iter::once(1e8)
        .chain((1..=40).map(|k| f64::from(k) * 1e9))
        .collect()
}

fn admittance(f: &[f64], y: impl Fn(f64) -> ComplexMatrix) -> YParameters {
    YParameters::new(f.to_vec(), f.iter().map(|&f| y(f)).collect()).unwrap()
}

fn network(f: &[f64], z: [f64; 2], y: impl Fn(f64) -> ComplexMatrix) -> Network {
    Network::new(
        f.to_vec(),
        z.to_vec(),
        f.iter().map(|&f| scattering(&y(f), z)).collect(),
    )
    .unwrap()
}

fn close(actual: f64, expected: f64, what: &str, f: f64) {
    assert!(
        (actual - expected).abs() <= TOLERANCE * expected.abs(),
        "{what} at {f} Hz: {actual:e}, expected {expected:e}"
    );
}

fn check_branches(model: &PiModel, pi: Pi) {
    assert_eq!(model.points.len(), SAMPLES);
    for p in &model.points {
        let f = p.frequency_hz;
        for (name, actual, expected) in [
            ("L_s", p.l_s_h, pi.l),
            ("R_s", p.r_s_ohm, pi.r),
            ("C_p1", p.c_p1_f, pi.c1),
            ("G_p1", p.g_p1_s, pi.g1),
            ("C_p2", p.c_p2_f, pi.c2),
            ("G_p2", p.g_p2_s, pi.g2),
        ] {
            close(actual, expected, name, f);
        }
        let ([y11, y22], ys) = pi.diagonal(f);
        let q = |y: Complex<f64>| -y.im / y.re;
        for (name, actual, y) in [
            ("Q_1", p.q_1, y11),
            ("Q_2", p.q_2, y22),
            ("Q_diff", p.q_diff, y11 + y22 + ys * 2.0),
        ] {
            // Q passes through zero at resonance, so the bound is absolute there.
            assert!(
                (actual - q(y)).abs() <= TOLERANCE * q(y).abs().max(1.0),
                "{name} at {f} Hz: {actual:e}, expected {:e}",
                q(y)
            );
        }
        assert_eq!(p.ill_conditioned(), [false, false]);
    }
}

#[test]
fn recovers_an_asymmetric_pi_from_y_and_s() {
    let f = sweep();
    let y = extract_pi_model_from_admittance(&admittance(&f, |f| SPIRAL.y(f))).unwrap();
    check_branches(&y, SPIRAL);
    assert_eq!(y.max_reciprocity_residual.unwrap().0, 0.0);
    for references in [[50.0, 50.0], [50.0, 75.0], [50.0, 200.0]] {
        let s = extract_pi_model(&network(&f, references, |f| SPIRAL.y(f))).unwrap();
        check_branches(&s, SPIRAL);
        assert!(s.max_reciprocity_residual.unwrap().0 <= TOLERANCE);
    }
}

#[test]
fn nonreciprocal_data_is_reported_and_split_by_column() {
    let y = |f| {
        let mut y = SPIRAL.y(f);
        y[(1, 0)] *= 1.25;
        y
    };
    let f = sweep();
    for model in [
        extract_pi_model_from_admittance(&admittance(&f, y)).unwrap(),
        extract_pi_model(&network(&f, [50.0, 75.0], y)).unwrap(),
    ] {
        for p in &model.points {
            let f = p.frequency_hz;
            let ([_, y22], ys) = SPIRAL.diagonal(f);
            let shunt = y22 - ys * 1.25;
            close(p.reciprocity_residual, 0.2, "residual", f);
            close(p.l_s_h, SPIRAL.l, "L_s", f);
            close(p.c_p1_f, SPIRAL.c1, "C_p1", f);
            close(p.g_p2_s, shunt.re, "G_p2", f);
            close(p.c_p2_f, shunt.im / (2.0 * PI * f), "C_p2", f);
        }
        close(model.max_reciprocity_residual.unwrap().0, 0.2, "max", 0.0);
    }
}

#[test]
fn resonances_match_the_analytic_frequencies() {
    let p = SPIRAL;
    // Im Y = 0 for Y = n/(R + jωL) + G + jωC.
    let resonance = |n: f64, c: f64| (n / (p.l * c) - (p.r / p.l).powi(2)).sqrt() / (2.0 * PI);
    let expected = [
        resonance(1.0, p.c1),
        resonance(1.0, p.c2),
        resonance(4.0, p.c1 + p.c2),
    ];
    let mut f: Vec<_> = expected
        .iter()
        .flat_map(|&f| [f * (1.0 - 1e-6), f * (1.0 + 1e-6)])
        .collect();
    f.sort_by(f64::total_cmp);
    for model in [
        extract_pi_model_from_admittance(&admittance(&f, |f| p.y(f))).unwrap(),
        extract_pi_model(&network(&f, [50.0, 75.0], |f| p.y(f))).unwrap(),
    ] {
        let actual = [
            model.srf_port_1_hz,
            model.srf_port_2_hz,
            model.srf_differential_hz,
        ];
        for (actual, expected) in actual.into_iter().zip(expected) {
            close(actual.unwrap(), expected, "SRF", expected);
        }
    }
}

fn values(p: &PiPoint) -> [f64; 10] {
    [
        p.l_s_h,
        p.r_s_ohm,
        p.c_p1_f,
        p.g_p1_s,
        p.c_p2_f,
        p.g_p2_s,
        p.q_1,
        p.q_2,
        p.q_diff,
        p.reciprocity_residual,
    ]
}

#[test]
fn tiny_shunts_warn_and_stay_finite() {
    let pi = Pi {
        c1: 1e-30,
        c2: 70e-15,
        ..SPIRAL
    };
    let f = sweep();
    for model in [
        extract_pi_model_from_admittance(&admittance(&f, |f| pi.y(f))).unwrap(),
        extract_pi_model(&network(&f, [50.0, 75.0], |f| pi.y(f))).unwrap(),
    ] {
        for p in &model.points {
            assert!(values(p).iter().all(|v| v.is_finite()), "{p:?}");
            // S rounding can leave a susceptance above the threshold.
            assert!(!p.ill_conditioned()[1]);
        }
        assert_eq!(model.conditioning[1].ill_conditioned_samples, 0);
    }
    // In Y the tiny susceptance rounds away entirely, at every sample.
    let model = extract_pi_model_from_admittance(&admittance(&f, |f| pi.y(f))).unwrap();
    assert!(model.points.iter().all(|p| p.ill_conditioned()[0]));
    assert_eq!(model.conditioning[0].ill_conditioned_samples, SAMPLES);
}

#[test]
fn undefined_samples_are_nan() {
    let f = [0.0, 1e9, 2e9];
    let y = |entries: [f64; 4]| {
        ComplexMatrix::from_row_slice(2, 2, &entries.map(|value| c(value, 0.0)))
    };
    let model = extract_pi_model_from_admittance(&admittance(&f, |f| {
        if f == 1e9 {
            // No coupling: no series branch.
            y([0.5, 0.0, 0.0, 0.25])
        } else {
            y([0.5, -0.25, -0.25, 0.5])
        }
    }))
    .unwrap();
    let dc = model.points[0];
    assert!(dc.l_s_h.is_nan() && dc.c_p1_f.is_nan() && dc.c_p2_f.is_nan());
    assert_eq!([dc.r_s_ohm, dc.g_p1_s, dc.g_p2_s], [4.0, 0.25, 0.25]);
    assert_eq!(dc.conditioning, [None, None]);
    let open = model.points[1];
    assert!(open.r_s_ohm.is_nan() && open.l_s_h.is_nan() && open.reciprocity_residual.is_nan());
    assert_eq!([open.g_p1_s, open.g_p2_s], [0.5, 0.25]);
    assert_eq!(open.conditioning, [None, None]);

    // S = −I has no admittance matrix.
    let short = Network::new(vec![1e9], vec![50.0; 2], vec![y([-1.0, 0.0, 0.0, -1.0])]).unwrap();
    let model = extract_pi_model(&short).unwrap();
    assert!(values(&model.points[0]).iter().all(|v| v.is_nan()));
}

#[test]
fn rejects_other_port_counts_and_unordered_sweeps() {
    let one = Network::new(vec![1e9], vec![50.0], vec![ComplexMatrix::zeros(1, 1)]).unwrap();
    assert_eq!(
        extract_pi_model(&one),
        Err(NetworkError::PortCount {
            expected: 2,
            actual: 1
        })
    );
    let unordered = admittance(&[2e9, 1e9], |f| SPIRAL.y(f));
    assert_eq!(
        extract_pi_model_from_admittance(&unordered),
        Err(NetworkError::FrequencyOrder { sample: 1 })
    );
}

#[test]
fn a_point_limit_keeps_the_full_sweep_summaries() {
    let network = network(&sweep(), [50.0, 50.0], |f| SPIRAL.y(f));
    let full = extract_pi_model(&network).unwrap();
    assert!(full.srf_port_1_hz.is_some());
    let cut = extract_pi_model_with_limit(&network, 0).unwrap();
    assert!(cut.points.is_empty());
    assert_eq!(
        cut,
        PiModel {
            points: Vec::new(),
            ..full
        }
    );
}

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

#[test]
fn cli_report() {
    let records: String = sweep()
        .into_iter()
        .map(|f| {
            let s = scattering(&SPIRAL.y(f), [50.0, 50.0]);
            let pairs: Vec<_> = [(0, 0), (1, 0), (0, 1), (1, 1)]
                .map(|index| format!("{:?} {:?}", s[index].re, s[index].im))
                .to_vec();
            format!("{f:?} {}\n", pairs.join(" "))
        })
        .collect();
    let file = fixture("pi.s2p", &records);
    let first = sparam(&["pi"], &file);
    assert!(first.status.success(), "{first:?}");
    assert_eq!(first.stdout, sparam(&["pi"], &file).stdout);

    let full = report(&["pi"], &file, 0);
    assert_eq!(full["schema_version"], 1);
    assert_eq!(full["command"], "pi");
    assert_eq!(full["points"]["truncated"], false);
    let p = &full["points"]["items"][9];
    close(p["l_s_h"].as_f64().unwrap(), SPIRAL.l, "L_s", 9e9);
    close(p["c_p2_f"].as_f64().unwrap(), SPIRAL.c2, "C_p2", 9e9);
    assert_eq!(p["warnings"], json!([]));
    assert_eq!(full["conditioning"]["threshold"], 1e-12);
    assert_eq!(full["passivity"]["passive"], true);

    let cut = report(&["pi", "--max-points", "1"], &file, 0);
    assert_eq!(cut["points"]["total"], SAMPLES);
    assert_eq!(cut["points"]["truncated"], true);
    assert_eq!(cut["points"]["items"].as_array().unwrap().len(), 1);
    for summary in ["srf_hz", "conditioning", "max_reciprocity_residual"] {
        assert_eq!(cut[summary], full[summary], "{summary}");
    }
    assert!(cut["srf_hz"]["differential"].is_f64());
}

#[test]
fn cli_undefined_values_warnings_and_status() {
    // DC, then no coupling between the ports, then a lossless short-circuited
    // pair (S = −I), which has no admittance matrix.
    let file = fixture(
        "pi-undefined.s2p",
        "0 0 0 0.5 0 0.5 0 0 0\n1 0 0 0 0 0 0 0 0\n2 -1 0 0 0 0 0 -1 0\n",
    );
    let json = report(&["pi"], &file, 0);
    let points = &json["points"]["items"];
    assert_eq!(points[0]["l_s_h"], Value::Null);
    assert_eq!(points[0]["c_p1_f"], Value::Null);
    assert!(points[0]["r_s_ohm"].is_f64());
    assert_eq!(points[1]["r_s_ohm"], Value::Null);
    assert_eq!(points[1]["conditioning_1"], Value::Null);
    // A matched port is a pure conductance: its shunt has no susceptance.
    assert_eq!(points[1]["c_p1_f"], 0.0);
    assert_eq!(points[2]["g_p1_s"], Value::Null);
    assert_eq!(points[2]["q_diff"], Value::Null);
    assert_eq!(json["srf_hz"]["port_1"], Value::Null);

    let resistive = fixture("pi-resistive.s2p", "1e9 0 0 0.5 0 0.5 0 0 0\n");
    let json = report(&["pi"], &resistive, 0);
    assert_eq!(
        json["points"]["items"][0]["warnings"],
        json!(["ill_conditioned_shunt_1", "ill_conditioned_shunt_2"])
    );
    assert_eq!(
        json["conditioning"]["shunt_2"]["ill_conditioned_samples"],
        1
    );

    let active = fixture("pi-active.s2p", "1e9 0.5 0 3 0 0.1 0 0.4 0\n");
    report(&["pi", "--strict"], &active, 1);
    let one_port = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("pi.s1p");
    std::fs::write(&one_port, "# Hz S RI R 50\n1e9 0 0\n").unwrap();
    assert_eq!(sparam(&["pi"], &one_port).status.code(), Some(2));
    assert_eq!(
        sparam(&["pi", "--mode", "se"], &resistive).status.code(),
        Some(2)
    );
}

#[test]
fn cli_an_underflowing_transfer_admittance_is_not_zero() {
    // At 2 GHz only Y12 couples the ports, and it is below the `f64` range.
    let file = fixture(
        "pi-underflow.s2p",
        "1e9 0 0 0.5 0 0.5 0 0 0\n2e9 0 0 0 0 5e-323 0 0 0\n",
    );
    for args in [&["pi"][..], &["pi", "--max-points", "1"]] {
        let json = report(args, &file, 0);
        assert_eq!(
            json["max_reciprocity_residual"],
            json!({"residual": 1.0, "frequency_hz": 2e9})
        );
        for (shunt, count) in [("shunt_1", 2), ("shunt_2", 1)] {
            assert_eq!(
                json["conditioning"][shunt]["ill_conditioned_samples"],
                count
            );
        }
    }
}

#[test]
fn cli_branch_values_survive_an_unrepresentable_reactance() {
    // Z_series = 25 + j 25 (1 + a²) / a with a = 1e-307.
    let file = fixture(
        "pi-large-reactance.s2p",
        "1e9 0 -1e-307 0 -1e-307 0 -1e-307 0 0\n",
    );
    let json = report(&["pi"], &file, 0);
    let p = &json["points"]["items"][0];
    close(p["r_s_ohm"].as_f64().unwrap(), 25.0, "R_s", 1e9);
    let l = 25.0 / (2.0 * PI * 1e9) / 1e-307;
    close(p["l_s_h"].as_f64().unwrap(), l, "L_s", 1e9);
}
