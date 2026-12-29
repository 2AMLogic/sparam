//! Acceptance tests of `sparam::adaptive` on synthetic circuits with exact
//! frequency responses.

use std::convert::Infallible;
use std::f64::consts::PI;

use sparam::adaptive::{
    adaptive_sweep, AdaptiveConfig, AdaptiveError, AdaptiveSweepPlanner, AdaptiveSweepResult,
    NetworkPoint, Status, Suspicion,
};
use sparam::network::{s_to_y, y_to_s, Complex, ComplexMatrix};

type C = Complex<f64>;

/// Magnitude below which an entry's error is measured absolutely.
const FLOOR: f64 = 1e-2;
/// Points of the dense sweep of the analytic model that gives the reference
/// `SRF` and locates its `Q_max`.
const DENSE: usize = 20_001;
/// Points of the second sweep, across the two dense steps around that peak,
/// which gives the reference `(Q_max, f_Qmax)`.
const ZOOM: usize = 2001;

#[derive(Clone, Copy)]
struct Spiral {
    ls: f64,
    rs: f64,
    cs: f64,
    cox: f64,
    rsub: f64,
    csub: f64,
}

/// A Π-model spiral: series R–L with a capacitance across it, and at each port
/// an oxide capacitance into a parallel substrate R–C.
impl Spiral {
    fn s(&self, f: f64) -> ComplexMatrix {
        let jw = C::new(0.0, 2.0 * PI * f);
        let series = (self.rs + jw * self.ls).inv() + jw * self.cs;
        let substrate = C::from(1.0 / self.rsub) + jw * self.csub;
        let shunt = jw * self.cox * substrate / (jw * self.cox + substrate);
        let y = ComplexMatrix::from_row_slice(
            2,
            2,
            &[series + shunt, -series, -series, series + shunt],
        );
        y_to_s(&y, &[50.0; 2]).unwrap()
    }
}

/// Synchronously tuned, lossy, directly coupled resonators in the low-pass to
/// band-pass variable `(f/f0 − f0/f)/bandwidth`.
fn cavities(couplings: &[f64], f: f64) -> ComplexMatrix {
    let (f0, bandwidth, loss, external) = (10e9, 0.1, 0.02, 1.0);
    let n = couplings.len() + 1;
    let omega = (f / f0 - f0 / f) / bandwidth;
    let mut a = ComplexMatrix::zeros(n, n);
    for i in 0..n {
        a[(i, i)] = C::new(loss, omega);
    }
    a[(0, 0)] += external;
    a[(n - 1, n - 1)] += external;
    for (i, &m) in couplings.iter().enumerate() {
        a[(i, i + 1)] = C::new(0.0, m);
        a[(i + 1, i)] = C::new(0.0, m);
    }
    let inverse = a.try_inverse().unwrap();
    let port = [0, n - 1];
    ComplexMatrix::from_fn(2, 2, |i, j| {
        let through = inverse[(port[i], port[j])] * (2.0 * external);
        through - if i == j { C::from(1.0) } else { C::from(0.0) }
    })
}

fn uniform(lo: f64, hi: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| {
            if i + 1 == count {
                hi
            } else {
                lo + (hi - lo) * i as f64 / (count - 1) as f64
            }
        })
        .collect()
}

fn run(
    config: AdaptiveConfig,
    output: &[f64],
    model: impl Fn(f64) -> ComplexMatrix,
) -> AdaptiveSweepResult {
    let mut requested = 0;
    let budget = config.max_evaluations;
    let result = adaptive_sweep::<Infallible>(config, output, |frequency_hz| {
        requested += 1;
        assert!(requested <= budget);
        Ok(NetworkPoint {
            frequency_hz,
            s: model(frequency_hz),
        })
    })
    .unwrap();
    assert_eq!(result.diagnostics.evaluations, requested);
    result
}

fn max_relative_error(result: &AdaptiveSweepResult, model: impl Fn(f64) -> ComplexMatrix) -> f64 {
    let network = &result.interpolated;
    let mut worst = 0.0_f64;
    for (&f, fit) in network.frequencies().iter().zip(network.matrices()) {
        for (a, b) in fit.iter().zip(model(f).iter()) {
            worst = worst.max((a - b).norm() / b.norm().max(FLOOR));
        }
    }
    worst
}

/// `(Q_max, f_Qmax, SRF)` of port 1 with port 2 shorted, `Z = 1/Y11`, read
/// from the analytic model in floating point, independently of
/// [`sparam::passives`].
fn reference_figures(lo: f64, hi: f64, model: impl Fn(f64) -> ComplexMatrix) -> ((f64, f64), f64) {
    let impedance = |f: f64| s_to_y(&model(f), &[50.0; 2]).unwrap()[(0, 0)].inv();
    let peak = |grid: &[f64]| {
        grid.iter()
            .map(|&f| (impedance(f), f))
            .filter(|(z, _)| z.im > 0.0 && z.re >= 0.0)
            .map(|(z, f)| (z.im / z.re, f))
            .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    };
    let dense = uniform(lo, hi, DENSE);
    let step = (hi - lo) / (DENSE - 1) as f64;
    let coarse = peak(&dense).1;
    let q_max = peak(&uniform(
        (coarse - step).max(lo),
        (coarse + step).min(hi),
        ZOOM,
    ));
    let srf = dense
        .windows(2)
        .find_map(|w| {
            let (a, b) = (impedance(w[0]).im, impedance(w[1]).im);
            (a > 0.0 && b <= 0.0).then(|| w[0] + (w[1] - w[0]) * a / (a - b))
        })
        .unwrap_or(f64::NAN);
    (q_max, srf)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-3 * b.abs()
}

const SPIRALS: [Spiral; 3] = [
    Spiral {
        ls: 2e-9,
        rs: 3.0,
        cs: 20e-15,
        cox: 80e-15,
        rsub: 300.0,
        csub: 20e-15,
    },
    Spiral {
        ls: 1e-9,
        rs: 1.0,
        cs: 10e-15,
        cox: 60e-15,
        rsub: 100.0,
        csub: 10e-15,
    },
    Spiral {
        ls: 5e-9,
        rs: 4.0,
        cs: 30e-15,
        cox: 100e-15,
        rsub: 1000.0,
        csub: 30e-15,
    },
];

#[test]
fn spiral_inductors_match_a_hundred_point_sweep() {
    let (lo, hi) = (0.5e9, 40e9);
    let output = uniform(lo, hi, 100);
    for (n, spiral) in SPIRALS.iter().enumerate() {
        let model = |f| spiral.s(f);
        let result = run(AdaptiveConfig::new(lo, hi, vec![50.0; 2]), &output, model);
        let d = &result.diagnostics;
        let error = max_relative_error(&result, model);
        let (q, srf) = reference_figures(lo, hi, model);
        let figures = d.figures.unwrap();
        println!(
            "spiral {n}: {} solves, error {error:e}, reference {q:?} {srf:?}, got {figures:?}",
            d.evaluations
        );
        assert_eq!(d.status, Status::Converged);
        assert!(d.evaluations <= 35);
        assert!(error < 5e-4);
        let (q, f_q) = q;
        assert!((8.0..=25.0).contains(&q), "Q_max {q}");
        let (got_q, got_f) = figures.q_max.unwrap();
        assert!(close(got_q, q) && close(got_f, f_q));
        assert!(close(figures.srf_hz.unwrap(), srf));
        assert!(!figures.boundary_limited_peak);
    }
}

#[test]
fn coupled_cavities_match_a_hundred_point_sweep() {
    let (lo, hi) = (8e9, 12e9);
    let output = uniform(lo, hi, 100);
    for couplings in [&[0.9_f64][..], &[0.8, 0.8], &[0.85, 0.65, 0.85]] {
        let model = |f| cavities(couplings, f);
        let result = run(AdaptiveConfig::new(lo, hi, vec![50.0; 2]), &output, model);
        let d = &result.diagnostics;
        let error = max_relative_error(&result, model);
        println!(
            "{} cavities: {} solves, error {error:e}",
            couplings.len() + 1,
            d.evaluations
        );
        assert_eq!(d.status, Status::Converged);
        assert!(d.evaluations <= 35);
        assert!(error < 5e-4);
        let (q, srf) = reference_figures(lo, hi, model);
        let figures = d.figures.unwrap();
        let (q, f_q) = q;
        let (got_q, got_f) = figures.q_max.unwrap();
        assert!(close(got_q, q) && close(got_f, f_q));
        assert!(close(figures.srf_hz.unwrap(), srf));
    }
}

#[test]
fn flags_a_peak_cut_off_by_the_upper_edge() {
    let spiral = SPIRALS[0];
    let model = |f| spiral.s(f);
    let (q, _) = reference_figures(0.5e9, 40e9, model);
    let f_q = q.1;
    for (hi, limited) in [(0.6 * f_q, true), (1.5 * f_q, false)] {
        let config = AdaptiveConfig::new(0.5e9, hi, vec![50.0; 2]);
        let result = run(config, &[0.5e9, hi], model);
        let figures = result.diagnostics.figures.unwrap();
        assert_eq!(figures.boundary_limited_peak, limited, "f_max {hi}");
        assert_eq!(
            result.to_json()["figures"]["boundary_limited_peak"],
            limited
        );
    }
}

fn planner_run(
    order: impl Fn(&mut Vec<NetworkPoint>),
    one_by_one: bool,
) -> (Vec<Vec<f64>>, String) {
    let spiral = SPIRALS[1];
    let mut config = AdaptiveConfig::new(0.5e9, 40e9, vec![50.0; 2]);
    config.batch_size = 4;
    let mut planner = AdaptiveSweepPlanner::new(config).unwrap();
    let mut rounds = Vec::new();
    loop {
        let batch = planner.next_frequencies();
        if batch.is_empty() {
            break;
        }
        rounds.push(batch.clone());
        let mut points: Vec<_> = batch
            .into_iter()
            .map(|frequency_hz| NetworkPoint {
                frequency_hz,
                s: spiral.s(frequency_hz),
            })
            .collect();
        order(&mut points);
        if one_by_one {
            for point in points {
                planner.record_samples(&[point]).unwrap();
                // A saved and restored planner carries on unchanged, part way
                // through a round too.
                let text = planner.to_json().to_string();
                planner =
                    AdaptiveSweepPlanner::from_json(&serde_json::from_str(&text).unwrap()).unwrap();
                assert_eq!(planner.to_json().to_string(), text);
            }
        } else {
            planner.record_samples(&points).unwrap();
        }
    }
    let output = uniform(0.5e9, 40e9, 100);
    let result = planner.finish(&output).unwrap();
    (rounds, result.to_json().to_string())
}

#[test]
fn the_plan_does_not_depend_on_completion_order() {
    let forward = planner_run(|_| {}, false);
    assert!(forward.0.len() > 1);
    assert_eq!(forward, planner_run(|p| p.reverse(), false));
    assert_eq!(forward, planner_run(|p| p.rotate_left(1), true));
}

#[test]
fn limits_end_the_sweep_unconverged() {
    let spiral = SPIRALS[0];
    let model = |f| spiral.s(f);
    let output = uniform(0.5e9, 40e9, 20);
    for (evaluations, rounds, status) in [
        (4, 30, Status::EvaluationLimit),
        (10, 30, Status::EvaluationLimit),
        (100, 1, Status::RoundLimit),
        (100, 2, Status::RoundLimit),
    ] {
        let mut config = AdaptiveConfig::new(0.5e9, 40e9, vec![50.0; 2]);
        config.max_evaluations = evaluations;
        config.max_rounds = rounds;
        // `run` panics on a request beyond the budget.
        let result = run(config, &output, model);
        let d = &result.diagnostics;
        assert_eq!(d.status, status);
        assert!(d.evaluations <= evaluations && d.rounds <= rounds);
        assert_eq!(result.to_json()["converged"], false);
    }
}

#[test]
fn reports_non_passive_samples_and_stays_finite() {
    // A resonance with gain: |S11| and |S21| exceed 1 near 5 GHz.
    let model = |f: f64| {
        let peak = C::new(0.0, 0.3e9) / C::new(f - 5e9, -0.2e9);
        ComplexMatrix::from_row_slice(2, 2, &[peak * 0.9, peak, peak, peak * 0.9])
    };
    let output = uniform(1e9, 10e9, 200);
    let mut config = AdaptiveConfig::new(1e9, 10e9, vec![50.0; 2]);
    config.max_diagnostics = 1;
    let result = run(config, &output, model);
    let d = &result.diagnostics;
    assert!(d.sample_passivity.violating_samples > 0);
    assert!(d.interpolated_passivity.max_sigma.unwrap().0 > 1.0);
    assert!(d.interpolated_passivity.intervals.len() <= 1);
    let matrices = result.interpolated.matrices();
    assert!(matrices
        .iter()
        .all(|m| m.iter().all(|v| v.re.is_finite() && v.im.is_finite())));
    let json = result.to_json();
    assert_eq!(json["sample_passivity"]["passive"], false);
    assert_eq!(json["sample_frequencies_hz"].as_array().unwrap().len(), 1);
    assert_eq!(json["total_sample_frequencies"], d.evaluations);
}

#[test]
fn an_unstable_pole_falls_back_to_straight_lines() {
    // A sharp pole on the unstable side of the axis, seen only by the seed.
    let model =
        |f: f64| ComplexMatrix::from_element(1, 1, C::new(0.0, 2e7) / C::new(f - 5.3e9, 5e7));
    let output = uniform(1e9, 10e9, 500);
    let mut config = AdaptiveConfig::new(1e9, 10e9, vec![50.0]);
    config.max_evaluations = 9;
    let result = run(config, &output, model);
    let d = &result.diagnostics;
    assert_eq!(d.status, Status::EvaluationLimit);
    assert_eq!(d.total_suspect_intervals, 1);
    assert_eq!(d.suspect_intervals[0].reason, Suspicion::UnstablePole);
    assert!(d.fallback_points > 0);
    assert_eq!(d.max_estimated_error, f64::INFINITY);
    assert_eq!(d.interpolated_passivity.violating_samples, 0);
    assert_eq!(
        result.to_json()["max_estimated_error"],
        serde_json::Value::Null
    );
}

#[test]
fn a_step_in_the_data_gives_finite_passive_output() {
    let model =
        |f: f64| ComplexMatrix::from_element(1, 1, C::from(if f < 4.7e9 { 0.2 } else { 0.8 }));
    let output = uniform(1e9, 10e9, 500);
    let mut config = AdaptiveConfig::new(1e9, 10e9, vec![50.0]);
    config.max_evaluations = 30;
    let result = run(config, &output, model);
    let d = &result.diagnostics;
    println!(
        "step: {:?} after {}, {} suspect, {} fallback, error {:e}",
        d.status,
        d.evaluations,
        d.total_suspect_intervals,
        d.fallback_points,
        d.max_estimated_error
    );
    assert_ne!(d.status, Status::Converged);
    assert_eq!(d.interpolated_passivity.violating_samples, 0);
    assert!(result
        .interpolated
        .matrices()
        .iter()
        .all(|m| m[(0, 0)].re.is_finite() && m[(0, 0)].im.is_finite()));
}

#[test]
fn rejects_bad_configurations_and_samples() {
    let config = AdaptiveConfig::new(1e9, 1e9, vec![50.0]);
    assert!(matches!(
        AdaptiveSweepPlanner::new(config),
        Err(AdaptiveError::Config(_))
    ));
    let mut planner = AdaptiveSweepPlanner::new(AdaptiveConfig::new(1e9, 2e9, vec![50.0])).unwrap();
    let point = |frequency_hz, value| NetworkPoint {
        frequency_hz,
        s: ComplexMatrix::from_element(1, 1, C::from(value)),
    };
    assert_eq!(
        planner.finish(&[1.5e9]).unwrap_err(),
        AdaptiveError::TooFewSamples
    );
    assert_eq!(
        planner.finish(&[3e9]).unwrap_err(),
        AdaptiveError::OutputGrid
    );
    let outstanding = planner.next_frequencies();
    for bad in [
        vec![point(1.01e9, 0.0)],
        vec![point(1e9, 0.0), point(1e9, 0.0)],
        vec![point(1e9, 0.0), point(2e9, f64::NAN)],
    ] {
        assert!(planner.record_samples(&bad).is_err());
        assert_eq!(planner.next_frequencies(), outstanding);
    }
}

/// A one-port from a function of the frequency in GHz.
fn one_port(s11: impl Fn(f64) -> C) -> impl Fn(f64) -> ComplexMatrix {
    move |f| ComplexMatrix::from_element(1, 1, s11(f / 1e9))
}

#[test]
fn gain_between_passive_samples_is_not_interpolated() {
    // Passive everywhere, with a plateau at exactly σmax = 1 that no seed
    // sample sees. A fit of the parabola overshoots it, and the coupling is
    // small beside the pivots.
    let c = 2.5e-7_f64;
    let model = |f: f64| {
        let x = f / 1e9 - 5.5;
        let d = C::from((1.0 - c).min(1.000_000_01 - 0.01 * x * x));
        ComplexMatrix::from_row_slice(2, 2, &[d, C::from(c), C::from(c), d])
    };
    let mut config = AdaptiveConfig::new(1e9, 9e9, vec![50.0; 2]);
    config.q_mode = None;
    let result = run(config, &[1e9, 5.5e9, 9e9], model);
    let d = &result.diagnostics;
    assert_eq!(d.sample_passivity.violating_samples, 0);
    assert_eq!(d.interpolated_passivity.violating_samples, 0);
}

#[test]
fn a_missed_q_prediction_does_not_converge() {
    // S11 barely moves, but Q falls below the fit of the seed by 8e-3.
    let model = one_port(|f| C::new(-1.0 + 1e-9 + 8e-12 * (PI * f).sin().powi(2), 1e-8));
    let mut planner = AdaptiveSweepPlanner::new(AdaptiveConfig::new(1e9, 9e9, vec![50.0])).unwrap();
    for _ in 0..2 {
        let points: Vec<_> = planner
            .next_frequencies()
            .into_iter()
            .map(|frequency_hz| NetworkPoint {
                frequency_hz,
                s: model(frequency_hz),
            })
            .collect();
        planner.record_samples(&points).unwrap();
    }
    assert_eq!(planner.status(), Status::InProgress);
}

#[test]
fn a_peak_just_below_the_upper_edge_is_not_boundary_limited() {
    let model = one_port(|f| {
        let z = C::new(50.0, 10.0 - (f - 1.9997).powi(2));
        (z - 50.0) / (z + 50.0)
    });
    let config = AdaptiveConfig::new(1e9, 2e9, vec![50.0]);
    let result = run(config, &[1e9, 2e9], model);
    let figures = result.diagnostics.figures.unwrap();
    assert!(close(figures.q_max.unwrap().1, 1.9997e9));
    assert!(!figures.boundary_limited_peak);
}

#[test]
fn finish_rejects_a_partly_recorded_round() {
    let mut planner = AdaptiveSweepPlanner::new(AdaptiveConfig::new(1e9, 9e9, vec![50.0])).unwrap();
    let point = |frequency_hz, value| NetworkPoint {
        frequency_hz,
        s: ComplexMatrix::from_element(1, 1, C::from(value)),
    };
    let seed: Vec<_> = planner
        .next_frequencies()
        .into_iter()
        .map(|f| point(f, 0.0))
        .collect();
    planner.record_samples(&seed).unwrap();
    assert!(planner.finish(&[1.5e9]).is_ok());
    let next = planner.next_frequencies();
    assert!(next.len() > 1);
    planner.record_samples(&[point(next[0], 1.2)]).unwrap();
    assert_eq!(
        planner.finish(&[next[0]]).unwrap_err(),
        AdaptiveError::PartialRound
    );
}
