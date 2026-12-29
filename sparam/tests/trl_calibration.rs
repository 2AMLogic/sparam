//! TRL fixture removal in the physical planes of analytically known DUTs.
mod common;
#[path = "common/trl_fixture.rs"]
mod trl_fixture;

use common::{c, from_rows, max_abs_error, real};
use sparam::network::{Complex, ComplexMatrix, Network};
use sparam::touchstone::read_file;
use sparam::trl::{TrlCalibration, TrlError};
use std::f64::consts::{PI, TAU};
use trl_fixture::{
    gamma, ideal_line, reciprocal_dut, reference, standard, Fixtures, LINE_Z, REFLECT_HINT,
    VELOCITY,
};

fn assert_recovered(actual: &Network, expected: &Network) {
    assert_eq!(actual.frequencies(), expected.frequencies());
    assert_eq!(
        actual.reference_impedances(),
        expected.reference_impedances()
    );
    for (i, (a, b)) in actual
        .matrices()
        .iter()
        .zip(expected.matrices())
        .enumerate()
    {
        let error = max_abs_error(a, b);
        assert!(error < 1e-11, "sample {i}, max S error {error:e}");
    }
}

// The simple velocity estimate differs from the true one, and the reflect
// hint specifies only a half-plane. Neither supplies the expected response.
fn check_kit(dut: &Network, thru_len: f64, lengths: &[f64], hint: Complex<f64>) -> TrlCalibration {
    let axis = dut.frequencies();
    let fixture = Fixtures::new(axis);
    let thru = fixture.line(thru_len);
    let lines: Vec<_> = lengths.iter().map(|&l| fixture.line(l)).collect();
    let standards: Vec<_> = lines
        .iter()
        .zip(lengths)
        .map(|(net, &l)| standard(net, l))
        .collect();
    let cal = TrlCalibration::solve(
        standard(&thru, thru_len),
        &fixture.reflect(hint),
        &standards,
        VELOCITY * 1.003,
        reference(hint),
    )
    .unwrap();
    assert_eq!(cal.frequencies(), axis);
    for (i, &f) in axis.iter().enumerate() {
        let sample = cal.sample(i).unwrap();
        let expected = gamma(f);
        let g = sample.gamma.unwrap();
        assert!((g.re - expected.re).abs() < 1e-10, "α at {f} Hz: {g}");
        assert!((g.im - expected.im).abs() < 1e-10, "β at {f} Hz: {g}");
        let margin = lengths
            .iter()
            .map(|&l| (expected.im * (l - thru_len)).sin().abs())
            .fold(0.0, f64::max);
        assert!((sample.phase_margin - margin).abs() < 1e-12);
    }
    assert_eq!(cal.sample(axis.len()), None);
    let recovered = cal.deembed(&fixture.embed(dut)).unwrap();
    let expected = dut.renormalize(&[LINE_Z; 2]).unwrap();
    assert_recovered(&recovered, &expected);
    assert_recovered(&cal.deembed(&thru).unwrap(), &ideal_line(axis, thru_len));
    cal
}

#[test]
fn nonzero_thru_and_multiple_wraps_for_both_reflect_roots() {
    let delta = 0.035;
    let axis: Vec<_> = (0..18)
        .map(|i| (0.30 + i as f64 * 0.5) * VELOCITY / (2.0 * delta))
        .collect();
    let dut = reciprocal_dut(&axis);
    for hint in [REFLECT_HINT, real(1.0), c(0.0, 1.0)] {
        check_kit(&dut, 0.012, &[0.012 + delta], hint);
        check_kit(&dut, 0.012, &[0.012 + delta, 0.064, 0.007], hint);
    }
}

#[test]
fn amplifier_through_asymmetric_boxes_with_one_or_several_lines() {
    let dut = read_file("tests/fixtures/touchstone_v1/amplifier.s2p", None)
        .unwrap()
        .network;
    for lengths in [&[0.30][..], &[0.30, 0.45]] {
        check_kit(&dut, 0.0, lengths, REFLECT_HINT);
    }
}

#[test]
fn multiline_spans_a_half_wave_and_all_pairs_singular_is_an_error() {
    let l = 0.041;
    let axis = [0.51, 0.9, 1.0, 1.1, 1.49].map(|n| n * VELOCITY / (2.0 * l));
    check_kit(&reciprocal_dut(&axis), 0.0, &[l, 1.5 * l], REFLECT_HINT);
    let fixture = Fixtures::new(&axis);
    let thru = fixture.line(0.0);
    let refl = fixture.reflect(REFLECT_HINT);
    let (line, twice) = (fixture.line(l), fixture.line(2.0 * l));
    for lines in [
        vec![standard(&line, l)],
        vec![standard(&line, l), standard(&twice, 2.0 * l)],
    ] {
        assert_eq!(
            TrlCalibration::solve(
                standard(&thru, 0.0),
                &refl,
                &lines,
                VELOCITY,
                reference(REFLECT_HINT)
            )
            .unwrap_err(),
            TrlError::LinePhase { sample: 2 }
        );
    }
}

#[test]
fn length_free_calibration_deembeds_a_blocked_forward_path_and_other_references() {
    let axis = [1e9, 2.1e9, 3.2e9];
    let fixture = Fixtures::new(&axis);
    let line = fixture.line(0.03).renormalize(&[59.0, 65.0]).unwrap();
    let cal = TrlCalibration::unknown_line(
        &fixture.line(0.0),
        &fixture.reflect(REFLECT_HINT),
        &line,
        &axis.map(|f| 1.02 * TAU * f * 0.03 / VELOCITY),
        reference(REFLECT_HINT),
    )
    .unwrap();
    assert_eq!(cal.sample(0).unwrap().gamma, None);
    let expected = Network::new(
        axis.to_vec(),
        vec![LINE_Z; 2],
        vec![from_rows(&[[c(0.3, -0.4), c(-0.1, 0.7)], [real(0.0), c(0.0, 0.8)]]); 3],
    )
    .unwrap();
    let measured = fixture.embed(&expected).renormalize(&[83.0, 37.0]).unwrap();
    assert_recovered(&cal.deembed(&measured).unwrap(), &expected);
}

#[test]
fn multiline_combines_redundant_measurements() {
    // Perturb just the optical length of the second line. Independent line
    // log errors with a shared thru give the slope of the centered fit.
    let axis = [1.0e9];
    let fixture = Fixtures::new(&axis);
    let thru = fixture.line(0.0);
    let reflect = fixture.reflect(REFLECT_HINT);
    let (a, b, offset) = (0.05, 0.073, 2e-6);
    let (line_a, line_b) = (fixture.line(a), fixture.line(b + offset));
    let cal = TrlCalibration::solve(
        standard(&thru, 0.0),
        &reflect,
        &[standard(&line_a, a), standard(&line_b, b)],
        VELOCITY,
        reference(REFLECT_HINT),
    )
    .unwrap();
    let mean = (a + b) / 3.0;
    let variance = mean.powi(2) + (a - mean).powi(2) + (b - mean).powi(2);
    let expected = gamma(axis[0]) * (1.0 + (b - mean) * offset / variance);
    assert!((cal.sample(0).unwrap().gamma.unwrap() - expected).norm() < 1e-11);
}

#[test]
fn resolved_phase_with_very_different_eigenvalue_magnitudes() {
    // Matched wave ports preserve the tiny forward wave, even when the ratio
    // of the two transfer eigenvalues is below machine epsilon.
    let axis = [1e9];
    let net = |s| Network::new(axis.to_vec(), vec![LINE_Z; 2], vec![s]).unwrap();
    let line = |p| net(from_rows(&[[real(0.0), p], [p, real(0.0)]]));
    let length = 0.05;
    let expected = c(400.0, TAU * axis[0] / VELOCITY);
    let thru = line(real(1.0));
    let lossy = line((-expected * length).exp());
    let open = net(ComplexMatrix::identity(2, 2));
    let cal = TrlCalibration::solve(
        standard(&thru, 0.0),
        &open,
        &[standard(&lossy, length)],
        VELOCITY,
        reference(real(1.0)),
    )
    .unwrap();
    assert!((cal.sample(0).unwrap().gamma.unwrap() - expected).norm() < 1e-11);
    let dut = reciprocal_dut(&axis);
    assert_recovered(&cal.deembed(&dut).unwrap(), &dut);
}

#[test]
fn redundant_line_reflections_contribute_to_fixture_removal() {
    // Lossless lines at 0°, 45°, 90° and 135° give orthogonal forward and
    // reverse columns with equal weights. Add ε of S11 only to the 45° line.
    // Projecting its transfer off-diagonal ε exp(jπ/4) onto the two columns
    // adds iε/4 in P and ε/4 in Q. The 90° pair alone sees no such error.
    let f = 1e9;
    let epsilon = 0.002;
    let net = |s| Network::new(vec![f], vec![LINE_Z; 2], vec![s]).unwrap();
    let line = |angle: f64, reflection| {
        let p = Complex::from_polar(1.0, -angle);
        net(from_rows(&[[real(reflection), p], [p, real(0.0)]]))
    };
    let thru = line(0.0, 0.0);
    let quarter = line(PI / 2.0, 0.0);
    let short = line(PI / 4.0, epsilon);
    let long = line(3.0 * PI / 4.0, 0.0);
    let open = net(ComplexMatrix::identity(2, 2));
    let lambda = VELOCITY / f;
    let cal = TrlCalibration::solve(
        standard(&thru, 0.0),
        &open,
        &[
            standard(&quarter, lambda / 4.0),
            standard(&short, lambda / 8.0),
            standard(&long, 3.0 * lambda / 8.0),
        ],
        VELOCITY,
        reference(real(1.0)),
    )
    .unwrap();
    // For an ideal open the reflect fixes k² = (1 − ε/4)(1 + iε/4).
    // Removing the estimated left fixture from a match then gives −ε/(4k).
    let match_dut = net(ComplexMatrix::zeros(2, 2));
    let s11 = cal.deembed(&match_dut).unwrap().matrices()[0][(0, 0)];
    let shift = epsilon / 4.0;
    let k = (real(1.0 - shift) * c(1.0, shift)).sqrt();
    assert!((s11 + real(shift) / k).norm() < 1e-12);
}

#[test]
fn malformed_standards_and_incompatible_duts_return_typed_errors() {
    let fixture = Fixtures::new(&[1.0e9]);
    let thru = fixture.line(0.0);
    let line = fixture.line(0.05);
    let refl = fixture.reflect(REFLECT_HINT);
    let reference = reference(REFLECT_HINT);
    let one_port = Network::new(vec![1.0e9], vec![50.0], vec![ComplexMatrix::zeros(1, 1)]).unwrap();
    let other_grid = reciprocal_dut(&[1.001e9]);
    let run = |r: &Network, measured: &Network, length| {
        TrlCalibration::solve(
            standard(&thru, 0.0),
            r,
            &[standard(measured, length)],
            VELOCITY,
            reference,
        )
    };
    assert_eq!(
        run(&refl, &one_port, 0.05).unwrap_err(),
        TrlError::PortCount { actual: 1 }
    );
    assert_eq!(
        run(&other_grid, &line, 0.05).unwrap_err(),
        TrlError::FrequencyGrid
    );
    assert_eq!(run(&refl, &line, f64::NAN).unwrap_err(), TrlError::Geometry);
    assert_eq!(
        run(&refl, &refl, 0.05).unwrap_err(),
        TrlError::Transmission { sample: 0 }
    );
    let matched = Network::new(
        vec![1.0e9],
        vec![LINE_Z; 2],
        vec![ComplexMatrix::zeros(2, 2)],
    )
    .unwrap();
    assert_eq!(
        run(&fixture.embed(&matched), &line, 0.05).unwrap_err(),
        TrlError::Reflect { sample: 0 }
    );
    assert_eq!(
        TrlCalibration::unknown_line(&thru, &refl, &line, &[PI, PI], reference).unwrap_err(),
        TrlError::PhaseEstimate
    );
    assert_eq!(
        TrlCalibration::unknown_line(&thru, &refl, &line, &[0.0], reference).unwrap_err(),
        TrlError::Direction { sample: 0 }
    );
    let cal = run(&refl, &line, 0.05).unwrap();
    assert_eq!(
        cal.deembed(&one_port).unwrap_err(),
        TrlError::PortCount { actual: 1 }
    );
    assert_eq!(
        cal.deembed(&other_grid).unwrap_err(),
        TrlError::FrequencyGrid
    );
}

// Weakly transmitting fixture boxes (|S21| = |S12| = t) with large mismatch.
// The line response is a small part of each measured reflection, which makes
// rounding errors in the transfer matrices large.
struct WeakFixtures {
    left: Network,
    right: Network,
}

impl WeakFixtures {
    fn new(t: f64) -> Self {
        let net = |refs: [f64; 2], a, b| {
            let s = from_rows(&[[a, real(t)], [real(t), b]]);
            Network::new(vec![1e9], refs.to_vec(), vec![s]).unwrap()
        };
        Self {
            left: net([LINE_Z; 2], c(-0.28, 0.21), c(0.31, 0.13)),
            right: net([LINE_Z; 2], c(0.46, -0.11), c(-0.35, 0.30)),
        }
    }

    fn embed(&self, network: &Network) -> Network {
        self.left
            .cascade(network)
            .unwrap()
            .cascade(&self.right)
            .unwrap()
    }

    /// A matched line of known real transmission.
    fn line(&self, p: f64) -> Network {
        let s = from_rows(&[[real(0.0), real(p)], [real(p), real(0.0)]]);
        self.embed(&Network::new(vec![1e9], vec![LINE_Z; 2], vec![s]).unwrap())
    }

    fn short(&self) -> Network {
        let s = from_rows(&[[real(-1.0), real(0.0)], [real(0.0), real(-1.0)]]);
        self.embed(&Network::new(vec![1e9], vec![LINE_Z; 2], vec![s]).unwrap())
    }
}

fn db(loss: f64) -> f64 {
    10f64.powf(-loss / 20.0)
}

#[test]
fn exact_half_wave_behind_weak_fixtures_is_an_error() {
    // 100 mm at 1 GHz and 2e8 m/s is exactly a half-wave.
    for t in [0.3, 0.1, 0.03, 0.01, 0.003] {
        for loss in [0.5, 3.0, 10.0] {
            let fixture = WeakFixtures::new(t);
            let thru = fixture.line(1.0);
            let line = fixture.line(-db(loss));
            let result = TrlCalibration::solve(
                standard(&thru, 0.0),
                &fixture.short(),
                &[standard(&line, 0.1)],
                VELOCITY,
                reference(REFLECT_HINT),
            );
            assert_eq!(
                result.map(|cal| cal.sample(0)).unwrap_err(),
                TrlError::LinePhase { sample: 0 },
                "t = {t}, loss = {loss} dB"
            );
        }
    }
}

#[test]
fn attenuated_redundant_line_does_not_spoil_multiline() {
    // 50 mm is a quarter-wave (4 dB); 500 mm is five half-waves (40 dB).
    let fixture = WeakFixtures::new(0.1);
    let thru = fixture.line(1.0);
    let p = Complex::from_polar(db(4.0), -PI / 2.0);
    let short_line = fixture.embed(
        &Network::new(
            vec![1e9],
            vec![LINE_Z; 2],
            vec![from_rows(&[[real(0.0), p], [p, real(0.0)]])],
        )
        .unwrap(),
    );
    let long_line = fixture.line(-db(40.0));
    let dut = reciprocal_dut(&[1e9]);
    for lines in [
        vec![standard(&short_line, 0.05)],
        vec![standard(&short_line, 0.05), standard(&long_line, 0.5)],
    ] {
        let cal = TrlCalibration::solve(
            standard(&thru, 0.0),
            &fixture.short(),
            &lines,
            VELOCITY,
            reference(REFLECT_HINT),
        )
        .unwrap();
        assert_recovered(&cal.deembed(&fixture.embed(&dut)).unwrap(), &dut);
    }
}

#[test]
fn reflect_transmission_entries_do_not_affect_the_calibration() {
    let fixture = Fixtures::new(&[1e9]);
    let thru = fixture.line(0.0);
    let line = fixture.line(0.05);
    let reflect = fixture
        .reflect(REFLECT_HINT)
        .renormalize(&[83.0, 37.0])
        .unwrap();
    let dut = reciprocal_dut(&[1e9]);
    for leak in [real(0.0), real(0.001), c(0.5, -0.4)] {
        let mut s = reflect.matrices()[0].clone();
        s[(0, 1)] = leak;
        s[(1, 0)] = leak;
        let leaky = Network::new(vec![1e9], vec![83.0, 37.0], vec![s]).unwrap();
        let cal = TrlCalibration::solve(
            standard(&thru, 0.0),
            &leaky,
            &[standard(&line, 0.05)],
            VELOCITY,
            reference(REFLECT_HINT),
        )
        .unwrap();
        assert_recovered(&cal.deembed(&fixture.embed(&dut)).unwrap(), &dut);
    }
}
