//! Lumped de-embedding of analytically known fixtures, and its errors.

mod common;
#[path = "common/deembed_fixture.rs"]
mod deembed_fixture;

use common::{c, real};
use deembed_fixture::{dut_y, fixtures, series_ohm, Fixture, FREQUENCIES, REFERENCES, SUBSTRATE_F};
use sparam::deembed::{
    deembed_open, deembed_open_short, deembed_short, deembed_short_open, DeembedError, Input,
    Operand,
};
use sparam::network::{y_to_z, Complex, ComplexMatrix, ConversionStep, Network, NetworkError};
use std::f64::consts::TAU;

fn run(f: &Fixture) -> Result<Network, DeembedError> {
    let open = || f.open.as_ref().unwrap();
    let short = || f.short.as_ref().unwrap();
    match f.method {
        "open" => deembed_open(&f.measured, open()),
        "short" => deembed_short(&f.measured, short()),
        "open-short" => deembed_open_short(&f.measured, open(), short()),
        "short-open" => deembed_short_open(&f.measured, short(), open()),
        other => panic!("unknown method {other}"),
    }
}

fn assert_relative(actual: Complex<f64>, expected: Complex<f64>, what: &str) {
    let error = (actual - expected).norm() / expected.norm();
    assert!(error <= 1e-10, "{what}: relative error {error:e}");
}

/// Y, Z and the three Π branches of a corrected network against the circuit.
fn assert_recovered(actual: &Network, what: &str) {
    assert_eq!(actual.frequencies(), FREQUENCIES);
    assert_eq!(actual.reference_impedances(), REFERENCES);
    let y = actual.to_admittance().unwrap();
    let z = actual.to_impedance().unwrap();
    for (i, &f) in FREQUENCIES.iter().enumerate() {
        let (y, z) = (&y.matrices()[i], &z.matrices()[i]);
        let expected_y = dut_y(f);
        let expected_z = y_to_z(&expected_y).unwrap();
        let what = format!("{what} at {f} Hz");
        for entry in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            assert_relative(y[entry], expected_y[entry], &what);
            assert_relative(z[entry], expected_z[entry], &what);
        }
        let substrate = c(0.0, TAU * f * SUBSTRATE_F);
        assert_relative(y[(0, 0)] + y[(0, 1)], substrate, &what);
        assert_relative(y[(1, 1)] + y[(1, 0)], substrate, &what);
        assert_relative(-y[(0, 1)].inv(), series_ohm(f), &what);
        assert_relative(-y[(1, 0)].inv(), series_ohm(f), &what);
    }
}

#[test]
fn every_method_recovers_its_fixture() {
    for fixture in fixtures() {
        assert_recovered(&run(&fixture).unwrap(), fixture.method);
    }
}

#[test]
fn standards_keep_their_own_references() {
    for mut fixture in fixtures() {
        for (standard, references) in [
            (&mut fixture.open, [25.0, 110.0]),
            (&mut fixture.short, [90.0, 33.0]),
        ] {
            if let Some(standard) = standard {
                *standard = standard.renormalize(&references).unwrap();
            }
        }
        assert_recovered(&run(&fixture).unwrap(), fixture.method);
    }
}

fn uniform(ports: usize, frequencies: &[f64], s: ComplexMatrix) -> Network {
    let matrices = vec![s; frequencies.len()];
    Network::new(frequencies.to_vec(), vec![50.0; ports], matrices).unwrap()
}

fn diagonal(ports: usize, value: f64) -> ComplexMatrix {
    ComplexMatrix::from_diagonal_element(ports, ports, real(value))
}

#[test]
fn every_input_must_be_a_two_port_on_the_same_grid() {
    let good = uniform(2, &[1e9, 2e9], diagonal(2, 0.2));
    for ports in [1, 3] {
        let bad = uniform(ports, &[1e9, 2e9], diagonal(ports, 0.2));
        let error = |input| {
            Err(DeembedError::PortCount {
                input,
                actual: ports,
            })
        };
        assert_eq!(deembed_open(&bad, &good), error(Input::Measurement));
        assert_eq!(deembed_short(&good, &bad), error(Input::Short));
        assert_eq!(deembed_open_short(&good, &bad, &good), error(Input::Open));
        assert_eq!(deembed_short_open(&good, &bad, &good), error(Input::Short));
    }
    for (frequencies, sample) in [(&[1e9, 3e9][..], 1), (&[1e9], 1), (&[1.5e9, 2e9], 0)] {
        let bad = uniform(2, frequencies, diagonal(2, 0.2));
        let error = |input| Err(DeembedError::FrequencyGrid { input, sample });
        assert_eq!(deembed_open(&good, &bad), error(Input::Open));
        assert_eq!(deembed_short(&good, &bad), error(Input::Short));
        assert_eq!(deembed_open_short(&good, &good, &bad), error(Input::Short));
        assert_eq!(deembed_short_open(&good, &good, &bad), error(Input::Open));
    }
}

/// A network with `first` at sample 0 and `second` at sample 1.
fn two_samples(first: f64, second: f64) -> Network {
    let matrices = vec![diagonal(2, first), diagonal(2, second)];
    Network::new(vec![1e9, 2e9], vec![50.0; 2], matrices).unwrap()
}

#[track_caller]
fn assert_singular(result: Result<Network, DeembedError>, operand: Operand, step: ConversionStep) {
    let error = result.unwrap_err();
    assert_eq!(
        error,
        DeembedError::Conversion {
            operand,
            sample: 1,
            source: NetworkError::Singular { step, sample: None },
        }
    );
    assert!(error.to_string().contains("frequency sample 1"), "{error}");
}

#[test]
fn singular_steps_name_the_operand_and_sample() {
    let a = two_samples(0.2, 0.2);
    let b = two_samples(0.4, 0.4);
    // Equal to `a` at the second sample only.
    let like_a = two_samples(0.6, 0.2);
    assert_singular(
        deembed_open(&a, &two_samples(0.0, -1.0)),
        Operand::Input(Input::Open),
        ConversionStep::ScatteringToAdmittance,
    );
    assert_singular(
        deembed_short(&two_samples(0.0, 1.0), &a),
        Operand::Input(Input::Measurement),
        ConversionStep::ScatteringToImpedance,
    );
    assert_singular(
        deembed_open_short(&a, &like_a, &b),
        Operand::CorrectedMeasurement,
        ConversionStep::AdmittanceToImpedance,
    );
    assert_singular(
        deembed_open_short(&b, &like_a, &a),
        Operand::CorrectedShort,
        ConversionStep::AdmittanceToImpedance,
    );
    assert_singular(
        deembed_short_open(&a, &like_a, &b),
        Operand::CorrectedMeasurement,
        ConversionStep::ImpedanceToAdmittance,
    );
    assert_singular(
        deembed_short_open(&b, &like_a, &a),
        Operand::CorrectedOpen,
        ConversionStep::ImpedanceToAdmittance,
    );
    // An ideal open less a matched 50 Ω load is −1/50 S at each port, which has
    // no S parameters at 50 Ω.
    assert_singular(
        deembed_open(&two_samples(0.2, 1.0), &two_samples(0.4, 0.0)),
        Operand::Dut,
        ConversionStep::AdmittanceToScattering,
    );
}
