//! Invalid inputs and singular conversions for `sparam::network`.

mod common;

use common::{assert_close, c, from_rows, real, TOLERANCE};
use sparam::network::{
    self, Complex, ComplexMatrix, ConversionStep, Network, NetworkError, YParameters, ZParameters,
};

const FREQUENCIES: [f64; 2] = [1.0e9, 2.0e9];
const REFERENCES: [f64; 2] = [50.0, 75.0];

fn one_port(value: Complex<f64>) -> Vec<ComplexMatrix> {
    vec![from_rows(&[[value]]); FREQUENCIES.len()]
}

fn diagonal(values: [Complex<f64>; 2]) -> Vec<ComplexMatrix> {
    let matrix = ComplexMatrix::from_fn(2, 2, |row, column| {
        if row == column {
            values[row]
        } else {
            real(0.0)
        }
    });
    vec![matrix; FREQUENCIES.len()]
}

fn minus_identity() -> ComplexMatrix {
    ComplexMatrix::identity(2, 2).scale(-1.0)
}

fn make_network(references: &[f64], matrices: Vec<ComplexMatrix>) -> Network {
    Network::new(FREQUENCIES.to_vec(), references.to_vec(), matrices).unwrap()
}

#[test]
fn construction_rejects_mismatched_and_empty_samples() {
    let error = Network::new(
        FREQUENCIES.to_vec(),
        vec![50.0],
        vec![ComplexMatrix::identity(1, 1)],
    )
    .unwrap_err();
    assert_eq!(
        error,
        NetworkError::SampleCount {
            frequencies: 2,
            matrices: 1
        }
    );

    let empty: Vec<ComplexMatrix> = Vec::new();
    for error in [
        Network::new(vec![], vec![50.0], empty.clone()).unwrap_err(),
        ZParameters::new(vec![], empty.clone()).unwrap_err(),
        YParameters::new(vec![], empty).unwrap_err(),
    ] {
        assert_eq!(error, NetworkError::NoSamples);
    }
}

#[test]
fn construction_rejects_zero_ports() {
    let empty_ports = vec![ComplexMatrix::zeros(0, 0); FREQUENCIES.len()];
    for error in [
        Network::new(FREQUENCIES.to_vec(), vec![], empty_ports.clone()).unwrap_err(),
        ZParameters::new(FREQUENCIES.to_vec(), empty_ports.clone()).unwrap_err(),
        YParameters::new(FREQUENCIES.to_vec(), empty_ports).unwrap_err(),
    ] {
        assert_eq!(error, NetworkError::NoPorts);
    }
}

#[test]
fn construction_rejects_malformed_matrices() {
    let wide = from_rows(&[[real(1.0), real(0.0)]]);
    for error in [
        Network::new(FREQUENCIES.to_vec(), vec![50.0], vec![wide.clone(); 2]).unwrap_err(),
        ZParameters::new(FREQUENCIES.to_vec(), vec![wide.clone(); 2]).unwrap_err(),
        YParameters::new(FREQUENCIES.to_vec(), vec![wide; 2]).unwrap_err(),
    ] {
        assert_eq!(
            error,
            NetworkError::MatrixShape {
                sample: Some(0),
                expected: 1,
                rows: 1,
                columns: 2
            }
        );
    }

    let grown = vec![ComplexMatrix::identity(1, 1), ComplexMatrix::identity(2, 2)];
    for error in [
        Network::new(FREQUENCIES.to_vec(), vec![50.0], grown.clone()).unwrap_err(),
        ZParameters::new(FREQUENCIES.to_vec(), grown.clone()).unwrap_err(),
        YParameters::new(FREQUENCIES.to_vec(), grown).unwrap_err(),
    ] {
        assert_eq!(
            error,
            NetworkError::MatrixShape {
                sample: Some(1),
                expected: 1,
                rows: 2,
                columns: 2
            }
        );
    }
}

#[test]
fn construction_rejects_invalid_frequencies() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        for error in [
            Network::new(vec![1.0e9, bad], vec![50.0], one_port(real(0.0))).unwrap_err(),
            ZParameters::new(vec![1.0e9, bad], one_port(real(0.0))).unwrap_err(),
            YParameters::new(vec![1.0e9, bad], one_port(real(0.0))).unwrap_err(),
        ] {
            assert!(
                matches!(error, NetworkError::FrequencyValue { sample: 1, value } if value.is_nan() || value == bad),
                "unexpected error {error:?} for frequency {bad}"
            );
        }
    }
    assert!(
        Network::new(vec![0.0], vec![50.0], vec![ComplexMatrix::identity(1, 1)]).is_ok(),
        "a DC sample is a valid frequency"
    );
}

#[test]
fn construction_rejects_non_finite_matrix_entries() {
    for bad in [
        c(f64::NAN, 0.0),
        c(0.0, f64::INFINITY),
        c(f64::NEG_INFINITY, 0.0),
    ] {
        let matrices = vec![
            ComplexMatrix::identity(2, 2),
            from_rows(&[[real(1.0), real(0.0)], [real(0.0), bad]]),
        ];
        for error in [
            Network::new(FREQUENCIES.to_vec(), REFERENCES.to_vec(), matrices.clone()).unwrap_err(),
            ZParameters::new(FREQUENCIES.to_vec(), matrices.clone()).unwrap_err(),
            YParameters::new(FREQUENCIES.to_vec(), matrices).unwrap_err(),
        ] {
            assert!(
                matches!(
                    error,
                    NetworkError::MatrixValue {
                        sample: Some(1),
                        row: 1,
                        column: 1
                    }
                ),
                "unexpected error {error:?}"
            );
        }
    }
}

#[test]
fn construction_rejects_invalid_reference_impedances() {
    let error = Network::new(
        FREQUENCIES.to_vec(),
        vec![50.0],
        vec![ComplexMatrix::identity(2, 2); 2],
    )
    .unwrap_err();
    assert_eq!(
        error,
        NetworkError::ReferenceCount {
            expected: 2,
            actual: 1
        }
    );

    for bad in [0.0, -50.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = Network::new(
            FREQUENCIES.to_vec(),
            vec![50.0, bad],
            vec![ComplexMatrix::identity(2, 2); 2],
        )
        .unwrap_err();
        assert!(
            matches!(error, NetworkError::ReferenceValue { port: 1, value } if value.is_nan() || value == bad),
            "unexpected error {error:?} for reference {bad}"
        );
    }
}

#[test]
fn conversions_reject_invalid_reference_impedances() {
    let impedance =
        ZParameters::new(FREQUENCIES.to_vec(), vec![ComplexMatrix::identity(2, 2); 2]).unwrap();
    let admittance =
        YParameters::new(FREQUENCIES.to_vec(), vec![ComplexMatrix::identity(2, 2); 2]).unwrap();
    let network = make_network(&REFERENCES, vec![ComplexMatrix::identity(2, 2); 2]);
    let short = vec![50.0];

    for error in [
        impedance.to_scattering(&short).unwrap_err(),
        admittance.to_scattering(&short).unwrap_err(),
        network.renormalize(&short).unwrap_err(),
    ] {
        assert_eq!(
            error,
            NetworkError::ReferenceCount {
                expected: 2,
                actual: 1
            }
        );
    }

    let negative = [50.0, -75.0];
    for error in [
        impedance.to_scattering(&negative).unwrap_err(),
        admittance.to_scattering(&negative).unwrap_err(),
        network.renormalize(&negative).unwrap_err(),
    ] {
        assert_eq!(
            error,
            NetworkError::ReferenceValue {
                port: 1,
                value: -75.0
            }
        );
    }
    assert!(matches!(
        network.renormalize(&[50.0, f64::NAN]).unwrap_err(),
        NetworkError::ReferenceValue { port: 1, value } if value.is_nan()
    ));
}

#[test]
fn open_circuits_have_no_impedance_parameters() {
    // S = 1 leaves I = 0 for every excitation: Z is undefined while Y = 0.
    let network = make_network(&[50.0], one_port(real(1.0)));
    assert_eq!(
        network.to_impedance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ScatteringToImpedance,
            sample: Some(0)
        }
    );
    assert_close(
        &network.to_admittance().unwrap().matrices()[0],
        &ComplexMatrix::zeros(1, 1),
        "Y of an open",
    );

    let error = make_network(&REFERENCES, vec![ComplexMatrix::identity(2, 2); 2])
        .to_impedance()
        .unwrap_err();
    assert_eq!(
        error,
        NetworkError::Singular {
            step: ConversionStep::ScatteringToImpedance,
            sample: Some(0)
        }
    );
}

#[test]
fn short_circuits_have_no_admittance_parameters() {
    // S = −1 leaves V = 0 for every excitation: Y is undefined while Z = 0.
    let network = make_network(&[50.0], one_port(real(-1.0)));
    assert_eq!(
        network.to_admittance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ScatteringToAdmittance,
            sample: Some(0)
        }
    );
    assert_close(
        &network.to_impedance().unwrap().matrices()[0],
        &ComplexMatrix::zeros(1, 1),
        "Z of a short",
    );

    let error = make_network(&REFERENCES, diagonal([real(-1.0), real(-1.0)]))
        .to_admittance()
        .unwrap_err();
    assert_eq!(
        error,
        NetworkError::Singular {
            step: ConversionStep::ScatteringToAdmittance,
            sample: Some(0)
        }
    );
}

#[test]
fn singular_conversions_report_the_failing_sample_and_step() {
    let network = Network::new(
        vec![1.0e9, 2.0e9, 3.0e9, 4.0e9],
        vec![50.0],
        vec![
            from_rows(&[[real(0.0)]]),
            from_rows(&[[real(1.0)]]),
            from_rows(&[[real(-1.0)]]),
            from_rows(&[[real(0.5)]]),
        ],
    )
    .unwrap();
    assert_eq!(
        network.to_impedance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ScatteringToImpedance,
            sample: Some(1)
        }
    );
    assert_eq!(
        network.to_admittance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ScatteringToAdmittance,
            sample: Some(2)
        }
    );

    let mixed = make_network(&REFERENCES, diagonal([real(1.0), real(-1.0)]));
    assert_eq!(
        mixed.to_impedance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ScatteringToImpedance,
            sample: Some(0)
        }
    );
    assert_eq!(
        mixed.to_admittance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ScatteringToAdmittance,
            sample: Some(0)
        }
    );
}

#[test]
fn singular_impedance_and_admittance_matrices_are_reported() {
    // Z = 0 is an ideal short at every port: S = −I is still well defined.
    let impedance = ZParameters::new(vec![1.0e9], vec![ComplexMatrix::zeros(2, 2)]).unwrap();
    assert_eq!(
        impedance.to_admittance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ImpedanceToAdmittance,
            sample: Some(0)
        }
    );
    assert_close(
        &impedance.to_scattering(&REFERENCES).unwrap().matrices()[0],
        &minus_identity(),
        "S of a short",
    );

    // Y = 0 is an ideal open at every port: S = I is still well defined.
    let admittance = YParameters::new(vec![1.0e9], vec![ComplexMatrix::zeros(2, 2)]).unwrap();
    assert_eq!(
        admittance.to_impedance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::AdmittanceToImpedance,
            sample: Some(0)
        }
    );
    assert_close(
        &admittance.to_scattering(&REFERENCES).unwrap().matrices()[0],
        &ComplexMatrix::identity(2, 2),
        "S of an open",
    );

    // Rank-deficient without a zero row or column.
    let rank_one = from_rows(&[[real(1.0), real(1.0)], [real(1.0), real(1.0)]]);
    let impedance = ZParameters::new(FREQUENCIES.to_vec(), vec![rank_one; 2]).unwrap();
    assert_eq!(
        impedance.to_admittance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ImpedanceToAdmittance,
            sample: Some(0)
        }
    );
}

#[test]
fn networks_oscillating_against_the_references_have_no_scattering_parameters() {
    // Z = −Z0 makes Z + Z0 singular.
    let impedance = ZParameters::new(FREQUENCIES.to_vec(), one_port(real(-50.0))).unwrap();
    assert_eq!(
        impedance.to_scattering(&[50.0]).unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ImpedanceToScattering,
            sample: Some(0)
        }
    );
    // Y = −1/Z0 makes Y + 1/Z0 singular.
    let admittance = YParameters::new(FREQUENCIES.to_vec(), one_port(real(-0.02))).unwrap();
    assert_eq!(
        admittance.to_scattering(&[50.0]).unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::AdmittanceToScattering,
            sample: Some(0)
        }
    );
}

#[test]
fn renormalization_reports_a_singular_new_reference() {
    // S = −3 at 50 Ω is z = 50·(1 + S)/(1 − S) = −25 Ω, which has no S at 25 Ω.
    let network = make_network(&[50.0], one_port(real(-3.0)));
    assert_eq!(
        network.renormalize(&[25.0]).unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::Renormalization,
            sample: Some(0)
        }
    );
    assert_close(
        &network.renormalize(&[75.0]).unwrap().matrices()[0],
        &from_rows(&[[real(-2.0)]]),
        "S = −3 at 50 Ω renormalized to 75 Ω",
    );
}

#[test]
fn renormalization_keeps_opens_and_shorts() {
    // With S = I (or −I) the impedance matrix does not exist, yet b = ±a in any reference.
    let open = make_network(&REFERENCES, vec![ComplexMatrix::identity(2, 2); 2]);
    let renormalized = open.renormalize(&[75.0, 50.0]).unwrap();
    assert_close(
        &renormalized.matrices()[0],
        &ComplexMatrix::identity(2, 2),
        "an open stays an open",
    );

    let short = make_network(&REFERENCES, diagonal([real(-1.0), real(-1.0)]));
    let renormalized = short.renormalize(&[75.0, 50.0]).unwrap();
    assert_close(
        &renormalized.matrices()[0],
        &minus_identity(),
        "a short stays a short",
    );
}

#[test]
fn free_functions_report_singular_inputs() {
    let identity = ComplexMatrix::identity(2, 2);
    let zeros = ComplexMatrix::zeros(2, 2);
    let step = |step| NetworkError::Singular { step, sample: None };
    assert_eq!(
        network::s_to_z(&identity, &REFERENCES).unwrap_err(),
        step(ConversionStep::ScatteringToImpedance)
    );
    assert_eq!(
        network::s_to_y(&minus_identity(), &REFERENCES).unwrap_err(),
        step(ConversionStep::ScatteringToAdmittance)
    );
    assert_eq!(
        network::z_to_y(&zeros).unwrap_err(),
        step(ConversionStep::ImpedanceToAdmittance)
    );
    assert_eq!(
        network::y_to_z(&zeros).unwrap_err(),
        step(ConversionStep::AdmittanceToImpedance)
    );
    assert_eq!(
        network::z_to_s(&from_rows(&[[real(-50.0)]]), &[50.0]).unwrap_err(),
        step(ConversionStep::ImpedanceToScattering)
    );
    assert_eq!(
        network::y_to_s(&from_rows(&[[real(-0.02)]]), &[50.0]).unwrap_err(),
        step(ConversionStep::AdmittanceToScattering)
    );
    assert_eq!(
        network::renormalize_s(&from_rows(&[[real(-3.0)]]), &[50.0], &[25.0]).unwrap_err(),
        step(ConversionStep::Renormalization)
    );

    // Rank-deficient with floating-point pivots that need not vanish exactly.
    let rank_two = from_rows(&[
        [real(1.0), real(2.0), real(3.0)],
        [real(4.0), real(5.0), real(6.0)],
        [real(7.0), real(8.0), real(9.0)],
    ]);
    assert_eq!(
        network::z_to_y(&rank_two).unwrap_err(),
        step(ConversionStep::ImpedanceToAdmittance)
    );
    let scattered = ComplexMatrix::identity(3, 3) - &rank_two;
    assert_eq!(
        network::s_to_z(&scattered, &[50.0, 75.0, 100.0]).unwrap_err(),
        step(ConversionStep::ScatteringToImpedance)
    );
}

#[test]
fn free_functions_validate_their_inputs() {
    let wide = from_rows(&[[real(0.0), real(0.0)]]);
    assert_eq!(
        network::s_to_z(&wide, &[50.0]).unwrap_err(),
        NetworkError::MatrixShape {
            sample: None,
            expected: 1,
            rows: 1,
            columns: 2
        }
    );
    assert_eq!(
        network::s_to_y(&wide, &[50.0]).unwrap_err(),
        NetworkError::MatrixShape {
            sample: None,
            expected: 1,
            rows: 1,
            columns: 2
        }
    );
    let identity = ComplexMatrix::identity(2, 2);
    for error in [
        network::s_to_z(&identity, &[50.0]).unwrap_err(),
        network::s_to_y(&identity, &[50.0]).unwrap_err(),
        network::z_to_s(&identity, &[50.0]).unwrap_err(),
        network::y_to_s(&identity, &[50.0]).unwrap_err(),
    ] {
        assert_eq!(
            error,
            NetworkError::ReferenceCount {
                expected: 2,
                actual: 1
            }
        );
    }
    for error in [
        network::z_to_s(&identity, &[50.0, 0.0]).unwrap_err(),
        network::y_to_s(&identity, &[50.0, -1.0]).unwrap_err(),
    ] {
        assert!(matches!(
            error,
            NetworkError::ReferenceValue { port: 1, .. }
        ));
    }
    let nan = from_rows(&[[real(1.0), real(0.0)], [c(f64::NAN, 0.0), real(1.0)]]);
    assert_eq!(
        network::z_to_y(&nan).unwrap_err(),
        NetworkError::MatrixValue {
            sample: None,
            row: 1,
            column: 0
        }
    );
    assert_eq!(
        network::y_to_z(&ComplexMatrix::zeros(0, 0)).unwrap_err(),
        NetworkError::NoPorts
    );

    assert_eq!(
        network::renormalize_s(&identity, &REFERENCES, &[50.0]).unwrap_err(),
        NetworkError::ReferenceCount {
            expected: 2,
            actual: 1
        }
    );
    assert_eq!(
        network::renormalize_s(&identity, &REFERENCES, &[50.0, f64::INFINITY]).unwrap_err(),
        NetworkError::ReferenceValue {
            port: 1,
            value: f64::INFINITY
        }
    );
}

#[test]
fn near_singular_inputs_yield_finite_data_or_an_error() {
    // S = 1 − 1e−15 is a 1e17 Ω one-port: far from matched, but finite and exact.
    let scattering = 1.0 - 1e-15;
    let impedance = network::s_to_z(&from_rows(&[[real(scattering)]]), &[50.0]).unwrap();
    let expected = 50.0 * (1.0 + scattering) / (1.0 - scattering);
    let actual = impedance[(0, 0)].re;
    let relative_error = (actual - expected).abs() / expected;
    assert!(
        relative_error <= TOLERANCE,
        "relative error {relative_error:e} for a near-open one-port"
    );
    assert!(impedance.iter().all(|value| value.is_finite()));

    // A denormal impedance has an admittance beyond the f64 range: reported, never silent.
    let impedance = ZParameters::new(vec![1.0e9], vec![from_rows(&[[real(1.0e-320)]])]).unwrap();
    assert_eq!(
        impedance.to_admittance().unwrap_err(),
        NetworkError::NonFiniteResult {
            step: ConversionStep::ImpedanceToAdmittance,
            sample: Some(0)
        }
    );
    assert_eq!(
        network::z_to_y(&from_rows(&[[real(1.0e-320)]])).unwrap_err(),
        NetworkError::NonFiniteResult {
            step: ConversionStep::ImpedanceToAdmittance,
            sample: None
        }
    );
}

#[test]
fn errors_are_displayable_standard_errors() {
    fn assert_standard_error(error: &impl std::error::Error) -> String {
        assert!(error.source().is_none());
        error.to_string()
    }

    assert_eq!(
        assert_standard_error(&NetworkError::Singular {
            step: ConversionStep::ScatteringToImpedance,
            sample: Some(3),
        }),
        "S → Z conversion needs the inverse of a singular matrix (I − S) at frequency sample 3"
    );
    assert_eq!(
        assert_standard_error(&NetworkError::Singular {
            step: ConversionStep::Renormalization,
            sample: None,
        }),
        "reference renormalization needs the inverse of a singular matrix (B·S + A)"
    );
    assert_eq!(
        assert_standard_error(&NetworkError::NonFiniteResult {
            step: ConversionStep::ImpedanceToAdmittance,
            sample: Some(0),
        }),
        "Z → Y conversion produced a value outside the finite f64 range at frequency sample 0"
    );
    assert_eq!(
        NetworkError::SampleCount {
            frequencies: 2,
            matrices: 1
        }
        .to_string(),
        "frequency and matrix sample counts differ: 2 frequencies, 1 matrix"
    );
    assert_eq!(
        NetworkError::ReferenceValue {
            port: 1,
            value: 0.0
        }
        .to_string(),
        "reference impedance of port 1 is not a finite positive real number of ohms: 0"
    );
    assert_eq!(
        NetworkError::NoPorts.to_string(),
        "a network needs at least one port"
    );
    assert!(NetworkError::FrequencyValue {
        sample: 0,
        value: -1.0
    }
    .to_string()
    .contains("frequency sample 0"));
    assert!(NetworkError::MatrixShape {
        sample: None,
        expected: 2,
        rows: 2,
        columns: 3
    }
    .to_string()
    .contains("2x3"));
    assert!(NetworkError::MatrixValue {
        sample: Some(1),
        row: 0,
        column: 1
    }
    .to_string()
    .contains("(0, 1)"));
    assert_eq!(
        NetworkError::NoSamples.to_string(),
        "a network needs at least one frequency sample"
    );
}

#[test]
fn renormalization_reports_a_cancelling_load_at_a_non_dyadic_ratio() {
    // S = −2 at 75 Ω is z = 75·(1 − 2)/(1 + 2) = −25 Ω, which has no S at 25 Ω.
    // The ratio 25/75 is not representable, so the cancellation must not go
    // through it.
    let singular = NetworkError::Singular {
        step: ConversionStep::Renormalization,
        sample: None,
    };
    assert_eq!(
        network::renormalize_s(&from_rows(&[[real(-2.0)]]), &[75.0], &[25.0]).unwrap_err(),
        singular
    );
    let network = make_network(&[75.0], one_port(real(-2.0)));
    assert_eq!(
        network.renormalize(&[25.0]).unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::Renormalization,
            sample: Some(0)
        }
    );
    let second_sample = make_network(
        &[75.0],
        vec![from_rows(&[[real(0.5)]]), from_rows(&[[real(-2.0)]])],
    );
    assert_eq!(
        second_sample.renormalize(&[25.0]).unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::Renormalization,
            sample: Some(1)
        }
    );
}

#[test]
fn extreme_references_keep_coupling_and_identity() {
    let coupled = from_rows(&[[real(1.0), real(1.0)], [real(0.0), real(1.0)]]);
    for reference in [1.0e200, 1.0e-200] {
        let references = [reference, reference];
        let scaled = coupled.map(|value| value * reference);
        let scattering = network::z_to_s(&scaled, &references).unwrap();
        // Normalized Ẑ = [[1, 1], [0, 1]] gives S12 = 0.5.
        assert!(
            (scattering[(0, 1)] - real(0.5)).norm() <= TOLERANCE,
            "S12 at {reference:e} Ω: {}",
            scattering[(0, 1)]
        );
        let back = network::s_to_z(&scattering, &references).unwrap();
        assert!(
            (back[(0, 1)] / reference - real(1.0)).norm() <= TOLERANCE,
            "Z12 at {reference:e} Ω: {}",
            back[(0, 1)]
        );
        let identity =
            network::renormalize_s(&from_rows(&[[real(0.5)]]), &[reference], &[reference]).unwrap();
        assert_close(
            &identity,
            &from_rows(&[[real(0.5)]]),
            "identical references",
        );
    }
}

#[test]
fn representable_complex_reciprocals_survive_extreme_magnitudes() {
    let impedance = from_rows(&[[c(1.0e308, 1.0e308)]]);
    let admittance = network::z_to_y(&impedance).unwrap();
    let expected = c(5.0e-309, -5.0e-309);
    let relative = (admittance[(0, 0)] - expected).norm() / expected.norm();
    assert!(relative <= 1e-3, "Y = {}", admittance[(0, 0)]);
    let swapped = network::z_to_y(&from_rows(&[[c(1.0e308, -1.0e308)]])).unwrap();
    assert!(swapped[(0, 0)].im > 0.0 && swapped[(0, 0)].re > 0.0);
    let tall = network::z_to_y(&from_rows(&[[c(1.0e307, 1.0e308)]])).unwrap();
    assert!(tall[(0, 0)].re > 0.0 && tall[(0, 0)].im < 0.0);
}
