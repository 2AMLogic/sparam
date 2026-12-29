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
    // With S = I (or −I) the terminal voltage or current is zero in any reference.
    let open = make_network(&REFERENCES, vec![ComplexMatrix::identity(2, 2); 2]);
    let renormalized = open.renormalize(&[75.0, 50.0]).unwrap();
    assert_eq!(renormalized.matrices()[0], ComplexMatrix::identity(2, 2));
    assert!(matches!(
        renormalized.to_impedance(),
        Err(NetworkError::Singular {
            step: ConversionStep::ScatteringToImpedance,
            sample: Some(0)
        })
    ));

    let short = make_network(&REFERENCES, diagonal([real(-1.0), real(-1.0)]));
    let renormalized = short.renormalize(&[75.0, 50.0]).unwrap();
    assert_eq!(renormalized.matrices()[0], minus_identity());
    assert!(matches!(
        renormalized.to_admittance(),
        Err(NetworkError::Singular {
            step: ConversionStep::ScatteringToAdmittance,
            sample: Some(0)
        })
    ));
}

#[test]
fn renormalization_keeps_adjacent_finite_loads_distinct_from_opens_and_shorts() {
    let near_open = 1.0 - 2.0_f64.powi(-53);
    for sign in [1.0, -1.0] {
        let endpoint = from_rows(&[[real(sign)]]);
        let adjacent = from_rows(&[[real(sign * near_open)]]);
        assert_eq!(
            network::renormalize_s(&endpoint, &[50.0], &[75.0]).unwrap(),
            endpoint
        );
        let changed = network::renormalize_s(&adjacent, &[50.0], &[75.0]).unwrap();
        // The scalar wave quotient rounds to the same adjacent float in both cases.
        assert_eq!(changed, adjacent);
        let physical = if sign > 0.0 {
            network::s_to_z(&changed, &[75.0])
        } else {
            network::s_to_y(&changed, &[75.0])
        }
        .unwrap();
        assert!(physical[(0, 0)].re > 0.0 && physical[(0, 0)].re.is_finite());
    }
}

#[test]
fn tiny_physical_loads_remain_distinct_from_ideal_opens_and_shorts() {
    let tiny = 2.0_f64.powi(-54);
    let near_open = 1.0 - 2.0_f64.powi(-53);
    for load in [
        from_rows(&[[real(tiny)]]),
        from_rows(&[[real(tiny), real(tiny)], [real(0.0), real(tiny)]]),
    ] {
        let references = vec![1.0; load.nrows()];
        let z_scattering = network::z_to_s(&load, &references).unwrap();
        let y_scattering = network::y_to_s(&load, &references).unwrap();
        for port in 0..load.nrows() {
            assert_eq!(z_scattering[(port, port)], real(-near_open));
            assert_eq!(y_scattering[(port, port)], real(near_open));
        }
        for back in [
            network::s_to_z(&z_scattering, &references).unwrap(),
            network::s_to_y(&y_scattering, &references).unwrap(),
        ] {
            for (actual, expected) in back.iter().zip(load.iter()) {
                assert!(((actual - expected) / tiny).norm() < TOLERANCE);
            }
        }
    }
}

#[test]
fn one_way_coupling_preserves_open_short_and_adjacent_reflections() {
    for sign in [1.0_f64, -1.0] {
        for magnitude in [1.0, 1.0 - 2.0_f64.powi(-53)] {
            let reflection = real(sign * magnitude);
            let upper = from_rows(&[[reflection, real(0.5)], [real(0.0), real(0.0)]]);
            for input in [upper.clone(), upper.transpose()] {
                let changed = network::renormalize_s(&input, &[50.0; 2], &[75.0, 50.0]).unwrap();
                // The scalar quotient (5x − 1)/(5 − x) rounds back to x
                // at each of these four floats. The coupling changes by
                // T/(1 + Γx), where Γ = −1/5 and T = √(1 − Γ²).
                let factor = 24.0_f64.sqrt() / (5.0 - reflection.re);
                assert_eq!(changed[(0, 0)], reflection);
                for ij in [(0, 1), (1, 0)] {
                    assert!((changed[ij] - input[ij] * factor).norm() < TOLERANCE);
                }
                let (physical, step) = if sign > 0.0 {
                    (
                        network::s_to_z(&changed, &[75.0, 50.0]),
                        ConversionStep::ScatteringToImpedance,
                    )
                } else {
                    (
                        network::s_to_y(&changed, &[75.0, 50.0]),
                        ConversionStep::ScatteringToAdmittance,
                    )
                };
                if magnitude == 1.0 {
                    assert_eq!(
                        physical.unwrap_err(),
                        NetworkError::Singular { step, sample: None }
                    );
                } else {
                    let unit = if sign > 0.0 { 75.0 } else { 1.0 / 75.0 };
                    let expected = unit * (1.0 + magnitude) / (1.0 - magnitude);
                    assert!((physical.unwrap()[(0, 0)] / expected - real(1.0)).norm() < TOLERANCE);
                }
            }
        }
    }
}

#[test]
fn tiny_physical_load_survives_large_one_way_coupling() {
    let tiny = 2.0_f64.powi(-54);
    let adjacent = 1.0 - 2.0_f64.powi(-53);
    for coupling in [0.4, 1.0, 2.0, 32.1] {
        let upper = from_rows(&[[real(tiny), real(coupling)], [real(0.0), real(1.0)]]);
        for load in [upper.clone(), upper.transpose()] {
            for (scattering, sign) in [
                (network::z_to_s(&load, &[1.0; 2]).unwrap(), -1.0),
                (network::y_to_s(&load, &[1.0; 2]).unwrap(), 1.0),
            ] {
                assert_eq!(scattering[(0, 0)], real(sign * adjacent));
                let back = if sign < 0.0 {
                    network::s_to_z(&scattering, &[1.0; 2])
                } else {
                    network::s_to_y(&scattering, &[1.0; 2])
                }
                .unwrap();
                assert!((back[(0, 0)] / tiny - real(1.0)).norm() < TOLERANCE);
                assert_close(&back, &load, "coupled load round trip");
            }
        }
    }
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
    for sample in [0, 2] {
        assert_eq!(
            NetworkError::FrequencyOrder { sample }.to_string(),
            format!("frequencies must be strictly increasing at sample {sample}")
        );
    }
    assert_eq!(
        NetworkError::FrequencyRange {
            sample: 3,
            value: 8.0e9,
            lowest: 1.0e9,
            highest: 4.0e9,
        }
        .to_string(),
        "requested frequency sample 3 (8000000000 Hz) is outside the sampled range 1000000000 to 4000000000 Hz; nothing is extrapolated"
    );
    assert_eq!(
        NetworkError::NoOverlap {
            first: (1.0e9, 2.0e9),
            second: (3.0e9, 4.0e9),
        }
        .to_string(),
        "the networks share no frequency: 1000000000 to 2000000000 Hz and 3000000000 to 4000000000 Hz"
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

#[test]
fn physical_reference_shifts_preserve_singular_loads() {
    let z = from_rows(&[[real(-49.0), real(1.0)], [real(1.0), real(-49.0)]]);
    assert_eq!(
        network::z_to_s(&z, &[50.0; 2]).unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ImpedanceToScattering,
            sample: None
        }
    );
    let y = network::z_to_y(&from_rows(&[[real(-49.0)]])).unwrap();
    assert_eq!(
        network::y_to_s(&y, &[49.0]).unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::AdmittanceToScattering,
            sample: None
        }
    );
}

#[test]
fn coupled_singular_loads_with_unequal_references_have_no_scattering_matrix() {
    // Z + diag(Z0) = [[5, 9], [15, 27]]. For the admittance case,
    // I + Y·diag(Z0) = [[−2, 1], [−6, 3]]. Both have rank one.
    // Scaling the couplings inversely leaves each determinant unchanged.
    for scale in [1.0, 2.0_f64.powi(256), 2.0_f64.powi(-256)] {
        let z = from_rows(&[
            [real(-45.0), real(9.0 * scale)],
            [real(15.0 / scale), real(-48.0)],
        ]);
        let y = from_rows(&[[real(-1.0), real(scale)], [real(-2.0 / scale), real(2.0)]])
            .scale(1.0 / 16.0);
        for (result, step) in [
            (
                network::z_to_s(&z, &[50.0, 75.0]),
                ConversionStep::ImpedanceToScattering,
            ),
            (
                network::y_to_s(&y, &[48.0, 16.0]),
                ConversionStep::AdmittanceToScattering,
            ),
        ] {
            assert_eq!(
                result.unwrap_err(),
                NetworkError::Singular { step, sample: None }
            );
        }
    }
}

#[test]
fn finite_loads_next_to_an_open_or_short_keep_the_small_wave() {
    let near_open = 1.0 - 2.0_f64.powi(-53);
    let large = 2.0_f64.powi(54);
    let open = from_rows(&[[real(near_open)]]);
    let short = from_rows(&[[real(-near_open)]]);
    assert_eq!(
        network::s_to_z(&short, &[large]).unwrap()[(0, 0)],
        real(1.0)
    );
    assert_eq!(
        network::s_to_y(&open, &[1.0 / large]).unwrap()[(0, 0)],
        real(1.0)
    );
    // The exact new reflection is ±1/(2⁵⁵ − 1). Scale it before comparing.
    for (s, reference, sign) in [(&open, large, -1.0), (&short, 1.0 / large, 1.0)] {
        let result = network::renormalize_s(s, &[1.0], &[reference]).unwrap();
        assert!((result[(0, 0)] * (2.0 * large) - real(sign)).norm() < TOLERANCE);
    }
}

#[test]
fn renormalization_preserves_a_reactance_at_distant_references() {
    let scattering = from_rows(&[[c(0.0, 1.0)]]);
    let large = 2.0_f64.powi(56);
    for reference in [large, large.recip()] {
        let changed = network::renormalize_s(&scattering, &[1.0], &[reference]).unwrap();
        let expected_im = 2.0 * reference / (1.0 + reference * reference);
        assert!(
            (changed[(0, 0)].im / expected_im - 1.0).abs() < TOLERANCE,
            "reflection at {reference:e} Ω: {}",
            changed[(0, 0)]
        );
        let impedance = network::s_to_z(&changed, &[reference]).unwrap();
        assert_close(&impedance, &scattering, "recovered 1 Ω reactance");
    }
}

#[test]
fn renormalization_preserves_reciprocal_transmission_at_distant_references() {
    let scattering = from_rows(&[[real(0.0), real(0.5)], [real(0.5), real(0.0)]]);
    let large = 2.0_f64.powi(56);
    for (old, new) in [
        (50.0_f64, 50.0 * large),
        (50.0, 50.0 / large),
        (1.0e-308, 1.0e308),
        (1.0e308, 1.0e-308),
    ] {
        // √r/(1 + r), with r = new/old. The reference ratio can overflow.
        let smaller = old.min(new);
        let larger = old.max(new);
        let expected = (smaller.sqrt() / larger.sqrt()) / (1.0 + smaller / larger);
        for port in 0..2 {
            let mut references = [old; 2];
            references[port] = new;
            let changed = network::renormalize_s(&scattering, &[old; 2], &references).unwrap();
            for (row, column) in [(0, 1), (1, 0)] {
                let actual = changed[(row, column)];
                assert!(
                    (actual / expected - real(1.0)).norm() < TOLERANCE,
                    "S[{row},{column}] changing port {port} from {old:e} to {new:e} Ω: {actual}"
                );
            }
        }
    }
}

#[test]
fn renormalization_depends_on_reference_ratios_across_ports() {
    let references = [1.0e-8, 1.0e8];
    let matched = ComplexMatrix::zeros(2, 2);
    let changed = network::renormalize_s(&matched, &references, &[2.0e-8, 2.0e8]).unwrap();
    assert_close(
        &changed,
        &ComplexMatrix::identity(2, 2).scale(-1.0 / 3.0),
        "doubled references",
    );
    assert_eq!(
        network::renormalize_s(&matched, &references, &references).unwrap(),
        matched
    );
    // With S² = 0 and both references doubled, S′ = −I/3 + 8S/9.
    // The geometric mean of the first two references lies between subnormals.
    let tiny = f64::from_bits(1);
    let through = from_rows(&[[real(0.0), real(1.0)], [real(0.0), real(0.0)]]);
    let doubled = network::renormalize_s(&through, &[tiny, 8.0], &[2.0 * tiny, 16.0]).unwrap();
    let expected = &through * real(8.0 / 9.0) - ComplexMatrix::identity(2, 2).scale(1.0 / 3.0);
    assert_close(&doubled, &expected, "coupling under doubled references");
    let coupled = from_rows(&[[real(0.5), c(-0.2, 0.1)], [real(0.3), real(0.5)]]);
    let extreme = [1.0e308, 1.0e-310];
    assert_eq!(
        network::renormalize_s(&coupled, &extreme, &extreme).unwrap(),
        coupled
    );
}

#[test]
fn large_complex_loads_have_representable_reciprocals_in_both_directions() {
    for (re, im) in [(1.0e308, 1.0e308), (1.2e308, -1.5e308), (1.5e308, 1.5e308)] {
        let z = from_rows(&[[c(re, im)]]);
        let y = network::z_to_y(&z).unwrap();
        let scaled = c(re / 1.0e308, im / 1.0e308);
        let expected = scaled.conj() / scaled.norm_sqr();
        assert!((y[(0, 0)] * 1.0e308 - expected).norm() < TOLERANCE);
        let back = network::y_to_z(&y).unwrap();
        assert!((back[(0, 0)] / 1.0e308 - scaled).norm() < TOLERANCE);
    }
}

#[test]
fn finite_scattering_survives_extreme_normalized_impedance_and_admittance() {
    let large = from_rows(&[[real(1.0e200)]]);
    assert_eq!(
        network::z_to_s(&large, &[1.0e-200]).unwrap()[(0, 0)],
        real(1.0)
    );
    assert_eq!(
        network::y_to_s(&large, &[1.0e200]).unwrap()[(0, 0)],
        real(-1.0)
    );
    // Matched and open/short loads also work when a reference admittance overflows.
    assert_eq!(
        network::y_to_s(&from_rows(&[[real(0.0)]]), &[1.0e-310]).unwrap()[(0, 0)],
        real(1.0)
    );
    assert_eq!(
        network::z_to_s(&from_rows(&[[real(1.0e308)]]), &[1.0e308]).unwrap()[(0, 0)],
        real(0.0)
    );
}

#[test]
fn coupled_ports_keep_their_dimensionless_scattering_across_reference_scales() {
    // In normalized units Z is [[1,0],[1,1]], and Y is its inverse.
    let r = [1.0e-200, 1.0e200];
    let z = from_rows(&[[real(r[0]), real(0.0)], [real(1.0), real(r[1])]]);
    let y = from_rows(&[
        [real(r[0].recip()), real(0.0)],
        [real(-1.0), real(r[1].recip())],
    ]);
    let expected = from_rows(&[[real(0.0), real(0.0)], [real(0.5), real(0.0)]]);
    assert_close(
        &network::z_to_s(&z, &r).unwrap(),
        &expected,
        "widely separated port impedances",
    );
    assert_close(
        &network::y_to_s(&y, &r).unwrap(),
        &expected,
        "widely separated port admittances",
    );
}

#[test]
fn small_coupling_survives_large_diagonal_loads() {
    // For M = t(I + E12), E12² = 0. The off-diagonal of the Cayley
    // transform is 2t/(1 ± t)², with sign set by the conversion direction.
    let t = 1e200;
    let large = from_rows(&[[real(t), real(t)], [real(0.0), real(t)]]);
    let coupling = |matrix: ComplexMatrix| matrix[(0, 1)] * t;
    assert!((coupling(network::z_to_s(&large, &[1.0; 2]).unwrap()) - real(2.0)).norm() < TOLERANCE);
    assert!((coupling(network::y_to_s(&large, &[1.0; 2]).unwrap()) + real(2.0)).norm() < TOLERANCE);
    assert!((network::s_to_z(&large, &[t; 2]).unwrap()[(0, 1)] - real(2.0)).norm() < TOLERANCE);
    assert!(
        (network::s_to_y(&large, &[1.0 / t; 2]).unwrap()[(0, 1)] + real(2.0)).norm() < TOLERANCE
    );
}

#[test]
fn renormalization_preserves_an_ideal_through_when_both_references_change() {
    let through = from_rows(&[[real(0.0), real(1.0)], [real(1.0), real(0.0)]]);
    for (old, new) in [(50.0, 5e16), (5e16, 50.0), (1e-308, 1e308), (1e308, 1e-308)] {
        let changed = network::renormalize_s(&through, &[old; 2], &[new; 2]).unwrap();
        assert_close(
            &changed,
            &through,
            "ideal through under simultaneous reference changes",
        );
    }
}

#[test]
fn renormalization_preserves_small_imaginary_part_of_large_reflection() {
    let t = 2.0_f64.powi(56);
    let scattering = from_rows(&[[c(t, t)]]);
    for (old, new) in [(50.0, 25.0), (25.0, 50.0)] {
        let result = network::renormalize_s(&scattering, &[old], &[new]).unwrap();
        // S' = (3S ± 1)/(±S + 3). The imaginary part has the same sign
        // in both cases, since the determinant of the transform is 8.
        let denominator_real = if old > new { t + 3.0 } else { 3.0 - t };
        let expected = 8.0 * t / (denominator_real * denominator_real + t * t);
        assert!(
            (result[(0, 0)].im / expected - 1.0).abs() < TOLERANCE,
            "imaginary reflection changing {old} to {new} Ω: {}",
            result[(0, 0)]
        );
        // Rounding S′ to f64 limits the accuracy of the reverse conversion,
        // but its nonzero imaginary part still makes the denominator nonzero.
        assert!(network::renormalize_s(&result, &[new], &[old]).is_ok());
    }
}

#[test]
fn physical_inversion_preserves_reciprocal_coupling_across_extreme_scales() {
    for (small, large) in [(1e-200, 1e200), (1e200, 1e-200)] {
        let matrix = from_rows(&[[real(small), real(1e-200)], [real(1e-200), real(large)]]);
        for inverse in [
            network::z_to_y(&matrix).unwrap(),
            network::y_to_z(&matrix).unwrap(),
        ] {
            for (row, col) in [(0, 1), (1, 0)] {
                assert!(
                    (inverse[(row, col)] / 1e-200 + real(1.0)).norm() < TOLERANCE,
                    "inverse coupling [{row},{col}]: {}",
                    inverse[(row, col)]
                );
            }
        }
    }
}

#[test]
fn extreme_scale_solves_still_report_singular_and_nonfinite_results() {
    // A wide component range selects the exact solve. Its zero pivot must
    // still be reported, including the network's frequency sample index.
    let singular = from_rows(&[[real(1e-200), real(1e200)], [real(1e-200), real(1e200)]]);
    let impedance = ZParameters::new(
        FREQUENCIES.to_vec(),
        vec![ComplexMatrix::identity(2, 2), singular],
    )
    .unwrap();
    assert_eq!(
        impedance.to_admittance().unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::ImpedanceToAdmittance,
            sample: Some(1),
        }
    );
    let scattering = make_network(
        &[129.0],
        vec![
            from_rows(&[[real(0.0)]]),
            from_rows(&[[real(-65.0 / 64.0)]]),
        ],
    );
    assert_eq!(
        scattering.renormalize(&[1.0]).unwrap_err(),
        NetworkError::Singular {
            step: ConversionStep::Renormalization,
            sample: Some(1),
        }
    );
    let tiny = from_rows(&[[real(1e-320), real(0.0)], [real(0.0), real(1.0)]]);
    assert_eq!(
        network::y_to_z(&tiny).unwrap_err(),
        NetworkError::NonFiniteResult {
            step: ConversionStep::AdmittanceToImpedance,
            sample: None,
        }
    );
}

#[test]
fn extreme_scale_inversion_handles_column_pivoting() {
    let matrix = from_rows(&[[real(0.0), real(1e200)], [real(1e-200), real(0.0)]]);
    let inverse = network::z_to_y(&matrix).unwrap();
    assert_eq!(inverse[(0, 0)], real(0.0));
    assert_eq!(inverse[(1, 1)], real(0.0));
    for (row, col) in [(0, 1), (1, 0)] {
        assert!((inverse[(row, col)] / matrix[(row, col)].re - real(1.0)).norm() < TOLERANCE);
    }
}

#[test]
fn renormalization_keeps_subnormal_transmission_at_moderate_reference_ratios() {
    let tiny = f64::from_bits(1);
    let s = from_rows(&[[real(0.0), real(tiny)], [real(tiny), real(0.0)]]);
    // The exact transmission is 8S12/9 up to terms of order S12 cubed,
    // which rounds to the smallest positive subnormal.
    let changed = network::renormalize_s(&s, &[50.0; 2], &[25.0; 2]).unwrap();
    assert_eq!(changed[(0, 1)], real(tiny));
    assert_eq!(changed[(1, 0)], real(tiny));
}

#[test]
fn scattering_to_physical_keeps_subnormal_transmissions_with_large_output_units() {
    let tiny = f64::from_bits(1);
    let scattering = from_rows(&[[real(0.0), real(tiny)], [real(tiny), real(0.0)]]);
    let z = network::s_to_z(&scattering, &[1e308; 2]).unwrap();
    let y = network::s_to_y(&scattering, &[1e-308; 2]).unwrap();
    let expected_z = 2.0 * tiny * 1e308;
    let expected_y = -2.0 * tiny / 1e-308;
    for (row, col) in [(0, 1), (1, 0)] {
        assert!((z[(row, col)] / expected_z - real(1.0)).norm() < TOLERANCE);
        assert!((y[(row, col)] / expected_y - real(1.0)).norm() < TOLERANCE);
    }
}

#[test]
fn physical_to_scattering_keeps_coupling_when_a_normalized_load_overflows() {
    let matrix = from_rows(&[[real(1e200), real(1e200)], [real(0.0), real(1e-200)]]);
    // With normalized M = [[t, t], [0, 1]], S12 = ±t/(t + 1).
    // Here t = 1e400 and the transmission rounds to ±1.
    let s_z = network::z_to_s(&matrix, &[1e-200; 2]).unwrap();
    let s_y = network::y_to_s(&matrix, &[1e200; 2]).unwrap();
    assert!((s_z[(0, 1)] - real(1.0)).norm() < TOLERANCE);
    assert!((s_y[(0, 1)] + real(1.0)).norm() < TOLERANCE);

    // The same normalized triangular form with t = 1e200 and unequal
    // references also exercises the similarity factors in the exact solve.
    let unequal = from_rows(&[[real(1e100), real(1e200)], [real(0.0), real(1e100)]]);
    let s_z = network::z_to_s(&unequal, &[1e-100, 1e100]).unwrap();
    let s_y = network::y_to_s(&unequal, &[1e100, 1e-100]).unwrap();
    assert!((s_z[(0, 1)] - real(1.0)).norm() < TOLERANCE);
    assert!((s_y[(0, 1)] + real(1.0)).norm() < TOLERANCE);
}
