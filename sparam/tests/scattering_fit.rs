//! Direct scattering fits, `sparam::vecfit::fit_scattering_direct`.
//!
//! Every accuracy fixture is a rational `S(s)` written out here from a circuit
//! or a pole-residue formula. The fits see one frequency grid and are compared,
//! every complex entry, on the frequencies halfway between.

mod common;

use common::c;
use sparam::network::{Complex, ComplexMatrix, Network};
use sparam::touchstone::read_file;
use sparam::vecfit::{
    fit_scattering, fit_scattering_direct, FitError, FitSettings, ModelError, RationalScattering,
    RealMatrix, Reciprocity,
};

const TAU: f64 = 2.0 * std::f64::consts::PI;
/// Largest absolute error of a complex S entry at a held-out frequency.
const TOLERANCE: f64 = 1e-9;

fn settings(real_poles: usize, conjugate_pairs: usize) -> FitSettings {
    FitSettings {
        real_poles,
        conjugate_pairs,
        max_iterations: 60,
        tolerance: 1.0e-8,
        reciprocity_tolerance: 1.0e-9,
    }
}

/// DC, then `count` frequencies geometrically spaced from `low` to `high`.
fn band_with_dc(count: usize, low: f64, high: f64) -> Vec<f64> {
    let step = (high / low).powf(1.0 / (count as f64 - 1.0));
    std::iter::once(0.0)
        .chain((0..count).map(|index| low * step.powi(index as i32)))
        .collect()
}

fn held_out(frequencies: &[f64]) -> Vec<f64> {
    frequencies
        .windows(2)
        .map(|pair| 0.5 * (pair[0] + pair[1]))
        .collect()
}

fn network(
    frequencies: &[f64],
    references: &[f64],
    exact: impl Fn(Complex<f64>) -> ComplexMatrix,
) -> Network {
    let matrices = frequencies
        .iter()
        .map(|&frequency| exact(c(0.0, TAU * frequency)))
        .collect();
    Network::new(frequencies.to_vec(), references.to_vec(), matrices).unwrap()
}

/// Fits and checks stability, references, held-out accuracy and, for a
/// reciprocal fit, exact symmetry.
fn check(
    frequencies: &[f64],
    references: &[f64],
    exact: impl Fn(Complex<f64>) -> ComplexMatrix,
    settings: &FitSettings,
    reciprocity: Reciprocity,
) -> RationalScattering {
    let samples = network(frequencies, references, &exact);
    let fit = fit_scattering_direct(&samples, settings, reciprocity).unwrap();
    let model = fit.model();
    assert!(model.is_stable());
    assert!(model.poles().iter().all(|pole| pole.re < 0.0));
    assert_eq!(model.reference_impedances(), references);
    assert!(fit.rms_error() < TOLERANCE, "{:e}", fit.rms_error());
    if reciprocity == Reciprocity::Reciprocal {
        assert_eq!(model.direct(), &model.direct().transpose());
        for residue in model.residues() {
            assert_eq!(residue, &residue.transpose());
        }
    }
    let between = held_out(frequencies);
    let fitted = model.to_network(&between).unwrap();
    assert_eq!(fitted.reference_impedances(), references);
    for (&frequency, fitted) in between.iter().zip(fitted.matrices()) {
        let expected = exact(c(0.0, TAU * frequency));
        for row in 0..references.len() {
            for column in 0..references.len() {
                let error = (fitted[(row, column)] - expected[(row, column)]).norm();
                assert!(
                    error <= TOLERANCE,
                    "S({row}, {column}) at {frequency} Hz: {error:e}"
                );
            }
        }
    }
    model.clone()
}

/// A shunt parallel LC: a short at DC, `S(0) = −1`.
fn shunt_lc(s: Complex<f64>) -> ComplexMatrix {
    let (l, capacitance, z0) = (5.0e-9, 2.0e-12, 50.0);
    // (Z − Z0)/(Z + Z0) with Z = sL/(1 + s²LC).
    let denominator = 1.0 + s * s * l * capacitance;
    ComplexMatrix::from_element(
        1,
        1,
        (s * l - z0 * denominator) / (s * l + z0 * denominator),
    )
}

#[test]
fn fits_a_dc_short_that_has_no_admittance() {
    let frequencies = band_with_dc(40, 1.0e8, 2.0e10);
    let samples = network(&frequencies, &[50.0], shunt_lc);
    assert!(matches!(
        fit_scattering(&samples, &settings(0, 1)),
        Err(FitError::Network(_))
    ));
    for reciprocity in [Reciprocity::Reciprocal, Reciprocity::General] {
        check(
            &frequencies,
            &[50.0],
            shunt_lc,
            &settings(0, 1),
            reciprocity,
        );
    }
}

#[test]
fn fits_an_ideal_through_that_has_no_admittance() {
    let through = |_| {
        ComplexMatrix::from_row_slice(2, 2, &[c(0.0, 0.0), c(1.0, 0.0), c(1.0, 0.0), c(0.0, 0.0)])
    };
    let frequencies = band_with_dc(20, 1.0e8, 1.0e10);
    let samples = network(&frequencies, &[50.0, 50.0], through);
    assert!(matches!(
        fit_scattering(&samples, &settings(1, 0)),
        Err(FitError::Network(_))
    ));
    check(
        &frequencies,
        &[50.0, 50.0],
        through,
        &settings(1, 0),
        Reciprocity::Reciprocal,
    );
}

const STAR_REFERENCES: [f64; 3] = [50.0, 75.0, 20.0];

/// Three series R-L branches from the ports to a node with a capacitor to
/// ground: order 4.
fn star(s: Complex<f64>) -> ComplexMatrix {
    let branches: Vec<_> = [(5.0, 4.0e-9), (8.0, 9.0e-9), (3.0, 2.0e-9)]
        .iter()
        .map(|&(r, l)| (r + s * l).inv())
        .collect();
    let node = branches.iter().sum::<Complex<f64>>() + s * 1.5e-12;
    // Ỹ = F·Y·F with F = diag(√Z0).
    let normalized = ComplexMatrix::from_fn(3, 3, |row, column| {
        let own = if row == column {
            branches[row]
        } else {
            c(0.0, 0.0)
        };
        (own - branches[row] * branches[column] / node)
            * (STAR_REFERENCES[row] * STAR_REFERENCES[column]).sqrt()
    });
    let identity = ComplexMatrix::identity(3, 3);
    (&identity - &normalized) * (&identity + &normalized).try_inverse().unwrap()
}

#[test]
fn fits_a_reciprocal_three_port_with_unequal_references() {
    let frequencies = band_with_dc(60, 5.0e7, 2.0e10);
    for reciprocity in [Reciprocity::Reciprocal, Reciprocity::General] {
        check(
            &frequencies,
            &STAR_REFERENCES,
            star,
            &settings(0, 2),
            reciprocity,
        );
    }
}

/// A band-limited circulator-like three-port: one real pole and one pair,
/// with different forward, reverse and reflected responses.
fn circulator(s: Complex<f64>) -> ComplexMatrix {
    let low = 1.0 / (1.0 + s / (TAU * 3.0e9));
    let pole = c(-TAU * 4.0e8, TAU * 2.0e9);
    let resonance = |residue: Complex<f64>| {
        residue * TAU * 3.0e8 / (s - pole) + residue.conj() * TAU * 3.0e8 / (s - pole.conj())
    };
    ComplexMatrix::from_fn(3, 3, |row, column| match (row + 3 - column) % 3 {
        0 => 0.05 + low * 0.1 * (row as f64 + 1.0),
        1 => low * 0.7 + resonance(c(0.2, 0.05 * column as f64)),
        _ => 0.02 + resonance(c(-0.03, 0.01 * (row as f64 + 1.0))),
    })
}

#[test]
fn fits_an_asymmetric_three_port_without_symmetrising_it() {
    let frequencies = band_with_dc(60, 5.0e7, 2.0e10);
    let references = [50.0, 75.0, 100.0];
    let model = check(
        &frequencies,
        &references,
        circulator,
        &settings(1, 1),
        Reciprocity::General,
    );
    let at = model.evaluate(1.0e9);
    assert!((at[(1, 0)] - at[(0, 1)]).norm() > 0.3);

    let samples = network(&frequencies, &references, circulator);
    assert!(matches!(
        fit_scattering_direct(&samples, &settings(1, 1), Reciprocity::Reciprocal),
        Err(FitError::NonReciprocal { .. })
    ));
}

#[test]
fn accepts_the_two_sample_asymmetric_files_in_general_mode() {
    for (name, ports) in [("circulator.s3p", 3), ("amplifier.s2p", 2)] {
        let path = format!(
            "{}/tests/fixtures/touchstone_v1/{name}",
            env!("CARGO_MANIFEST_DIR")
        );
        let data = read_file(path, Some(ports)).unwrap().network;
        assert_eq!(data.sample_count(), 2);
        let fit = fit_scattering_direct(&data, &settings(1, 0), Reciprocity::General)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(fit.model().is_stable());
        assert_eq!(
            fit.model().reference_impedances(),
            data.reference_impedances()
        );
    }
}

#[test]
fn reports_too_few_samples_for_each_mode() {
    // Order 4: 2·Ns·C > C·5 + 4 needs 3 samples for C = 6 and for C = 9.
    for reciprocity in [Reciprocity::Reciprocal, Reciprocity::General] {
        let samples = network(&[1.0e9, 2.0e9], &STAR_REFERENCES, star);
        assert_eq!(
            fit_scattering_direct(&samples, &settings(0, 2), reciprocity),
            Err(FitError::TooFewSamples {
                samples: 2,
                required: 3
            })
        );
    }
    // One port, order 2: 2·Ns > 5.
    let samples = network(&[1.0e9, 2.0e9], &[50.0], shunt_lc);
    assert_eq!(
        fit_scattering_direct(&samples, &settings(0, 1), Reciprocity::General),
        Err(FitError::TooFewSamples {
            samples: 2,
            required: 3
        })
    );
}

#[test]
fn reports_a_degenerate_band_and_non_convergence() {
    let samples = network(&[0.0, 0.0, 0.0], &[50.0], shunt_lc);
    assert_eq!(
        fit_scattering_direct(&samples, &settings(1, 0), Reciprocity::General),
        Err(FitError::DegenerateBand { samples: 3 })
    );
    let samples = network(&band_with_dc(40, 1.0e8, 2.0e10), &[50.0], shunt_lc);
    let strict = FitSettings {
        max_iterations: 1,
        ..settings(0, 1)
    };
    assert!(matches!(
        fit_scattering_direct(&samples, &strict, Reciprocity::Reciprocal),
        Err(FitError::NoConvergence { iterations: 1, .. })
    ));
}

#[test]
fn model_validates_references_and_keeps_asymmetric_matrices() {
    let direct = RealMatrix::from_row_slice(2, 2, &[0.0, 0.1, 0.9, 0.0]);
    let model =
        |references| RationalScattering::new(Vec::new(), Vec::new(), direct.clone(), references);
    let valid = model(vec![50.0, 75.0]).unwrap();
    assert_eq!(valid.evaluate(1.0e9), direct.map(Complex::from));
    assert_eq!(
        model(vec![50.0]),
        Err(ModelError::ReferenceCount {
            references: 1,
            ports: 2
        })
    );
    assert_eq!(
        model(vec![50.0, 0.0]),
        Err(ModelError::Reference {
            port: 1,
            value: 0.0
        })
    );
}
