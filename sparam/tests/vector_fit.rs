//! Analytical fixtures for `sparam::vecfit`.
//!
//! Every fixture is a small circuit whose admittance follows from its branch
//! admittances, written out here without any conversion machinery, and whose
//! scattering matrices are derived independently from the same circuit
//! description: a one-port reflection `(Z − Z0)/(Z + Z0)`, and for two ports
//! `S = (I − Ỹ)(I + Ỹ)⁻¹` with `Ỹ = F·Y·F`, inverted through an explicit
//! `2×2` determinant. The fits are converted back to scattering parameters
//! through the library with the port references of the input and compared
//! with those values at the sample frequencies.
//!
//! Every fixture documents its band, its sampling and its fit order. The
//! error bound is the RMS magnitude of the complex S error over all frequency
//! samples and matrix entries, at most 0.01.

mod common;

use common::{c, real};
use sparam::network::{Complex, ComplexMatrix, ConversionStep, Network, NetworkError, YParameters};
use sparam::vecfit::{
    fit_admittance, fit_scattering, FitError, FitSettings, ModelError, ModelMatrix,
    RationalAdmittance, RealMatrix,
};

const TAU: f64 = 2.0 * std::f64::consts::PI;
const S_ERROR_BOUND: f64 = 0.01;

fn s_at(frequency: f64) -> Complex<f64> {
    c(0.0, TAU * frequency)
}

/// `count` frequencies geometrically spaced from `low` to `high`, both included.
fn log_band(count: usize, low: f64, high: f64) -> Vec<f64> {
    (0..count)
        .map(|index| low * (high / low).powf(index as f64 / (count as f64 - 1.0)))
        .collect()
}

fn one_port(frequencies: &[f64], admittance: impl Fn(Complex<f64>) -> Complex<f64>) -> YParameters {
    let matrices = frequencies
        .iter()
        .map(|&frequency| ComplexMatrix::from_element(1, 1, admittance(s_at(frequency))))
        .collect();
    YParameters::new(frequencies.to_vec(), matrices).unwrap()
}

fn settings(real_poles: usize, conjugate_pairs: usize) -> FitSettings {
    FitSettings {
        real_poles,
        conjugate_pairs,
        max_iterations: 40,
        tolerance: 1.0e-6,
        reciprocity_tolerance: 1.0e-9,
    }
}

fn one_port_reflection(impedance: Complex<f64>, reference: f64) -> Complex<f64> {
    (impedance - reference) / (impedance + reference)
}

/// `S = (I − Ỹ)(I + Ỹ)⁻¹` with `Ỹ = F·Y·F`, `F = diag(√Z0)`, for two ports.
fn two_port_scattering(admittance: &ComplexMatrix, references: &[f64]) -> ComplexMatrix {
    let normalized = ComplexMatrix::from_fn(2, 2, |row, column| {
        admittance[(row, column)] * (references[row] * references[column]).sqrt()
    });
    let identity = ComplexMatrix::identity(2, 2);
    let plus = &identity + &normalized;
    let determinant = plus[(0, 0)] * plus[(1, 1)] - plus[(0, 1)] * plus[(1, 0)];
    let inverse = ComplexMatrix::from_fn(2, 2, |row, column| {
        let cofactor = plus[(1 - column, 1 - row)];
        (if row == column { cofactor } else { -cofactor }) / determinant
    });
    (&identity - &normalized) * inverse
}

fn rms_s_error(
    model: &RationalAdmittance,
    frequencies: &[f64],
    references: &[f64],
    exact: &[ComplexMatrix],
) -> f64 {
    let fitted = model
        .to_admittance(frequencies)
        .unwrap()
        .to_scattering(references)
        .unwrap();
    let mut sum = 0.0;
    for (fitted, exact) in fitted.matrices().iter().zip(exact) {
        for index in 0..fitted.len() {
            sum += (fitted[index] - exact[index]).norm_sqr();
        }
    }
    let count = (frequencies.len() * references.len() * references.len()) as f64;
    (sum / count).sqrt()
}

fn assert_conjugate(model: &RationalAdmittance, frequencies: &[f64]) {
    for &frequency in frequencies {
        let at = model.evaluate_at(s_at(frequency));
        let mirrored = model.evaluate_at(-s_at(frequency));
        for index in 0..at.len() {
            let error = (mirrored[index] - at[index].conj()).norm();
            assert!(
                error <= 1e-13 * at[index].norm(),
                "{error:e} at {frequency} Hz"
            );
        }
    }
}

fn assert_reciprocal(model: &RationalAdmittance, frequencies: &[f64]) {
    for matrix in model.residues() {
        for row in 0..model.ports() {
            for column in 0..row {
                assert_eq!(matrix[(row, column)], matrix[(column, row)]);
            }
        }
    }
    for &frequency in frequencies {
        let at = model.evaluate(frequency);
        assert_eq!(at, at.transpose());
    }
}

fn assert_strictly_stable(model: &RationalAdmittance) {
    assert!(model.is_stable());
    assert!(model.poles().iter().all(|pole| pole.re < 0.0));
}

fn relative(actual: Complex<f64>, expected: Complex<f64>) -> f64 {
    (actual - expected).norm() / expected.norm()
}

fn relative_real(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs()
}

/// Series RLC one-port: `Y = 1/(R + sL + 1/(sC))`, one conjugate pair.
#[test]
fn fits_a_series_rlc_one_port_with_a_conjugate_pair() {
    // Band 100 MHz to 10 GHz, 60 logarithmically spaced samples, order 2:
    // one conjugate pair.
    let (r, l, capacitance) = (10.0, 10.0e-9, 1.0e-12);
    let frequencies = log_band(60, 1.0e8, 1.0e10);
    let impedance = |s: Complex<f64>| r + s * l + 1.0 / (s * capacitance);
    let samples = one_port(&frequencies, |s| 1.0 / impedance(s));
    let fit = fit_admittance(&samples, &settings(0, 1)).unwrap();
    let model = fit.model();

    assert_strictly_stable(model);
    assert_conjugate(model, &frequencies);

    // The poles of s²L + sR + 1/C; the residue at p is (1/L)·p/(p − p̄).
    let alpha = r / (2.0 * l);
    let beta = (1.0 / (l * capacitance) - alpha * alpha).sqrt();
    let pole = c(-alpha, beta);
    let residue = (1.0 / l) * pole / (pole - pole.conj());
    assert_eq!(model.poles().len(), 2);
    assert!(relative(model.poles()[0], pole) < 1e-9);
    assert!(relative(model.poles()[1], pole.conj()) < 1e-9);
    assert!(relative(model.residues()[0][(0, 0)], residue) < 1e-9);
    assert!(relative(model.residues()[1][(0, 0)], residue.conj()) < 1e-9);
    assert_eq!(
        model.residues()[1][(0, 0)],
        model.residues()[0][(0, 0)].conj()
    );
    // Neither a direct nor a proportional term: 1 S and 1 F are the units.
    assert!(
        model.direct()[(0, 0)].abs() < 1e-15,
        "{}",
        model.direct()[(0, 0)]
    );
    assert!(
        model.proportional()[(0, 0)].abs() < 1e-24,
        "{}",
        model.proportional()[(0, 0)]
    );

    for reference in [50.0, 75.0] {
        let exact: Vec<_> = frequencies
            .iter()
            .map(|&f| {
                ComplexMatrix::from_element(
                    1,
                    1,
                    one_port_reflection(impedance(s_at(f)), reference),
                )
            })
            .collect();
        let error = rms_s_error(model, &frequencies, &[reference], &exact);
        eprintln!(
            "series RLC, order 2, one pair, Z0 = {reference}: S error {error:e} in {} relocations",
            fit.iterations()
        );
        assert!(error <= S_ERROR_BOUND);
    }
}

/// Two series RC branches in parallel with a shunt capacitor: two real poles,
/// a direct term and a proportional term.
#[test]
fn fits_a_two_branch_rc_one_port_with_real_poles() {
    // Band 10 MHz to 10 GHz, 80 logarithmically spaced samples, order 2: two
    // real poles.
    let (r1, c1, r2, c2, shunt) = (50.0, 10.0e-12, 200.0, 1.0e-12, 0.5e-12);
    let branch = |s: Complex<f64>, r: f64, c: f64| s * c / (1.0 + s * r * c);
    let admittance = |s: Complex<f64>| s * shunt + branch(s, r1, c1) + branch(s, r2, c2);
    let frequencies = log_band(80, 1.0e7, 1.0e10);
    let samples = one_port(&frequencies, admittance);
    let fit = fit_admittance(&samples, &settings(2, 0)).unwrap();
    let model = fit.model();

    assert_strictly_stable(model);
    assert_eq!(model.poles().len(), 2);
    // sC/(1 + sRC) = 1/R − (1/(R²C))/(s + 1/(RC)).
    let expected = [
        (-1.0 / (r2 * c2), -1.0 / (r2 * r2 * c2)),
        (-1.0 / (r1 * c1), -1.0 / (r1 * r1 * c1)),
    ];
    for (index, (pole, residue)) in expected.iter().enumerate() {
        assert_eq!(model.poles()[index].im, 0.0);
        assert!(relative_real(model.poles()[index].re, *pole) < 1e-9);
        let found = model.residues()[index][(0, 0)];
        assert_eq!(found.im, 0.0);
        assert!(relative_real(found.re, *residue) < 1e-9);
    }
    assert!(relative_real(model.direct()[(0, 0)], 1.0 / r1 + 1.0 / r2) < 1e-12);
    assert!(relative_real(model.proportional()[(0, 0)], shunt) < 1e-12);

    let exact: Vec<_> = frequencies
        .iter()
        .map(|&f| {
            ComplexMatrix::from_element(1, 1, one_port_reflection(1.0 / admittance(s_at(f)), 50.0))
        })
        .collect();
    let error = rms_s_error(model, &frequencies, &[50.0], &exact);
    eprintln!(
        "two-branch RC, order 2, two real poles: S error {error:e} in {} relocations",
        fit.iterations()
    );
    assert!(error <= S_ERROR_BOUND);

    // One pole more than the circuit has: the extra pole carries no residue.
    let fit = fit_admittance(&samples, &settings(3, 0)).unwrap();
    let model = fit.model();
    assert_strictly_stable(model);
    assert_eq!(model.poles().len(), 3);
    let magnitudes: Vec<f64> = model
        .residues()
        .iter()
        .map(|residue| residue[(0, 0)].re.abs())
        .collect();
    let largest = magnitudes.iter().copied().fold(0.0, f64::max);
    let smallest = magnitudes.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(smallest < 1e-9 * largest, "{magnitudes:?}");
    assert!(rms_s_error(model, &frequencies, &[50.0], &exact) <= S_ERROR_BOUND);
}

const COUPLING: (f64, f64) = (25.0, 2.0e-12);
const BRANCHES: [(f64, f64, f64); 2] = [(5.0, 10.0e-9, 1.0e-12), (8.0, 20.0e-9, 0.5e-12)];
const SHUNTS: [(f64, f64); 2] = [(1.0 / 100.0, 0.3e-12), (1.0 / 150.0, 0.7e-12)];

/// Two nodes over a common ground. Each node has a series RLC branch to
/// ground, a conductance and a capacitor to ground; a series RC branch joins
/// the nodes. Two conjugate pairs, one real pole, `D` and `E` populated.
fn coupled_two_port() -> (Vec<f64>, Vec<ComplexMatrix>) {
    // Band 10 MHz to 10 GHz, 100 logarithmically spaced samples.
    let frequencies = log_band(100, 1.0e7, 1.0e10);
    let admittances = frequencies
        .iter()
        .map(|&frequency| {
            let s = s_at(frequency);
            let series = |r: f64, l: f64, c: f64| 1.0 / (r + s * l + 1.0 / (s * c));
            let ya = series(BRANCHES[0].0, BRANCHES[0].1, BRANCHES[0].2);
            let yb = series(BRANCHES[1].0, BRANCHES[1].1, BRANCHES[1].2);
            let yc = s * COUPLING.1 / (1.0 + s * COUPLING.0 * COUPLING.1);
            ComplexMatrix::from_fn(2, 2, |row, column| match (row, column) {
                (0, 0) => ya + yc + SHUNTS[0].0 + s * SHUNTS[0].1,
                (1, 1) => yb + yc + SHUNTS[1].0 + s * SHUNTS[1].1,
                _ => -yc,
            })
        })
        .collect();
    (frequencies, admittances)
}

#[test]
fn fits_a_coupled_two_port_with_real_and_complex_poles() {
    let (frequencies, admittances) = coupled_two_port();
    let samples = YParameters::new(frequencies.clone(), admittances.clone()).unwrap();
    // Order 5: one real pole and two conjugate pairs.
    let fit = fit_admittance(&samples, &settings(1, 2)).unwrap();
    let model = fit.model();

    assert_strictly_stable(model);
    assert_reciprocal(model, &frequencies);
    assert_conjugate(model, &frequencies);

    // Branch poles: the RC coupling and the two RLC characteristic roots,
    // ascending by (Re, Im) with the positive imaginary part first.
    let mut expected = vec![c(-1.0 / (COUPLING.0 * COUPLING.1), 0.0)];
    for &(r, l, capacitance) in &BRANCHES {
        let alpha = r / (2.0 * l);
        let beta = (1.0 / (l * capacitance) - alpha * alpha).sqrt();
        expected.push(c(-alpha, beta));
        expected.push(c(-alpha, -beta));
    }
    assert_eq!(model.poles().len(), 5);
    for (found, want) in model.poles().iter().zip(&expected) {
        assert!(relative(*found, *want) < 1e-9, "{found} vs {want}");
    }
    // The coupling branch: sC/(1 + sRC) = 1/R − (1/(R²C))/(s + 1/(RC)),
    // entering the node equations with both signs and adding 1/R to the
    // diagonal at infinity.
    let (rc, cc) = COUPLING;
    for (row, &(conductance, capacitance)) in SHUNTS.iter().enumerate() {
        for column in 0..2 {
            let diagonal = row == column;
            // Minus 1/(R²C) where the branch meets the node, plus 1/(R²C)
            // across the two nodes.
            let sign = if diagonal { -1.0 } else { 1.0 };
            assert!(
                relative_real(model.residues()[0][(row, column)].re, sign / (rc * rc * cc)) < 1e-9,
                "{}",
                model.residues()[0][(row, column)]
            );
            assert_eq!(model.residues()[0][(row, column)].im, 0.0);
            // The branch also adds 1/R to its node at infinity, and only
            // the shunt capacitors contribute to E, on the diagonal.
            let direct = if diagonal {
                conductance + 1.0 / rc
            } else {
                -1.0 / rc
            };
            assert!(relative_real(model.direct()[(row, column)], direct) < 1e-12);
            let proportional = if diagonal { capacitance } else { 0.0 };
            assert!((model.proportional()[(row, column)] - proportional).abs() < 1e-24);
        }
    }

    for references in [&[50.0, 50.0], &[50.0, 75.0]] {
        let exact: Vec<_> = admittances
            .iter()
            .map(|y| two_port_scattering(y, references))
            .collect();
        // The fixture is coupled: the fit has to reproduce an off-diagonal S.
        assert!(exact.iter().all(|s| s[(0, 1)].norm() > 1.0e-4));
        let error = rms_s_error(model, &frequencies, references, &exact);
        eprintln!(
            "coupled two-port, order 5, references {references:?}: S error {error:e} in {} relocations",
            fit.iterations()
        );
        assert!(error <= S_ERROR_BOUND);
    }

    // The scattering route fits the same samples to the same poles.
    let network = samples.to_scattering(&[50.0, 75.0]).unwrap();
    let via_scattering = fit_scattering(&network, &settings(1, 2)).unwrap();
    assert_eq!(via_scattering.model().poles().len(), 5);
    for (a, b) in via_scattering.model().poles().iter().zip(model.poles()) {
        assert!(relative(*a, *b) < 1e-9);
    }
}

/// An in-band skin-effect approximation: `Z = Z0·sqrt(1 + s/ωc)`, a branch
/// point in the left half-plane where a pole-residue model has poles.
#[test]
fn fits_a_skin_effect_impedance_with_log_spaced_real_poles() {
    // Band 1 MHz to 10 GHz, 120 logarithmically spaced samples, order 12:
    // twelve real poles.
    let (z0, corner) = (50.0, 1.0e8);
    let impedance = |s: Complex<f64>| z0 * (Complex::from(1.0) + s / (TAU * corner)).sqrt();
    let frequencies = log_band(120, 1.0e6, 1.0e10);
    let samples = one_port(&frequencies, |s| 1.0 / impedance(s));
    let fit = fit_admittance(&samples, &settings(12, 0)).unwrap();
    let model = fit.model();

    assert_strictly_stable(model);
    assert_eq!(model.poles().len(), 12);
    assert!(model.poles().iter().all(|pole| pole.im == 0.0));
    let exact: Vec<_> = frequencies
        .iter()
        .map(|&f| ComplexMatrix::from_element(1, 1, one_port_reflection(impedance(s_at(f)), 50.0)))
        .collect();
    let error = rms_s_error(model, &frequencies, &[50.0], &exact);
    eprintln!(
        "skin effect, order 12, real poles: S error {error:e} in {} relocations",
        fit.iterations()
    );
    assert!(error <= S_ERROR_BOUND);
    assert!(fit.rms_error() < 1e-6);
}

#[test]
fn is_deterministic() {
    let (frequencies, admittances) = coupled_two_port();
    let samples = YParameters::new(frequencies, admittances).unwrap();
    let first = fit_admittance(&samples, &settings(1, 2)).unwrap();
    let second = fit_admittance(&samples, &settings(1, 2)).unwrap();
    assert_eq!(first, second);

    let impatient = FitSettings {
        max_iterations: 1,
        ..settings(1, 2)
    };
    let failure = fit_admittance(&samples, &impatient);
    assert_eq!(failure, fit_admittance(&samples, &impatient));
    assert!(matches!(failure, Err(FitError::NoConvergence { .. })));
}

#[test]
fn accepts_zero_unsorted_and_repeated_samples() {
    let (r, l, capacitance) = (10.0, 10.0e-9, 1.0e-12);
    // The series RLC is an open at 0 Hz.
    let admittance = |s: Complex<f64>| {
        if s == Complex::from(0.0) {
            Complex::from(0.0)
        } else {
            1.0 / (r + s * l + 1.0 / (s * capacitance))
        }
    };
    let mut frequencies = log_band(60, 1.0e8, 1.0e10);
    frequencies.push(0.0);
    frequencies.push(2.5e9);
    frequencies.push(2.5e9);
    frequencies.rotate_left(17);
    let samples = one_port(&frequencies, admittance);
    let fit = fit_admittance(&samples, &settings(0, 1)).unwrap();
    assert_strictly_stable(fit.model());

    let mut sorted = frequencies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let fitted = fit.model().to_admittance(&sorted).unwrap();
    for (&frequency, matrix) in sorted.iter().zip(fitted.matrices()) {
        let error = (matrix[(0, 0)] - admittance(s_at(frequency))).norm();
        assert!(
            error <= 1e-12 * matrix[(0, 0)].norm() + 1e-15,
            "{error:e} at {frequency} Hz"
        );
    }
}

fn nearly_diagonal_two_port(
    off_diagonal: impl Fn(Complex<f64>) -> [Complex<f64>; 2],
) -> Vec<ComplexMatrix> {
    log_band(40, 1.0e7, 1.0e10)
        .iter()
        .map(|&frequency| {
            let s = s_at(frequency);
            let [upper, lower] = off_diagonal(s);
            ComplexMatrix::from_fn(2, 2, |row, column| match (row, column) {
                (0, 0) => 1.0 / 50.0 + s * 1.0e-12,
                (1, 1) => 1.0 / 75.0 + s * 2.0e-12,
                (0, 1) => upper,
                _ => lower,
            })
        })
        .collect()
}

#[test]
fn rejects_asymmetric_samples_beyond_the_tolerance() {
    let matrices = nearly_diagonal_two_port(|s| {
        let direction = s / s.norm();
        [direction * 1.0e-3, direction * 2.0e-3]
    });
    let peak = matrices
        .iter()
        .flat_map(|matrix| matrix.iter().map(|value| value.norm()))
        .fold(0.0, f64::max);
    let asymmetry = (matrices[0][(0, 1)] - matrices[0][(1, 0)]).norm() / peak;
    assert!((asymmetry - 1.0e-3 / peak).abs() < 1e-16);
    let frequencies = log_band(40, 1.0e7, 1.0e10);
    let samples = YParameters::new(frequencies, matrices).unwrap();
    let error = fit_admittance(&samples, &settings(1, 1)).unwrap_err();
    assert_eq!(
        error,
        FitError::NonReciprocal {
            sample: 0,
            row: 0,
            column: 1,
            asymmetry,
            tolerance: 1.0e-9,
        }
    );
    assert!(error.to_string().contains("not reciprocal"));
}

#[test]
fn averages_samples_that_are_asymmetric_within_the_tolerance() {
    let coupling = |s: Complex<f64>| 1.0 / (20.0 + 1.0 / (s * 3.0e-12));
    // 5e-13 siemens of asymmetry at every sample: above 1e-12·max|Y| and
    // below 1e-9·max|Y|.
    let nearly = nearly_diagonal_two_port(|s| {
        let symmetric = -coupling(s);
        [symmetric + 5.0e-13, symmetric]
    });
    // The fit is that of the two triangles averaged, entry for entry.
    let averaged: Vec<_> = nearly
        .iter()
        .map(|matrix| {
            let mut matrix = matrix.clone();
            let mean = (matrix[(0, 1)] + matrix[(1, 0)]) * 0.5;
            matrix[(0, 1)] = mean;
            matrix[(1, 0)] = mean;
            matrix
        })
        .collect();
    let frequencies = log_band(40, 1.0e7, 1.0e10);
    let nearly = YParameters::new(frequencies.clone(), nearly).unwrap();
    let averaged = YParameters::new(frequencies.clone(), averaged).unwrap();
    let fit = fit_admittance(&nearly, &settings(1, 1)).unwrap();
    let reference = fit_admittance(&averaged, &settings(1, 1)).unwrap();
    assert_eq!(fit.model(), reference.model());
    assert_eq!(fit.iterations(), reference.iterations());
    assert_eq!(fit.pole_shift(), reference.pole_shift());
    // The deviation from the asymmetric samples is the averaged asymmetry.
    assert!(fit.rms_error() < 1e-9);
    assert!(reference.rms_error() < 1e-12);
    assert_reciprocal(fit.model(), &frequencies);

    // The same asymmetry fails when the tolerance is tighter than it.
    let strict = FitSettings {
        reciprocity_tolerance: 1.0e-12,
        ..settings(1, 1)
    };
    assert!(matches!(
        fit_admittance(&nearly, &strict),
        Err(FitError::NonReciprocal {
            sample: 0,
            row: 0,
            column: 1,
            ..
        })
    ));
}

#[test]
fn reports_too_few_samples_for_the_order() {
    let five = one_port(&log_band(5, 1.0e8, 1.0e9), |s| 1.0 / (50.0 + s * 1.0e-9));
    // Order 4 with one response: 1·(4 + 2) + 4 = 10 unknowns against 10
    // equations from 5 samples, so one more sample is needed.
    assert_eq!(
        fit_admittance(&five, &settings(0, 2)),
        Err(FitError::TooFewSamples {
            samples: 5,
            required: 6
        })
    );
    // Order 2 needs 1·(2 + 2) + 2 = 6 equations: four samples at least.
    let three = one_port(&log_band(3, 1.0e8, 1.0e9), |s| 1.0 / (50.0 + s * 1.0e-9));
    assert_eq!(
        fit_admittance(&three, &settings(2, 0)),
        Err(FitError::TooFewSamples {
            samples: 3,
            required: 4
        })
    );
    // Order 1 needs 1·(1 + 2) + 1 = 4 equations: three samples do.
    assert!(fit_admittance(&three, &settings(1, 0)).is_ok());
}

#[test]
fn reports_invalid_settings() {
    let (frequencies, admittances) = coupled_two_port();
    let samples = YParameters::new(frequencies, admittances).unwrap();
    let valid = settings(1, 2);

    assert_eq!(
        fit_admittance(
            &samples,
            &FitSettings {
                real_poles: 0,
                conjugate_pairs: 0,
                ..valid
            }
        ),
        Err(FitError::NoPoles)
    );
    assert_eq!(
        fit_admittance(
            &samples,
            &FitSettings {
                max_iterations: 0,
                ..valid
            }
        ),
        Err(FitError::IterationLimit { limit: 0 })
    );
    for tolerance in [0.0, -1.0e-6, f64::INFINITY] {
        assert_eq!(
            fit_admittance(&samples, &FitSettings { tolerance, ..valid }),
            Err(FitError::Tolerance { value: tolerance })
        );
    }
    assert!(matches!(
        fit_admittance(&samples, &FitSettings { tolerance: f64::NAN, ..valid }),
        Err(FitError::Tolerance { value }) if value.is_nan()
    ));
    for reciprocity_tolerance in [-1.0e-9, f64::INFINITY] {
        assert_eq!(
            fit_admittance(
                &samples,
                &FitSettings {
                    reciprocity_tolerance,
                    ..valid
                }
            ),
            Err(FitError::ReciprocityTolerance {
                value: reciprocity_tolerance
            })
        );
    }
    assert!(matches!(
        fit_admittance(
            &samples,
            &FitSettings { reciprocity_tolerance: f64::NAN, ..valid }
        ),
        Err(FitError::ReciprocityTolerance { value }) if value.is_nan()
    ));
    assert!(fit_admittance(
        &samples,
        &FitSettings {
            reciprocity_tolerance: 0.0,
            ..valid
        }
    )
    .is_ok());
}

#[test]
fn reports_a_network_without_admittance() {
    // A short: I + S is singular, so Y does not exist at the sample.
    let scattering = ComplexMatrix::from_element(1, 1, real(-1.0));
    let network = Network::new(vec![1.0e9], vec![50.0], vec![scattering]).unwrap();
    let error = fit_scattering(&network, &settings(1, 0)).unwrap_err();
    assert_eq!(
        error,
        FitError::Network(NetworkError::Singular {
            step: ConversionStep::ScatteringToAdmittance,
            sample: Some(0),
        })
    );
    assert!(error.to_string().contains("no admittance"));

    // Non-finite samples are refused by the sample type, before any fit.
    let non_finite = ComplexMatrix::from_element(1, 1, c(f64::NAN, 0.0));
    assert_eq!(
        YParameters::new(vec![1.0e9], vec![non_finite]),
        Err(NetworkError::MatrixValue {
            sample: Some(0),
            row: 0,
            column: 0,
        })
    );
    // So is a matrix shape that changes between samples.
    assert!(matches!(
        YParameters::new(
            vec![1.0e9, 2.0e9],
            vec![ComplexMatrix::zeros(1, 1), ComplexMatrix::zeros(2, 2)]
        ),
        Err(NetworkError::MatrixShape {
            sample: Some(1),
            ..
        })
    ));
}

#[test]
fn reports_non_convergence_within_a_small_iteration_limit() {
    let (frequencies, admittances) = coupled_two_port();
    let samples = YParameters::new(frequencies, admittances).unwrap();
    // The coupled fixture settles its poles in two relocations; one is not
    // enough for this tolerance.
    let error = fit_admittance(
        &samples,
        &FitSettings {
            max_iterations: 1,
            tolerance: 1.0e-14,
            ..settings(1, 2)
        },
    )
    .unwrap_err();
    match error {
        FitError::NoConvergence {
            iterations,
            shift,
            tolerance,
        } => {
            assert_eq!(iterations, 1);
            assert_eq!(tolerance, 1.0e-14);
            assert!(shift > tolerance);
        }
        other => panic!("expected NoConvergence, got {other:?}"),
    }
    assert!(error.to_string().contains("did not converge"));
    // Two relocations are enough for the default tolerance.
    assert_eq!(
        fit_admittance(&samples, &settings(1, 2))
            .unwrap()
            .iterations(),
        2
    );
}

#[test]
fn reports_a_band_without_a_positive_frequency() {
    let samples = one_port(&[0.0, 0.0, 0.0], |s| 1.0 / (50.0 + s));
    assert_eq!(
        fit_admittance(&samples, &settings(1, 0)),
        Err(FitError::DegenerateBand { samples: 3 })
    );
}

const OFF_DIAGONAL: [Complex<f64>; 4] = [
    Complex::new(1.0e-3, 2.0e-4),
    Complex::new(-3.0e-4, 1.0e-4),
    Complex::new(-3.0e-4, 1.0e-4),
    Complex::new(0.0, -5.0e-4),
];
const REAL_RESIDUE: [f64; 4] = [1.0e-3, 5.0e-4, 5.0e-4, 2.0e-3];
const DIRECT: [f64; 4] = [1.0e-3, 2.0e-4, 2.0e-4, 3.0e-3];
const PROPORTIONAL: [f64; 4] = [1.0e-12, 0.0, 0.0, 2.0e-12];

fn square(values: &[Complex<f64>]) -> ComplexMatrix {
    ComplexMatrix::from_row_slice(2, 2, values)
}

fn square_real(values: &[f64]) -> RealMatrix {
    RealMatrix::from_row_slice(2, 2, values)
}

/// Given out of canonical order: a pair first, with its negative-imaginary
/// member first, then the real pole.
fn model_with_off_diagonal_terms() -> RationalAdmittance {
    RationalAdmittance::new(
        vec![c(-2.0e9, -3.0e9), c(-1.0e9, 0.0), c(-2.0e9, 3.0e9)],
        vec![
            square(&OFF_DIAGONAL).map(|value| value.conj()),
            square_real(&REAL_RESIDUE).map(Complex::from),
            square(&OFF_DIAGONAL),
        ],
        square_real(&DIRECT),
        square_real(&PROPORTIONAL),
    )
    .unwrap()
}

#[test]
fn evaluation_matches_an_independent_value_with_off_diagonal_entries() {
    let model = model_with_off_diagonal_terms();
    assert_eq!(model.ports(), 2);
    assert!(model.is_stable());

    let frequency = 731.25e6;
    let s = c(0.0, TAU * frequency);
    // Entry by entry from the fixture tables, with explicit arithmetic.
    let mut expected = ComplexMatrix::zeros(2, 2);
    for row in 0..2 {
        for column in 0..2 {
            let index = 2 * row + column;
            let mut value = c(DIRECT[index], 0.0) + s * PROPORTIONAL[index];
            value += OFF_DIAGONAL[index] / (s - c(-2.0e9, 3.0e9));
            value += OFF_DIAGONAL[index].conj() / (s - c(-2.0e9, -3.0e9));
            value += Complex::from(REAL_RESIDUE[index]) / (s + 1.0e9);
            expected[(row, column)] = value;
        }
    }
    let fitted = model.evaluate(frequency);
    for index in 0..4 {
        assert!(
            (fitted[index] - expected[index]).norm() < 1e-13 * expected[index].norm(),
            "{} vs {}",
            fitted[index],
            expected[index]
        );
    }
    // The off-diagonal entries are populated, reciprocal and conjugate.
    assert!(fitted[(0, 1)].norm() > 1.0e-6);
    assert_eq!(fitted[(0, 1)], fitted[(1, 0)]);
    assert_eq!(fitted, model.evaluate_at(s));
    let mirrored = model.evaluate_at(-s);
    for index in 0..4 {
        assert!((mirrored[index] - fitted[index].conj()).norm() < 1e-15 * fitted[index].norm());
    }
    assert_eq!(
        model.to_admittance(&[frequency]).unwrap().matrices()[0],
        fitted
    );

    // At a pole the evaluation is not finite.
    let on_pole = model.evaluate_at(c(-1.0e9, 0.0));
    assert!(!on_pole[(0, 0)].is_finite());
}

#[test]
fn model_represents_unstable_poles_and_reports_them() {
    let residue = ComplexMatrix::from_element(1, 1, real(1.0));
    let direct = RealMatrix::from_element(1, 1, 0.0);
    let build = |poles: Vec<Complex<f64>>, residues: Vec<ComplexMatrix>| {
        RationalAdmittance::new(poles, residues, direct.clone(), direct.clone())
    };

    let unstable = build(vec![c(1.0e9, 0.0)], vec![residue.clone()]).unwrap();
    assert!(!unstable.is_stable());
    assert_eq!(unstable.poles(), &[c(1.0e9, 0.0)]);
    let on_axis = build(vec![c(0.0, 0.0)], vec![residue.clone()]).unwrap();
    assert!(!on_axis.is_stable());
    let pair = build(
        vec![c(1.0e9, 2.0e9), c(1.0e9, -2.0e9)],
        vec![residue.clone(), residue.clone()],
    )
    .unwrap();
    assert!(!pair.is_stable());
}

#[test]
fn model_rejects_invalid_input() {
    let direct = RealMatrix::from_element(1, 1, 1.0e-3);
    let residue = ComplexMatrix::from_element(1, 1, real(1.0));
    let symmetric = square_real(&[1.0, 2.0, 2.0, 4.0]);
    let build = |poles: Vec<Complex<f64>>,
                 residues: Vec<ComplexMatrix>,
                 direct: RealMatrix,
                 proportional: RealMatrix| {
        RationalAdmittance::new(poles, residues, direct, proportional)
    };

    assert_eq!(
        build(
            vec![c(-1.0, 0.0)],
            Vec::new(),
            direct.clone(),
            direct.clone()
        ),
        Err(ModelError::PoleCount {
            poles: 1,
            residues: 0
        })
    );
    assert_eq!(
        build(
            Vec::new(),
            Vec::new(),
            RealMatrix::zeros(0, 0),
            direct.clone()
        ),
        Err(ModelError::NoPorts)
    );
    assert_eq!(
        build(
            Vec::new(),
            Vec::new(),
            RealMatrix::zeros(1, 2),
            direct.clone()
        ),
        Err(ModelError::Shape {
            matrix: ModelMatrix::Direct,
            rows: 1,
            columns: 2,
            expected: 1
        })
    );
    assert_eq!(
        build(
            Vec::new(),
            Vec::new(),
            direct.clone(),
            RealMatrix::zeros(2, 2)
        ),
        Err(ModelError::Shape {
            matrix: ModelMatrix::Proportional,
            rows: 2,
            columns: 2,
            expected: 1
        })
    );
    assert_eq!(
        build(
            vec![c(-1.0, 0.0)],
            vec![ComplexMatrix::zeros(2, 2)],
            direct.clone(),
            direct.clone()
        ),
        Err(ModelError::Shape {
            matrix: ModelMatrix::Residue(0),
            rows: 2,
            columns: 2,
            expected: 1
        })
    );
    let non_finite_pole = build(
        vec![c(f64::NAN, 0.0)],
        vec![residue.clone()],
        direct.clone(),
        direct.clone(),
    );
    assert!(matches!(
        non_finite_pole,
        Err(ModelError::PoleValue { pole: 0, value }) if value.is_nan()
    ));
    assert_eq!(
        build(
            Vec::new(),
            Vec::new(),
            RealMatrix::from_element(1, 1, f64::INFINITY),
            direct.clone()
        ),
        Err(ModelError::MatrixValue {
            matrix: ModelMatrix::Direct,
            row: 0,
            column: 0
        })
    );
    assert_eq!(
        build(
            vec![c(-1.0, 0.0)],
            vec![ComplexMatrix::from_element(1, 1, c(1.0, f64::NAN))],
            direct.clone(),
            direct.clone()
        ),
        Err(ModelError::MatrixValue {
            matrix: ModelMatrix::Residue(0),
            row: 0,
            column: 0
        })
    );

    let skewed = square_real(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        build(Vec::new(), Vec::new(), skewed.clone(), symmetric.clone()),
        Err(ModelError::MatrixSymmetry {
            matrix: ModelMatrix::Direct,
            row: 0,
            column: 1
        })
    );
    assert_eq!(
        build(Vec::new(), Vec::new(), symmetric.clone(), skewed.clone()),
        Err(ModelError::MatrixSymmetry {
            matrix: ModelMatrix::Proportional,
            row: 0,
            column: 1
        })
    );
    let skewed_residue = square_real(&[1.0, 2.0, 3.0, 4.0]).map(Complex::from);
    assert_eq!(
        build(
            vec![c(-1.0, 0.0)],
            vec![skewed_residue],
            symmetric.clone(),
            symmetric.clone()
        ),
        Err(ModelError::MatrixSymmetry {
            matrix: ModelMatrix::Residue(0),
            row: 0,
            column: 1
        })
    );
    assert_eq!(
        build(
            vec![c(-1.0, 1.0)],
            vec![residue.clone()],
            direct.clone(),
            direct.clone()
        ),
        Err(ModelError::UnpairedPole {
            pole: 0,
            value: c(-1.0, 1.0)
        })
    );
    // Two poles of one pair whose residues are not conjugate.
    assert_eq!(
        build(
            vec![c(-1.0, 1.0), c(-1.0, -1.0)],
            vec![
                ComplexMatrix::from_element(1, 1, c(1.0, 1.0)),
                residue.clone()
            ],
            direct.clone(),
            direct.clone()
        ),
        Err(ModelError::UnpairedResidue {
            pole: 0,
            partner: 1
        })
    );
    assert_eq!(
        build(
            vec![c(-1.0, 0.0)],
            vec![ComplexMatrix::from_element(1, 1, c(1.0, 1.0))],
            direct.clone(),
            direct.clone()
        ),
        Err(ModelError::ComplexResidue {
            pole: 0,
            row: 0,
            column: 0
        })
    );

    let messages = [
        ModelError::PoleCount {
            poles: 1,
            residues: 0,
        },
        ModelError::NoPorts,
        ModelError::Shape {
            matrix: ModelMatrix::Residue(3),
            rows: 1,
            columns: 2,
            expected: 1,
        },
        ModelError::PoleValue {
            pole: 0,
            value: c(f64::NAN, 0.0),
        },
        ModelError::MatrixValue {
            matrix: ModelMatrix::Proportional,
            row: 0,
            column: 0,
        },
        ModelError::MatrixSymmetry {
            matrix: ModelMatrix::Residue(2),
            row: 0,
            column: 1,
        },
        ModelError::UnpairedPole {
            pole: 0,
            value: c(-1.0, 1.0),
        },
        ModelError::UnpairedResidue {
            pole: 0,
            partner: 1,
        },
        ModelError::ComplexResidue {
            pole: 0,
            row: 0,
            column: 0,
        },
    ];
    for message in messages.map(|error| error.to_string()) {
        assert!(!message.is_empty(), "empty message");
        eprintln!("{message}");
    }
}

#[test]
fn model_stores_poles_in_canonical_order() {
    let model = model_with_off_diagonal_terms();
    assert_eq!(
        model.poles(),
        &[c(-1.0e9, 0.0), c(-2.0e9, 3.0e9), c(-2.0e9, -3.0e9)]
    );
    assert_eq!(
        model.residues()[0],
        square_real(&REAL_RESIDUE).map(Complex::from)
    );
    assert_eq!(model.residues()[1], square(&OFF_DIAGONAL));
    assert_eq!(
        model.residues()[2],
        square(&OFF_DIAGONAL).map(|value| value.conj())
    );
    assert_eq!(model.direct(), &square_real(&DIRECT));
    assert_eq!(model.proportional(), &square_real(&PROPORTIONAL));
}

/// A resistive three-port with 1 pF at each port: every response is a
/// constant plus `jωC`, so the pole-residue columns of the fit are dependent.
/// With unchecked nalgebra 0.35.0 factors this returned, without an error, a
/// model whose RMS admittance error was about 4e-5 S.
#[test]
fn rank_deficient_fit_of_a_resistive_three_port_is_exact() {
    let conductance = [0.04, 0.03, -0.03, 0.03, -0.06, 0.03, -0.03, 0.03, -0.08];
    let frequencies: Vec<f64> = (1..=12).map(|k| f64::from(k) * 1.0e8).collect();
    let matrices = frequencies
        .iter()
        .map(|&frequency| {
            ComplexMatrix::from_fn(3, 3, |row, column| {
                let capacitance = if row == column { 1.0e-12 } else { 0.0 };
                c(conductance[3 * row + column], 0.0) + s_at(frequency) * capacitance
            })
        })
        .collect();
    let samples = YParameters::new(frequencies, matrices).unwrap();
    let settings = FitSettings {
        max_iterations: 2,
        tolerance: 1.0e-9,
        ..settings(3, 4)
    };
    let fit = fit_admittance(&samples, &settings).unwrap();
    assert!(fit.rms_error() < 1.0e-10, "RMS {}", fit.rms_error());
}
