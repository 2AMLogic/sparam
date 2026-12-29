//! Passivity enforcement fixtures for `sparam::passivity`.
//!
//! Each fixture is a passive network whose samples are exact, and a fitted
//! model that differs from it in one residue: a resonance dip, or the coupling
//! of a branch, is a little too strong and the conductance dips below zero in
//! a narrow band. The correction is checked against the continuous
//! verification, against the structure of the model, and against an
//! independent computation of the S-parameter error.

use sparam::network::{Complex, ComplexMatrix, Network, NetworkError, YParameters};
use sparam::passivity::{
    enforce_passivity, verify_passivity, EnforcementError, EnforcementResult, EnforcementSettings,
    PassivityError, Unresolved, Verdict, MAX_STATES, SWEEP_POINTS,
};
use sparam::vecfit::{fit_admittance, FitSettings, RationalAdmittance, RealMatrix};

const TAU: f64 = 2.0 * std::f64::consts::PI;
/// Largest sample frequency of the fixtures, in hertz.
const F_MAX: f64 = 1.0e10;
/// Samples per decade of the logarithmic frequency axis, 1 MHz to 10 GHz.
const SAMPLES_PER_DECADE: usize = 40;
/// Bound on the S-parameter error of the repaired fixtures.
const ERROR_BOUND: f64 = 0.01;
const SETTINGS: EnforcementSettings = EnforcementSettings { max_iterations: 40 };

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

fn square(rows: &[f64]) -> RealMatrix {
    let ports = if rows.len() == 1 { 1 } else { 2 };
    RealMatrix::from_row_slice(ports, ports, rows)
}

fn complex(rows: &[f64], factor: Complex<f64>) -> ComplexMatrix {
    square(rows).map(|value| factor * value)
}

fn model(
    terms: Vec<(Complex<f64>, ComplexMatrix)>,
    direct: &[f64],
    proportional: &[f64],
) -> RationalAdmittance {
    let (poles, residues) = terms.into_iter().unzip();
    RationalAdmittance::new(poles, residues, square(direct), square(proportional)).unwrap()
}

/// The two terms of `weights · 2σs/(s² + 2σs + ω₀²)`, whose real part on the
/// axis is `weights · u(ω)`, `u = 4σ²ω²/((ω₀² − ω²)² + 4σ²ω²)`, `u(ω₀) = 1`.
fn resonance(f0: f64, width_hz: f64, weights: &[f64]) -> Vec<(Complex<f64>, ComplexMatrix)> {
    let (w0, sigma) = (TAU * f0, TAU * width_hz);
    let pole = c(-sigma, (w0 * w0 - sigma * sigma).sqrt());
    let factor = pole * (2.0 * sigma) / (pole - pole.conj());
    vec![
        (pole, complex(weights, factor)),
        (pole.conj(), complex(weights, factor.conj())),
    ]
}

/// `weights · a/(s + a)`: a real pole whose DC contribution is `weights`.
fn real_pole(f_pole: f64, weights: &[f64]) -> Vec<(Complex<f64>, ComplexMatrix)> {
    let a = TAU * f_pole;
    vec![(c(-a, 0.0), complex(weights, c(a, 0.0)))]
}

fn frequencies() -> Vec<f64> {
    let count = 3 * SAMPLES_PER_DECADE;
    (0..count)
        .map(|k| 1.0e7 * 1000.0_f64.powf(k as f64 / (count - 1) as f64))
        .collect()
}

fn samples_of(physical: &RationalAdmittance, references: &[f64]) -> Network {
    let frequencies = frequencies();
    let admittances: Vec<_> = frequencies.iter().map(|&f| physical.evaluate(f)).collect();
    YParameters::new(frequencies, admittances)
        .unwrap()
        .to_scattering(references)
        .unwrap()
}

/// One-port: a shunt conductor and capacitor with a series R-L branch and a
/// resonance whose real part dips, with `weight` the depth of the dip.
fn one_port(weight: f64) -> RationalAdmittance {
    model(
        [
            real_pole(1.0e8, &[0.03]),
            resonance(4.0e8, 2.0e7, &[weight]),
        ]
        .concat(),
        &[0.02],
        &[1.0e-13],
    )
}

/// Two-port with equal shunt conductors and a resonance whose off-diagonal
/// coupling `h` exceeds what the conductors can carry: `Re Y = [[g, h·u],
/// [h·u, g]]`, `λ_min = g − h·u`.
fn coupled_two_port(h: f64) -> RationalAdmittance {
    model(
        resonance(4.0e8, 2.0e7, &[0.0, h, h, 0.0]),
        &[0.02, 0.0, 0.0, 0.02],
        &[0.0; 4],
    )
}

/// Two-port with unequal conductors and capacitors, a series R-L branch into
/// port 1 and a resonance whose diagonal and off-diagonal weights compete.
fn asymmetric_two_port(h: f64) -> RationalAdmittance {
    model(
        [
            real_pole(1.0e8, &[0.03, 0.0, 0.0, 0.02]),
            resonance(4.0e8, 2.0e7, &[0.004, h, h, -0.006]),
        ]
        .concat(),
        &[0.02, 0.0, 0.0, 0.03],
        &[1.0e-13, 0.0, 0.0, 2.0e-13],
    )
}

/// Two-port Π network: shunt conductors and capacitors, and a series R-L
/// branch between the ports whose off-diagonal coupling is `k` times its
/// diagonal. `k = 1` is the physical branch; the smaller eigenvalue of
/// `Re Y` at DC is `g + 0.2·(1 − k)`.
fn pi_network(k: f64) -> RationalAdmittance {
    let terms: Vec<_> = real_pole(2.5e9 / TAU, &[1.0, -k, -k, 1.0])
        .into_iter()
        .map(|(pole, residue)| (pole, residue.map(|value| value * (5.0e8 / 2.5e9))))
        .collect();
    model(
        terms,
        &[0.01, 0.0, 0.0, 0.01],
        &[1.0e-13, 0.0, 0.0, 1.0e-13],
    )
}

fn enforce(fitted: &RationalAdmittance, samples: &Network) -> EnforcementResult {
    let before = verify_passivity(fitted, F_MAX).unwrap();
    assert_eq!(before.verdict, Verdict::Violating, "{before:?}");
    let result = enforce_passivity(fitted, samples, &SETTINGS).unwrap();
    assert_repaired(fitted, &result);
    result
}

/// The corrected model is passive at every frequency, the dense diagnostic
/// covers 0 Hz to ten times the largest sample frequency, and the poles, the
/// fixed terms and the residue structure are those of the input.
fn assert_repaired(input: &RationalAdmittance, result: &EnforcementResult) {
    let report = result.report();
    assert_eq!(report.verdict, Verdict::Passive, "{report:?}");
    assert!(report.violations.is_empty() && report.violation_count == 0);
    assert!(!report.violations_truncated);
    assert!(report.proportional_is_psd);
    assert!(result.iterations() >= 1);
    assert_eq!(report.sweep.stop_hz, 10.0 * F_MAX);
    assert_eq!(report.sweep.points, SWEEP_POINTS);
    assert!(report.sweep.min_eigenvalue >= -report.tolerance);
    assert!((0.0..=report.sweep.stop_hz).contains(&report.sweep.frequency_hz));
    assert!(report.dc_min_eigenvalue >= -report.tolerance);
    assert!(report.asymptotic_min_eigenvalue >= -report.tolerance);

    let corrected = result.model();
    assert_eq!(corrected.ports(), input.ports());
    assert_eq!(corrected.poles(), input.poles());
    assert_eq!(corrected.direct(), input.direct());
    assert_eq!(corrected.proportional(), input.proportional());
    assert!(corrected.is_stable());
    assert_eq!(corrected.residues().len(), input.residues().len());
    for (index, (pole, residue)) in corrected
        .poles()
        .iter()
        .zip(corrected.residues())
        .enumerate()
    {
        assert_eq!(residue, &residue.transpose());
        if pole.im == 0.0 {
            assert!(residue.iter().all(|value| value.im == 0.0), "{residue}");
        } else if pole.im > 0.0 {
            assert_eq!(corrected.poles()[index + 1], pole.conj());
            assert_eq!(
                corrected.residues()[index + 1],
                residue.map(|value| value.conj())
            );
        }
    }
    assert!(result.corrected_rms_error().is_finite());
}

/// The root mean square of the complex deviation from the samples, computed
/// here from the power-wave definition `S = (I − A)(I + A)⁻¹` with
/// `A = Z₀^{½} Y Z₀^{½}`, independent of the crate's conversion.
fn independent_rms(model: &RationalAdmittance, samples: &Network) -> f64 {
    let references = samples.reference_impedances();
    let roots: Vec<f64> = references.iter().map(|z| z.sqrt()).collect();
    let ports = samples.port_count();
    let identity = ComplexMatrix::identity(ports, ports);
    let mut sum = 0.0;
    for (frequency, sample) in samples.frequencies().iter().zip(samples.matrices()) {
        let admittance = model.evaluate(*frequency);
        let normalized = ComplexMatrix::from_fn(ports, ports, |row, column| {
            admittance[(row, column)] * (roots[row] * roots[column])
        });
        let scattering =
            (&identity - &normalized) * (&identity + &normalized).try_inverse().unwrap();
        sum += scattering
            .iter()
            .zip(sample.iter())
            .map(|(a, b)| (a - b).norm_sqr())
            .sum::<f64>();
    }
    (sum / (samples.sample_count() * ports * ports) as f64).sqrt()
}

fn assert_errors_match(result: &EnforcementResult, input: &RationalAdmittance, samples: &Network) {
    let original = independent_rms(input, samples);
    let corrected = independent_rms(result.model(), samples);
    assert!(
        (result.original_rms_error() - original).abs() <= 1e-9 * original.abs().max(1.0),
        "{} vs {original}",
        result.original_rms_error()
    );
    assert!(
        (result.corrected_rms_error() - corrected).abs() <= 1e-9 * corrected.abs().max(1.0),
        "{} vs {corrected}",
        result.corrected_rms_error()
    );
}

fn assert_close(actual: f64, expected: f64, scale: f64) {
    assert!(
        (actual - expected).abs() <= 1e-9 * scale,
        "{actual} differs from {expected}"
    );
}

#[test]
fn one_port_resonance_dip_is_repaired() {
    let physical = one_port(-0.021);
    let fitted = one_port(-0.025);
    let samples = samples_of(&physical, &[50.0]);
    let result = enforce(&fitted, &samples);
    assert_errors_match(&result, &fitted, &samples);
    assert!(result.corrected_rms_error() <= ERROR_BOUND, "{result:?}");
    assert!(result.corrected_rms_error() < result.original_rms_error());
}

#[test]
fn coupled_two_port_off_diagonal_violation_is_repaired_at_unequal_references() {
    let physical = coupled_two_port(0.019);
    let fitted = coupled_two_port(0.021);
    let samples = samples_of(&physical, &[50.0, 75.0]);
    assert_eq!(samples.reference_impedances(), &[50.0, 75.0]);
    let before = verify_passivity(&fitted, F_MAX).unwrap();
    assert_close(before.violations[0].min_eigenvalue, -0.001, 1.0);
    let result = enforce(&fitted, &samples);
    assert_errors_match(&result, &fitted, &samples);
    assert!(result.corrected_rms_error() <= ERROR_BOUND, "{result:?}");
}

#[test]
fn asymmetric_two_port_is_repaired() {
    let physical = asymmetric_two_port(0.0245);
    let fitted = asymmetric_two_port(0.0265);
    let samples = samples_of(&physical, &[50.0, 75.0]);
    let result = enforce(&fitted, &samples);
    assert_errors_match(&result, &fitted, &samples);
    assert!(result.corrected_rms_error() <= ERROR_BOUND, "{result:?}");
}

#[test]
fn pi_network_off_diagonal_coupling_is_repaired() {
    let physical = pi_network(1.0);
    let fitted = pi_network(1.1);
    let samples = samples_of(&physical, &[50.0, 50.0]);
    // The coupling exceeds the conductors by twice their margin at DC.
    let before = verify_passivity(&fitted, F_MAX).unwrap();
    assert_close(before.dc_min_eigenvalue, -0.01, 1.0);
    let result = enforce(&fitted, &samples);
    assert_errors_match(&result, &fitted, &samples);
    assert_close(result.report().dc_min_eigenvalue, 0.0, 1.0);
}

#[test]
fn violation_to_infinity_with_singular_direct_term_is_repaired() {
    // `y = −2a/(s + a)`, `D = 0`: `Re y = −2a²/(ω² + a²)` is negative at
    // every frequency and vanishes at infinity.
    let a = TAU * 1.0e8;
    let fitted = model(
        vec![(c(-a, 0.0), complex(&[1.0], c(-2.0 * a, 0.0)))],
        &[0.0],
        &[0.0],
    );
    let before = verify_passivity(&fitted, F_MAX).unwrap();
    assert_eq!(before.verdict, Verdict::Violating);
    assert_eq!(before.violations[0].start_hz, 0.0);
    let physical = model(
        vec![(c(-a, 0.0), complex(&[1.0], c(a, 0.0)))],
        &[0.0],
        &[0.0],
    );
    let samples = samples_of(&physical, &[50.0]);
    let result = enforce(&fitted, &samples);
    assert_errors_match(&result, &fitted, &samples);
    assert_eq!(result.report().asymptotic_min_eigenvalue, 0.0);
    assert_close(result.model().residues()[0][(0, 0)].re, 0.0, a);
}

#[test]
fn passive_input_is_returned_unchanged() {
    for passive in [
        one_port(-0.021),
        coupled_two_port(0.019),
        asymmetric_two_port(0.0245),
        pi_network(1.0),
        // A model that only touches the boundary is passive.
        coupled_two_port(0.02),
    ] {
        let references = vec![50.0; passive.ports()];
        let samples = samples_of(&passive, &references);
        let result = enforce_passivity(&passive, &samples, &SETTINGS).unwrap();
        assert_eq!(result.model(), &passive);
        assert_eq!(result.iterations(), 0);
        assert_eq!(result.original_rms_error(), result.corrected_rms_error());
        assert_eq!(result.original_rms_error(), 0.0);
        assert_eq!(result.report().verdict, Verdict::Passive);
    }
}

#[test]
fn non_psd_direct_term_is_not_repaired() {
    // `Re y = −1 + 2ap/(ω² + p²)`: negative for `ω > p` and at infinity.
    let p = TAU * 1.0e8;
    let one = model(
        vec![(c(-p, 0.0), complex(&[1.0], c(2.0 * p, 0.0)))],
        &[-1.0],
        &[0.0],
    );
    let samples = samples_of(&model(Vec::new(), &[1.0], &[0.0]), &[50.0]);
    assert_eq!(
        enforce_passivity(&one, &samples, &SETTINGS),
        Err(EnforcementError::DirectTerm {
            min_eigenvalue: -1.0
        })
    );
    assert!(enforce_passivity(&one, &samples, &SETTINGS)
        .unwrap_err()
        .to_string()
        .contains("direct term D"));

    // A two-port whose direct term has a negative eigenvalue, with a PSD residue.
    let two = model(
        real_pole(1.0e8, &[1.0, 0.0, 0.0, 1.0]),
        &[0.02, 0.0, 0.0, -0.01],
        &[0.0; 4],
    );
    let samples = samples_of(
        &model(
            real_pole(1.0e8, &[1.0, 0.0, 0.0, 1.0]),
            &[0.02, 0.0, 0.0, 0.01],
            &[0.0; 4],
        ),
        &[50.0, 50.0],
    );
    assert!(matches!(
        enforce_passivity(&two, &samples, &SETTINGS),
        Err(EnforcementError::DirectTerm { min_eigenvalue }) if (min_eigenvalue + 0.01).abs() < 1e-12
    ));
}

#[test]
fn non_psd_proportional_term_is_not_repaired() {
    let one = RationalAdmittance::new(
        Vec::new(),
        Vec::new(),
        RealMatrix::from_element(1, 1, 0.02),
        RealMatrix::from_element(1, 1, -1.0e-12),
    )
    .unwrap();
    let samples = samples_of(&one, &[50.0]);
    let error = enforce_passivity(&one, &samples, &SETTINGS).unwrap_err();
    assert!(matches!(
        error,
        EnforcementError::ProportionalTerm { min_eigenvalue } if (min_eigenvalue + 1.0e-12).abs() < 1e-20
    ));
    assert!(error.to_string().contains("proportional term E"));

    let two = model(
        Vec::new(),
        &[0.02, 0.0, 0.0, 0.02],
        &[1.0e-12, 2.0e-12, 2.0e-12, 1.0e-12],
    );
    let samples = samples_of(&two, &[50.0, 50.0]);
    assert!(matches!(
        enforce_passivity(&two, &samples, &SETTINGS),
        Err(EnforcementError::ProportionalTerm { min_eigenvalue }) if (min_eigenvalue + 1.0e-12).abs() < 1e-20
    ));
}

#[test]
fn exhausted_iterations_are_an_error() {
    let physical = asymmetric_two_port(0.0245);
    // A deep dip: its eigenvector turns with the residues, so the first
    // solve, which cannot anticipate that, leaves a violation.
    let fitted = asymmetric_two_port(0.03);
    let samples = samples_of(&physical, &[50.0, 75.0]);
    for limit in [1usize, 2] {
        let error = enforce_passivity(
            &fitted,
            &samples,
            &EnforcementSettings {
                max_iterations: limit,
            },
        )
        .unwrap_err();
        assert_eq!(error, EnforcementError::NoConvergence { iterations: limit });
        assert!(error.to_string().contains("still violates passivity"));
    }
    let result = enforce_passivity(
        &fitted,
        &samples,
        &EnforcementSettings { max_iterations: 40 },
    )
    .unwrap();
    assert_repaired(&fitted, &result);
    let error = enforce_passivity(
        &fitted,
        &samples,
        &EnforcementSettings { max_iterations: 0 },
    )
    .unwrap_err();
    assert_eq!(error, EnforcementError::IterationLimit { limit: 0 });
}

#[test]
fn unstable_inconclusive_and_unsupported_models_are_errors() {
    let passive = one_port(-0.021);
    let samples = samples_of(&passive, &[50.0]);
    let settings = SETTINGS;

    let unstable = model(
        vec![(c(1.0e8, 0.0), complex(&[1.0], c(1.0e8, 0.0)))],
        &[0.02],
        &[0.0],
    );
    assert_eq!(
        enforce_passivity(&unstable, &samples, &settings),
        Err(EnforcementError::Unstable)
    );

    let pole = c(-1.0e8, 0.0);
    let cancelling = model(
        vec![
            (pole, complex(&[1.0], c(1.0e30, 0.0))),
            (pole, complex(&[1.0], c(-1.0e30, 0.0))),
        ],
        &[1.0],
        &[0.0],
    );
    assert_eq!(
        enforce_passivity(&cancelling, &samples, &settings),
        Err(EnforcementError::Inconclusive(Unresolved::Rounding))
    );

    let terms = (0..=MAX_STATES)
        .map(|k| (c(-1.0e9 - k as f64, 0.0), complex(&[1.0], c(1.0e9, 0.0))))
        .collect();
    let oversized = model(terms, &[1.0], &[0.0]);
    assert_eq!(
        enforce_passivity(&oversized, &samples, &settings),
        Err(EnforcementError::Unsupported)
    );
}

#[test]
fn repeating_the_call_gives_the_same_result() {
    let physical = asymmetric_two_port(0.0245);
    let fitted = asymmetric_two_port(0.0265);
    let samples = samples_of(&physical, &[50.0, 75.0]);
    let first = enforce_passivity(&fitted, &samples, &SETTINGS).unwrap();
    let second = enforce_passivity(&fitted, &samples, &SETTINGS).unwrap();
    assert_eq!(first, second);
    let repeated = enforce_passivity(first.model(), &samples, &SETTINGS).unwrap();
    assert_eq!(repeated.model(), first.model());
    assert_eq!(repeated.iterations(), 0);
}

#[test]
fn largest_sample_frequency_bounds_the_diagnostic_whatever_the_sample_order() {
    let physical = coupled_two_port(0.019);
    let fitted = coupled_two_port(0.021);
    let ordered = samples_of(&physical, &[50.0, 50.0]);
    let mut frequencies = ordered.frequencies().to_vec();
    frequencies.reverse();
    let mut matrices = ordered.matrices().to_vec();
    matrices.reverse();
    let shuffled = Network::new(frequencies, vec![50.0, 50.0], matrices).unwrap();
    let result = enforce_passivity(&fitted, &shuffled, &SETTINGS).unwrap();
    assert_repaired(&fitted, &result);
    assert_errors_match(&result, &fitted, &shuffled);
    let straight = enforce_passivity(&fitted, &ordered, &SETTINGS).unwrap();
    assert_eq!(
        result.report().sweep.stop_hz,
        straight.report().sweep.stop_hz
    );
    assert_eq!(result.report().sweep.points, straight.report().sweep.points);
    assert!((result.corrected_rms_error() - straight.corrected_rms_error()).abs() < 1e-12);
}

#[test]
fn invalid_inputs_are_errors() {
    let passive = one_port(-0.021);
    let fitted = one_port(-0.025);
    let zero = YParameters::new(vec![0.0], vec![passive.evaluate(0.0)])
        .unwrap()
        .to_scattering(&[50.0])
        .unwrap();
    assert_eq!(
        enforce_passivity(&fitted, &zero, &SETTINGS),
        Err(EnforcementError::Passivity(PassivityError::MaxFrequency(
            0.0
        )))
    );
    let two_port = samples_of(&coupled_two_port(0.019), &[50.0, 50.0]);
    assert!(matches!(
        enforce_passivity(&fitted, &two_port, &SETTINGS),
        Err(EnforcementError::Scattering(
            NetworkError::ReferenceCount { .. }
        ))
    ));
}

#[test]
fn curvature_adjusted_solves_converge_on_a_deep_dip() {
    let physical = asymmetric_two_port(0.0245);
    let fitted = asymmetric_two_port(0.03);
    let samples = samples_of(&physical, &[50.0, 5.0]);
    let settings = EnforcementSettings { max_iterations: 3 };
    let result = enforce_passivity(&fitted, &samples, &settings).unwrap();
    assert_repaired(&fitted, &result);
    assert_errors_match(&result, &fitted, &samples);
    assert!(result.corrected_rms_error() < 0.006, "{result:?}");
}

#[test]
fn terminal_verdicts_precede_scoring() {
    // `I + Z₀Y` is singular for `D = −1 S` at 1 Ω: there is no S to score.
    let negative = model(Vec::new(), &[-1.0], &[0.0]);
    let sample = complex(&[0.0], c(1.0, 0.0));
    let samples = Network::new(vec![F_MAX], vec![1.0], vec![sample]).unwrap();
    assert_eq!(
        enforce_passivity(&negative, &samples, &SETTINGS),
        Err(EnforcementError::DirectTerm {
            min_eigenvalue: -1.0
        })
    );
}

#[test]
fn oversized_repairs_are_an_error() {
    let ports = 40;
    let identity = ComplexMatrix::identity(ports, ports);
    let poles = [1.0e8, 2.0e8].map(|f| c(-TAU * f, 0.0));
    let fitted = RationalAdmittance::new(
        poles.to_vec(),
        poles
            .map(|pole| identity.map(|value| value * pole * 0.03))
            .to_vec(),
        RealMatrix::identity(ports, ports) * 0.02,
        RealMatrix::zeros(ports, ports),
    )
    .unwrap();
    let samples = Network::new(vec![F_MAX], vec![50.0; ports], vec![identity]).unwrap();
    let error = enforce_passivity(&fitted, &samples, &SETTINGS).unwrap_err();
    assert!(
        matches!(error, EnforcementError::TooLarge { unknowns: 1640, .. }),
        "{error:?}"
    );
    assert!(error.to_string().contains("1640 unknowns"));
}

#[test]
fn extreme_errors_keep_their_magnitude() {
    // A matched one-port: the modelled S is zero, so the error is |sample|.
    let matched = model(Vec::new(), &[1.0], &[0.0]);
    for magnitude in [1.0e200, 1.0e-200] {
        let sample = complex(&[magnitude], c(1.0, 0.0));
        let samples = Network::new(vec![F_MAX], vec![1.0], vec![sample]).unwrap();
        let result = enforce_passivity(&matched, &samples, &SETTINGS).unwrap();
        assert_eq!(result.original_rms_error(), magnitude);
        assert_eq!(result.corrected_rms_error(), magnitude);
    }
}

/// The fit of a pure 1 pF capacitor has dependent columns, and repairing it
/// solves a rank-deficient dual system. With unchecked nalgebra 0.35.0
/// factors the repair failed as not converged.
#[test]
fn rank_deficient_repair_of_a_capacitor_fit_converges() {
    let frequencies: Vec<f64> = (1..=15).map(|k| f64::from(k) * 1.0e8).collect();
    let matrices = frequencies
        .iter()
        .map(|&frequency| ComplexMatrix::from_element(1, 1, c(0.0, TAU * frequency * 1.0e-12)))
        .collect();
    let samples = YParameters::new(frequencies, matrices).unwrap();
    let settings = FitSettings {
        real_poles: 4,
        conjugate_pairs: 2,
        max_iterations: 4,
        tolerance: 1.0e-9,
        reciprocity_tolerance: 1.0e-6,
    };
    let fit = fit_admittance(&samples, &settings).unwrap();
    let network = samples.to_scattering(&[50.0]).unwrap();
    let result = enforce_passivity(fit.model(), &network, &SETTINGS).unwrap();
    assert_eq!(result.report().verdict, Verdict::Passive);
    assert!(result.corrected_rms_error() < 1.0e-10);
}
