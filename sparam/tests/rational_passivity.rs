//! Analytical fixtures for `sparam::passivity`.
//!
//! Each fixture is a small pole-residue model whose `Re Y(jω)`, and therefore
//! whose violation band, follows in closed form.

use sparam::network::{Complex, ComplexMatrix};
use sparam::passivity::{
    verify_passivity, PassivityError, PassivityReport, Unresolved, Verdict, MAX_STATES,
    MAX_VIOLATIONS, SWEEP_POINTS,
};
use sparam::vecfit::{RationalAdmittance, RealMatrix};

const TAU: f64 = 2.0 * std::f64::consts::PI;
/// Sweep spacing is `F_MAX/200` = 5 MHz.
const F_MAX: f64 = 1.0e9;
/// Relative bound on reported crossover frequencies.
const FREQUENCY_TOLERANCE: f64 = 1.0e-6;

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

fn verify(model: &RationalAdmittance) -> PassivityReport {
    verify_passivity(model, F_MAX).unwrap()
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

/// Where `u(ω) > ratio`, in hertz: `|ω₀² − ω²| < 2σωk`, `k² = 1/ratio − 1`.
fn resonance_band(f0: f64, width_hz: f64, ratio: f64) -> (f64, f64) {
    let half = width_hz * (1.0 / ratio - 1.0).sqrt();
    let centre = half.hypot(f0);
    (centre - half, centre + half)
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= FREQUENCY_TOLERANCE * expected.abs(),
        "{actual} differs from {expected}"
    );
}

fn assert_passive(model: &RationalAdmittance) {
    let report = verify(model);
    assert_eq!(report.verdict, Verdict::Passive, "{report:?}");
    assert!(report.violations.is_empty());
    assert!(report.proportional_is_psd);
}

fn only_violation(report: &PassivityReport) -> (f64, Option<f64>) {
    assert_eq!(report.verdict, Verdict::Violating, "{report:?}");
    assert_eq!(report.violation_count, 1, "{report:?}");
    assert!(!report.violations_truncated);
    (report.violations[0].start_hz, report.violations[0].end_hz)
}

/// Series R-L, `y = (1/L)/(s + R/L)`, `D = 0`.
fn series_rl(weights: &[f64]) -> RationalAdmittance {
    let (r, l) = (5.0, 2.0e-9);
    let zero = vec![0.0; weights.len()];
    model(
        vec![(c(-r / l, 0.0), complex(weights, c(1.0 / l, 0.0)))],
        &zero,
        &zero,
    )
}

#[test]
fn series_rl_with_singular_direct_term_is_passive() {
    let report = verify(&series_rl(&[1.0]));
    assert_eq!(report.verdict, Verdict::Passive, "{report:?}");
    assert_eq!(report.asymptotic_min_eigenvalue, 0.0);
    assert!((report.dc_min_eigenvalue - 0.2).abs() < 1e-12);
}

/// A floating series branch: `Re Y` is singular at every frequency.
#[test]
fn floating_series_two_port_is_passive() {
    assert_passive(&series_rl(&[1.0, -1.0, -1.0, 1.0]));
}

#[test]
fn strictly_passive_models_are_passive() {
    // Π of shunt conductance and capacitance around a series R-L.
    let l = 2.0e-9;
    assert_passive(&model(
        vec![(
            c(-5.0 / l, 0.0),
            complex(&[1.0, -1.0, -1.0, 1.0], c(1.0 / l, 0.0)),
        )],
        &[1e-3, 0.0, 0.0, 2e-3],
        &[1e-13, 0.0, 0.0, 1e-13],
    ));
    assert_passive(&model(resonance(1.0025e9, 1.0e4, &[0.01]), &[0.02], &[0.0]));
    assert_passive(&model(Vec::new(), &[0.0], &[1e-12]));
    assert_passive(&model(Vec::new(), &[0.0], &[0.0]));
}

/// The boundary `λ_min(Re Y) = 0` is passive: at DC, `y = s/(s + p)`; at an
/// interior tangency, `y = g(1 − u)`; and in the off-diagonal form of it.
#[test]
fn semidefinite_boundary_is_passive() {
    let p = TAU * 1.0e8;
    assert_passive(&model(
        vec![(c(-p, 0.0), complex(&[1.0], c(-p, 0.0)))],
        &[1.0],
        &[0.0],
    ));
    assert_passive(&model(resonance(3.0e8, 1.0e6, &[-0.02]), &[0.02], &[0.0]));
    assert_passive(&model(
        resonance(3.0e8, 1.0e6, &[0.0, 0.02, 0.02, 0.0]),
        &[0.02, 0.0, 0.0, 0.02],
        &[0.0; 4],
    ));
}

/// `Re y = d − ap/(ω² + p²)` with `a = 2pd`: negative for `ω < p`.
#[test]
fn violation_from_dc() {
    let p = TAU * 1.0e8;
    let report = verify(&model(
        vec![(c(-p, 0.0), complex(&[1.0], c(-2.0 * p, 0.0)))],
        &[1.0],
        &[0.0],
    ));
    let (start, end) = only_violation(&report);
    assert_eq!(start, 0.0);
    assert_close(end.unwrap(), 1.0e8);
    assert!((report.violations[0].min_eigenvalue + 1.0).abs() < 1e-9);
    assert!((report.dc_min_eigenvalue + 1.0).abs() < 1e-9);
}

/// `Re y = −d + ap/(ω² + p²)` with `a = 2pd`: negative for `ω > p`.
#[test]
fn violation_to_infinity() {
    let p = TAU * 1.0e8;
    let report = verify(&model(
        vec![(c(-p, 0.0), complex(&[1.0], c(2.0 * p, 0.0)))],
        &[-1.0],
        &[0.0],
    ));
    let (start, end) = only_violation(&report);
    assert_close(start, 1.0e8);
    assert_eq!(end, None);
    assert_eq!(report.violations[0].worst_hz, None);
    assert_eq!(report.asymptotic_min_eigenvalue, -1.0);
}

#[test]
fn narrow_violation_between_sweep_points() {
    let (f0, width) = (1.0025e9, 1.0e4);
    let report = verify(&model(resonance(f0, width, &[-0.03]), &[0.02], &[0.0]));
    assert_eq!(report.sweep.points, SWEEP_POINTS);
    assert!(report.sweep.min_eigenvalue >= 0.0, "{report:?}");
    let (start, end) = only_violation(&report);
    let (low, high) = resonance_band(f0, width, 2.0 / 3.0);
    assert!(high - low < 2.0e4);
    assert_close(start, low);
    assert_close(end.unwrap(), high);
    assert_close(report.violations[0].worst_hz.unwrap(), f0);
    assert!((report.violations[0].min_eigenvalue + 0.01).abs() < 1e-9);
}

/// `Re Y = [[g, hu], [hu, g]]` with `h > g`: both diagonal entries are
/// positive and `λ_min = g − hu`.
#[test]
fn off_diagonal_coupling_violation() {
    let (f0, width) = (4.0e8, 2.0e7);
    let report = verify(&model(
        resonance(f0, width, &[0.0, 0.05, 0.05, 0.0]),
        &[0.02, 0.0, 0.0, 0.02],
        &[0.0; 4],
    ));
    let (start, end) = only_violation(&report);
    let (low, high) = resonance_band(f0, width, 0.4);
    assert_close(start, low);
    assert_close(end.unwrap(), high);
}

#[test]
fn non_psd_proportional_term_is_not_passive() {
    for (direct, proportional) in [
        (&[0.0][..], &[-1.0e-12][..]),
        (&[1.0, 0.0, 0.0, 1.0], &[1.0e-12, 2.0e-12, 2.0e-12, 1.0e-12]),
    ] {
        let report = verify(&model(Vec::new(), direct, proportional));
        assert_eq!(report.verdict, Verdict::Violating);
        assert!(!report.proportional_is_psd);
        assert!(report.violations.is_empty());
    }
}

#[test]
fn unstable_models_are_not_tested() {
    for pole in [1.0e8, 0.0] {
        let report = verify(&model(
            vec![(c(pole, 0.0), complex(&[1.0], c(1.0, 0.0)))],
            &[1.0],
            &[0.0],
        ));
        assert_eq!(report.verdict, Verdict::Unstable);
    }
}

#[test]
fn cancelling_residues_are_inconclusive() {
    let pole = c(-1.0e8, 0.0);
    let report = verify(&model(
        vec![
            (pole, complex(&[1.0], c(1.0e30, 0.0))),
            (pole, complex(&[1.0], c(-1.0e30, 0.0))),
        ],
        &[1.0],
        &[0.0],
    ));
    assert_eq!(report.verdict, Verdict::Inconclusive(Unresolved::Rounding));
}

#[test]
fn wide_pole_spread_is_inconclusive() {
    let report = verify(&model(
        vec![
            (c(-1.0, 0.0), complex(&[1.0], c(1.0, 0.0))),
            (c(-1.0e9, 0.0), complex(&[1.0], c(1.0e9, 0.0))),
        ],
        &[1.0],
        &[0.0],
    ));
    assert_eq!(
        report.verdict,
        Verdict::Inconclusive(Unresolved::PoleSpread)
    );
}

#[test]
fn oversized_models_are_unsupported() {
    let terms = (0..=MAX_STATES)
        .map(|k| (c(-1.0e9 - k as f64, 0.0), complex(&[1.0], c(1.0, 0.0))))
        .collect();
    let report = verify(&model(terms, &[1.0], &[0.0]));
    assert_eq!(report.verdict, Verdict::Unsupported);
}

#[test]
fn violation_list_is_bounded_and_reports_repeat() {
    let count = MAX_VIOLATIONS + 6;
    let terms = (0..count)
        .flat_map(|k| resonance(1.0e8 + 1.0e7 * k as f64, 1.0e5, &[-0.03]))
        .collect();
    let many = model(terms, &[0.02], &[0.0]);
    let report = verify(&many);
    assert_eq!(report.verdict, Verdict::Violating);
    assert_eq!(report.violation_count, count);
    assert_eq!(report.violations.len(), MAX_VIOLATIONS);
    assert!(report.violations_truncated);
    assert!(report
        .violations
        .windows(2)
        .all(|pair| pair[0].end_hz.unwrap() < pair[1].start_hz));
    assert_eq!(report, verify(&many));
}

#[test]
fn invalid_maximum_frequency_is_an_error() {
    let passive = series_rl(&[1.0]);
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(matches!(
            verify_passivity(&passive, value),
            Err(PassivityError::MaxFrequency(_))
        ));
    }
}

/// Random reciprocal two-ports against a brute-force logarithmic sweep: a
/// negative sample forbids a passive verdict, and each negative sample lies in
/// a reported interval.
#[test]
fn random_models_agree_with_brute_force() {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut passive, mut violating) = (0, 0);
    for _ in 0..200 {
        let mut terms = Vec::new();
        for _ in 0..3 {
            let f0 = 1.0e7 * 100f64.powf(uniform());
            let weights: Vec<f64> = (0..3).map(|_| uniform() - 0.3).collect();
            let weights = [weights[0], 0.5 * weights[1], 0.5 * weights[1], weights[2]];
            terms.extend(resonance(f0, f0 * (0.01 + 0.5 * uniform()), &weights));
        }
        let p = TAU * 1.0e7 * 100f64.powf(uniform());
        terms.push((
            c(-p, 0.0),
            complex(&[1.0, 0.2, 0.2, 0.5], c(p * (uniform() - 0.2), 0.0)),
        ));
        let d = 0.8 * uniform();
        let random = model(terms, &[d, 0.0, 0.0, d], &[0.0; 4]);
        let report = verify(&random);
        match report.verdict {
            Verdict::Passive => passive += 1,
            Verdict::Violating => violating += 1,
            other => panic!("unexpected verdict {other:?}"),
        }
        for k in 0..4000 {
            let f = 1.0e5 * 1.0e5_f64.powf(f64::from(k) / 3999.0);
            let smallest = random
                .evaluate(f)
                .map(|value| value.re)
                .symmetric_eigenvalues()
                .min();
            if smallest < -1.0e-6 {
                assert!(
                    report
                        .violations
                        .iter()
                        .any(|v| v.start_hz <= f && v.end_hz.is_none_or(|end| f <= end)),
                    "{smallest} at {f} Hz is not reported: {report:?}"
                );
            }
        }
    }
    assert!(passive > 10 && violating > 10, "{passive} {violating}");
}
