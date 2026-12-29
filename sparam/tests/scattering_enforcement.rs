//! Fixed-pole repair checked against analytic gains and the continuous verifier.

mod common;

use common::c;
use common::rational::{complex, resonance, scattering, TAU};
use sparam::passivity::{
    enforce_scattering_passivity as repair, verify_scattering_passivity as verify,
    ScatteringEnforcementError as Error, Unresolved, Verdict, MAX_SCATTERING_REPAIR_ITERATIONS,
};

#[test]
fn small_reciprocal_resonance_bounds_both_changes_and_measures_the_sample_peak() {
    // S12 = S21 = d + (k-d)H. For this bandpass Re H = |H|², so the
    // maximum magnitude is exactly k, reached when H = 1 at f0.
    let (f0, d, k) = (1e6, 0.25, 1.002);
    let model = scattering(
        resonance(f0, 2e4, &[0.0, k - d, k - d, 0.0]),
        &[0.0, d, d, 0.0],
    );
    let samples = [0.0, f0, 1.5 * f0];
    assert_eq!(verify(&model).verdict, Verdict::Violating);
    let result = repair(&model, &samples, 16).unwrap();
    let fixed = &result.model;
    assert_eq!(result.report, verify(fixed));
    assert_eq!(result.report.verdict, Verdict::Passive);
    assert_eq!(fixed.poles(), model.poles());
    assert_eq!(fixed.reference_impedances(), &[75.0, 50.0]);
    assert_eq!(*fixed.direct(), fixed.direct().transpose());
    for r in fixed.residues() {
        assert_eq!(*r, r.transpose());
    }
    assert_eq!(fixed.residues()[1], fixed.residues()[0].conjugate());

    // Scaling by 1/k suffices even at the continuous peak. Neither
    // coefficient norm needs to change by more than 1-1/k of its input
    // norm, allowing 1e-12 for floating-point evaluation of the peak.
    let relative_bound = 1.0 - k.recip() + 1e-12;
    let residues_norm = model
        .residues()
        .iter()
        .map(|r| r.norm_squared())
        .sum::<f64>()
        .sqrt();
    let dr = fixed
        .residues()
        .iter()
        .zip(model.residues())
        .map(|(after, before)| (after - before).norm_squared())
        .sum::<f64>()
        .sqrt();
    let dd = (fixed.direct() - model.direct()).norm();
    assert!(dr > 0.0 && dr <= relative_bound * residues_norm);
    assert!(dd > 0.0 && dd <= relative_bound * model.direct().norm());
    assert!((result.residue_change - dr).abs() <= 1e-12 * dr);
    assert!((result.direct_change - dd).abs() <= 1e-12 * dd);

    let changes = samples.map(|f| (fixed.evaluate(f) - model.evaluate(f)).norm());
    assert!(changes[1] > changes[0] && changes[1] > changes[2]);
    assert!((result.max_sample_change - changes[1]).abs() <= 1e-12 * changes[1]);
    // At f0 both off-diagonals lose k-1, within the verifier's gain tolerance.
    assert!((result.max_sample_change - 2.0_f64.sqrt() * (k - 1.0)).abs() < 2e-9);
    assert_eq!(result, repair(&model, &samples, 16).unwrap());
}

#[test]
fn repairs_a_feedthrough_violation_and_keeps_forward_and_reverse_distinct() {
    // Forward high pass 1.02 s/(s+a), reverse constant 0.2.
    let a = TAU * 1e8;
    let model = scattering(
        vec![(c(-a, 0.0), complex(&[0.0, 0.0, -1.02, 0.0], c(a, 0.0)))],
        &[0.0, 0.2, 1.02, 0.0],
    );
    let before = verify(&model);
    assert_eq!(before.verdict, Verdict::Violating);
    assert_eq!(before.witness.unwrap().frequency_hz, None);
    assert_eq!(before.violations[0].end_hz, None);
    let fixed = repair(&model, &[0.0, 1e7], 16).unwrap().model;
    assert_eq!(verify(&fixed).verdict, Verdict::Passive);
    assert!(fixed.direct()[(1, 0)] <= 1.0 + 1e-9);
    let response = fixed.evaluate(1e8);
    assert!(response[(1, 0)].norm() > 0.7);
    assert!(response[(0, 1)].norm() < 0.2);
}

#[test]
fn passive_input_is_unchanged_even_at_unit_gain() {
    let model = scattering(vec![], &[0.0, 1.0, 1.0, 0.0]);
    let result = repair(&model, &[0.0, 1e10], 1).unwrap();
    assert_eq!(result.model, model);
    assert_eq!(result.report, verify(&model));
    assert_eq!(result.report.verdict, Verdict::Passive);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.direct_change, 0.0);
    assert_eq!(result.residue_change, 0.0);
    assert_eq!(result.max_sample_change, 0.0);
}

#[test]
fn another_witness_can_require_a_second_iteration() {
    // Peak of K(a+b)s/((s+a)(s+b)) is between the two poles.
    let (a, b, k) = (1.0, 23.0, 2.0);
    let r = k * (a + b) / (b - a);
    let model = scattering(
        vec![
            (c(-a, 0.0), complex(&[-a * r], c(1.0, 0.0))),
            (c(-b, 0.0), complex(&[b * r], c(1.0, 0.0))),
        ],
        &[0.0],
    );
    assert_eq!(
        repair(&model, &[], 1),
        Err(Error::NoConvergence { iterations: 1 })
    );
    let result = repair(&model, &[], 16).unwrap();
    assert!((2..=16).contains(&result.iterations));
    assert_eq!(verify(&result.model).verdict, Verdict::Passive);
    assert_eq!(result.max_sample_change, 0.0);
}

#[test]
fn inconclusive_after_correction_is_an_error_even_at_the_iteration_limit() {
    let model = scattering(
        vec![
            (c(-1.0, 0.0), complex(&[0.1], c(1.0, 0.0))),
            (c(-1e9, 0.0), complex(&[-0.1], c(1.0, 0.0))),
        ],
        &[2.0],
    );
    let initial = verify(&model);
    assert_eq!(initial.verdict, Verdict::Violating);
    assert!(!initial.bands_complete);
    assert_eq!(
        repair(&model, &[], 1),
        Err(Error::Verification {
            iterations: 1,
            verdict: Verdict::Inconclusive(Unresolved::PoleSpread),
        })
    );
}

#[test]
fn accepts_the_maximum_iteration_cap_and_rejects_invalid_arguments() {
    let model = scattering(vec![], &[1.5]);
    for limit in [0, MAX_SCATTERING_REPAIR_ITERATIONS + 1, usize::MAX] {
        assert_eq!(
            repair(&model, &[], limit),
            Err(Error::IterationLimit { limit })
        );
    }
    let result = repair(&model, &[], MAX_SCATTERING_REPAIR_ITERATIONS).unwrap();
    assert_eq!(result.iterations, 1);
    assert_eq!(verify(&result.model).verdict, Verdict::Passive);
    for frequency in [-1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(
            repair(&model, &[0.0, frequency], 1),
            Err(Error::InvalidFrequency { index: 1 })
        );
    }
}

#[test]
fn rejects_an_unstable_model_and_an_oversized_pencil_before_any_update() {
    let unstable = scattering(vec![(c(1.0, 0.0), complex(&[1.0], c(1.0, 0.0)))], &[2.0]);
    assert_eq!(
        repair(&unstable, &[], 1),
        Err(Error::Verification {
            iterations: 0,
            verdict: Verdict::Unstable
        })
    );

    // The scalar coefficients take kilobytes. Just one dense matrix for
    // this pencil of order 16,386 would take over 2 GiB.
    let many = scattering(
        (0..8192)
            .map(|i| (c(-1.0 - f64::from(i), 0.0), complex(&[0.1], c(1.0, 0.0))))
            .collect(),
        &[1.5],
    );
    assert_eq!(
        repair(&many, &[], 1),
        Err(Error::Verification {
            iterations: 0,
            verdict: Verdict::Unsupported
        })
    );
}

#[test]
fn sampled_change_resolves_large_and_small_pole_units() {
    // S(s) = 1.5a/(s+a) has DC gain 1.5 for any a > 0.
    for a in [1e-310, 1e-200, 1e200, 1e308] {
        let model = scattering(vec![(c(-a, 0.0), complex(&[1.5], c(a, 0.0)))], &[0.0]);
        let result = repair(&model, &[0.0, a / TAU], 1).unwrap();
        assert_eq!(verify(&result.model).verdict, Verdict::Passive);
        assert!((result.max_sample_change - 0.5).abs() < 2e-13);
    }
}

#[test]
fn unrepresentable_stacked_change_is_an_error() {
    // The two equal ports each lose more than 1.3e308 in residue magnitude.
    // Each individual change fits in f64, but their combined norm does not.
    let model = scattering(
        vec![(
            c(-1e308, 0.0),
            complex(&[1.0, 0.0, 0.0, 1.0], c(1.78e308, 0.0)),
        )],
        &[2.0, 0.0, 0.0, 2.0],
    );
    assert_eq!(verify(&model).verdict, Verdict::Violating);
    assert_eq!(repair(&model, &[0.0], 16), Err(Error::ChangeOutOfRange));
}
