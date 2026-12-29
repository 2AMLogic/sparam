//! Closed-form singular values and crossover frequencies of rational S models.

mod common;

use common::c;
use common::rational::{complex, model, resonance, scattering, TAU};
use sparam::network::{Complex, ComplexMatrix};
use sparam::passivity::scattering::{ScatteringViolation, GAIN_THRESHOLD};
use sparam::passivity::{
    enforce_scattering_passivity, verify_passivity, verify_scattering_passivity as verify,
    Unresolved, Verdict, MAX_STATES,
};
use sparam::vecfit::{
    fit_scattering_direct, FitSettings, RationalScattering, RealMatrix, Reciprocity,
};

fn one_band(s: &RationalScattering) -> ScatteringViolation {
    let report = verify(s);
    assert_eq!(report.verdict, Verdict::Violating, "{report:?}");
    assert!(report.bands_complete, "{report:?}");
    assert!(report.witness.unwrap().gain > GAIN_THRESHOLD);
    assert_eq!(report.violations.len(), 1, "{report:?}");
    report.violations[0]
}

// Relative tolerance on the frequency in Hz. Even the narrow-band fixture's
// permitted edge error is much smaller than the width of its violating band.
fn edge(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 2e-7 * expected,
        "{actual} vs {expected} Hz"
    );
}

#[test]
fn passive_and_lossless_models() {
    let p = TAU * 1e8;
    for s in [
        scattering(vec![(c(-p, 0.0), complex(&[0.7], c(p, 0.0)))], &[0.1]),
        scattering(resonance(1e9, 1e5, &[0.9]), &[0.0]),
        scattering(vec![], &[0.0, 1.0, 1.0, 0.0]),
        scattering(vec![], &[1.0 + 0.25e-9]),
    ] {
        let report = verify(&s);
        assert_eq!(report.verdict, Verdict::Passive, "{report:?}");
        assert!(report.bands_complete && report.violations.is_empty() && report.witness.is_none());
    }
}

#[test]
fn asymmetric_rank_one_gain_exceeds_every_entry_and_eigenvalue() {
    let fc = 2e8;
    let p = TAU * fc;
    // Rank-one three-port with a complex Hermitian Gram matrix away from DC.
    let mut direct = RealMatrix::zeros(3, 3);
    direct[(0, 0)] = 0.6;
    let mut residue = ComplexMatrix::zeros(3, 3);
    residue[(0, 1)] = c(0.7 * p, 0.0);
    residue[(0, 2)] = c(-0.7 * p, 0.0);
    let s = RationalScattering::new(
        vec![c(-p, 0.0)],
        vec![residue],
        direct,
        vec![25.0, 50.0, 75.0],
    )
    .unwrap();
    let band = one_band(&s);
    assert_eq!(band.start_hz, 0.0);
    edge(
        band.end_hz.unwrap(),
        fc * (0.98 / (GAIN_THRESHOLD.powi(2) - 0.36) - 1.0).sqrt(),
    );
}

#[test]
fn two_disjoint_bands_at_dc_and_infinity() {
    // Independent low pass 2p/(s+p) and high pass 2s/(s+q).
    let p = TAU * 1e7;
    let q = TAU * 2e8;
    let s = scattering(
        vec![
            (c(-p, 0.0), complex(&[2.0, 0.0, 0.0, 0.0], c(p, 0.0))),
            (c(-q, 0.0), complex(&[0.0, 0.0, 0.0, -2.0], c(q, 0.0))),
        ],
        &[0.0, 0.0, 0.0, 2.0],
    );
    let r = verify(&s);
    assert_eq!(r.verdict, Verdict::Violating);
    assert!(r.bands_complete);
    assert_eq!(r.violations.len(), 2);
    let factor = ((2.0 / GAIN_THRESHOLD).powi(2) - 1.0).sqrt();
    assert_eq!(r.violations[0].start_hz, 0.0);
    edge(r.violations[0].end_hz.unwrap(), p / TAU * factor);
    edge(r.violations[1].start_hz, q / TAU / factor);
    assert_eq!(r.violations[1].end_hz, None);
}

#[test]
fn a_unit_feedthrough_can_have_a_finite_violating_band() {
    // H = 2σs/(s²+2σs+ω₀²) has Re H = |H|², hence
    // |1 + h H|² = 1 + (2h+h²)|H|². Both endpoints have exactly unit gain.
    let (f0, width, h) = (4e7, 3e5, 2e-6);
    let band = one_band(&scattering(resonance(f0, width, &[h]), &[1.0]));
    let half = width
        * ((2.0 * h + h * h) / ((GAIN_THRESHOLD - 1.0) * (GAIN_THRESHOLD + 1.0)) - 1.0).sqrt();
    edge(band.start_hz, f0.hypot(half) - half);
    edge(band.end_hz.unwrap(), f0.hypot(half) + half);
}

#[test]
fn direct_fits_with_a_narrow_band_between_or_above_all_samples() {
    // H = k(a+b)s/((s+a)(s+b)). Its maximum k is at sqrt(ab),
    // separated from either real pole. Every supplied sample passes.
    let (fa, fb) = (1e6, 25e6);
    let (a, b, k) = (TAU * fa, TAU * fb, 1.0000002);
    let s = scattering(
        vec![
            (
                c(-a, 0.0),
                complex(&[1.0], c(-k * (a + b) * a / (b - a), 0.0)),
            ),
            (
                c(-b, 0.0),
                complex(&[1.0], c(k * (a + b) * b / (b - a), 0.0)),
            ),
        ],
        &[0.0],
    );
    let half = 0.5 * (fa + fb) * ((k / GAIN_THRESHOLD).powi(2) - 1.0).sqrt();
    let centre = (fa * fb).sqrt().hypot(half);
    assert!(2.0 * half < 2e4);
    for step_hz in [2e6, 1e5] {
        let frequencies: Vec<_> = (0..=20).map(|k| f64::from(k) * step_hz).collect();
        let data = s.to_network(&frequencies).unwrap();
        assert!(data.matrices().iter().all(|m| m[(0, 0)].norm() < 1.0));
        let fit = fit_scattering_direct(
            &data,
            &FitSettings {
                real_poles: 2,
                conjugate_pairs: 0,
                max_iterations: 50,
                tolerance: 1e-9,
                reciprocity_tolerance: 1e-9,
            },
            Reciprocity::Reciprocal,
        )
        .unwrap();
        let band = one_band(fit.model());
        edge(band.start_hz, centre - half);
        edge(band.end_hz.unwrap(), centre + half);
        if step_hz == 1e5 {
            assert!(band.start_hz > *frequencies.last().unwrap());
        } else {
            assert!(frequencies
                .windows(2)
                .any(|fs| fs[0] < band.start_hz && fs[1] > band.end_hz.unwrap()));
        }
        let repaired = enforce_scattering_passivity(fit.model(), &frequencies, 16).unwrap();
        assert_eq!(verify(&repaired.model).verdict, Verdict::Passive);
        assert_eq!(repaired.model.poles(), fit.model().poles());
        assert_eq!(
            repaired.model.reference_impedances(),
            data.reference_impedances()
        );
    }
}

#[test]
fn reciprocal_scattering_and_admittance_verdicts_agree() {
    let (p, z0) = (TAU * 8e7, 75.0);
    for (k, expected) in [(0.4, Verdict::Passive), (1.4, Verdict::Violating)] {
        // S = kp/(s+p), Y = (1−S)/(Z₀(1+S)). The conversion exists on the axis.
        let s = scattering(vec![(c(-p, 0.0), complex(&[k], c(p, 0.0)))], &[0.0]);
        assert_eq!(s.reference_impedances(), &[z0]);
        let y = model(
            vec![(
                c(-p * (1.0 + k), 0.0),
                complex(&[1.0], c(-2.0 * k * p / z0, 0.0)),
            )],
            &[1.0 / z0],
            &[0.0],
        );
        for f in [0.0, 3e7, 8e7, 4e8] {
            let v = s.evaluate(f)[(0, 0)];
            assert!((y.evaluate(f)[(0, 0)] - (1.0 - v) / (z0 * (1.0 + v))).norm() < 1e-15);
        }
        assert_eq!(verify(&s).verdict, expected);
        assert_eq!(verify_passivity(&y, 1e8).unwrap().verdict, expected);
    }
}

#[test]
fn failures_do_not_mask_a_confirmed_violation_or_certify_a_model() {
    for p in [0.0, 1.0] {
        let s = scattering(vec![(c(p, 0.0), complex(&[1.0], c(1.0, 0.0)))], &[0.0]);
        assert_eq!(verify(&s).verdict, Verdict::Unstable);
    }
    let wide = vec![
        (c(-1.0, 0.0), complex(&[1.0], c(0.1, 0.0))),
        (c(-1e9, 0.0), complex(&[1.0], c(-0.1, 0.0))),
    ];
    assert_eq!(
        verify(&scattering(wide.clone(), &[0.0])).verdict,
        Verdict::Inconclusive(Unresolved::PoleSpread)
    );
    let r = verify(&scattering(wide, &[1.0]));
    assert_eq!(r.verdict, Verdict::Violating);
    assert!(!r.bands_complete && r.witness.is_some());

    let cancelled = scattering(
        vec![
            (c(-1.0, 0.0), complex(&[1.0], c(1e30, 0.0))),
            (c(-1.0, 0.0), complex(&[1.0], c(-1e30, 0.0))),
        ],
        &[0.0],
    );
    assert!(matches!(
        verify(&cancelled).verdict,
        Verdict::Inconclusive(_)
    ));

    let many = (0..MAX_STATES)
        .map(|k| (c(-1.0 - k as f64, 0.0), complex(&[1.0], c(0.01, 0.0))))
        .collect();
    assert_eq!(
        verify(&scattering(many, &[0.0])).verdict,
        Verdict::Unsupported
    );
}

#[test]
fn the_conjugate_pole_crossover_can_be_far_from_the_pole_frequency() {
    // H(s) = K/(s² + 2αs + ω₀²). Its peak is at ωp² = ω₀² − 2α².
    // |denominator|² = (ω² − ωp²)² + (2αβ)², with β = Im p.
    let w0 = TAU * 5e7;
    let alpha = 0.55 * w0;
    let beta = (w0 * w0 - alpha * alpha).sqrt();
    let peak_gain = 1.000001;
    let p = c(-alpha, beta);
    let r = c(0.0, -alpha * peak_gain);
    let s = scattering(
        vec![
            (p, complex(&[1.0], r)),
            (p.conj(), complex(&[1.0], r.conj())),
        ],
        &[0.0],
    );
    let band = one_band(&s);
    let centre_sq = w0 * w0 - 2.0 * alpha * alpha;
    let half = 2.0 * alpha * beta * ((peak_gain / GAIN_THRESHOLD).powi(2) - 1.0).sqrt();
    edge(band.start_hz, (centre_sq - half).sqrt() / TAU);
    edge(band.end_hz.unwrap(), (centre_sq + half).sqrt() / TAU);
    assert!(band.end_hz.unwrap() < beta / TAU);
}

#[test]
fn a_smaller_singular_value_crossing_does_not_split_a_band() {
    let s = scattering(
        vec![(c(-1.0, 0.0), complex(&[0.0, 0.0, 0.0, 2.0], c(1.0, 0.0)))],
        &[1.5, 0.0, 0.0, 0.0],
    );
    assert_eq!(
        one_band(&s),
        ScatteringViolation {
            start_hz: 0.0,
            end_hz: None
        }
    );
}

#[test]
fn singular_crossover_pencil_preserves_a_finite_gain_witness() {
    // One isolated channel is exactly at the numerical crossing threshold
    // at *every* frequency. The other violates at DC and decays to zero.
    let s = scattering(
        vec![(c(-1.0, 0.0), complex(&[0.0, 0.0, 0.0, 2.0], c(1.0, 0.0)))],
        &[GAIN_THRESHOLD, 0.0, 0.0, 0.0],
    );
    let report = verify(&s);
    assert_eq!(report.verdict, Verdict::Violating);
    assert!(!report.bands_complete);
    let witness = report.witness.unwrap();
    assert_eq!(witness.frequency_hz, Some(0.0));
    assert!((witness.gain - 2.0).abs() < 1e-12);
}

#[test]
fn truncated_list_contains_the_first_bands_in_frequency_order() {
    use sparam::passivity::MAX_VIOLATIONS;
    let centre = |i: usize| 1e7 + i as f64 * 1e6;
    let terms = (0..=MAX_VIOLATIONS)
        .flat_map(|i| resonance(centre(i), 2e3, &[1.4]))
        .collect();
    let report = verify(&scattering(terms, &[0.0]));
    assert_eq!(report.verdict, Verdict::Violating);
    assert!(!report.bands_complete);
    assert_eq!(report.violations.len(), MAX_VIOLATIONS);
    for (i, band) in report.violations.iter().enumerate() {
        assert!(band.start_hz < centre(i) && band.end_hz.unwrap() > centre(i));
        assert!(band.end_hz.unwrap() < centre(i) + 0.5e6);
    }
}

#[test]
fn a_barely_violating_band_is_not_lost_beside_a_confirmed_one() {
    // S11 = 0.2/(s+0.1) violates from DC. S22 = k(a+b)s/((s+a)(s+b))
    // peaks barely above the threshold, at sqrt(ab). The smaller excess is
    // within the rounding bound, so the list must not be called complete.
    let (a, b) = (1.0, 1.002);
    for (excess, resolvable) in [(2e-9, true), (2e-10, false)] {
        let k = GAIN_THRESHOLD + excess;
        let channel = |index: usize, residue: f64| {
            let mut m = ComplexMatrix::zeros(2, 2);
            m[(index, index)] = c(residue, 0.0);
            m
        };
        let s = scattering(
            vec![
                (c(-0.1, 0.0), channel(0, 0.2)),
                (c(-a, 0.0), channel(1, -a * (a + b) * k / (b - a))),
                (c(-b, 0.0), channel(1, b * (a + b) * k / (b - a))),
            ],
            &[0.0; 4],
        );
        let report = verify(&s);
        assert_eq!(report.verdict, Verdict::Violating, "{report:?}");
        if !resolvable && !report.bands_complete {
            continue;
        }
        assert!(report.bands_complete, "{report:?}");
        assert_eq!(report.violations.len(), 2, "{report:?}");
        let half = 0.5 * (a + b) * ((k / GAIN_THRESHOLD).powi(2) - 1.0).sqrt();
        let centre = (a * b).sqrt().hypot(half);
        let band = report.violations[1];
        // The flat peak limits the attainable accuracy of these edges.
        for (actual, expected) in [
            (band.start_hz, (centre - half) / TAU),
            (band.end_hz.unwrap(), (centre + half) / TAU),
        ] {
            assert!(
                (actual - expected).abs() < 1e-6 * expected,
                "{actual} vs {expected} Hz"
            );
        }
    }
}

#[test]
fn rounding_to_hertz_neither_fakes_a_witness_nor_a_complete_band() {
    // Poles and residues at the bottom of the subnormal range.
    let u = f64::from_bits(1);
    let pole = c(-u, 128.0 * u);
    let s = scattering(
        vec![
            (pole, complex(&[1.0], c(2.0 * u, 0.0))),
            (pole.conj(), complex(&[1.0], c(2.0 * u, 0.0))),
        ],
        &[0.0],
    );
    let report = verify(&s);
    assert_eq!(report.verdict, Verdict::Violating, "{report:?}");
    assert!(!report.bands_complete, "{report:?}");
    if let Some(witness) = report.witness {
        // The same transfer function with every frequency in units of u.
        let w = TAU * (witness.frequency_hz.unwrap() / u);
        let term = |im: f64| Complex::new(2.0, 0.0) / Complex::new(1.0, w - im);
        let gain = (term(128.0) + term(-128.0)).norm();
        assert!(gain > GAIN_THRESHOLD, "{gain} {report:?}");
        assert!((witness.gain - gain).abs() < 1e-9 * gain, "{report:?}");
    }
}
