//! `sparam::checks` against closed forms. The two-port references are written
//! in Y parameters or Smith-chart geometry, not with the implementation's
//! S-parameter expressions.

use sparam::checks::{
    dominant_singular, passivity, passivity_with_limit, reciprocity, reciprocity_with_limit,
    two_port_figures, DEFAULT_PASSIVITY_TOLERANCE, DEFAULT_RECIPROCITY_TOLERANCE,
};
use sparam::network::{s_to_y, z_to_s, Complex, ComplexMatrix, Network};

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

fn polar(magnitude: f64, degrees: f64) -> Complex<f64> {
    Complex::from_polar(magnitude, degrees.to_radians())
}

/// Entries in row-major order.
fn matrix(n: usize, entries: &[Complex<f64>]) -> ComplexMatrix {
    ComplexMatrix::from_row_slice(n, n, entries)
}

fn sweep(references: &[f64], matrices: Vec<ComplexMatrix>) -> Network {
    let frequencies = (1..=matrices.len()).map(|k| k as f64 * 1e9).collect();
    Network::new(frequencies, references.to_vec(), matrices).unwrap()
}

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-10 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn reflection_above_one_is_reported_at_its_frequency() {
    let one = |m: f64| matrix(1, &[polar(m, 40.0)]);
    let network = sweep(&[50.0], vec![one(0.9), one(1.02), one(0.9)]);
    let report = passivity(&network, DEFAULT_PASSIVITY_TOLERANCE).unwrap();
    assert!(!report.passive);
    assert_eq!(report.violating_samples, 1);
    let (hertz, worst) = report.worst.unwrap();
    assert_eq!(hertz, 2e9);
    close(worst.sigma, 1.02);
    assert_eq!(report.intervals.len(), 1);
    assert_eq!(
        (report.intervals[0].start_hz, report.intervals[0].stop_hz),
        (2e9, 2e9)
    );

    let passive = sweep(&[50.0], vec![one(0.9), one(1.0), one(0.0)]);
    let report = passivity(&passive, DEFAULT_PASSIVITY_TOLERANCE).unwrap();
    assert!(report.passive && report.worst.is_none() && report.intervals.is_empty());
}

#[test]
fn intervals_are_runs_of_consecutive_violating_samples() {
    let one = |m: f64| matrix(1, &[c(m, 0.0)]);
    let magnitudes = [1.1, 1.3, 0.5, 1.2];
    let report = passivity(&sweep(&[50.0], magnitudes.map(one).to_vec()), 0.0).unwrap();
    let runs: Vec<_> = report
        .intervals
        .iter()
        .map(|i| (i.start_hz, i.stop_hz, i.samples, i.max_sigma_hz))
        .collect();
    assert_eq!(runs, [(1e9, 2e9, 2, 2e9), (4e9, 4e9, 1, 4e9)]);
}

#[test]
fn default_diagnostic_lists_are_bounded() {
    let network = sweep(
        &[50.0; 2],
        (0..250)
            .map(|i| {
                let mut s = ComplexMatrix::zeros(2, 2);
                let gain = if i == 248 {
                    3.0
                } else if i % 2 == 0 {
                    2.0
                } else {
                    0.5
                };
                s[(1, 0)] = c(gain, 0.0);
                s
            })
            .collect(),
    );
    let pass = passivity(&network, 0.0).unwrap();
    let reciprocal = reciprocity(&network, 0.0).unwrap();
    assert_eq!(pass.violating_samples, 125);
    assert_eq!(pass.total_intervals, 125);
    assert!(pass.intervals_truncated());
    assert_eq!(pass.intervals.len(), 20);
    assert_eq!(reciprocal.violating_samples, 250);
    assert!(reciprocal.violations_truncated());
    assert_eq!(reciprocal.violations.len(), 20);
    for limit in [0, 1, 125, 250] {
        let pass = passivity_with_limit(&network, 0.0, limit).unwrap();
        let reciprocal = reciprocity_with_limit(&network, 0.0, limit).unwrap();
        assert!(!pass.passive && !reciprocal.reciprocal);
        assert_eq!(pass.violating_samples, 125);
        assert_eq!(pass.total_intervals, 125);
        assert_eq!(pass.intervals.len(), limit.min(125));
        assert_eq!(pass.intervals_truncated(), limit < 125);
        assert_eq!(pass.max_sigma, Some((3.0, 249e9)));
        assert_eq!(pass.worst.unwrap().0, 249e9);
        assert_eq!(reciprocal.violating_samples, 250);
        assert_eq!(reciprocal.violations.len(), limit);
        assert_eq!(reciprocal.violations_truncated(), limit < 250);
        assert_eq!(reciprocal.worst.unwrap().frequency_hz, 249e9);
    }
}

#[test]
fn an_omitted_interval_cannot_extend_a_retained_interval() {
    let samples = [2.0, 3.0, 0.5, 4.0, 5.0].map(|x| matrix(1, &[c(x, 0.0)]));
    let report = passivity_with_limit(&sweep(&[50.0], samples.to_vec()), 0.0, 1).unwrap();
    assert_eq!((report.violating_samples, report.total_intervals), (4, 2));
    let run = report.intervals[0];
    assert_eq!(
        (run.start_hz, run.stop_hz, run.samples, run.max_sigma),
        (1e9, 2e9, 2, 3.0)
    );
    assert_eq!(report.max_sigma, Some((5.0, 5e9)));
}

#[test]
fn strict_passivity_detects_a_sub_ulp_complex_gain_excess() {
    // σ² = 1 + 2⁻⁸⁰. In I − SᴴS a zero diagonal has a nonzero off-diagonal.
    let mut s = ComplexMatrix::zeros(2, 2);
    s[(0, 0)] = c(1.0, 0.0);
    s[(0, 1)] = c(0.0, 2.0_f64.powi(-40));
    let report = passivity(&sweep(&[50.0; 2], vec![s]), 0.0).unwrap();
    assert!(!report.passive);
    assert_eq!(report.max_sigma, Some((1.0_f64.next_up(), 1e9)));
    let input = report.worst.unwrap().1.input;
    assert!(input[0].re > 0.0 && input[1].im < 0.0);
}

#[test]
fn multiport_with_bounded_entries_can_still_be_active() {
    // The all-0.6 three-port has σmax = 1.8 along (1, 1, 1)/√3.
    let s = matrix(3, &[c(0.6, 0.0); 9]);
    let report = passivity(
        &sweep(&[50.0; 3], vec![s.clone()]),
        DEFAULT_PASSIVITY_TOLERANCE,
    )
    .unwrap();
    let (_, worst) = report.worst.unwrap();
    close(worst.sigma, 1.8);
    for wave in worst.input.iter().chain(&worst.output) {
        close(wave.re, 1.0 / 3f64.sqrt());
        close(wave.im, 0.0);
    }
}

#[test]
fn rank_deficient_matrices_have_the_right_norm() {
    // S = x·yᵀ has σmax = |x|·|y|.
    for n in [2, 3, 4, 8, 16, 70] {
        let x = ComplexMatrix::from_fn(n, 1, |i, _| polar(0.1, 37.0 * i as f64));
        let y = ComplexMatrix::from_fn(n, 1, |i, _| polar(0.2 + 0.01 * i as f64, 11.0 * i as f64));
        let dominant = dominant_singular(&(&x * y.transpose())).unwrap();
        close(dominant.sigma, x.norm() * y.norm());
        let uniform = dominant_singular(&ComplexMatrix::from_element(n, n, c(0.1, 0.0))).unwrap();
        close(uniform.sigma, 0.1 * n as f64);
    }
}

#[test]
fn singular_vectors_satisfy_their_definition_and_are_canonical() {
    let s = matrix(2, &[c(0.3, 0.4), c(-0.2, 0.9), c(1.1, -0.5), c(0.05, -0.3)]);
    let dominant = dominant_singular(&s).unwrap();
    // σ² is the larger eigenvalue of the 2×2 Hermitian matrix S^H·S.
    let h = s.adjoint() * &s;
    let (a, d, b) = (h[(0, 0)].re, h[(1, 1)].re, h[(0, 1)].norm_sqr());
    let lambda = 0.5 * (a + d) + (0.25 * (a - d).powi(2) + b).sqrt();
    close(dominant.sigma, lambda.sqrt());
    for i in 0..2 {
        let sv = s[(i, 0)] * dominant.input[0] + s[(i, 1)] * dominant.input[1];
        assert!((sv - dominant.output[i] * dominant.sigma).norm() < 1e-12);
    }
    assert!(dominant.input.iter().any(|w| w.im == 0.0 && w.re > 0.0));

    // Every vector is a singular vector of a repeated σ; the first port wins.
    let repeated = matrix(2, &[c(0.0, 0.0), c(0.0, 2.0), c(2.0, 0.0), c(0.0, 0.0)]);
    let dominant = dominant_singular(&repeated).unwrap();
    close(dominant.sigma, 2.0);
    assert!((dominant.input[0] - c(1.0, 0.0)).norm() < 1e-12);
    assert!((dominant.output[1] - c(1.0, 0.0)).norm() < 1e-12);

    // |9 + 40j| = 41 exactly. Scaling by 41 would round the first squared
    // magnitude slightly below one, even with a zero eigensolver residual.
    let repeated = matrix(2, &[c(9.0, 40.0), c(0.0, 0.0), c(0.0, 0.0), c(41.0, 0.0)]);
    let dominant = dominant_singular(&repeated).unwrap();
    assert_eq!(dominant.input, [c(1.0, 0.0), c(0.0, 0.0)]);
}

#[test]
fn worst_excitation_resolves_close_but_distinct_gains() {
    let low = 1.0000000098;
    let high = 1.0000000102;
    let s = matrix(2, &[c(low, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(high, 0.0)]);
    let report = passivity(
        &sweep(&[50.0; 2], vec![s.clone()]),
        DEFAULT_PASSIVITY_TOLERANCE,
    )
    .unwrap();
    let (_, worst) = report.worst.unwrap();
    assert_eq!(worst.input, [c(0.0, 0.0), c(1.0, 0.0)]);
    let input = ComplexMatrix::from_column_slice(2, 1, &worst.input);
    let gain = (s * input).norm();
    assert!(gain > 1.0 + DEFAULT_PASSIVITY_TOLERANCE);
    assert!((gain - worst.sigma).abs() <= f64::EPSILON * high);
}

#[test]
fn worst_excitation_resolves_a_coupled_port_direction() {
    let limit = 1.0 + DEFAULT_PASSIVITY_TOLERANCE;
    let mut s = ComplexMatrix::zeros(3, 3);
    s[(0, 0)] = c(limit, 0.0);
    // The lower block has gain |limit + j·2⁻²⁶| along (0, 1, 1)/√2.
    // Its first Schur pivot is positive, so the witness must back-substitute.
    s.view_mut((1, 1), (2, 2))
        .fill(c(limit / 2.0, 2.0_f64.powi(-27)));
    let report = passivity(&sweep(&[50.0; 3], vec![s]), DEFAULT_PASSIVITY_TOLERANCE).unwrap();
    let (_, worst) = report.worst.unwrap();
    assert_eq!(worst.sigma, limit.next_up());
    assert_eq!(worst.input[0], c(0.0, 0.0));
    let unit = 0.5_f64.sqrt();
    for wave in &worst.input[1..] {
        assert!((wave.re - unit).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(wave.im, 0.0);
    }
}

#[test]
fn invalid_tolerances_are_errors() {
    let network = sweep(
        &[50.0; 2],
        vec![matrix(
            2,
            &[c(0.0, 0.0), c(0.0, 0.0), c(2.0, 0.0), c(0.0, 0.0)],
        )],
    );
    for tolerance in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        assert!(reciprocity(&network, tolerance).is_err());
        assert!(passivity(&network, tolerance).is_err());
    }
}

#[test]
fn reciprocity_with_equal_and_unequal_references() {
    // A reciprocal impedance matrix described with references 50 Ω and 75 Ω.
    let z = matrix(
        2,
        &[c(30.0, 5.0), c(10.0, -4.0), c(10.0, -4.0), c(80.0, 9.0)],
    );
    let s = z_to_s(&z, &[50.0, 75.0]).unwrap();
    assert!(
        reciprocity(
            &sweep(&[50.0, 75.0], vec![s]),
            DEFAULT_RECIPROCITY_TOLERANCE
        )
        .unwrap()
        .reciprocal
    );

    let symmetric = matrix(2, &[c(0.1, 0.0), c(0.5, 0.2), c(0.5, 0.2), c(0.3, 0.0)]);
    let mut asymmetric = symmetric.clone();
    asymmetric[(1, 0)] = c(0.5, 0.3);
    let report = reciprocity(
        &sweep(&[50.0, 50.0], vec![symmetric, asymmetric]),
        DEFAULT_RECIPROCITY_TOLERANCE,
    )
    .unwrap();
    assert!(!report.reciprocal);
    assert_eq!(report.violations.len(), 1);
    assert_eq!(report.violations[0].frequency_hz, 2e9);
    assert_eq!(report.violations[0].ports, (0, 1));
    close(report.violations[0].magnitude, 0.1);
}

/// Rollett's K and Mason's U in admittance parameters.
fn admittance_forms(s: &ComplexMatrix) -> (f64, f64) {
    let y = s_to_y(s, &[50.0, 50.0]).unwrap();
    let (y11, y12, y21, y22) = (y[(0, 0)], y[(0, 1)], y[(1, 0)], y[(1, 1)]);
    let k = (2.0 * y11.re * y22.re - (y12 * y21).re) / (y12 * y21).norm();
    let u = (y21 - y12).norm_sqr() / (4.0 * (y11.re * y22.re - y12.re * y21.re));
    (k, u)
}

/// The distance of the load stability circle from the chart centre,
/// `|C_L| − r_L`, which is μ when the centre is outside the circle.
fn circle_distance(s: &ComplexMatrix) -> f64 {
    let delta = s[(0, 0)] * s[(1, 1)] - s[(0, 1)] * s[(1, 0)];
    let denominator = s[(1, 1)].norm_sqr() - delta.norm_sqr();
    let centre = (s[(1, 1)] - delta * s[(0, 0)].conj()).conj() / denominator;
    let radius = (s[(0, 1)] * s[(1, 0)] / denominator).norm();
    centre.norm() - radius
}

fn check_bilateral(s: &ComplexMatrix, stable: bool) {
    let figures = two_port_figures(s).unwrap();
    let (k, u) = admittance_forms(s);
    close(figures.k, k);
    close(figures.u, u);
    close(
        figures.delta_magnitude,
        (s[(0, 0)] * s[(1, 1)] - s[(0, 1)] * s[(1, 0)]).norm(),
    );
    close(figures.mu, circle_distance(s));
    // μ′ is μ of the port-swapped device.
    let swapped = matrix(2, &[s[(1, 1)], s[(1, 0)], s[(0, 1)], s[(0, 0)]]);
    close(figures.mu_prime, circle_distance(&swapped));
    let msg = s[(1, 0)].norm() / s[(0, 1)].norm();
    close(figures.msg, msg);
    assert_eq!(figures.unconditionally_stable, stable);
    assert_eq!(figures.mu_prime > 1.0, stable);
    match figures.mag {
        Some(mag) => {
            assert!(stable);
            close(mag, msg * (k - (k * k - 1.0).sqrt()));
        }
        None => assert!(!stable),
    }
}

#[test]
fn bilateral_two_ports() {
    let stable = matrix(
        2,
        &[
            polar(0.3, 140.0),
            polar(0.05, 60.0),
            polar(3.0, 80.0),
            polar(0.4, -40.0),
        ],
    );
    check_bilateral(&stable, true);
    let conditional = matrix(
        2,
        &[
            polar(0.6, -120.0),
            polar(0.15, 30.0),
            polar(3.0, 80.0),
            polar(0.5, -60.0),
        ],
    );
    check_bilateral(&conditional, false);
}

#[test]
fn unilateral_two_ports() {
    let unilateral = |s11: f64, s22: f64| {
        matrix(
            2,
            &[c(s11, 0.0), c(0.0, 0.0), polar(3.0, 70.0), c(0.0, s22)],
        )
    };
    let gain = 9.0 / ((1.0 - 0.36) * (1.0 - 0.25));
    let stable = two_port_figures(&unilateral(0.6, 0.5)).unwrap();
    assert_eq!((stable.k, stable.msg), (f64::INFINITY, f64::INFINITY));
    close(stable.delta_magnitude, 0.3);
    close(stable.mu, 2.0);
    close(stable.mu_prime, 1.0 / 0.6);
    close(stable.mag.unwrap(), gain);
    close(stable.u, gain);

    // |S22| > 1: a passive load cannot be chosen freely.
    let conditional = two_port_figures(&unilateral(0.6, 1.25)).unwrap();
    close(conditional.mu, 0.8);
    assert!(conditional.mu_prime < 0.0);
    assert!(!conditional.unconditionally_stable && conditional.mag.is_none());
}

#[test]
fn marginal_bilateral_device_has_no_mag() {
    // |S12·S21| = 37/64, so the denominator of μ is exactly one.
    let reverse = c(0.125, 0.75);
    let boundary = 27.0 / 64.0;
    let figures_at = |s22| {
        let s = matrix(2, &[c(0.0, 0.0), reverse, reverse.conj(), c(s22, 0.0)]);
        two_port_figures(&s).unwrap()
    };
    let figures = figures_at(boundary);
    assert_eq!(figures.mu, 1.0);
    assert_eq!(figures.mu_prime, 1.0);
    assert_eq!(figures.k, 1.0);
    assert!(!figures.unconditionally_stable);
    assert_eq!(figures.mag, None);

    // The exact denominator moves across one even though both perturbations
    // are too small to survive rounding that sum to f64.
    let stable = figures_at(boundary.next_down());
    assert!(stable.mu > 1.0 && stable.mu_prime > 1.0);
    assert!(stable.unconditionally_stable && stable.mag.unwrap().is_finite());
    let conditional = figures_at(boundary.next_up());
    assert!(conditional.mu <= 1.0 && conditional.mu_prime <= 1.0);
    assert!(!conditional.unconditionally_stable && conditional.mag.is_none());
}

#[test]
fn nearly_lossless_unilateral_device_has_finite_gain() {
    let r = 1.0 - 2.0_f64.powi(-28);
    let s = matrix(2, &[c(r, 0.0), c(0.0, 0.0), c(1.0, 0.0), c(r, 0.0)]);
    let figures = two_port_figures(&s).unwrap();
    assert_eq!(figures.mu, 1.0 / r);
    assert_eq!(figures.mu_prime, 1.0 / r);
    assert!(figures.unconditionally_stable);
    assert_eq!(figures.k, f64::INFINITY);
    let gain = ((1.0 - r) * (1.0 + r)).powi(-2);
    close(figures.mag.unwrap(), gain);
    close(figures.u, gain);
}

fn assert_unilateral_gain(reflection: f64, forward: f64, expected: f64) {
    let s = matrix(
        2,
        &[reflection, 0.0, forward, reflection].map(Complex::from),
    );
    let figures = two_port_figures(&s).unwrap();
    assert!(figures.unconditionally_stable);
    let gain = figures.mag.unwrap();
    assert!(gain.is_finite() && gain > 0.0, "MAG was {gain:e}");
    assert!((gain / expected - 1.0).abs() <= 2.0 * f64::EPSILON);
    assert!((gain / figures.u - 1.0).abs() <= 2.0 * f64::EPSILON);
}

#[test]
fn unilateral_gain_survives_intermediate_overflow() {
    assert_unilateral_gain(0.0, 1e154, 1e308);
}

#[test]
fn unilateral_gain_survives_intermediate_underflow() {
    let r = 1.0 - 2.0_f64.powi(-52);
    let forward = 2.0_f64.powi(-540);
    let ratio = forward / ((1.0 - r) * (1.0 + r));
    assert_unilateral_gain(r, forward, ratio * ratio);
}

#[test]
fn two_port_figures_need_two_ports() {
    assert!(two_port_figures(&ComplexMatrix::zeros(3, 3)).is_err());
}

#[test]
fn mason_gain_for_a_large_rank_one_two_port() {
    // Δ = 0, B = 1 − 2x² and 2 Re(S21 S12*) = −2x². U has denominator 1.
    for x in [1e5, 1e10] {
        let s = matrix(2, &[x, -x, x, -x].map(Complex::from));
        assert_eq!(two_port_figures(&s).unwrap().u, 4.0 * x * x);
    }
}
