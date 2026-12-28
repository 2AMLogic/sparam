//! Kramers-Kronig causality residual. Unless a test says otherwise the grid is
//! 0 to 20 GHz in 100 MHz steps, with the default 8 subtractions and `M = 1`.

mod common;

use std::f64::consts::TAU;

use common::{c, from_rows, real};
use sparam::causality::{
    kramers_kronig_residual, CausalityError, CausalityOptions, CausalityReport,
    MIN_RELATIVE_SPACING,
};
use sparam::network::{Complex, ComplexMatrix, Network};

/// A one-port or two-port response as a function of frequency in hertz.
type Response = fn(f64) -> ComplexMatrix;

fn one_port(value: Complex<f64>) -> ComplexMatrix {
    ComplexMatrix::from_element(1, 1, value)
}

fn two_port(reflection: Complex<f64>, transmission: Complex<f64>) -> ComplexMatrix {
    from_rows(&[[reflection, transmission], [transmission, reflection]])
}

fn delay_by(f: f64, seconds: f64) -> Complex<f64> {
    Complex::from_polar(1.0, -TAU * f * seconds)
}

/// 100 Ω in parallel with 1 pF, one-port in 50 Ω.
fn rc(f: f64) -> ComplexMatrix {
    let z = real(100.0) / c(1.0, TAU * f * 100.0 * 1e-12);
    one_port((z - 50.0) / (z + 50.0))
}

/// Series 10 Ω, 5 nH, 1 pF between two 50 Ω ports (resonance at 2.25 GHz).
fn rlc(f: f64) -> ComplexMatrix {
    // The admittance is finite at 0 Hz, where the capacitor is open.
    let jw = c(0.0, TAU * f);
    let y = jw * 1e-12 / (real(1.0) + jw * 1e-12 * 10.0 + jw * jw * 5e-9 * 1e-12);
    let through = y * 100.0 / (real(1.0) + y * 100.0);
    two_port(real(1.0) - through, through)
}

/// Matched line of 0.2 ns delay.
fn line(f: f64) -> ComplexMatrix {
    two_port(real(0.0), delay_by(f, 2e-10))
}

fn uniform() -> Vec<f64> {
    (0..=200).map(|i| f64::from(i) * 1e8).collect()
}

fn without_dc() -> Vec<f64> {
    uniform().split_off(1)
}

fn non_uniform() -> Vec<f64> {
    (0..=200)
        .map(|i| 2e10 * (f64::from(i) / 200.0).powf(1.5))
        .collect()
}

fn network(frequencies: &[f64], response: impl Fn(f64) -> ComplexMatrix) -> Network {
    let matrices: Vec<_> = frequencies.iter().map(|&f| response(f)).collect();
    let references = vec![50.0; matrices[0].nrows()];
    Network::new(frequencies.to_vec(), references, matrices).unwrap()
}

fn check(network: &Network) -> CausalityReport {
    kramers_kronig_residual(network, &CausalityOptions::default()).unwrap()
}

/// Every testable sample of every entry is within its estimate, and almost
/// every sample is testable.
fn assert_causal(frequencies: &[f64], response: Response, what: &str) {
    let net = network(frequencies, response);
    let report = check(&net);
    let ports = net.port_count();
    let mut tested = 0;
    for (sample, frequency) in frequencies.iter().enumerate() {
        for row in 0..ports {
            for column in 0..ports {
                let Some(r) = report.residual(sample, row, column) else {
                    continue;
                };
                tested += 1;
                assert!(
                    !r.is_significant(),
                    "{what}: S({row}, {column}) at {frequency} Hz: {r:?}"
                );
            }
        }
    }
    // Four subtraction samples and the top one are not testable.
    assert_eq!(tested, (frequencies.len() - 5) * ports * ports, "{what}");
}

fn flagged_fraction(report: &CausalityReport, row: usize, column: usize) -> f64 {
    let tested: Vec<_> = (0..report.sample_count())
        .filter_map(|sample| report.residual(sample, row, column))
        .collect();
    tested.iter().filter(|r| r.is_significant()).count() as f64 / tested.len() as f64
}

type Grid = fn() -> Vec<f64>;

const GRIDS: [(&str, Grid); 3] = [
    ("uniform", uniform),
    ("without 0 Hz", without_dc),
    ("non-uniform", non_uniform),
];

#[test]
fn causal_cases_stay_within_the_estimate() {
    for (name, grid) in GRIDS {
        let grid = grid();
        assert_causal(&grid, rc, &format!("RC, {name}"));
        assert_causal(&grid, rlc, &format!("RLC, {name}"));
        assert_causal(&grid, line, &format!("delay, {name}"));
    }
}

#[test]
fn a_negative_delay_is_flagged() {
    // The line advanced by 0.3 ns, a net advance of 0.1 ns; the RC load
    // advanced by 50 ps; the RLC transmission advanced by 0.5 ns.
    let advanced_line: Response = |f| two_port(real(0.0), delay_by(f, -1e-10));
    let advanced_rc: Response = |f| rc(f) * delay_by(f, -5e-11);
    let advanced_rlc: Response = |f| rlc(f) * delay_by(f, -5e-10);
    for (name, grid) in GRIDS {
        for (what, response, row) in [
            ("delay", advanced_line, 1),
            ("RC", advanced_rc, 0),
            ("RLC", advanced_rlc, 1),
        ] {
            let report = check(&network(&grid(), response));
            let fraction = flagged_fraction(&report, row, 0);
            assert!(fraction > 0.5, "{what}, {name}: flagged {fraction}");
        }
    }
}

#[test]
fn a_shifted_imaginary_part_is_flagged() {
    // j·0.1·exp(−((f − 8 GHz)/2 GHz)²) added at every f > 0.
    let shifted: Response = |f| {
        let bump = if f > 0.0 {
            0.1 * (-((f - 8e9) / 2e9).powi(2)).exp()
        } else {
            0.0
        };
        rc(f) + one_port(c(0.0, bump))
    };
    for (name, grid) in GRIDS {
        let grid = grid();
        let report = check(&network(&grid, shifted));
        let (sample, _, _, worst) = report.worst().unwrap();
        assert!(
            worst.residual.norm() > 3.0 * worst.estimate(),
            "{name}: {} Hz {worst:?}",
            grid[sample]
        );
    }
}

#[test]
fn only_the_changed_entry_is_flagged() {
    let report = check(&network(&uniform(), |f| {
        let mut s = line(f);
        s[(1, 0)] = delay_by(f, -1e-10);
        s
    }));
    assert!(flagged_fraction(&report, 1, 0) > 0.5);
    for (row, column) in [(0, 0), (0, 1), (1, 1)] {
        assert_eq!(flagged_fraction(&report, row, column), 0.0);
    }
    let (_, row, column, _) = report.worst().unwrap();
    assert_eq!((row, column), (1, 0));
}

#[test]
fn an_advance_smaller_than_the_delay_stays_causal() {
    assert_causal(
        &uniform(),
        |f| two_port(real(0.0), delay_by(f, 2e-10 - 1.5e-10)),
        "shortened delay",
    );
}

#[test]
fn unsorted_input_is_reported_in_input_order() {
    let sorted = non_uniform();
    let n = sorted.len();
    // 37 is coprime to 201, so this visits every sample once.
    let permutation: Vec<usize> = (0..n).map(|i| (i * 37) % n).collect();
    let shuffled: Vec<f64> = permutation.iter().map(|&i| sorted[i]).collect();
    let expected = check(&network(&sorted, rlc));
    let actual = check(&network(&shuffled, rlc));
    for (position, &original) in permutation.iter().enumerate() {
        assert_eq!(
            actual.residual(position, 1, 0),
            expected.residual(original, 1, 0)
        );
    }
    let nodes: Vec<usize> = actual
        .subtraction_samples()
        .iter()
        .map(|&i| permutation[i])
        .collect();
    assert_eq!(nodes, expected.subtraction_samples());
}

#[test]
fn the_result_is_deterministic() {
    let net = network(&uniform(), rlc);
    assert_eq!(check(&net), check(&net));
}

#[test]
fn untestable_samples_have_no_residual() {
    let report = check(&network(&uniform(), rc));
    assert_eq!(report.subtraction_samples().len(), 4);
    for &sample in report.subtraction_samples() {
        assert_eq!(report.residual(sample, 0, 0), None);
    }
    assert_eq!(report.residual(200, 0, 0), None);
    assert!(report.residual(0, 0, 0).is_some());
    assert_eq!(report.residual(201, 0, 0), None);
    assert_eq!(report.residual(0, 1, 0), None);
}

#[test]
fn a_coarse_grid_raises_the_discretization_estimate() {
    let coarse: Vec<f64> = (0..=40).map(|i| f64::from(i) * 5e8).collect();
    let at_1_ghz = |grid: &[f64], sample: usize| {
        assert_eq!(grid[sample], 1e9);
        check(&network(grid, line))
            .residual(sample, 1, 0)
            .unwrap()
            .discretization
    };
    assert!(at_1_ghz(&coarse, 2) > 4.0 * at_1_ghz(&uniform(), 10));
}

#[test]
fn a_larger_magnitude_bound_raises_only_the_truncation_estimate() {
    let net = network(&uniform(), rc);
    let wide = kramers_kronig_residual(
        &net,
        &CausalityOptions {
            magnitude_bound: 3.0,
            ..Default::default()
        },
    )
    .unwrap();
    let narrow = check(&net).residual(50, 0, 0).unwrap();
    let wide = wide.residual(50, 0, 0).unwrap();
    assert_eq!(wide.residual, narrow.residual);
    assert!((wide.truncation - 3.0 * narrow.truncation).abs() < 1e-12);
}

#[test]
fn a_constant_response_stays_within_its_share_of_the_truncation_bound() {
    // Only the band above 20 GHz is missing, and there |H| is 0.5, half of M.
    let report = check(&network(&uniform(), |_| one_port(real(0.5))));
    for sample in 0..201 {
        if let Some(r) = report.residual(sample, 0, 0) {
            assert!(
                r.residual.norm() <= 0.5 * r.truncation + r.discretization,
                "{sample}: {r:?}"
            );
        }
    }
}

#[test]
fn too_few_samples_is_a_typed_error() {
    let grid: Vec<f64> = (0..7).map(|i| f64::from(i) * 1e9).collect();
    assert_eq!(
        kramers_kronig_residual(&network(&grid, rc), &CausalityOptions::default()),
        Err(CausalityError::TooFewSamples {
            needed: 8,
            actual: 7
        })
    );
    // The smallest accepted size works, with or without a 0 Hz sample.
    for start in [0, 1] {
        let grid: Vec<f64> = (start..start + 8).map(|i| f64::from(i) * 1e9).collect();
        assert!(check(&network(&grid, rc)).worst().is_some());
    }
}

#[test]
fn repeated_frequencies_are_a_typed_error() {
    let mut grid = uniform();
    grid[9] = grid[3];
    assert_eq!(
        kramers_kronig_residual(&network(&grid, rc), &CausalityOptions::default()),
        Err(CausalityError::RepeatedFrequency {
            first: 3,
            second: 9
        })
    );
}

#[test]
fn bad_options_are_typed_errors() {
    let net = network(&uniform(), rc);
    for subtractions in [0, 3, 18] {
        let options = CausalityOptions {
            subtractions,
            ..Default::default()
        };
        assert_eq!(
            kramers_kronig_residual(&net, &options),
            Err(CausalityError::Subtractions {
                value: subtractions
            })
        );
    }
    for magnitude_bound in [0.0, -1.0, f64::INFINITY] {
        let options = CausalityOptions {
            magnitude_bound,
            ..Default::default()
        };
        assert_eq!(
            kramers_kronig_residual(&net, &options),
            Err(CausalityError::MagnitudeBound {
                value: magnitude_bound
            })
        );
    }
}

#[test]
fn two_subtractions_still_need_three_samples() {
    let options = CausalityOptions {
        subtractions: 2,
        ..Default::default()
    };
    assert_eq!(
        kramers_kronig_residual(&network(&[0.0, 1e9], rc), &options),
        Err(CausalityError::TooFewSamples {
            needed: 3,
            actual: 2
        })
    );
    let report = kramers_kronig_residual(&network(&[0.0, 1e9, 2e9], rc), &options).unwrap();
    assert_eq!(report.subtraction_samples(), [1]);
    assert!(report.residual(0, 0, 0).is_some());
}

fn advanced(f: f64) -> ComplexMatrix {
    one_port(delay_by(f, -1e-10))
}

#[test]
fn unresolvably_close_frequencies_are_a_typed_error() {
    // The first pair merges when scaled by the top frequency. The second stays
    // distinct, but its interval is too narrow to hold quadrature points.
    for (frequency, first) in [(11_100_000_000.0_f64, 111), (16_600_000_000.0, 166)] {
        let mut grid = uniform();
        grid.push(frequency.next_up());
        assert_eq!(
            kramers_kronig_residual(&network(&grid, advanced), &CausalityOptions::default()),
            Err(CausalityError::UnresolvedFrequencies { first, second: 201 }),
            "{frequency}"
        );
    }
}

#[test]
fn the_closest_accepted_frequencies_give_usable_residuals() {
    // Just above the limit: beside an ordinary sample, a subtraction node and
    // the top sample.
    let smooth: [(Response, bool); 2] = [(advanced, false), (delayed_one_port, true)];
    for frequency in [5e7, 1e8, 11.1e9, 16.6e9, 18.5e9, 20e9] {
        let mut grid = uniform();
        if frequency == 5e7 {
            grid.push(frequency);
        }
        let factor = 1.0 - 2.0 * MIN_RELATIVE_SPACING;
        grid.push(frequency * factor);
        for (response, causal) in smooth {
            let report = check(&network(&grid, response));
            let tested = (0..grid.len())
                .filter(|&i| report.residual(i, 0, 0).is_some())
                .count();
            // Four subtraction samples and the top one are not testable.
            assert_eq!(tested, grid.len() - 5, "{frequency}");
            let flagged = report.significant_count();
            if causal {
                assert_eq!(flagged, 0, "{frequency}");
            } else {
                assert!(flagged > tested / 2, "{frequency}: {flagged}");
            }
        }
    }
}

fn delayed_one_port(f: f64) -> ComplexMatrix {
    one_port(delay_by(f, 2e-10))
}

#[test]
fn a_non_finite_result_is_a_typed_error() {
    // Finite samples whose interpolation overflows.
    let net = network(&uniform(), |_| one_port(real(f64::MAX)));
    assert!(matches!(
        kramers_kronig_residual(&net, &CausalityOptions::default()),
        Err(CausalityError::NotFinite {
            row: 0,
            column: 0,
            ..
        })
    ));
}
