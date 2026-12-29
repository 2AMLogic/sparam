//! Differential checks of `sparam` against `scikit-rf`, run as a separate
//! process through `tests/oracle/scikit_rf_oracle.py`.
//!
//! * `SPARAM_ORACLE_PYTHON` names the interpreter (default `python3`).
//! * `SPARAM_REQUIRE_SKRF=1` makes a missing oracle a failure. Without it the
//!   tests pass and say on stderr that they were skipped.
//!
//! An oracle that is installed but fails always fails the test. The pinned
//! versions are in `tests/oracle/requirements.txt`.
//!
//! # Wave convention
//!
//! The oracle is called with `s_def="power"` (Kurokawa power waves) and one
//! real, positive reference per port, matrices indexed (response, excitation),
//! as documented in `sparam::network`. For real references the other `s_def`
//! choices of `scikit-rf` give the same numbers, so they cannot tell a wrong
//! convention apart; the negative case instead transposes the port indexing and
//! applies one scalar reference to unequal ports.

mod common;
#[path = "common/deembed_fixture.rs"]
mod deembed_fixture;
#[path = "common/trl_fixture.rs"]
mod trl_fixture;

use std::fmt::Write as _;
use std::io::Write as _;
use std::process::Stdio;

use common::oracle::{python, skipped};
use common::{c, max_abs_error};
use sparam::deembed::{deembed_open, deembed_open_short, deembed_short, deembed_short_open};
use sparam::network::mixed_mode::PortPair;
use sparam::network::noise::NoisyTwoPort;
use sparam::network::resample::Interpolation;
use sparam::network::{Complex, ComplexMatrix, Network, YParameters, ZParameters};
use sparam::time_domain::{TimeOptions, Window};
use sparam::touchstone::NoisePoint;
use sparam::vecfit::{fit_admittance, fit_scattering_direct, FitSettings, Reciprocity};

/// Largest entry error of a conversion, relative to the largest entry of the
/// oracle's matrix.
const CONVERSION_TOLERANCE: f64 = 1e-11;

/// Largest entry error of a fitted admittance at a sample, relative to the
/// largest entry of the matrix it is compared with. Applies to each fit against
/// the known response and to the two fits against each other.
const FIT_TOLERANCE: f64 = 1e-10;

/// Largest absolute error of a complex S entry of a scattering fit at a
/// held-out frequency, against the known response and between the two fits.
const SCATTERING_FIT_TOLERANCE: f64 = 1e-9;

/// Largest entry error of a resampled matrix, relative to the largest entry
/// of the oracle's matrix.
const INTERPOLATION_TOLERANCE: f64 = 1e-12;

/// Largest error of a group delay, impulse or step response or time axis,
/// relative to the largest magnitude of the oracle's array.
const TIME_TOLERANCE: f64 = 1e-12;

/// Runs the oracle script and returns the numbers it printed.
fn oracle(mode: &str, request: &str) -> Vec<f64> {
    let mut child = python()
        .args(["scikit_rf_oracle.py", mode])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("cannot start the oracle");
    // A script that dies early closes the pipe; its status and stderr say why.
    let sent = child.stdin.take().unwrap().write_all(request.as_bytes());
    let output = child
        .wait_with_output()
        .expect("cannot wait for the oracle");
    assert!(
        output.status.success(),
        "the scikit-rf oracle failed: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    sent.expect("cannot send the request to the oracle");
    String::from_utf8(output.stdout)
        .expect("oracle output is not UTF-8")
        .split_whitespace()
        .map(|token| token.parse().expect("oracle output is not a number"))
        .collect()
}

fn push_numbers(request: &mut String, values: &[f64]) {
    for value in values {
        // `{:?}` of an f64 is the shortest text that reads back exactly.
        write!(request, "{value:?} ").unwrap();
    }
    request.push('\n');
}

fn push_matrices(request: &mut String, matrices: &[ComplexMatrix]) {
    for matrix in matrices {
        for row in 0..matrix.nrows() {
            for column in 0..matrix.ncols() {
                let value = matrix[(row, column)];
                push_numbers(request, &[value.re, value.im]);
            }
        }
    }
}

fn read_matrices(
    numbers: &mut impl Iterator<Item = f64>,
    samples: usize,
    ports: usize,
) -> Vec<ComplexMatrix> {
    (0..samples)
        .map(|_| {
            let values: Vec<_> = (0..ports * ports)
                .map(|_| {
                    let re = numbers.next().expect("oracle output is too short");
                    let im = numbers.next().expect("oracle output is too short");
                    c(re, im)
                })
                .collect();
            ComplexMatrix::from_row_slice(ports, ports, &values)
        })
        .collect()
}

fn relative_error(actual: &ComplexMatrix, expected: &ComplexMatrix) -> f64 {
    max_abs_error(actual, expected) / expected.iter().map(|v| v.norm()).fold(0.0, f64::max)
}

/// One comparison: what `sparam` computed and what the oracle is asked for.
struct Case {
    label: String,
    operation: &'static str,
    references: Vec<f64>,
    new_references: Vec<f64>,
    input: Vec<ComplexMatrix>,
    ours: Vec<ComplexMatrix>,
}

/// The oracle's result matrices, one list per case, from a single process.
fn ask(cases: &[Case]) -> Vec<Vec<ComplexMatrix>> {
    let mut request = String::new();
    for case in cases {
        let ports = case.references.len();
        writeln!(request, "{} {ports} {}", case.operation, case.input.len()).unwrap();
        push_numbers(&mut request, &case.references);
        push_numbers(&mut request, &case.new_references);
        push_matrices(&mut request, &case.input);
    }
    let mut numbers = oracle("convert", &request).into_iter();
    let results = cases
        .iter()
        .map(|case| read_matrices(&mut numbers, case.input.len(), case.references.len()))
        .collect();
    assert_eq!(numbers.next(), None, "oracle output is too long");
    results
}

/// A fixed pseudo-random sequence in `[-1, 1)` (Knuth's MMIX multiplier).
struct Sequence(u64);

impl Sequence {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn matrix(&mut self, ports: usize, scale: f64) -> ComplexMatrix {
        ComplexMatrix::from_fn(ports, ports, |_, _| c(self.next(), self.next()) * scale)
    }
}

const SAMPLES: usize = 3;

/// The five conversions of non-reciprocal networks for one choice of port
/// count and references.
fn conversion_cases(
    random: &mut Sequence,
    references: &[f64],
    new_references: &[f64],
) -> Vec<Case> {
    let ports = references.len();
    let frequencies = vec![1.0e9, 2.0e9, 3.0e9];
    // Every row of |S| sums to less than 0.85, so I ± S are well conditioned.
    let scattering: Vec<_> = (0..SAMPLES)
        .map(|_| random.matrix(ports, 0.6 / ports as f64))
        .collect();
    // Diagonally dominant with a positive real diagonal, not symmetric.
    let mut dominant = |diagonal: f64| -> Vec<ComplexMatrix> {
        (0..SAMPLES)
            .map(|_| {
                let mut matrix = random.matrix(ports, 0.4 * diagonal / ports as f64);
                for port in 0..ports {
                    matrix[(port, port)] += c(diagonal, 0.0);
                }
                matrix
            })
            .collect()
    };
    let impedance = dominant(60.0);
    let admittance = dominant(0.02);
    if ports > 1 {
        for matrix in scattering.iter().chain(&impedance).chain(&admittance) {
            assert!(max_abs_error(matrix, &matrix.transpose()) > 0.0);
        }
    }

    let network =
        Network::new(frequencies.clone(), references.to_vec(), scattering.clone()).unwrap();
    let z = ZParameters::new(frequencies.clone(), impedance.clone()).unwrap();
    let y = YParameters::new(frequencies, admittance.clone()).unwrap();

    let results = [
        (
            "s2z",
            &scattering,
            network.to_impedance().unwrap().matrices().to_vec(),
        ),
        (
            "s2y",
            &scattering,
            network.to_admittance().unwrap().matrices().to_vec(),
        ),
        (
            "z2s",
            &impedance,
            z.to_scattering(references).unwrap().matrices().to_vec(),
        ),
        (
            "y2s",
            &admittance,
            y.to_scattering(references).unwrap().matrices().to_vec(),
        ),
        (
            "renorm",
            &scattering,
            network
                .renormalize(new_references)
                .unwrap()
                .matrices()
                .to_vec(),
        ),
    ];
    results
        .into_iter()
        .map(|(operation, input, ours)| Case {
            label: format!("{operation}, Z0 = {references:?} (renorm to {new_references:?})"),
            operation,
            references: references.to_vec(),
            new_references: new_references.to_vec(),
            input: input.clone(),
            ours,
        })
        .collect()
}

/// The mixed-mode transform of four pairs and `singles` single-ended ports.
///
/// scikit-rf's `se2gmm(p)` takes ports (0, 1), (2, 3), … as the pairs, lower
/// port positive, returns `[d…, c…]` and leaves ports from `2p` single-ended.
/// So the oracle is given the network with its ports permuted into that order.
fn mixed_mode_case(random: &mut Sequence, singles: usize) -> Case {
    let ports = 8 + singles;
    let pairs = [(5, 2), (0, 7), (6, 4), (1, 3)]
        .map(|(positive, negative)| PortPair { positive, negative });
    let single_ended: Vec<_> = (8..ports).collect();
    // The oracle's port `i` is our port `order[i]`.
    let order: Vec<_> = pairs
        .iter()
        .flat_map(|p| [p.positive, p.negative])
        .chain(single_ended.iter().copied())
        .collect();
    let mut references = vec![65.0; ports];
    for (pair, reference) in pairs.iter().zip([50.0, 42.5, 75.0, 10.0]) {
        references[pair.positive] = reference;
        references[pair.negative] = reference;
    }
    let scattering: Vec<_> = (0..SAMPLES)
        .map(|_| random.matrix(ports, 0.6 / ports as f64))
        .collect();
    let mixed = Network::new(
        vec![1.0e9, 2.0e9, 3.0e9],
        references.clone(),
        scattering.clone(),
    )
    .unwrap()
    .to_mixed_mode_n(&pairs, &single_ended)
    .unwrap();
    Case {
        label: format!("se2gmm, {ports} ports"),
        operation: "se2gmm",
        references: order.iter().map(|&i| references[i]).collect(),
        // The mode references, which the oracle script checks.
        new_references: mixed.reference_impedances().to_vec(),
        input: scattering
            .iter()
            .map(|s| ComplexMatrix::from_fn(ports, ports, |i, j| s[(order[i], order[j])]))
            .collect(),
        ours: mixed.matrices().to_vec(),
    }
}

#[test]
fn conversions_agree_with_scikit_rf() {
    if skipped("conversions_agree_with_scikit_rf") {
        return;
    }
    const EQUAL: [f64; 4] = [50.0; 4];
    const NEW_EQUAL: [f64; 4] = [75.0; 4];
    const UNEQUAL: [f64; 4] = [25.0, 75.0, 100.0, 10.0];
    const NEW_UNEQUAL: [f64; 4] = [90.0, 30.0, 45.0, 120.0];

    let mut random = Sequence(39);
    let mut cases = Vec::new();
    for ports in 1..=4 {
        for (references, new_references) in [
            (EQUAL, NEW_EQUAL),
            (EQUAL, NEW_UNEQUAL),
            (UNEQUAL, NEW_UNEQUAL),
            (UNEQUAL, EQUAL),
        ] {
            let (references, new_references) = (&references[..ports], &new_references[..ports]);
            assert!(references.iter().zip(new_references).all(|(a, b)| a != b));
            cases.extend(conversion_cases(&mut random, references, new_references));
        }
    }

    // Four pairs, and four pairs with one port left single-ended.
    cases.push(mixed_mode_case(&mut random, 0));
    cases.push(mixed_mode_case(&mut random, 1));

    for (case, theirs) in cases.iter().zip(ask(&cases)) {
        for (sample, (ours, theirs)) in case.ours.iter().zip(&theirs).enumerate() {
            let error = relative_error(ours, theirs);
            assert!(
                error <= CONVERSION_TOLERANCE,
                "{}, sample {sample}: relative error {error:e}\nsparam:\n{ours}\nscikit-rf:\n{theirs}",
                case.label
            );
        }
    }
}

#[test]
fn port_connections_agree_with_scikit_rf() {
    if skipped("port_connections_agree_with_scikit_rf") {
        return;
    }
    let mut random = Sequence(48);
    let mut four_port = |references: &[f64]| {
        Network::new(
            vec![1.0e9, 2.0e9, 3.0e9],
            references.to_vec(),
            (0..SAMPLES).map(|_| random.matrix(4, 0.15)).collect(),
        )
        .unwrap()
    };
    let a = four_port(&[25.0, 50.0, 15.0, 35.0]);
    let b = four_port(&[100.0, 90.0, 65.0, 75.0]);
    let pairs = [(3, 0), (1, 2)];
    for (mode, networks, wires, result) in [
        (
            "connect",
            vec![&a, &b],
            &pairs[..],
            a.connect(&b, &pairs).unwrap(),
        ),
        (
            "innerconnect",
            vec![&a],
            &pairs[..1],
            a.inner_connect(3, 0).unwrap(),
        ),
    ] {
        let mut request = format!("{SAMPLES}\n");
        push_numbers(&mut request, a.frequencies());
        for network in networks {
            writeln!(request, "{}", network.port_count()).unwrap();
            push_numbers(&mut request, network.reference_impedances());
            push_matrices(&mut request, network.matrices());
        }
        writeln!(request, "{}", wires.len()).unwrap();
        for (p, q) in wires {
            writeln!(request, "{p} {q}").unwrap();
        }
        let mut numbers = oracle(mode, &request).into_iter();
        let ports = result.port_count();
        let references: Vec<_> = numbers.by_ref().take(ports).collect();
        assert_eq!(result.reference_impedances(), references);
        let expected = read_matrices(&mut numbers, SAMPLES, ports);
        assert_eq!(numbers.next(), None, "oracle output is too long");
        for (sample, (ours, theirs)) in result.matrices().iter().zip(expected).enumerate() {
            assert!(
                theirs.iter().all(|v| v.is_finite()),
                "{mode} sample {sample}"
            );
            let error = relative_error(ours, &theirs);
            assert!(
                error <= CONVERSION_TOLERANCE,
                "{mode} sample {sample}: relative error {error:e}"
            );
        }
    }
}

#[test]
fn a_wrong_convention_on_the_oracle_side_is_rejected() {
    if skipped("a_wrong_convention_on_the_oracle_side_is_rejected") {
        return;
    }
    let references = [25.0, 75.0, 100.0];
    let new_references = [90.0, 30.0, 45.0];
    let right = conversion_cases(&mut Sequence(39), &references, &new_references);

    let mut wrong = Vec::new();
    for case in &right {
        // Ports indexed (excitation, response).
        wrong.push(Case {
            label: format!("transposed ports: {}", case.label),
            input: case.input.iter().map(|m| m.transpose()).collect(),
            references: case.references.clone(),
            new_references: case.new_references.clone(),
            ours: case.ours.clone(),
            operation: case.operation,
        });
        // The reference of port 0 used for every port.
        wrong.push(Case {
            label: format!("one scalar reference: {}", case.label),
            input: case.input.clone(),
            references: vec![case.references[0]; references.len()],
            new_references: vec![case.new_references[0]; references.len()],
            ours: case.ours.clone(),
            operation: case.operation,
        });
    }

    for (case, theirs) in wrong.iter().zip(ask(&wrong)) {
        for (ours, theirs) in case.ours.iter().zip(&theirs) {
            let error = relative_error(ours, theirs);
            assert!(
                error > 1e6 * CONVERSION_TOLERANCE,
                "{} was not rejected: relative error {error:e}",
                case.label
            );
        }
    }
}

/// Asks the oracle to resample each network to its request with `kind`, and
/// returns its matrices per record.
fn ask_interpolation(
    networks: &[&Network],
    requests: &[&[f64]],
    kind: &str,
) -> Vec<Vec<ComplexMatrix>> {
    let mut request = String::new();
    for (network, requested) in networks.iter().zip(requests) {
        writeln!(
            request,
            "{} {} {} {kind}",
            network.port_count(),
            network.sample_count(),
            requested.len()
        )
        .unwrap();
        push_numbers(&mut request, network.reference_impedances());
        push_numbers(&mut request, network.frequencies());
        push_numbers(&mut request, requested);
        push_matrices(&mut request, network.matrices());
    }
    let mut numbers = oracle("interpolate", &request).into_iter();
    let results = networks
        .iter()
        .zip(requests)
        .map(|(network, requested)| {
            read_matrices(&mut numbers, requested.len(), network.port_count())
        })
        .collect();
    assert_eq!(numbers.next(), None, "oracle output is too long");
    results
}

/// Random 3-port and 4-port networks with unequal references on a non-uniform
/// axis that has two close pairs and one wide gap.
fn resampling_networks() -> Vec<Network> {
    const AXIS: [f64; 8] = [0.9e9, 1.0e9, 1.7e9, 2.2e9, 4.0e9, 4.1e9, 7.3e9, 8.7e9];
    let mut random = Sequence(50);
    [vec![25.0, 50.0, 75.0], vec![50.0, 40.0, 60.0, 10.0]]
        .into_iter()
        .map(|references| {
            let ports = references.len();
            let scattering = (0..AXIS.len())
                .map(|_| random.matrix(ports, 0.6 / ports as f64))
                .collect();
            Network::new(AXIS.to_vec(), references, scattering).unwrap()
        })
        .collect()
}

#[test]
fn linear_resampling_agrees_with_scikit_rf() {
    if skipped("linear_resampling_agrees_with_scikit_rf") {
        return;
    }
    // The first, the last, two interior samples, both gaps of the close pairs
    // and the widest one. Increasing, as scikit-rf requires.
    const REQUEST: [f64; 10] = [
        0.9e9, 0.95e9, 1.0e9, 1.7e9, 2.0e9, 3.9e9, 4.05e9, 4.1e9, 6.0e9, 8.7e9,
    ];
    let networks = resampling_networks();
    let ours: Vec<_> = networks
        .iter()
        .map(|network| network.resample(&REQUEST, Interpolation::Linear).unwrap())
        .collect();
    let references: Vec<_> = networks.iter().collect();
    let theirs = ask_interpolation(&references, &[&REQUEST[..]; 2], "linear");
    for (ours, theirs) in ours.iter().zip(&theirs) {
        assert_eq!(ours.port_count(), theirs[0].nrows());
        assert_eq!(ours.frequencies(), REQUEST);
        for (sample, (matrix, theirs)) in ours.matrices().iter().zip(theirs).enumerate() {
            assert!(theirs.iter().all(|v| v.is_finite()), "sample {sample}");
            let error = relative_error(matrix, theirs);
            assert!(
                error <= INTERPOLATION_TOLERANCE,
                "{} ports, sample {sample} ({} Hz): relative error {error:e}\nsparam:\n{matrix}\nscikit-rf:\n{theirs}",
                ours.port_count(),
                REQUEST[sample]
            );
        }
    }
}

#[test]
fn magnitude_and_phase_interpolation_of_the_oracle_is_rejected() {
    if skipped("magnitude_and_phase_interpolation_of_the_oracle_is_rejected") {
        return;
    }
    // Between samples only: at a sample every method returns the stored matrix.
    const BETWEEN: [f64; 4] = [0.95e9, 2.0e9, 3.9e9, 6.0e9];
    let networks = resampling_networks();
    let references: Vec<_> = networks.iter().collect();
    let theirs = ask_interpolation(&references, &[&BETWEEN[..]; 2], "polar");
    for (network, theirs) in networks.iter().zip(&theirs) {
        let ours = network.resample(&BETWEEN, Interpolation::Linear).unwrap();
        for (sample, (matrix, theirs)) in ours.matrices().iter().zip(theirs).enumerate() {
            let error = relative_error(matrix, theirs);
            assert!(
                error > 1e6 * INTERPOLATION_TOLERANCE,
                "{} ports, sample {sample}: magnitude and phase interpolation was not rejected: relative error {error:e}",
                network.port_count()
            );
        }
    }
}

/// The known response: a reciprocal two-port Π network. Port 1 has a series
/// R-L-C to ground in parallel with a capacitor, port 2 a series R-L-C in
/// parallel with a conductance, and a series R-L joins the ports. It has two
/// conjugate pole pairs, one real pole, and both a direct and a proportional
/// term.
fn known_admittance(frequency: f64) -> ComplexMatrix {
    let s = c(0.0, 2.0 * std::f64::consts::PI * frequency);
    let series_rlc = |r: f64, l: f64, capacitance: f64| -> Complex<f64> {
        (r + s * l + 1.0 / (s * capacitance)).inv()
    };
    let coupling = (20.0 + s * 4.0e-9).inv();
    let port1 = series_rlc(8.0, 6.0e-9, 1.5e-12) + s * 0.3e-12;
    let port2 = series_rlc(12.0, 3.0e-9, 0.4e-12) + 2.0e-3;
    ComplexMatrix::from_row_slice(
        2,
        2,
        &[port1 + coupling, -coupling, -coupling, port2 + coupling],
    )
}

#[test]
fn rational_fits_agree_with_the_known_response_and_each_other() {
    if skipped("rational_fits_agree_with_the_known_response_and_each_other") {
        return;
    }
    // 100 MHz to 10 GHz, 80 logarithmically spaced samples; order 5.
    let frequencies: Vec<f64> = (0..80)
        .map(|index| 1.0e8 * 100.0_f64.powf(f64::from(index) / 79.0))
        .collect();
    let exact: Vec<_> = frequencies.iter().map(|&f| known_admittance(f)).collect();
    let settings = FitSettings {
        real_poles: 1,
        conjugate_pairs: 2,
        max_iterations: 40,
        tolerance: 1.0e-6,
        reciprocity_tolerance: 1.0e-9,
    };
    let samples = YParameters::new(frequencies.clone(), exact.clone()).unwrap();
    let fit = fit_admittance(&samples, &settings).unwrap();
    let ours = fit.model().to_admittance(&frequencies).unwrap();

    let mut request = format!(
        "2 {} {} {}\n",
        frequencies.len(),
        settings.real_poles,
        settings.conjugate_pairs
    );
    push_numbers(&mut request, &[50.0, 50.0]);
    push_numbers(&mut request, &frequencies);
    push_matrices(&mut request, &exact);
    let mut numbers = oracle("fit", &request).into_iter();
    let theirs = read_matrices(&mut numbers, frequencies.len(), 2);
    assert_eq!(numbers.next(), None, "oracle output is too long");

    let mut worst = [0.0_f64; 3];
    for ((ours, theirs), exact) in ours.matrices().iter().zip(&theirs).zip(&exact) {
        let errors = [
            relative_error(ours, exact),
            relative_error(theirs, exact),
            relative_error(ours, theirs),
        ];
        for (worst, error) in worst.iter_mut().zip(errors) {
            // `f64::max` would drop a NaN.
            assert!(error.is_finite());
            *worst = worst.max(error);
        }
    }
    eprintln!(
        "worst relative errors: sparam {:e}, scikit-rf {:e}, between them {:e}",
        worst[0], worst[1], worst[2]
    );
    assert!(worst[0] <= FIT_TOLERANCE, "sparam fit: {:e}", worst[0]);
    assert!(worst[1] <= FIT_TOLERANCE, "scikit-rf fit: {:e}", worst[1]);
    assert!(
        worst[2] <= FIT_TOLERANCE,
        "between the fits: {:e}",
        worst[2]
    );
}

/// An asymmetric two-port with unequal references: one real pole and one
/// conjugate pair, different forward and reverse responses, and `S11 = −1` at
/// DC, so there is no admittance there.
fn known_scattering(frequency: f64) -> ComplexMatrix {
    let tau = 2.0 * std::f64::consts::PI;
    let s = c(0.0, tau * frequency);
    let low = 1.0 / (1.0 + s / (tau * 3.0e9));
    let pole = c(-tau * 4.0e8, tau * 2.0e9);
    let resonance = |residue: Complex<f64>| {
        tau * 3.0e8 * (residue / (s - pole) + residue.conj() / (s - pole.conj()))
    };
    // The resonant part of S11 is removed at DC so that S11(0) stays −1.
    let shape = resonance(c(0.2, 0.1));
    let at_dc = -2.0 * tau * 3.0e8 * (c(0.2, 0.1) / pole).re;
    ComplexMatrix::from_row_slice(
        2,
        2,
        &[
            -low + shape - low * at_dc,
            low * 0.05 + resonance(c(0.02, -0.01)),
            low * 2.0 + resonance(c(-0.4, 0.3)),
            0.1 + resonance(c(0.05, 0.2)),
        ],
    )
}

#[test]
fn scattering_fits_agree_with_the_known_response_and_each_other() {
    if skipped("scattering_fits_agree_with_the_known_response_and_each_other") {
        return;
    }
    let frequencies: Vec<f64> = (0..60).map(|index| 2.0e8 * f64::from(index)).collect();
    let held_out: Vec<f64> = (0..59)
        .map(|index| 2.0e8 * f64::from(index) + 1.0e8)
        .collect();
    let references = [50.0, 75.0];
    let exact: Vec<_> = frequencies.iter().map(|&f| known_scattering(f)).collect();
    let settings = FitSettings {
        real_poles: 1,
        conjugate_pairs: 1,
        max_iterations: 60,
        tolerance: 1.0e-8,
        reciprocity_tolerance: 1.0e-9,
    };
    let samples = Network::new(frequencies.clone(), references.to_vec(), exact.clone()).unwrap();
    let fit = fit_scattering_direct(&samples, &settings, Reciprocity::General).unwrap();

    let mut request = format!(
        "2 {} {} {} {}\n",
        frequencies.len(),
        held_out.len(),
        settings.real_poles,
        settings.conjugate_pairs
    );
    push_numbers(&mut request, &references);
    push_numbers(&mut request, &frequencies);
    push_numbers(&mut request, &held_out);
    push_matrices(&mut request, &exact);
    let mut numbers = oracle("sfit", &request).into_iter();
    let theirs = read_matrices(&mut numbers, held_out.len(), 2);
    assert_eq!(numbers.next(), None, "oracle output is too long");

    let mut worst = [0.0_f64; 3];
    for (&frequency, theirs) in held_out.iter().zip(&theirs) {
        let ours = fit.model().evaluate(frequency);
        let exact = known_scattering(frequency);
        let pairs = [(&ours, &exact), (theirs, &exact), (&ours, theirs)];
        for (worst, (left, right)) in worst.iter_mut().zip(pairs) {
            for (left, right) in left.iter().zip(right.iter()) {
                let error = (left - right).norm();
                // `f64::max` would drop a NaN.
                assert!(error.is_finite());
                *worst = worst.max(error);
            }
        }
    }
    eprintln!(
        "worst errors: sparam {:e}, scikit-rf {:e}, between them {:e}",
        worst[0], worst[1], worst[2]
    );
    for (worst, label) in worst
        .into_iter()
        .zip(["sparam fit", "scikit-rf fit", "between the fits"])
    {
        assert!(worst <= SCATTERING_FIT_TOLERANCE, "{label}: {worst:e}");
    }
}

/// Random 2-ports with unequal references on the given axes. Their phase is
/// far from linear, so the difference formulas of the group delay show.
fn random_two_ports(random: &mut Sequence, axes: &[Vec<f64>]) -> Vec<Network> {
    axes.iter()
        .map(|axis| {
            let matrices = axis.iter().map(|_| random.matrix(2, 0.3)).collect();
            Network::new(axis.clone(), vec![50.0, 75.0], matrices).unwrap()
        })
        .collect()
}

/// Grids from DC with even and odd sample counts.
fn dc_axes() -> Vec<Vec<f64>> {
    [2, 3, 16, 101]
        .map(|samples| (0..samples).map(|m| f64::from(m) * 1.0e8).collect())
        .to_vec()
}

fn push_network(request: &mut String, network: &Network) {
    push_numbers(request, network.reference_impedances());
    push_numbers(request, network.frequencies());
    push_matrices(request, network.matrices());
}

fn assert_series(ours: &[f64], numbers: &mut impl Iterator<Item = f64>, label: &str) {
    let theirs: Vec<_> = numbers.by_ref().take(ours.len()).collect();
    assert_eq!(theirs.len(), ours.len(), "{label}: oracle output is short");
    let scale = theirs.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (k, (a, b)) in ours.iter().zip(&theirs).enumerate() {
        assert!(
            b.is_finite() && (a - b).abs() <= TIME_TOLERANCE * scale,
            "{label}, sample {k}: sparam {a:e}, scikit-rf {b:e}"
        );
    }
}

#[test]
fn group_delay_agrees_with_scikit_rf() {
    if skipped("group_delay_agrees_with_scikit_rf") {
        return;
    }
    let mut axes = dc_axes();
    // Non-uniform, above DC.
    axes.push(vec![0.9e9, 1.0e9, 1.7e9, 2.2e9, 4.0e9, 4.1e9, 7.3e9]);
    let networks = random_two_ports(&mut Sequence(63), &axes);
    let mut request = String::new();
    for network in &networks {
        writeln!(request, "2 {}", network.sample_count()).unwrap();
        push_network(&mut request, network);
    }
    let mut numbers = oracle("groupdelay", &request).into_iter();
    for network in &networks {
        for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let ours: Vec<_> = network
                .group_delay(i, j)
                .unwrap()
                .into_iter()
                .map(Option::unwrap)
                .collect();
            let label = format!("{} samples, S({i}, {j})", ours.len());
            assert_series(&ours, &mut numbers, &label);
        }
    }
    assert_eq!(numbers.next(), None, "oracle output is too long");
}

#[test]
fn impulse_and_step_responses_agree_with_scikit_rf() {
    if skipped("impulse_and_step_responses_agree_with_scikit_rf") {
        return;
    }
    let windows = [
        (Window::None, "boxcar", 0.0),
        (Window::Hann, "hann", 0.0),
        (Window::Hamming, "hamming", 0.0),
        (Window::Kaiser(0.0), "kaiser", 0.0),
        (Window::Kaiser(8.6), "kaiser", 8.6),
    ];
    let networks = random_two_ports(&mut Sequence(630), &dc_axes());
    let mut request = String::new();
    for (_, name, beta) in windows {
        for network in &networks {
            writeln!(request, "2 {} {name} {beta:?}", network.sample_count()).unwrap();
            push_network(&mut request, network);
        }
    }
    let mut numbers = oracle("time", &request).into_iter();
    for (window, _, _) in windows {
        let options = TimeOptions {
            window,
            ..TimeOptions::default()
        };
        for network in &networks {
            for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let impulse = network.impulse_response(i, j, &options).unwrap();
                let step = network.step_response(i, j, &options).unwrap();
                let label = format!(
                    "{window:?}, {} samples, S({i}, {j})",
                    network.sample_count()
                );
                assert_series(&impulse.time, &mut numbers, &format!("{label}, time"));
                assert_series(&impulse.values, &mut numbers, &format!("{label}, impulse"));
                assert_series(&step.values, &mut numbers, &format!("{label}, step"));
            }
        }
    }
    assert_eq!(numbers.next(), None, "oracle output is too long");
}

/// Largest relative error of a noise quantity against the oracle. The oracle
/// takes square roots of differences in its correlation matrix.
const NOISE_TOLERANCE: f64 = 1e-10;

const NOISE_FREQUENCIES: [f64; 3] = [1.0e9, 2.0e9, 4.0e9];

/// Source impedances in ohms, as real and imaginary parts.
const NOISE_SOURCES: [[f64; 2]; 4] = [[50.0, 0.0], [12.0, 35.0], [200.0, -80.0], [5.0, 2.0]];

/// An active, non-reciprocal two-port whose matrix and noise vary with the
/// sample; `base` is (nf_min_db, |gamma_opt|, rn_ohms).
fn noisy_stage(references: [f64; 2], phase: f64, base: [f64; 3]) -> (Network, Vec<NoisePoint>) {
    let mut matrices = Vec::new();
    let mut noise = Vec::new();
    for (index, &frequency_hz) in NOISE_FREQUENCIES.iter().enumerate() {
        let k = index as f64;
        let angle = phase + 0.7 * k;
        matrices.push(ComplexMatrix::from_row_slice(
            2,
            2,
            &[
                Complex::from_polar(0.35, angle),
                Complex::from_polar(0.08, 1.9 * angle),
                Complex::from_polar(3.0 - 0.6 * k, 2.0 - angle),
                Complex::from_polar(0.45, -angle),
            ],
        ));
        noise.push(NoisePoint {
            frequency_hz,
            nf_min_db: base[0] + 0.3 * k,
            gamma_opt: Complex::from_polar(base[1], 1.3 * angle),
            rn_ohms: base[2] + 2.0 * k,
        });
    }
    let network = Network::new(NOISE_FREQUENCIES.to_vec(), references.to_vec(), matrices).unwrap();
    (network, noise)
}

/// The noise parameters and noise factors the oracle printed for one network.
fn assert_noise_matches(ours: &NoisyTwoPort, theirs: &mut impl Iterator<Item = f64>, what: &str) {
    let mut next = || theirs.next().expect("oracle output is too short");
    let close = |actual: f64, expected: f64, quantity: &str| {
        assert!(
            (actual - expected).abs() <= NOISE_TOLERANCE * expected.abs().max(1.0),
            "{what}: {quantity}: sparam {actual}, scikit-rf {expected}"
        );
    };
    for point in ours.noise_points().unwrap() {
        close(point.nf_min_db, next(), "nf_min_db");
        close(point.gamma_opt.re, next(), "Re gamma_opt");
        close(point.gamma_opt.im, next(), "Im gamma_opt");
        close(point.rn_ohms, next(), "rn_ohms");
    }
    let z0 = ours.network().reference_impedances()[0];
    for [re, im] in NOISE_SOURCES {
        let gamma = (c(re, im) - z0) / (c(re, im) + z0);
        for sample in 0..NOISE_FREQUENCIES.len() {
            let factor = ours.noise_factor(sample, gamma).unwrap();
            close(factor, next(), "noise factor");
        }
    }
}

#[test]
fn noise_renormalization_figure_and_cascade_agree_with_the_oracle() {
    if skipped("noise_renormalization_figure_and_cascade_agree_with_the_oracle") {
        return;
    }
    // Equal and unequal references, including a mismatch at the joint.
    let cases = [
        ([50.0, 50.0], [50.0, 50.0], [75.0, 75.0]),
        ([50.0, 75.0], [30.0, 40.0], [20.0, 110.0]),
    ];
    for (first, second, new) in cases {
        let (a, a_noise) = noisy_stage(first, 0.4, [0.9, 0.35, 12.0]);
        let (b, b_noise) = noisy_stage(second, -1.1, [2.2, 0.5, 30.0]);
        let mut request = format!("{} {}\n", NOISE_FREQUENCIES.len(), NOISE_SOURCES.len());
        push_numbers(&mut request, &NOISE_FREQUENCIES);
        for (network, noise) in [(&a, &a_noise), (&b, &b_noise)] {
            push_numbers(&mut request, network.reference_impedances());
            push_matrices(&mut request, network.matrices());
            for point in noise {
                push_numbers(
                    &mut request,
                    &[
                        point.nf_min_db,
                        point.gamma_opt.re,
                        point.gamma_opt.im,
                        point.rn_ohms,
                    ],
                );
            }
        }
        push_numbers(&mut request, &new);
        for source in NOISE_SOURCES {
            push_numbers(&mut request, &source);
        }
        let mut numbers = oracle("noise", &request).into_iter();

        let a = NoisyTwoPort::new(a, &a_noise).unwrap();
        let b = NoisyTwoPort::new(b, &b_noise).unwrap();
        let renormalized = a.renormalize(&new).unwrap();
        assert_noise_matches(&renormalized, &mut numbers, "renormalized");
        let cascade = a.cascade(&b).unwrap();
        assert_noise_matches(&cascade, &mut numbers, "cascade");
        let theirs = read_matrices(&mut numbers, NOISE_FREQUENCIES.len(), 2);
        for (ours, theirs) in cascade.network().matrices().iter().zip(&theirs) {
            assert!(relative_error(ours, theirs) <= CONVERSION_TOLERANCE);
        }
        assert_eq!(numbers.next(), None, "oracle output is too long");
    }
}

/// Absolute entry tolerance for corrected S, and absolute component tolerance
/// in Np/m and rad/m for gamma. The external solvers use different eigenvalue
/// and least-squares routines. The exact synthetic standards share an 8-term
/// model and a real, constant characteristic impedance.
const TRL_S_TOLERANCE: f64 = 1e-11;
const TRL_GAMMA_TOLERANCE: f64 = 1e-9;

fn compare_trl(axis: &[f64], thru_len: f64, lengths: &[f64]) {
    use sparam::trl::TrlCalibration;
    use trl_fixture::{
        reciprocal_dut, reference, standard, Fixtures, LINE_Z, REFLECT_HINT, VELOCITY,
    };

    let fixture = Fixtures::new(axis);
    // scikit-rf expects one common impedance across these two-port standards.
    let at_line_z = |net: Network| net.renormalize(&[LINE_Z; 2]).unwrap();
    let (thru, reflect) = (
        at_line_z(fixture.line(thru_len)),
        at_line_z(fixture.reflect(REFLECT_HINT)),
    );
    let lines: Vec<_> = lengths
        .iter()
        .map(|&l| at_line_z(fixture.line(l)))
        .collect();
    let measured = at_line_z(fixture.embed(&reciprocal_dut(axis)));
    let standards: Vec<_> = lines
        .iter()
        .zip(lengths)
        .map(|(s, &l)| standard(s, l))
        .collect();
    let velocity = VELOCITY * 1.003;
    let calibration = TrlCalibration::solve(
        standard(&thru, thru_len),
        &reflect,
        &standards,
        velocity,
        reference(REFLECT_HINT),
    )
    .unwrap();
    let corrected = calibration.deembed(&measured).unwrap();
    let mut request = format!("{} {}\n", axis.len(), lengths.len());
    push_numbers(&mut request, axis);
    push_numbers(&mut request, &[LINE_Z, velocity, thru_len]);
    push_numbers(&mut request, lengths);
    for net in [&thru, &reflect]
        .into_iter()
        .chain(&lines)
        .chain([&measured])
    {
        push_matrices(&mut request, net.matrices());
    }
    let mut result = oracle("trl", &request).into_iter();
    let oracle_s = read_matrices(&mut result, axis.len(), 2);
    for (i, s) in corrected.matrices().iter().enumerate() {
        assert!(
            oracle_s[i].iter().all(|v| v.is_finite()),
            "non-finite oracle S at {i}"
        );
        let error = max_abs_error(s, &oracle_s[i]);
        assert!(error < TRL_S_TOLERANCE, "TRL sample {i}: S error {error:e}");
        let ours = calibration.sample(i).unwrap().gamma.unwrap();
        let theirs = c(result.next().unwrap(), result.next().unwrap());
        assert!(
            (ours.re - theirs.re).abs() < TRL_GAMMA_TOLERANCE
                && (ours.im - theirs.im).abs() < TRL_GAMMA_TOLERANCE,
            "TRL sample {i}: gamma {ours}, oracle {theirs}"
        );
    }
    assert_eq!(result.next(), None);
}

#[test]
fn single_line_trl_agrees_with_scikit_rf() {
    if skipped("single_line_trl_agrees_with_scikit_rf") {
        return;
    }
    let axis: Vec<_> = (0..17).map(|i| (0.31 + 0.5 * f64::from(i)) * 2e9).collect();
    compare_trl(&axis, 0.0, &[0.05]);
}

#[test]
fn multiline_trl_agrees_with_scikit_rf() {
    if skipped("multiline_trl_agrees_with_scikit_rf") {
        return;
    }
    let axis: Vec<_> = (3..47).map(|i| f64::from(i) * 2e8).collect();
    // The first line crosses a half-wave relative to the thru at 4 and 8 GHz.
    compare_trl(&axis, 0.013, &[0.038, 0.052, 0.077]);
}

#[test]
fn lumped_deembedding_matches() {
    if skipped("lumped_deembedding_matches") {
        return;
    }
    // The short-open fixture, and unrelated standards that no method inverts
    // exactly, so that every formula gives a distinct answer.
    let [.., fixture] = deembed_fixture::fixtures();
    let measured = fixture.measured;
    let open = fixture.open.unwrap().renormalize(&[25.0, 110.0]).unwrap();
    let short = fixture.short.unwrap().renormalize(&[90.0, 33.0]).unwrap();

    let samples = measured.sample_count();
    let mut request = format!("{samples}\n");
    push_numbers(&mut request, measured.frequencies());
    for network in [&measured, &open, &short] {
        push_numbers(&mut request, network.reference_impedances());
        push_matrices(&mut request, network.matrices());
    }
    let mut numbers = oracle("deembed", &request).into_iter();
    for (method, actual) in [
        ("open", deembed_open(&measured, &open)),
        ("short", deembed_short(&measured, &short)),
        ("open-short", deembed_open_short(&measured, &open, &short)),
        ("short-open", deembed_short_open(&measured, &short, &open)),
    ] {
        let expected = read_matrices(&mut numbers, samples, 2);
        for (a, e) in actual.unwrap().matrices().iter().zip(&expected) {
            let error = relative_error(a, e);
            assert!(error < 1e-10, "{method}: relative error {error:e}");
        }
    }
    assert_eq!(numbers.next(), None, "oracle output is too long");
}

/// Π branches against those computed from the oracle's admittance matrices, at
/// unequal references.
#[test]
fn pi_model_matches_skrf_admittances() {
    if skipped("pi_model_matches_skrf_admittances") {
        return;
    }
    let mut random = Sequence(28);
    let input: Vec<_> = (0..SAMPLES).map(|_| random.matrix(2, 0.3)).collect();
    let frequencies = vec![1.0e9, 2.0e9, 3.0e9];
    let references = vec![50.0, 75.0];
    let network = Network::new(frequencies, references.clone(), input.clone()).unwrap();
    let model = sparam::passives::extract_pi_model(&network).unwrap();
    let case = Case {
        label: "pi".to_owned(),
        operation: "s2y",
        new_references: references.clone(),
        references,
        input,
        ours: Vec::new(),
    };
    let admittances = ask(std::slice::from_ref(&case)).remove(0);
    for (p, y) in model.points.iter().zip(&admittances) {
        let omega = std::f64::consts::TAU * p.frequency_hz;
        let ours = [
            c(p.r_s_ohm, omega * p.l_s_h),
            c(p.g_p1_s, omega * p.c_p1_f),
            c(p.g_p2_s, omega * p.c_p2_f),
        ];
        let theirs = [
            -c(1.0, 0.0) / y[(0, 1)],
            y[(0, 0)] + y[(0, 1)],
            y[(1, 1)] + y[(1, 0)],
        ];
        for (ours, theirs) in ours.into_iter().zip(theirs) {
            assert!(
                (ours - theirs).norm() <= CONVERSION_TOLERANCE * theirs.norm(),
                "{ours} != {theirs}"
            );
        }
    }
}
