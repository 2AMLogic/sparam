//! `sparam::passives` against impedances and resonances derived by hand from
//! the circuits.

use std::f64::consts::PI;

use sparam::network::{Complex, ComplexMatrix, NetworkError, YParameters, ZParameters};
use sparam::passives::{extract, Extraction, Mode};

const L: f64 = 5e-9;
const RS: f64 = 4.0;
const C: f64 = 200e-15;

fn j(x: f64) -> Complex<f64> {
    Complex::new(0.0, x)
}

fn grid(start: f64, step: f64, stop: f64) -> Vec<f64> {
    let n = ((stop - start) / step).round() as usize;
    (0..=n).map(|k| start + k as f64 * step).collect()
}

/// Series `RS + L` in parallel with `c`.
fn tank(hertz: f64, c: f64) -> Complex<f64> {
    let w = 2.0 * PI * hertz;
    (((j(w * L) + RS).finv()) + j(w * c)).finv()
}

fn one_port(frequencies: &[f64], c: f64) -> Extraction {
    let z = frequencies
        .iter()
        .map(|&f| ComplexMatrix::from_element(1, 1, tank(f, c)))
        .collect();
    let network = ZParameters::new(frequencies.to_vec(), z)
        .unwrap()
        .to_scattering(&[50.0])
        .unwrap();
    extract(&network, Mode::SingleEnded).unwrap()
}

fn srf(c: f64) -> f64 {
    (1.0 / (L * c) - (RS / L).powi(2)).sqrt() / (2.0 * PI)
}

/// `(Q_max, f_Qmax)` of the tank. `Q(ω) = ω(L − RS²C − ω²L²C)/RS` is largest
/// at `ω² = (L − RS²C)/(3L²C)`.
fn q_peak(c: f64) -> (f64, f64) {
    let a = L - RS * RS * c;
    let w = (a / (3.0 * L * L * c)).sqrt();
    (2.0 * w * a / (3.0 * RS), w / (2.0 * PI))
}

#[track_caller]
fn close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{actual} != {expected}"
    );
}

/// The sampled `Q_max` lies within a grid step of the peak of the curve, and
/// `Q` is flat there.
fn check_q_and_srf(extraction: &Extraction, c: f64, step: f64) {
    let (q, hertz) = extraction.q_max.unwrap();
    let (expected_q, expected_hertz) = q_peak(c);
    close(q, expected_q, (step / expected_hertz).powi(2));
    assert!((hertz - expected_hertz).abs() <= step);
    assert!((extraction.srf_hz.unwrap() - srf(c)).abs() <= step);
}

#[test]
fn rlc_inductance_q_and_resonance() {
    let step = 50e6;
    let frequencies = grid(step, step, 12e9);
    let extraction = one_port(&frequencies, C);
    for p in &extraction.points {
        let w = 2.0 * PI * p.frequency_hz;
        let denominator = (1.0 - w * w * L * C).powi(2) + (w * RS * C).powi(2);
        let x = w * (L * (1.0 - w * w * L * C) - RS * RS * C) / denominator;
        let r = RS / denominator;
        close(p.inductance_h, x / w, 1e-9);
        close(p.resistance_ohm, r, 1e-9);
        close(p.q, x / r, 1e-9);
    }
    check_q_and_srf(&extraction, C, step);
}

#[test]
fn resonance_error_shrinks_with_the_grid() {
    // The resonance is about SRF/Q ≈ 130 MHz wide. Any grid bounds the error
    // by its spacing; one that resolves the resonance converges much faster.
    let error = |step: f64| {
        let extraction = one_port(&grid(step, step, 6e9), C);
        (extraction.srf_hz.unwrap() - srf(C)).abs()
    };
    let (coarse, medium, fine) = (error(100e6), error(10e6), error(1e6));
    assert!(coarse <= 100e6, "{coarse}");
    assert!(medium <= 0.5e6, "{medium}");
    assert!(fine <= 5e3, "{fine}");
}

/// Series `RS + L` with `cp` across it, `c1` and `c2` from the ports to
/// ground.
fn spiral(frequencies: &[f64], cp: f64, c1: f64, c2: f64) -> sparam::network::Network {
    let y = frequencies
        .iter()
        .map(|&f| {
            let w = 2.0 * PI * f;
            let series = tank(f, cp).finv();
            ComplexMatrix::from_row_slice(
                2,
                2,
                &[series + j(w * c1), -series, -series, series + j(w * c2)],
            )
        })
        .collect();
    YParameters::new(frequencies.to_vec(), y)
        .unwrap()
        .to_scattering(&[50.0, 50.0])
        .unwrap()
}

#[test]
fn spiral_single_ended_and_differential() {
    let (cp, step) = (20e-15, 20e6);
    let frequencies = grid(step, step, 14e9);
    // Symmetric and asymmetric substrate capacitance.
    for (c1, c2) in [(120e-15, 120e-15), (150e-15, 60e-15)] {
        let network = spiral(&frequencies, cp, c1, c2);
        // Port 2 shorted removes c2. A balanced drive puts half the voltage
        // across each shunt capacitor: (c1 + c2)/4 across the winding.
        for (mode, c) in [
            (Mode::SingleEnded, cp + c1),
            (Mode::Differential, cp + (c1 + c2) / 4.0),
        ] {
            let extraction = extract(&network, mode).unwrap();
            for p in &extraction.points {
                let expected = tank(p.frequency_hz, c);
                assert!((p.impedance.unwrap() - expected).norm() <= 1e-8 * expected.norm());
            }
            check_q_and_srf(&extraction, c, step);
        }
    }
}

#[test]
fn undefined_samples_do_not_discard_the_sweep() {
    // DC, an open circuit, a resistor and a short.
    let one = |x: f64| ComplexMatrix::from_element(1, 1, Complex::new(x, 0.0));
    let network = sparam::network::Network::new(
        vec![0.0, 1e9, 2e9, 3e9],
        vec![50.0],
        vec![one(0.0), one(1.0), one(0.0), one(-1.0)],
    )
    .unwrap();
    let extraction = extract(&network, Mode::SingleEnded).unwrap();
    let p = &extraction.points;
    assert!(p[0].inductance_h.is_nan() && p[0].q == 0.0);
    assert!(p[1].impedance.is_none() && p[1].q.is_nan());
    assert_eq!(p[2].resistance_ohm, 50.0);
    assert!(p[3].q.is_nan());
    assert_eq!((extraction.q_max, extraction.srf_hz), (None, None));
}

#[test]
fn open_circuit_breaks_the_resonance_bracket() {
    let one = |s| ComplexMatrix::from_element(1, 1, s);
    let mut frequencies = vec![1.0, 2.0, 4.0];
    let mut samples = vec![one(j(1.0)), one(Complex::new(1.0, 0.0)), one(j(-1.0))];
    let resonance = |frequencies, samples| {
        let network = sparam::network::Network::new(frequencies, vec![50.0], samples).unwrap();
        extract(&network, Mode::SingleEnded).unwrap().srf_hz
    };
    assert_eq!(resonance(frequencies.clone(), samples.clone()), None);
    frequencies.extend([6.0, 8.0]);
    samples.extend([one(j(1.0)), one(j(-1.0))]);
    assert_eq!(resonance(frequencies, samples), Some(7.0));
}

#[test]
fn large_common_mode_admittance_preserves_differential_impedance() {
    // The common-mode reflection is just above -1. The differential
    // excitation is in the null space of S and sees the two references in series.
    let s = ComplexMatrix::from_element(2, 2, Complex::new((-0.5_f64).next_up(), 0.0));
    let z = sparam::passives::input_impedance(&s, &[50.0; 2], Mode::Differential).unwrap();
    assert_eq!(z, Some(Complex::new(100.0, 0.0)));

    // With 25 and 100 Ω references, the balanced incident wave is
    // proportional to (2, -1). The same null-space argument gives 80 Ω.
    let x = Complex::new((-0.2_f64).next_up(), 0.0);
    let s = ComplexMatrix::from_row_slice(2, 2, &[x, 2.0 * x, 2.0 * x, 4.0 * x]);
    let z = sparam::passives::input_impedance(&s, &[25.0, 100.0], Mode::Differential).unwrap();
    assert_eq!(z, Some(Complex::new(80.0, 0.0)));
}

#[test]
fn differential_reference_scaling_is_consistent() {
    // The null-space argument above, with the reference ratio 1:4 at two levels.
    let x = Complex::new((-0.2_f64).next_up(), 0.0);
    let s = ComplexMatrix::from_row_slice(2, 2, &[x, 2.0 * x, 2.0 * x, 4.0 * x]);
    for (references, ohms) in [([25.0, 100.0], 80.0), ([50.0, 200.0], 160.0)] {
        let z = sparam::passives::input_impedance(&s, &references, Mode::Differential).unwrap();
        assert_eq!(z, Some(Complex::new(ohms, 0.0)));
    }
}

#[test]
fn a_resistive_differential_response_has_no_resonance() {
    // S annihilates the differential drive, so Z is exactly 100 Ω.
    let a = Complex::new(0.125, 0.25);
    let samples = vec![
        ComplexMatrix::from_element(2, 2, a),
        ComplexMatrix::from_element(2, 2, a.conj()),
    ];
    let network = sparam::network::Network::new(vec![1e9, 2e9], vec![50.0; 2], samples).unwrap();
    let extraction = extract(&network, Mode::Differential).unwrap();
    for p in &extraction.points {
        assert_eq!(p.impedance, Some(Complex::new(100.0, 0.0)));
    }
    assert_eq!(extraction.srf_hz, None);
    assert_eq!(extraction.q_max, None);
}

#[test]
fn unequal_references_preserve_zero_differential_reactance() {
    // The port susceptances are −1/50 and (4/5)/40. Their sum is zero.
    let mut s = ComplexMatrix::zeros(2, 2);
    s[(0, 0)] = j(1.0);
    s[(1, 1)] = j(-0.5);
    let network = sparam::network::Network::new(
        vec![1e9, 2e9],
        vec![50.0, 40.0],
        vec![s.clone(), s.conjugate()],
    )
    .unwrap();
    let result = extract(&network, Mode::Differential).unwrap();
    for point in result.points {
        assert_eq!(point.impedance, Some(Complex::new(800.0 / 3.0, 0.0)));
    }
    assert_eq!(result.srf_hz, None);
}

#[test]
fn unequal_references_preserve_an_open_differential_drive() {
    // With references in the ratio 1:9 the balanced incident wave is (3, −1).
    // It is a +1 eigenvector, hence the applied voltage draws no current.
    let s =
        ComplexMatrix::from_row_slice(2, 2, &[0.875, -0.375, -0.375, -0.125].map(Complex::from));
    assert_eq!(
        sparam::passives::input_impedance(&s, &[75.0, 675.0], Mode::Differential).unwrap(),
        None
    );
}

#[test]
fn irrational_reference_factor_preserves_both_sides_of_an_open_drive() {
    // With R1 = 2, R2 = 1 and only S12 = x nonzero, Z = 8/(3 + 2x√2).
    // Neighboring binary x straddle the pole. Expected values were evaluated
    // from that expression with the exact binary input and 130 decimal digits.
    let x = -1.0606601717798212_f64;
    for (s12, ohms) in [
        (x, 3.008044889622308e16),
        (x.next_down(), -2.2094350823251068e16),
    ] {
        let mut s = ComplexMatrix::zeros(2, 2);
        s[(0, 1)] = Complex::from(s12);
        assert_eq!(
            sparam::passives::input_impedance(&s, &[2.0, 1.0], Mode::Differential).unwrap(),
            Some(Complex::new(ohms, 0.0))
        );
    }
    // With S12 = j, Z = (24 − 16j√2)/17.
    let mut s = ComplexMatrix::zeros(2, 2);
    s[(0, 1)] = j(1.0);
    let z = sparam::passives::input_impedance(&s, &[2.0, 1.0], Mode::Differential)
        .unwrap()
        .unwrap();
    assert_eq!(z.re, 24.0 / 17.0);
    close(z.im, -16.0 * 2f64.sqrt() / 17.0, f64::EPSILON);
}

#[test]
fn extraction_rejects_a_reversed_or_duplicate_frequency() {
    for frequencies in [vec![3.0, 1.0], vec![1.0, 1.0]] {
        let network = sparam::network::Network::new(
            frequencies,
            vec![50.0],
            [j(1.0), j(-1.0)]
                .map(|s| ComplexMatrix::from_element(1, 1, s))
                .to_vec(),
        )
        .unwrap();
        assert!(matches!(
            extract(&network, Mode::SingleEnded),
            Err(NetworkError::FrequencyOrder { sample: 1 })
        ));
    }
}

#[test]
fn a_valid_resonance_bracket_can_span_extreme_reactances() {
    // At S11 = ±j the reactances are ±R. Their difference overflows f64.
    let network = sparam::network::Network::new(
        vec![1.0, 3.0],
        vec![1e308],
        [j(1.0), j(-1.0)]
            .map(|s| ComplexMatrix::from_element(1, 1, s))
            .to_vec(),
    )
    .unwrap();
    assert_eq!(
        extract(&network, Mode::SingleEnded).unwrap().srf_hz,
        Some(2.0)
    );
}

#[test]
fn a_reactive_differential_response_has_infinite_q() {
    let h = Complex::new(0.0, 0.5);
    let s = ComplexMatrix::from_row_slice(2, 2, &[h, -h, -h, h]);
    let network = sparam::network::Network::new(vec![1e9], vec![50.0; 2], vec![s]).unwrap();
    let extraction = extract(&network, Mode::Differential).unwrap();
    assert_eq!(
        extraction.points[0].impedance,
        Some(Complex::new(0.0, 100.0))
    );
    assert_eq!(extraction.points[0].q, f64::INFINITY);
    assert_eq!(extraction.q_max, Some((f64::INFINITY, 1e9)));
}

#[test]
fn an_open_single_ended_input_has_no_impedance() {
    // (1 − S11)(1 + S22) + S12·S21 is exactly zero and det(I + S) = 2.5.
    let c = |re, im| Complex::new(re, im);
    let s = ComplexMatrix::from_row_slice(
        2,
        2,
        &[
            c(0.82421875, 0.0),
            c(0.0, 0.46875),
            c(0.0, 0.46875),
            c(0.25, 0.0),
        ],
    );
    let z = sparam::passives::input_impedance(&s, &[50.0; 2], Mode::SingleEnded).unwrap();
    assert_eq!(z, None);
}

#[test]
fn port_counts_are_checked() {
    let one = one_port(&[1e9], C);
    assert!(one.srf_hz.is_none());
    for (ports, mode) in [(1, Mode::Differential), (3, Mode::SingleEnded)] {
        let network = sparam::network::Network::new(
            vec![1e9],
            vec![50.0; ports],
            vec![ComplexMatrix::zeros(ports, ports)],
        )
        .unwrap();
        assert!(matches!(
            extract(&network, mode),
            Err(NetworkError::PortCount { .. })
        ));
    }
}
