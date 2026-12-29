//! Phase, group delay and time-domain responses against analytic answers.

mod common;

use std::f64::consts::TAU;

use common::c;
use sparam::network::mixed_mode::PortPair;
use sparam::network::{Complex, ComplexMatrix, Network};
use sparam::time_domain::{
    DcHandling, TimeDomainError, TimeOptions, TimeResponse, Window, MAX_GRID_SAMPLES,
};

fn one_port(frequencies: &[f64], response: impl Fn(f64) -> Complex<f64>) -> Network {
    let matrices = frequencies
        .iter()
        .map(|&f| ComplexMatrix::from_element(1, 1, response(f)))
        .collect();
    Network::new(frequencies.to_vec(), vec![50.0], matrices).unwrap()
}

fn uniform(samples: usize, step: f64) -> Vec<f64> {
    (0..samples).map(|m| m as f64 * step).collect()
}

fn delay(tau: f64) -> impl Fn(f64) -> Complex<f64> {
    move |f| Complex::from_polar(1.0, -TAU * f * tau)
}

/// The value at the sample nearest to `time`.
fn at(response: &TimeResponse, values: &[f64], time: f64) -> f64 {
    let k = response.time.partition_point(|&t| t < time);
    values[k]
}

#[test]
fn group_delay_of_a_delay_line_is_exact_on_a_non_uniform_grid() {
    const TAU_0: f64 = 1e-9;
    // Uneven steps, all below 1/(2·τ0), through many turns of phase.
    let mut frequencies = vec![1.0e8];
    for k in 0..200 {
        let step = [0.5e8, 1.7e8, 0.9e8, 3.1e8, 0.2e8][k % 5];
        frequencies.push(frequencies[k] + step);
    }
    let network = one_port(&frequencies, delay(TAU_0));
    for (sample, value) in network.group_delay(0, 0).unwrap().iter().enumerate() {
        let error = (value.unwrap() / TAU_0 - 1.0).abs();
        assert!(error <= 1e-12, "sample {sample}: {error:e}");
    }
    let phase = network.unwrapped_phase(0, 0).unwrap();
    let turns = phase[0].unwrap() + TAU * frequencies[0] * TAU_0;
    for (value, f) in phase.iter().zip(&frequencies) {
        assert!((value.unwrap() + TAU * f * TAU_0 - turns).abs() < 1e-10);
    }
}

#[test]
fn group_delay_is_second_order_inside_and_two_point_at_the_edges() {
    // phase = −a·f² has delay a·f/π, which three points reproduce exactly.
    // Two points give the delay at their midpoint.
    let frequencies = [1.0, 1.5, 2.5, 2.75, 4.0];
    let network = one_port(&frequencies, |f| Complex::from_polar(1.0, -0.1 * f * f));
    let expected = [1.25, 1.5, 2.5, 2.75, 3.375];
    for (value, f) in network.group_delay(0, 0).unwrap().iter().zip(expected) {
        assert!((value.unwrap() - 0.2 * f / TAU).abs() < 1e-12);
    }
    let two = one_port(&[1.0, 2.0], delay(0.1));
    for value in two.group_delay(0, 0).unwrap() {
        assert!((value.unwrap() - 0.1).abs() < 1e-12);
    }
}

#[test]
fn a_zero_entry_has_no_phase_and_restarts_unwrapping() {
    let frequencies = uniform(8, 1.0);
    let line = delay(0.3);
    let network = one_port(
        &frequencies,
        |f| {
            if f == 3.0 {
                c(0.0, 0.0)
            } else {
                line(f)
            }
        },
    );
    let phase = network.unwrapped_phase(0, 0).unwrap();
    assert_eq!(phase[3], None);
    assert_eq!(phase[4], Some(line(4.0).arg()));
    let missing: Vec<_> = network
        .group_delay(0, 0)
        .unwrap()
        .iter()
        .map(Option::is_none)
        .collect();
    assert_eq!(
        missing,
        [false, false, true, true, true, false, false, false]
    );
}

#[test]
fn queries_check_ports_order_and_length() {
    let options = TimeOptions::default();
    for frequencies in [[0.0, 2.0, 1.0], [0.0, 1.0, 1.0]] {
        let network = one_port(&frequencies, |_| c(0.5, 0.0));
        let error = TimeDomainError::FrequencyOrder { sample: 2 };
        assert_eq!(network.unwrapped_phase(0, 0), Err(error));
        assert_eq!(network.group_delay(0, 0), Err(error));
        assert_eq!(network.impulse_response(0, 0, &options), Err(error));
        assert_eq!(network.step_response(0, 0, &options), Err(error));
        assert_eq!(network.tdr_impedance(0, &options), Err(error));
    }
    let single = one_port(&[0.0], |_| c(0.5, 0.0));
    assert_eq!(
        single.group_delay(0, 0),
        Err(TimeDomainError::TooFewSamples)
    );
    assert_eq!(
        single.impulse_response(0, 0, &options),
        Err(TimeDomainError::TooFewSamples)
    );
    let port = TimeDomainError::PortIndex {
        port: 1,
        port_count: 1,
    };
    assert_eq!(single.unwrapped_phase(0, 1), Err(port));
    assert_eq!(single.tdr_impedance(1, &options), Err(port));
}

#[test]
fn unsupported_grids_are_typed_errors() {
    let options = |dc| TimeOptions {
        dc,
        ..TimeOptions::default()
    };
    let error = |frequencies: &[f64], dc| {
        one_port(frequencies, |_| c(0.5, 0.0))
            .impulse_response(0, 0, &options(dc))
            .unwrap_err()
    };
    use DcHandling::{Extrapolate, Require};
    assert_eq!(
        error(&[0.0, 1.0, 2.5], Require),
        TimeDomainError::NonUniform { sample: 1 }
    );
    assert_eq!(
        error(&[2.0, 3.0, 4.0], Require),
        TimeDomainError::MissingDc { lowest: 2.0 }
    );
    assert_eq!(
        error(&[2.5, 3.5, 4.5], Extrapolate),
        TimeDomainError::DcGap {
            lowest: 2.5,
            step: 1.0
        }
    );
    assert_eq!(
        error(&[1e9, 1e9 + 1.0], Extrapolate),
        TimeDomainError::TooLong
    );
    assert_eq!(
        error(&uniform(MAX_GRID_SAMPLES + 1, 1.0), Require),
        TimeDomainError::TooLong
    );
    for beta in [-1.0, f64::NAN, 701.0] {
        let network = one_port(&uniform(4, 1.0), |_| c(0.5, 0.0));
        let options = TimeOptions {
            window: Window::Kaiser(beta),
            ..TimeOptions::default()
        };
        assert!(matches!(
            network.impulse_response(0, 0, &options),
            Err(TimeDomainError::KaiserBeta { .. })
        ));
    }
}

#[test]
fn the_impulse_of_a_delay_line_peaks_at_the_delay() {
    const TAU_0: f64 = 1e-9;
    let network = one_port(&uniform(101, 1e8), delay(TAU_0));
    for window in [
        Window::None,
        Window::Hann,
        Window::Hamming,
        Window::Kaiser(6.0),
    ] {
        let options = TimeOptions {
            window,
            ..TimeOptions::default()
        };
        let response = network.impulse_response(0, 0, &options).unwrap();
        assert_eq!(response.values.len(), 201);
        assert_eq!(response.time.len(), 201);
        assert_eq!(response.time[100], 0.0);
        assert!((response.time_step - 1.0 / (201.0 * 1e8)).abs() < 1e-24);
        let peak = (0..201)
            .max_by(|&a, &b| response.values[a].total_cmp(&response.values[b]))
            .unwrap();
        assert!((response.time[peak] - TAU_0).abs() <= response.time_step);
        // The weights of one period sum to the DC value.
        let sum: f64 = response.values.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "{window:?}: {sum}");
        assert_eq!(response, network.impulse_response(0, 0, &options).unwrap());
    }
}

#[test]
fn every_grid_length_reproduces_a_flat_spectrum() {
    let options = TimeOptions {
        window: Window::None,
        ..TimeOptions::default()
    };
    for samples in 2..20 {
        let network = one_port(&uniform(samples, 1.0), |_| c(0.25, 0.0));
        let response = network.impulse_response(0, 0, &options).unwrap();
        for (k, value) in response.values.iter().enumerate() {
            let expected = if k == samples - 1 { 0.25 } else { 0.0 };
            assert!((value - expected).abs() < 1e-14, "{samples} samples, {k}");
        }
    }
}

#[test]
fn a_dc_gap_is_filled_and_reported() {
    // Re is a + b·f² and Im is c·f + d·f³, which the fit reproduces.
    let exact = |f: f64| c(0.3 - 0.002 * f * f, 0.05 * f - 0.0003 * f * f * f);
    let options = TimeOptions {
        dc: DcHandling::Extrapolate,
        ..TimeOptions::default()
    };
    let full = one_port(&uniform(12, 1.0), exact)
        .impulse_response(0, 0, &options)
        .unwrap();
    assert_eq!(full.extrapolation, None);
    let high = one_port(&uniform(12, 1.0)[3..], exact)
        .impulse_response(0, 0, &options)
        .unwrap();
    let report = high.extrapolation.unwrap();
    assert_eq!(report.samples, 3);
    assert!((report.dc_value - 0.3).abs() < 1e-13);
    assert_eq!(high.time, full.time);
    for (a, b) in high.values.iter().zip(&full.values) {
        assert!((a - b).abs() < 1e-13);
    }

    let complex_dc = one_port(&uniform(4, 1.0), |_| c(0.5, 0.25));
    let response = complex_dc.impulse_response(0, 0, &options).unwrap();
    assert_eq!(response.discarded_dc_imaginary, 0.25);
}

/// `S11` at 50 Ω of a `z1` line of one-way delay `tau` into a load `z2`, which
/// stands for a `z2` section too long to send anything back.
fn stepped_line(z1: f64, z2: f64, tau: f64) -> impl Fn(f64) -> Complex<f64> {
    let first = (z1 - 50.0) / (z1 + 50.0);
    let second = (z2 - z1) / (z2 + z1);
    move |f| {
        let back = Complex::from_polar(second, -TAU * f * 2.0 * tau);
        (back + first) / (back * first + 1.0)
    }
}

#[test]
fn tdr_of_a_stepped_line_follows_the_bounce_diagram() {
    // 75 Ω from 0 to 2 ns, then the reflection from the 30 Ω section; the next
    // bounce arrives at 4 ns.
    let network = one_port(&uniform(2001, 2e7), stepped_line(75.0, 30.0, 1e-9));
    let profile = network.tdr_impedance(0, &TimeOptions::default()).unwrap();
    assert_eq!(profile.near_open, None);
    let z = |time| {
        let values: Vec<_> = profile.impedance.iter().map(|z| z.unwrap()).collect();
        at(&profile.reflection, &values, time)
    };
    // ρ1 = 0.2 and ρ2 = −3/7: the second level is ρ1 + (1 − ρ1²)·ρ2.
    let rho: f64 = 0.2 - 0.96 * 3.0 / 7.0;
    let second = 50.0 * (1.0 + rho) / (1.0 - rho);
    assert!((second - 32.55).abs() < 0.005);
    for time in [0.5e-9, 1.0e-9, 1.5e-9] {
        assert!((z(time) - 75.0).abs() < 0.1, "{}", z(time));
    }
    for time in [2.5e-9, 3.0e-9, 3.5e-9] {
        assert!((z(time) - second).abs() < 0.1, "{}", z(time));
    }
    // Before the first edge, and after the bounces have died out.
    assert!((z(-1.0e-9) - 50.0).abs() < 0.1);
    assert!((z(20.0e-9) - 30.0).abs() < 0.1);
}

#[test]
fn tdr_reports_an_open_end() {
    let network = one_port(&uniform(201, 5e7), |_| c(1.0, 0.0));
    let options = TimeOptions {
        window: Window::None,
        ..TimeOptions::default()
    };
    let profile = network.tdr_impedance(0, &options).unwrap();
    let open = profile.near_open.unwrap();
    // ρ is 0 before t = 0, ½ at it and 1 afterwards.
    assert_eq!((open.first_sample, open.count), (201, 200));
    assert!((profile.impedance[200].unwrap() - 150.0).abs() < 1e-9);
    assert!(profile.impedance[201..].iter().all(Option::is_none));
}

#[test]
fn mixed_mode_reflection_takes_the_mode_reference() {
    // Two uncoupled lines of 75 Ω into 75 Ω, referred to 50 Ω: ρ = 0.2.
    let matrix =
        ComplexMatrix::from_fn(2, 2, |i, j| if i == j { c(0.2, 0.0) } else { c(0.0, 0.0) });
    let network = Network::new(uniform(101, 1e8), vec![50.0; 2], vec![matrix; 101]).unwrap();
    let pair = PortPair {
        positive: 0,
        negative: 1,
    };
    let mixed = network.to_mixed_mode_n(&[pair], &[]).unwrap();
    for (port, expected) in [(0, 150.0), (1, 37.5)] {
        let profile = mixed.tdr_impedance(port, &TimeOptions::default()).unwrap();
        let z: Vec<_> = profile.impedance.iter().map(|z| z.unwrap()).collect();
        let value = at(&profile.reflection, &z, 2e-9);
        assert!((value / expected - 1.0).abs() < 1e-3, "{value}");
    }
}
