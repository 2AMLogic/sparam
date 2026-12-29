//! Analytical checks of two-port noise algebra: correlation matrix conversions,
//! degenerate two-ports, passive thermal noise and noisy composition.

mod common;

use common::{c, max_abs_error, real};
use sparam::network::noise::{
    admittance_to_chain_correlation, admittance_to_wave_correlation, chain_correlation,
    chain_to_admittance_correlation, chain_to_impedance_correlation, chain_to_wave_correlation,
    check_noise_point, impedance_to_chain_correlation, impedance_to_wave_correlation, noise_circle,
    noise_factor, noise_figure_db, noise_parameters, renormalize_noise_point,
    thermal_admittance_correlation, thermal_impedance_correlation, thermal_wave_correlation,
    wave_to_admittance_correlation, wave_to_chain_correlation, wave_to_impedance_correlation,
    NoisyTwoPort, BOLTZMANN, T0_KELVIN,
};
use sparam::network::twoport::abcd_to_s;
use sparam::network::{s_to_y, s_to_z, Complex, ComplexMatrix, Network, NetworkError};
use sparam::touchstone::NoisePoint;

const F: f64 = 1.0e9;

fn matrix(entries: [Complex<f64>; 4]) -> ComplexMatrix {
    ComplexMatrix::from_row_slice(2, 2, &entries)
}

fn network(s: ComplexMatrix, references: [f64; 2]) -> Network {
    Network::new(vec![F], references.to_vec(), vec![s]).unwrap()
}

fn from_abcd(a: f64, b: f64, c_: f64, d: f64, references: [f64; 2]) -> Network {
    let abcd = matrix([real(a), real(b), real(c_), real(d)]);
    network(abcd_to_s(&abcd, &references).unwrap(), references)
}

fn series_resistor(r: f64, references: [f64; 2]) -> Network {
    from_abcd(1.0, r, 0.0, 1.0, references)
}

fn shunt_resistor(r: f64, references: [f64; 2]) -> Network {
    from_abcd(1.0, 0.0, 1.0 / r, 1.0, references)
}

/// A matched resistive pi attenuator of loss `L` (power ratio).
fn attenuator(loss: f64, z0: f64) -> Network {
    let s21 = real(loss.sqrt().recip());
    network(matrix([real(0.0), s21, s21, real(0.0)]), [z0, z0])
}

fn point(nf_min_db: f64, gamma_opt: Complex<f64>, rn_ohms: f64) -> NoisePoint {
    NoisePoint {
        frequency_hz: F,
        nf_min_db,
        gamma_opt,
        rn_ohms,
    }
}

/// An active, non-reciprocal two-port with noise.
fn amplifier(references: [f64; 2], noise: NoisePoint) -> NoisyTwoPort {
    let s = matrix([c(0.3, -0.2), c(0.05, 0.02), c(2.5, 1.5), c(0.4, 0.1)]);
    NoisyTwoPort::new(network(s, references), &[noise]).unwrap()
}

fn first() -> NoisePoint {
    point(1.2, c(0.3, 0.25), 12.0)
}

fn second() -> NoisePoint {
    point(2.5, c(-0.2, 0.4), 30.0)
}

fn assert_relative(actual: &ComplexMatrix, expected: &ComplexMatrix, tolerance: f64) {
    let scale = expected.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let error = max_abs_error(actual, expected);
    assert!(
        error <= tolerance * scale,
        "relative error {:e}\n{actual}{expected}",
        error / scale
    );
}

fn assert_near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

fn assert_points(actual: &NoisePoint, expected: &NoisePoint) {
    assert_near(actual.nf_min_db, expected.nf_min_db, 1e-12);
    assert_near(actual.rn_ohms, expected.rn_ohms, 1e-12);
    assert!(
        (actual.gamma_opt - expected.gamma_opt).norm() < 1e-12,
        "{} != {}",
        actual.gamma_opt,
        expected.gamma_opt
    );
}

/// Source reflection coefficient of an impedance for a reference.
fn reflection(z: Complex<f64>, z0: f64) -> Complex<f64> {
    (z - z0) / (z + z0)
}

const SOURCES: [(f64, f64); 4] = [(50.0, 0.0), (12.0, 35.0), (200.0, -80.0), (3.0, 1.0)];

fn assert_same_noise(a: &NoisyTwoPort, b: &NoisyTwoPort) {
    for (re, im) in SOURCES {
        let factor = |p: &NoisyTwoPort| {
            let gamma = reflection(c(re, im), p.network().reference_impedances()[0]);
            p.noise_factor(0, gamma).unwrap()
        };
        assert_near(factor(a), factor(b), 1e-11);
    }
}

#[test]
fn every_representation_round_trips() {
    let refs = [50.0, 75.0];
    let amp = amplifier(refs, first());
    let s = amp.network().matrices()[0].clone();
    let y = s_to_y(&s, &refs).unwrap();
    let z = s_to_z(&s, &refs).unwrap();
    let ca = chain_correlation(&first(), refs[0]).unwrap();

    let cy = chain_to_admittance_correlation(&ca, &y).unwrap();
    let cz = chain_to_impedance_correlation(&ca, &z).unwrap();
    let cs = chain_to_wave_correlation(&ca, &s, &refs).unwrap();
    assert_relative(
        &admittance_to_chain_correlation(&cy, &y).unwrap(),
        &ca,
        1e-12,
    );
    assert_relative(
        &impedance_to_chain_correlation(&cz, &z).unwrap(),
        &ca,
        1e-12,
    );
    assert_relative(
        &wave_to_chain_correlation(&cs, &s, &refs).unwrap(),
        &ca,
        1e-12,
    );
    // The direct wave routes agree with the routes through the chain form.
    assert_relative(
        &admittance_to_wave_correlation(&cy, &s, &refs).unwrap(),
        &cs,
        1e-12,
    );
    assert_relative(
        &impedance_to_wave_correlation(&cz, &s, &refs).unwrap(),
        &cs,
        1e-12,
    );
    assert_relative(
        &wave_to_admittance_correlation(&cs, &s, &refs).unwrap(),
        &cy,
        1e-12,
    );
    assert_relative(
        &wave_to_impedance_correlation(&cs, &s, &refs).unwrap(),
        &cz,
        1e-12,
    );
    for sample in [first(), second()] {
        let chain = chain_correlation(&sample, refs[0]).unwrap();
        assert_points(&noise_parameters(&chain, refs[0], F).unwrap(), &sample);
    }
}

#[test]
fn renormalization_keeps_the_noise_factor_of_every_source() {
    let amp = amplifier([50.0, 75.0], first());
    let moved = amp.renormalize(&[20.0, 130.0]).unwrap();
    assert_same_noise(&amp, &moved);
    let direct = renormalize_noise_point(&first(), 50.0, 20.0).unwrap();
    assert_points(&moved.noise_point(0).unwrap(), &direct);
    assert_points(
        &renormalize_noise_point(&direct, 20.0, 50.0).unwrap(),
        &first(),
    );
    for (re, im) in SOURCES {
        assert_near(
            noise_factor(&direct, 20.0, reflection(c(re, im), 20.0)).unwrap(),
            noise_factor(&first(), 50.0, reflection(c(re, im), 50.0)).unwrap(),
            1e-12,
        );
    }
    // The open and short endpoints stay where they are.
    for (gamma, rn) in [(1.0, 5.0), (-1.0, 0.0)] {
        let end = point(0.0, real(gamma), rn);
        let renormalized = renormalize_noise_point(&end, 50.0, 10.0).unwrap();
        assert_eq!(renormalized.gamma_opt, real(gamma));
    }
}

#[test]
fn the_noise_factor_agrees_between_parameters_and_correlation_matrix() {
    let amp = amplifier([50.0, 50.0], first());
    for (re, im) in SOURCES {
        let gamma = reflection(c(re, im), 50.0);
        assert_near(
            amp.noise_factor(0, gamma).unwrap(),
            noise_factor(&first(), 50.0, gamma).unwrap(),
            1e-12,
        );
    }
    assert_near(
        noise_figure_db(&first(), 50.0, first().gamma_opt).unwrap(),
        1.2,
        1e-12,
    );
}

#[test]
fn every_point_of_a_noise_circle_has_its_noise_figure() {
    let level = 2.4;
    let circle = noise_circle(&first(), 50.0, level).unwrap();
    for step in 0..12 {
        let angle = f64::from(step) * std::f64::consts::TAU / 12.0;
        let gamma = circle.center + Complex::from_polar(circle.radius, angle);
        assert!(gamma.norm() < 1.0);
        assert_near(
            noise_figure_db(&first(), 50.0, gamma).unwrap(),
            level,
            1e-11,
        );
    }
    let minimum = noise_circle(&first(), 50.0, 1.2).unwrap();
    assert_eq!(minimum.radius, 0.0);
    assert_eq!(minimum.center, first().gamma_opt);
}

#[test]
fn a_circle_without_noise_resistance_or_below_the_minimum_is_an_error() {
    let below = noise_circle(&first(), 50.0, 1.0);
    assert!(matches!(below, Err(NetworkError::NoNoiseCircle { .. })));
    let flat = point(0.0, real(0.0), 0.0);
    for level in [0.0, 1.0] {
        let circle = noise_circle(&flat, 50.0, level);
        assert!(matches!(circle, Err(NetworkError::NoNoiseCircle { .. })));
    }
    assert!(noise_circle(&first(), 50.0, f64::NAN).is_err());
}

#[test]
fn unphysical_samples_and_sources_are_rejected() {
    check_noise_point(&first(), 50.0).unwrap();
    for bad in [
        point(-0.1, real(0.0), 10.0),
        point(1.0, real(0.0), -1.0),
        point(0.0, real(1.01), 10.0),
        // 4·R_n·G_opt < F_min − 1.
        point(3.0, real(0.0), 1.0),
        // The unit circle is physical only with F_min = 1.
        point(1.0, real(1.0), 10.0),
        point(1.0, real(0.0), 0.0),
        point(f64::NAN, real(0.0), 1.0),
        // A short as optimum source with R_n > 0 has no finite matrix.
        point(0.0, real(-1.0), 10.0),
    ] {
        let result = chain_correlation(&bad, 50.0);
        assert_eq!(
            result,
            Err(NetworkError::NonPhysicalNoise { sample: None }),
            "{bad:?}"
        );
    }
    let indefinite = matrix([real(1e-18), real(1e-18), real(1e-18), real(0.0)]);
    assert!(noise_parameters(&indefinite, 50.0, F).is_err());
    for gamma in [real(1.0), c(0.8, 0.8), real(f64::NAN)] {
        assert!(matches!(
            noise_factor(&first(), 50.0, gamma),
            Err(NetworkError::SourceReflection { .. })
        ));
    }
    let amp = amplifier([50.0, 50.0], first());
    assert!(matches!(
        amp.noise_factor(1, real(0.0)),
        Err(NetworkError::SampleIndex { .. })
    ));
}

#[test]
fn a_series_resistor_has_its_optimum_on_the_unit_circle() {
    for refs in [[50.0, 50.0], [30.0, 80.0]] {
        for r in [1.0, 25.0, 1000.0] {
            let stage = NoisyTwoPort::passive(series_resistor(r, refs), T0_KELVIN).unwrap();
            let sample = stage.noise_point(0).unwrap();
            assert_eq!(sample.nf_min_db, 0.0);
            assert_near(sample.rn_ohms, r, 1e-12);
            assert!((sample.gamma_opt - real(1.0)).norm() < 1e-12);
            check_noise_point(&sample, refs[0]).unwrap();
            // F = 1 + R/R_s for a resistive source.
            let gamma = reflection(real(75.0), refs[0]);
            assert_near(stage.noise_factor(0, gamma).unwrap(), 1.0 + r / 75.0, 1e-12);
        }
    }
}

#[test]
fn a_shunt_resistor_has_noise_but_no_noise_parameters() {
    let stage = NoisyTwoPort::passive(shunt_resistor(100.0, [50.0, 50.0]), T0_KELVIN).unwrap();
    let chain = &stage.chain_correlations()[0];
    assert!(chain[(0, 0)].norm() < 1e-30);
    assert_near(
        chain[(1, 1)].re / (4.0 * BOLTZMANN * T0_KELVIN),
        0.01,
        1e-12,
    );
    let none = NetworkError::NoNoiseParameters { sample: Some(0) };
    assert_eq!(stage.noise_point(0), Err(none));
    assert_eq!(stage.noise_points(), Err(none));
    assert_eq!(stage.noise_circle(0, 3.0), Err(none));
    // F = 1 + G/G_s, and the stage still composes.
    assert_near(stage.noise_factor(0, real(0.0)).unwrap(), 1.5, 1e-12);
    let series = NoisyTwoPort::passive(series_resistor(20.0, [50.0, 50.0]), T0_KELVIN).unwrap();
    let both = stage.cascade(&series).unwrap();
    assert!(both.noise_point(0).is_ok());
}

#[test]
fn a_noiseless_two_port_reports_a_defined_optimum() {
    let cold = NoisyTwoPort::passive(attenuator(4.0, 50.0), 0.0).unwrap();
    let lossless = NoisyTwoPort::passive(
        network(
            matrix([real(0.6), c(0.0, 0.8), c(0.0, 0.8), real(0.6)]),
            [50.0, 50.0],
        ),
        T0_KELVIN,
    )
    .unwrap();
    for stage in [cold, lossless] {
        let sample = stage.noise_point(0).unwrap();
        assert_eq!(sample.nf_min_db, 0.0);
        assert_eq!(sample.rn_ohms, 0.0);
        assert_eq!(sample.gamma_opt, real(0.0));
        assert_near(stage.noise_factor(0, c(0.3, 0.4)).unwrap(), 1.0, 1e-12);
    }
}

#[test]
fn a_matched_attenuator_at_t0_has_its_loss_as_noise_factor() {
    for loss in [1.25, 4.0, 1000.0] {
        let stage = NoisyTwoPort::passive(attenuator(loss, 50.0), T0_KELVIN).unwrap();
        assert_near(stage.noise_factor(0, real(0.0)).unwrap(), loss, 1e-12);
        let sample = stage.noise_point(0).unwrap();
        assert_near(sample.nf_min_db, 10.0 * loss.log10(), 1e-11);
        assert!(sample.gamma_opt.norm() < 1e-9);
    }
    // At another temperature F = 1 + (L − 1)·T/T0.
    let warm = NoisyTwoPort::passive(attenuator(4.0, 50.0), 2.0 * T0_KELVIN).unwrap();
    assert_near(warm.noise_factor(0, real(0.0)).unwrap(), 7.0, 1e-12);
}

#[test]
fn matched_cascades_obey_the_friis_formula() {
    let pad = NoisyTwoPort::passive(attenuator(4.0, 50.0), T0_KELVIN).unwrap();
    let both = pad.cascade(&pad).unwrap();
    assert_near(both.noise_factor(0, real(0.0)).unwrap(), 16.0, 1e-12);

    // A matched unilateral amplifier: F = F1 + (F2 − 1)/G1.
    let gain = 10.0;
    let s = matrix([real(0.0), real(0.0), real(gain), real(0.0)]);
    let noise = point(10.0 * 2.0_f64.log10(), real(0.0), 30.0);
    let amp = NoisyTwoPort::new(network(s, [50.0, 50.0]), &[noise]).unwrap();
    let friis = amp.cascade(&pad).unwrap();
    assert_near(
        friis.noise_factor(0, real(0.0)).unwrap(),
        2.0 + 3.0 / 100.0,
        1e-12,
    );
}

#[test]
fn passive_noise_of_a_non_reciprocal_two_port_agrees_between_routes() {
    let refs = [50.0, 75.0];
    let s = matrix([c(0.2, 0.1), c(0.1, -0.05), c(0.6, 0.2), c(-0.1, 0.3)]);
    let wave = thermal_wave_correlation(&s, 77.0).unwrap();
    let y = s_to_y(&s, &refs).unwrap();
    let z = s_to_z(&s, &refs).unwrap();
    assert!((y[(0, 1)] - y[(1, 0)]).norm() > 1e-3);
    let admittance = thermal_admittance_correlation(&y, 77.0).unwrap();
    let impedance = thermal_impedance_correlation(&z, 77.0).unwrap();
    assert_relative(
        &admittance_to_wave_correlation(&admittance, &s, &refs).unwrap(),
        &wave,
        1e-12,
    );
    assert_relative(
        &impedance_to_wave_correlation(&impedance, &s, &refs).unwrap(),
        &wave,
        1e-12,
    );
    let stage = NoisyTwoPort::passive(network(s.clone(), refs), 77.0).unwrap();
    assert_relative(
        &stage.chain_correlations()[0],
        &admittance_to_chain_correlation(&admittance, &y).unwrap(),
        1e-12,
    );
    // An isolator the wrong way round has no chain form but has wave noise.
    let blocked = matrix([real(0.0), real(0.5), real(0.0), real(0.0)]);
    assert!(thermal_wave_correlation(&blocked, 290.0).is_ok());
    assert!(matches!(
        NoisyTwoPort::passive(network(blocked, refs), 290.0),
        Err(NetworkError::Singular { .. })
    ));
}

#[test]
fn an_active_network_has_no_thermal_noise() {
    let amp = amplifier([50.0, 50.0], first());
    let s = &amp.network().matrices()[0];
    let error = NetworkError::NonPassive { sample: None };
    assert_eq!(thermal_wave_correlation(s, 290.0), Err(error));
    assert_eq!(
        NoisyTwoPort::passive(amp.network().clone(), 290.0),
        Err(NetworkError::NonPassive { sample: Some(0) })
    );
    let negative = matrix([real(-0.01), real(0.0), real(0.0), real(0.02)]);
    assert_eq!(thermal_admittance_correlation(&negative, 290.0), Err(error));
    assert_eq!(thermal_impedance_correlation(&negative, 290.0), Err(error));
    for kelvin in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            NoisyTwoPort::passive(attenuator(2.0, 50.0), kelvin),
            Err(NetworkError::TemperatureValue { .. })
        ));
    }
}

/// Series and parallel composition of passive networks at one temperature is
/// the thermal noise of the composite, whichever way it is computed.
#[test]
fn series_and_parallel_of_passive_stages_are_thermal() {
    let a = network(
        matrix([c(0.2, 0.1), c(0.3, -0.05), c(0.5, 0.2), c(-0.1, 0.3)]),
        [50.0, 75.0],
    );
    let b = network(
        matrix([c(-0.3, 0.2), c(0.4, 0.1), c(0.4, 0.1), c(0.1, -0.2)]),
        [20.0, 90.0],
    );
    let noisy = |n: &Network| NoisyTwoPort::passive(n.clone(), 200.0).unwrap();
    for (composed, plain) in [
        (noisy(&a).series(&noisy(&b)), a.series(&b)),
        (noisy(&a).parallel(&noisy(&b)), a.parallel(&b)),
    ] {
        let composed = composed.unwrap();
        let plain = plain.unwrap();
        assert_eq!(composed.network(), &plain);
        assert_eq!(composed.network().reference_impedances(), [50.0, 75.0]);
        assert_relative(
            &composed.chain_correlations()[0],
            &noisy(&plain).chain_correlations()[0],
            1e-11,
        );
    }
}

/// Two series resistors in parallel are one of half the resistance; two shunt
/// resistors in series are one of twice the resistance.
#[test]
fn series_and_parallel_composition_of_resistors() {
    let refs = [50.0, 50.0];
    let tee = |r: f64| {
        // Series arm `r` followed by a 100 Ω shunt: has both Y and Z.
        let series = NoisyTwoPort::passive(series_resistor(r, refs), T0_KELVIN).unwrap();
        let shunt = NoisyTwoPort::passive(shunt_resistor(100.0, refs), T0_KELVIN).unwrap();
        series.cascade(&shunt).unwrap()
    };
    let parallel = tee(40.0).parallel(&tee(40.0)).unwrap();
    let series_half = NoisyTwoPort::passive(series_resistor(20.0, refs), T0_KELVIN).unwrap();
    let shunt_half = NoisyTwoPort::passive(shunt_resistor(50.0, refs), T0_KELVIN).unwrap();
    assert_same_noise(&parallel, &series_half.cascade(&shunt_half).unwrap());

    let series = tee(40.0).series(&tee(40.0)).unwrap();
    let series_double = NoisyTwoPort::passive(series_resistor(80.0, refs), T0_KELVIN).unwrap();
    let shunt_double = NoisyTwoPort::passive(shunt_resistor(200.0, refs), T0_KELVIN).unwrap();
    assert_same_noise(&series, &series_double.cascade(&shunt_double).unwrap());
}

/// Active stages: the immittance correlation of the result is the sum of the
/// operands', which is independent of the chain form returned.
#[test]
fn active_series_and_parallel_add_immittance_correlations() {
    let a = amplifier([50.0, 75.0], first());
    let b = amplifier([30.0, 40.0], second());
    let y = |p: &NoisyTwoPort| {
        s_to_y(
            &p.network().matrices()[0],
            p.network().reference_impedances(),
        )
        .unwrap()
    };
    let z = |p: &NoisyTwoPort| {
        s_to_z(
            &p.network().matrices()[0],
            p.network().reference_impedances(),
        )
        .unwrap()
    };
    let cy = |p: &NoisyTwoPort| {
        chain_to_admittance_correlation(&p.chain_correlations()[0], &y(p)).unwrap()
    };
    let cz = |p: &NoisyTwoPort| {
        chain_to_impedance_correlation(&p.chain_correlations()[0], &z(p)).unwrap()
    };
    assert_relative(&cy(&a.parallel(&b).unwrap()), &(cy(&a) + cy(&b)), 1e-11);
    assert_relative(&cz(&a.series(&b).unwrap()), &(cz(&a) + cz(&b)), 1e-11);
}

#[test]
fn composition_with_unequal_references_matches_renormalizing_first() {
    let a = amplifier([50.0, 75.0], first());
    let b = amplifier([30.0, 40.0], second());
    let renormalized = b.renormalize(&[75.0, 40.0]).unwrap();
    let cascade = a.cascade(&b).unwrap();
    assert_eq!(cascade.network().reference_impedances(), [50.0, 40.0]);
    assert_same_noise(&cascade, &a.cascade(&renormalized).unwrap());
    let same = b.renormalize(&[50.0, 75.0]).unwrap();
    assert_same_noise(&a.series(&b).unwrap(), &a.series(&same).unwrap());
    assert_same_noise(&a.parallel(&b).unwrap(), &a.parallel(&same).unwrap());
    let parallel = a.parallel(&b).unwrap();
    assert_eq!(parallel.network().reference_impedances(), [50.0, 75.0]);
}

#[test]
fn different_frequencies_are_not_composed() {
    let a = amplifier([50.0, 50.0], first());
    let moved = Network::new(
        vec![2.0 * F],
        vec![50.0, 50.0],
        a.network().matrices().to_vec(),
    )
    .unwrap();
    let noise = NoisePoint {
        frequency_hz: 2.0 * F,
        ..first()
    };
    let b = NoisyTwoPort::new(moved.clone(), &[noise]).unwrap();
    let error = NetworkError::FrequencyAxis { sample: 0 };
    assert_eq!(a.cascade(&b), Err(error));
    assert_eq!(a.series(&b), Err(error));
    assert_eq!(a.parallel(&b), Err(error));
    // Noise data is not interpolated or truncated onto the network either.
    assert_eq!(NoisyTwoPort::new(moved, &[first()]), Err(error));
    assert_eq!(
        NoisyTwoPort::new(a.network().clone(), &[first(), noise]),
        Err(NetworkError::FrequencyAxis { sample: 1 })
    );
    assert_eq!(
        NoisyTwoPort::new(a.network().clone(), &[]),
        Err(NetworkError::FrequencyAxis { sample: 0 })
    );
}

#[test]
fn composition_without_a_required_matrix_is_a_typed_error() {
    let refs = [50.0, 50.0];
    let ok = NoisyTwoPort::passive(attenuator(4.0, 50.0), T0_KELVIN).unwrap();
    // A series resistor has no Z matrix, a shunt resistor no Y matrix.
    let series = NoisyTwoPort::passive(series_resistor(20.0, refs), T0_KELVIN).unwrap();
    let shunt = NoisyTwoPort::passive(shunt_resistor(20.0, refs), T0_KELVIN).unwrap();
    assert!(matches!(
        ok.series(&series),
        Err(NetworkError::Singular { .. })
    ));
    assert!(matches!(
        ok.parallel(&shunt),
        Err(NetworkError::Singular { .. })
    ));
    // No ABCD matrix: S21 = 0.
    let open = network(ComplexMatrix::identity(2, 2), refs);
    assert!(matches!(
        NoisyTwoPort::new(open, &[first()]),
        Err(NetworkError::Singular { .. })
    ));
    // Y21 or Z21 = 0 leaves no chain form.
    let diagonal = matrix([real(0.01), real(0.0), real(0.0), real(0.01)]);
    assert!(matches!(
        admittance_to_chain_correlation(&diagonal, &diagonal),
        Err(NetworkError::Singular { .. })
    ));
    assert!(matches!(
        impedance_to_chain_correlation(&diagonal, &diagonal),
        Err(NetworkError::Singular { .. })
    ));
}
