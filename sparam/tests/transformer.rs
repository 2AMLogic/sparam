//! `sparam::passives::extract_transformer` against figures derived by hand
//! from coupled-inductor circuits, and against `ngspice` as a black-box power
//! oracle.
//!
//! # Fixtures
//!
//! * Coupled inductors: winding `i` is `R_i` in series with `L_i`, with
//!   `L_1 = 3 nH`, `L_2 = 7 nH`, `R_1 = 2 Ω`, `R_2 = 5 Ω` and
//!   `M = k·sqrt(L_1·L_2)`, sampled against 50 Ω from 100 MHz to 10 GHz in
//!   100 MHz steps.
//! * Four-port: the same windings floating between terminals 1, 2 and 3, 4,
//!   each terminal with a capacitor to ground.
//!
//! # Tolerances
//!
//! A figure recovered from its fixture agrees to `1e-12` relative. The
//! simulator check agrees to `1e-5`, leaving room for the printed precision of
//! other simulator versions.
//!
//! # Simulator run
//!
//! `ngspice` (or `SPARAM_NGSPICE`) is run as `ngspice -n -b -r <raw> <deck>`
//! with `SPICE_ASCIIRAWFILE=1`. A missing simulator skips with a message
//! unless `SPARAM_REQUIRE_NGSPICE` is set.

use std::f64::consts::PI;
use std::io::{ErrorKind, Write as _};
use std::path::PathBuf;
use std::process::Command;

use sparam::network::mixed_mode::PortPair;
use sparam::network::termination::Load;
use sparam::network::{
    y_to_z, z_to_s, z_to_y, Complex, ComplexMatrix, Network, NetworkError, YParameters, ZParameters,
};
use sparam::passives::{extract_transformer, extract_transformer_with_limit, TransformerPoint};

const L1: f64 = 3e-9;
const L2: f64 = 7e-9;
const R1: f64 = 2.0;
const R2: f64 = 5.0;
/// Largest relative error of a figure against its independent value.
const TOLERANCE: f64 = 1e-12;
/// Largest relative error of the simulator's power transfer.
const SIMULATOR_TOLERANCE: f64 = 1e-5;

/// Coupled inductors: winding `i` is `r_i` in series with `l_i`, coupled by
/// the signed `m`.
#[derive(Clone, Copy)]
struct Pair {
    l1: f64,
    l2: f64,
    r1: f64,
    r2: f64,
    m: f64,
}

impl Pair {
    /// The fixture windings coupled by the signed `k`.
    fn coupled(k: f64) -> Self {
        Self {
            l1: L1,
            l2: L2,
            r1: R1,
            r2: R2,
            m: k * (L1 * L2).sqrt(),
        }
    }

    fn impedance(&self, hertz: f64) -> ComplexMatrix {
        let w = 2.0 * PI * hertz;
        ComplexMatrix::from_row_slice(
            2,
            2,
            &[
                c(self.r1, w * self.l1),
                c(0.0, w * self.m),
                c(0.0, w * self.m),
                c(self.r2, w * self.l2),
            ],
        )
    }
}

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

fn grid(start: f64, step: f64, stop: f64) -> Vec<f64> {
    let n = ((stop - start) / step).round() as usize;
    (0..=n).map(|k| start + k as f64 * step).collect()
}

/// The pair sampled against 50 Ω.
fn two_port(pair: &Pair, frequencies: &[f64]) -> Network {
    let impedance = frequencies.iter().map(|&f| pair.impedance(f)).collect();
    ZParameters::new(frequencies.to_vec(), impedance)
        .unwrap()
        .to_scattering(&[50.0, 50.0])
        .unwrap()
}

/// The pair floating between terminals 1, 2 and 3, 4 with `capacitance[i]`
/// from terminal `i` to ground: the four-port against 50 Ω, and the admittance
/// matrices it was built from.
fn four_port(
    pair: &Pair,
    frequencies: &[f64],
    capacitance: &[f64; 4],
) -> (Network, Vec<ComplexMatrix>) {
    // A floating winding carries equal and opposite currents at its terminals.
    let (sign, winding) = ([1.0, -1.0, 1.0, -1.0], [0, 0, 1, 1]);
    let admittances: Vec<_> = frequencies
        .iter()
        .map(|&hertz| {
            let inverse = z_to_y(&pair.impedance(hertz)).unwrap();
            let mut y = ComplexMatrix::from_fn(4, 4, |i, j| {
                Complex::from(sign[i] * sign[j]) * inverse[(winding[i], winding[j])]
            });
            for i in 0..4 {
                y[(i, i)] += c(0.0, 2.0 * PI * hertz * capacitance[i]);
            }
            y
        })
        .collect();
    let network = YParameters::new(frequencies.to_vec(), admittances.clone())
        .unwrap()
        .to_scattering(&[50.0; 4])
        .unwrap();
    (network, admittances)
}

fn block(matrix: &ComplexMatrix, row: usize, column: usize) -> ComplexMatrix {
    ComplexMatrix::from_fn(2, 2, |i, j| matrix[(row + i, column + j)])
}

/// The differential two-port of a four-port admittance `y` whose common-mode
/// ports see the load admittance `load` in siemens. With `Vd = Vp − Vn`,
/// `Id = (Ip − In)/2`, `Vc = (Vp + Vn)/2` and `Ic = Ip + In`, the mode
/// currents are `I_mm = T·I` and the terminal voltages `V = Tᵀ·V_mm`, so
/// `Y_mm = T·Y·Tᵀ`. Terminating the common mode leaves the differential ports
/// with `Y_dd − Y_dc·(Y_cc + load)⁻¹·Y_cd`, here as an impedance in ohms.
fn differential_impedance(y: &ComplexMatrix, load: Complex<f64>) -> ComplexMatrix {
    let t = ComplexMatrix::from_row_slice(
        4,
        4,
        &[
            0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0,
        ]
        .map(Complex::from),
    );
    let y_mm = &t * y * t.transpose();
    let (y_dd, y_dc, y_cd, y_cc) = (
        block(&y_mm, 0, 0),
        block(&y_mm, 0, 2),
        block(&y_mm, 2, 0),
        block(&y_mm, 2, 2),
    );
    let mut terminated = y_cc;
    for i in 0..2 {
        terminated[(i, i)] += load;
    }
    let reduced = y_dd - y_dc * y_to_z(&terminated).unwrap() * y_cd;
    y_to_z(&reduced).unwrap()
}

#[track_caller]
fn close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{actual} != {expected}"
    );
}

#[track_caller]
fn close_complex(actual: Complex<f64>, expected: Complex<f64>) {
    assert!(
        (actual - expected).norm() <= TOLERANCE * expected.norm(),
        "{actual} != {expected}"
    );
}

/// The figures of one sample against those of an independently computed
/// impedance matrix `z`, by the module's definitions.
#[track_caller]
fn check_figures(p: &TransformerPoint, z: &ComplexMatrix) {
    let w = 2.0 * PI * p.frequency_hz;
    let impedance = p.impedance.unwrap();
    for (entry, expected) in [
        (impedance.z11, z[(0, 0)]),
        (impedance.z12, z[(0, 1)]),
        (impedance.z21, z[(1, 0)]),
        (impedance.z22, z[(1, 1)]),
    ] {
        close_complex(entry, expected);
    }
    close(p.l1_h, z[(0, 0)].im / w, TOLERANCE);
    close(p.l2_h, z[(1, 1)].im / w, TOLERANCE);
    close(p.r1_ohm, z[(0, 0)].re, TOLERANCE);
    close(p.r2_ohm, z[(1, 1)].re, TOLERANCE);
    close(p.m_h, z[(1, 0)].im / w, TOLERANCE);
    close(
        p.k,
        z[(1, 0)].im / (z[(0, 0)].im.abs().sqrt() * z[(1, 1)].im.abs().sqrt()),
        TOLERANCE,
    );
    close(p.n, z[(1, 0)].im / z[(0, 0)].im, TOLERANCE);
    close(p.q1, z[(0, 0)].im / z[(0, 0)].re, TOLERANCE);
    close(p.q2, z[(1, 1)].im / z[(1, 1)].re, TOLERANCE);
}

#[test]
fn coupled_inductors_recover_their_figures() {
    let frequencies = grid(1e8, 1e8, 1e10);
    for k in [0.1, 0.7, -0.85] {
        let pair = Pair::coupled(k);
        let extraction = extract_transformer(&two_port(&pair, &frequencies)).unwrap();
        assert_eq!(extraction.total_points, frequencies.len());
        assert_eq!(
            (
                extraction.undefined_samples,
                extraction.undefined_g_max_samples
            ),
            (0, 0)
        );
        for (p, &hertz) in extraction.points.iter().zip(&frequencies) {
            assert_eq!(p.frequency_hz, hertz);
            close(p.l1_h, L1, TOLERANCE);
            close(p.l2_h, L2, TOLERANCE);
            close(p.r1_ohm, R1, TOLERANCE);
            close(p.r2_ohm, R2, TOLERANCE);
            close(p.m_h, pair.m, TOLERANCE);
            close(p.k, k, TOLERANCE);
        }
    }
}

#[test]
fn reversing_a_winding_flips_the_coupling_and_keeps_the_windings() {
    let frequencies = grid(1e8, 1e8, 1e10);
    let forward = Pair::coupled(0.7);
    // The secondary's terminals swapped: Z12 and Z21 change sign.
    let reversed = Pair {
        m: -forward.m,
        ..forward
    };
    let a = extract_transformer(&two_port(&forward, &frequencies)).unwrap();
    let b = extract_transformer(&two_port(&reversed, &frequencies)).unwrap();
    for (p, q) in a.points.iter().zip(&b.points) {
        for (x, y) in [
            (p.l1_h, q.l1_h),
            (p.l2_h, q.l2_h),
            (p.r1_ohm, q.r1_ohm),
            (p.r2_ohm, q.r2_ohm),
            (p.q1, q.q1),
            (p.q2, q.q2),
            (p.g_max.unwrap(), q.g_max.unwrap()),
        ] {
            close(y, x, TOLERANCE);
        }
        for (x, y) in [(p.m_h, q.m_h), (p.k, q.k), (p.n, q.n)] {
            close(y, -x, TOLERANCE);
        }
    }
}

#[test]
fn q_turns_ratio_and_power_transfer_match_independent_derivations() {
    let k = 0.5;
    let pair = Pair::coupled(k);
    let frequencies = grid(1e8, 1e8, 1e10);
    let extraction = extract_transformer(&two_port(&pair, &frequencies)).unwrap();
    for p in &extraction.points {
        let w = 2.0 * PI * p.frequency_hz;
        let (q1, q2) = (w * L1 / R1, w * L2 / R2);
        close(p.q1, q1, TOLERANCE);
        close(p.q2, q2, TOLERANCE);
        // n = M/L_1 = k·sqrt(L_2/L_1).
        close(p.n, k * (L2 / L1).sqrt(), TOLERANCE);

        // The power-transfer efficiency of coupled inductors at simultaneous
        // conjugate match: k²Q1Q2 / (1 + sqrt(1 + k²Q1Q2))².
        let x = k * k * q1 * q2;
        let root = (1.0 + x).sqrt();
        let g_max = p.g_max.unwrap();
        close(g_max, x / (1.0 + root).powi(2), TOLERANCE);

        // The power in the load under that match, from the extracted Z and the
        // documented terminations Z_s = root·R_1 − jωL_1 and
        // Z_L = root·R_2 − jωL_2.
        let (z_s, z_l) = (c(root * R1, -w * L1), c(root * R2, -w * L2));
        let z = p.impedance.unwrap();
        let denominator = (z_s + z.z11) * (z_l + z.z22) - z.z12 * z.z21;
        close(
            g_max,
            4.0 * z_s.re * z_l.re * z.z21.norm_sqr() / denominator.norm_sqr(),
            TOLERANCE,
        );
        // The load seen through the transformer is the conjugate of the source.
        let z_in = z.z11 - z.z12 * z.z21 / (z_l + z.z22);
        close_complex(z_in, z_s.conj());
    }

    // Uncoupled windings with positive losses transfer no power.
    let uncoupled = Pair { m: 0.0, ..pair };
    let extraction = extract_transformer(&two_port(&uncoupled, &frequencies)).unwrap();
    assert_eq!(extraction.undefined_g_max_samples, 0);
    for p in &extraction.points {
        assert_eq!(p.g_max, Some(0.0));
        assert_eq!((p.m_h, p.k, p.n), (0.0, 0.0, 0.0));
    }
}

#[test]
fn samples_keep_their_input_order() {
    let pair = Pair::coupled(0.7);
    let extraction = extract_transformer(&two_port(&pair, &[3e9, 1e9])).unwrap();
    let frequencies: Vec<_> = extraction.points.iter().map(|p| p.frequency_hz).collect();
    assert_eq!(frequencies, vec![3e9, 1e9]);
}

/// The four-port reduced with explicit windings and its common-mode ports
/// terminated by `load`.
fn differential(network: &Network, pairs: [PortPair; 2], load: Load) -> Network {
    let mixed = network.to_mixed_mode(pairs).unwrap();
    mixed.terminate(&[(2, load), (3, load)]).unwrap()
}

#[test]
fn four_port_data_reduces_to_the_differential_two_port() {
    let frequencies = grid(1e9, 1e9, 1e10);
    let pair = Pair::coupled(0.7);
    // Asymmetric terminal capacitors mix the modes, so the common-mode load
    // changes the differential two-port.
    let capacitance = [0.8e-12, 1.2e-12, 0.5e-12, 0.9e-12];
    let (network, admittances) = four_port(&pair, &frequencies, &capacitance);
    let pairs = [
        PortPair {
            positive: 0,
            negative: 1,
        },
        PortPair {
            positive: 2,
            negative: 3,
        },
    ];
    let mut couplings: Vec<Vec<f64>> = Vec::new();
    // The common-mode ports are referred to Z0/2 = 25 Ω: matched is 1/25 S,
    // open is 0 S.
    for (load, admittance) in [
        (Load::Matched, c(1.0 / 25.0, 0.0)),
        (Load::Open, c(0.0, 0.0)),
    ] {
        let reduced = differential(&network, pairs, load);
        assert_eq!(reduced.reference_impedances(), &[100.0, 100.0]);
        let extraction = extract_transformer(&reduced).unwrap();
        assert_eq!(extraction.undefined_samples, 0);
        for (p, y) in extraction.points.iter().zip(&admittances) {
            check_figures(p, &differential_impedance(y, admittance));
        }
        couplings.push(extraction.points.iter().map(|p| p.k).collect());
    }
    // The common-mode load changes every sample of this fixture.
    for (matched, open) in couplings[0].iter().zip(&couplings[1]) {
        assert!((matched - open).abs() > 1e-3, "{matched} vs {open}");
    }
}

#[test]
fn winding_order_and_polarity_follow_the_pairs() {
    let pair = Pair::coupled(0.7);
    let (network, _) = four_port(&pair, &[1e9], &[0.0; 4]);
    let (a, b) = (
        PortPair {
            positive: 0,
            negative: 1,
        },
        PortPair {
            positive: 2,
            negative: 3,
        },
    );
    // A floating winding has an open common mode.
    let figure = |pairs| {
        extract_transformer(&differential(&network, pairs, Load::Open))
            .unwrap()
            .points[0]
    };

    let forward = figure([a, b]);
    close(forward.l1_h, L1, TOLERANCE);
    close(forward.l2_h, L2, TOLERANCE);
    close(forward.m_h, pair.m, TOLERANCE);
    close(forward.k, 0.7, TOLERANCE);
    close(forward.n, pair.m / L1, TOLERANCE);

    // The pairs name which winding is the primary.
    let swapped = figure([b, a]);
    close(swapped.l1_h, L2, TOLERANCE);
    close(swapped.l2_h, L1, TOLERANCE);
    close(swapped.m_h, pair.m, TOLERANCE);
    close(swapped.k, 0.7, TOLERANCE);
    close(swapped.n, pair.m / L2, TOLERANCE);

    // The secondary's terminals swapped dots its other end.
    let flipped = PortPair {
        positive: 3,
        negative: 2,
    };
    let reversed = figure([a, flipped]);
    close(reversed.l1_h, L1, TOLERANCE);
    close(reversed.l2_h, L2, TOLERANCE);
    close(reversed.m_h, -pair.m, TOLERANCE);
    close(reversed.k, -0.7, TOLERANCE);
    close(reversed.n, -pair.m / L1, TOLERANCE);
}

#[test]
fn undefined_values_are_reported_and_singular_samples_retained() {
    // A sample with an open-circuit mode: I − S has rank one.
    let open_mode = ComplexMatrix::from_row_slice(2, 2, &[0.5, 0.5, 0.5, 0.5].map(Complex::from));
    // Lossless, uncoupled windings in exactly representable data: S = jI is
    // Z = diag(j·50 Ω, j·50 Ω) against the 50 Ω reference.
    let lossless =
        ComplexMatrix::from_row_slice(2, 2, &[c(0.0, 1.0), c(0.0, 0.0), c(0.0, 0.0), c(0.0, 1.0)]);
    let lossy = Pair::coupled(0.7);
    let scattering = |z: &ComplexMatrix| z_to_s(z, &[50.0, 50.0]).unwrap();
    let network = Network::new(
        vec![0.0, 1e9, 2e9, 3e9],
        vec![50.0; 2],
        vec![
            scattering(&lossy.impedance(0.0)),
            lossless,
            scattering(&lossy.impedance(2e9)),
            open_mode,
        ],
    )
    .unwrap();
    let extraction = extract_transformer(&network).unwrap();
    let p = &extraction.points;
    assert_eq!(extraction.total_points, 4);
    assert_eq!(extraction.undefined_samples, 1);
    assert_eq!(extraction.undefined_g_max_samples, 2);

    // DC: no inductances, but the losses and a stable sample.
    for value in [p[0].l1_h, p[0].l2_h, p[0].m_h, p[0].k, p[0].n] {
        assert!(value.is_nan());
    }
    close(p[0].r1_ohm, R1, TOLERANCE);
    close(p[0].r2_ohm, R2, TOLERANCE);
    assert_eq!((p[0].q1, p[0].q2, p[0].g_max), (0.0, 0.0, Some(0.0)));

    // Zero winding resistance: infinite Q, and G_max at the stability boundary.
    let henries = 50.0 / (2.0 * PI * 1e9);
    assert_eq!((p[1].r1_ohm, p[1].r2_ohm), (0.0, 0.0));
    close(p[1].l1_h, henries, TOLERANCE);
    close(p[1].l2_h, henries, TOLERANCE);
    assert_eq!((p[1].q1, p[1].q2), (f64::INFINITY, f64::INFINITY));
    assert_eq!((p[1].m_h, p[1].k, p[1].n), (0.0, 0.0, 0.0));
    assert_eq!(p[1].g_max, None);

    // The singular sample has no impedance matrix; its neighbours are intact.
    assert_eq!(p[3].impedance, None);
    for value in [
        p[3].l1_h,
        p[3].l2_h,
        p[3].r1_ohm,
        p[3].r2_ohm,
        p[3].m_h,
        p[3].k,
        p[3].n,
        p[3].q1,
        p[3].q2,
    ] {
        assert!(value.is_nan());
    }
    assert_eq!(p[3].g_max, None);
    close(p[2].k, 0.7, TOLERANCE);

    // A limit of zero keeps the counts over the full sweep.
    let empty = extract_transformer_with_limit(&network, 0).unwrap();
    assert_eq!(
        (
            empty.total_points,
            empty.points.len(),
            empty.undefined_samples
        ),
        (4, 0, 1)
    );

    // Other port counts are refused.
    for ports in [1, 3] {
        let network = Network::new(
            vec![1e9],
            vec![50.0; ports],
            vec![ComplexMatrix::zeros(ports, ports)],
        )
        .unwrap();
        assert!(matches!(
            extract_transformer(&network),
            Err(NetworkError::PortCount { expected: 2, actual }) if actual == ports
        ));
    }
}

/// The voltage across the load of `deck`, the only node named `out`, from an
/// AC analysis with one point; `None` when the simulator does not exist.
fn load_voltage(deck: &str) -> Option<Complex<f64>> {
    let program = std::env::var("SPARAM_NGSPICE").unwrap_or_else(|_| "ngspice".into());
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("transformer_{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("match.cir");
    let raw = directory.join("match.raw");
    std::fs::write(&path, deck).unwrap();
    let output = Command::new(&program)
        .args(["-n", "-b", "-r"])
        .arg(&raw)
        .arg(&path)
        .env("SPICE_ASCIIRAWFILE", "1")
        .current_dir(&directory)
        .output();
    let output = match output {
        Ok(output) => output,
        Err(error) if error.kind() == ErrorKind::NotFound => return None,
        Err(error) => panic!("cannot run {program}: {error}"),
    };
    let text = std::fs::read_to_string(&raw).ok();
    std::fs::remove_dir_all(&directory).unwrap();
    assert!(
        output.status.success() && text.is_some(),
        "{program} failed on the deck:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let text = text.unwrap();
    let names: Vec<String> = text
        .lines()
        .skip_while(|line| !line.starts_with("Variables:"))
        .skip(1)
        .take_while(|line| line.starts_with('\t'))
        .map(|line| line.split_whitespace().nth(1).unwrap().to_lowercase())
        .collect();
    let values: Vec<&str> = text
        .split_once("Values:")
        .unwrap()
        .1
        .split_whitespace()
        .collect();
    // The point index precedes one "re,im" per variable, frequency first.
    let value = |name: &str| -> Complex<f64> {
        let index = 1 + names.iter().position(|n| n == name).unwrap();
        let (re, im) = values[index].split_once(',').unwrap();
        c(re.parse().unwrap(), im.parse().unwrap())
    };
    Some(value("v(out)"))
}

#[test]
fn ngspice_measures_the_documented_power_transfer() {
    let k = 0.5;
    let pair = Pair::coupled(k);
    let hertz = 2e9;
    let w = 2.0 * PI * hertz;
    // The simultaneous conjugate match of the module documentation.
    let root = (1.0 + k * k * (w * L1 / R1) * (w * L2 / R2)).sqrt();
    let (r_s, r_l) = (root * R1, root * R2);
    let (c_s, c_l) = (1.0 / (w * w * L1), 1.0 / (w * w * L2));
    let deck = format!(
        "Transformer at simultaneous conjugate match
Vs in 0 AC 1
Rs in a {r_s}
Cs a b {c_s}
Rw1 b p {R1}
Lw1 p 0 {L1}
Lw2 s 0 {L2}
Rw2 s c {R2}
Kx Lw1 Lw2 {k}
Cl c out {c_l}
Rl out 0 {r_l}
.ac lin 1 {hertz} {hertz}
.end
"
    );
    let Some(voltage) = load_voltage(&deck) else {
        assert!(
            std::env::var_os("SPARAM_REQUIRE_NGSPICE").is_none(),
            "SPARAM_REQUIRE_NGSPICE is set but ngspice was not found"
        );
        #[allow(clippy::explicit_write)]
        writeln!(
            std::io::stderr(),
            "SKIPPED ngspice_measures_the_documented_power_transfer: ngspice is not available"
        )
        .unwrap();
        return;
    };
    // With a unit source, P_AVS = 1/(8·R_s) and P_L = |V_out|²/(2·R_l).
    let measured = 4.0 * r_s * voltage.norm_sqr() / r_l;
    let extraction = extract_transformer(&two_port(&pair, &[hertz])).unwrap();
    let g_max: f64 = extraction.points[0].g_max.unwrap();
    assert!(
        (measured - g_max).abs() <= SIMULATOR_TOLERANCE * g_max,
        "ngspice measured {measured}, G_max is {g_max}"
    );
    // The coupled transformer does transfer most of the available power.
    assert!(g_max > 0.1 && g_max < 1.0);
}
