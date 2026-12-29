//! `sparam::spice`: emission rules, an independent nodal solve of the emitted
//! text, and AC and terminated-step runs in external simulators.
//!
//! # Fixtures
//!
//! The admittance fixtures are lumped circuits sampled here. The emitter takes
//! the model returned by `fit_admittance`.
//!
//! * One-port RLC: 2 mS and 0.2 pF in parallel with a series 10 Ω, 5 nH,
//!   2 pF branch. Band 0.1 to 10 GHz.
//! * Two-port spiral equivalent: 3 Ω + 4 nH with 20 fF across it from port 1
//!   to port 2, and an oxide capacitor in series with a substrate resistor
//!   from each port to the reference, 150 fF and 200 Ω at port 1, 100 fF and
//!   350 Ω at port 2. Band 0.1 to 20 GHz.
//! * The scattering fixtures include an ideal open, short and through, and a
//!   directional four-port with a real pole, a conjugate pair and unequal port
//!   references. Every pin is terminated in its reference impedance.
//!
//! # Tolerances
//!
//! Every complex entry of `Y` must satisfy
//! `|ΔY_ik| ≤ absolute + relative·|Y_ik|`: 1e-10 S and 1e-8 for the nodal
//! solve here, 1e-9 S and 1e-6 for a simulator.
//! Each `|ΔS_ik|` must stay within 1e-8 for the nodal solve and 1e-6 for
//! a simulator.
//!
//! # Simulator runs
//!
//! `ngspice` (or `SPARAM_NGSPICE`) is run as `ngspice -n -b -r <raw> <deck>`,
//! and `SPARAM_CAPSAICIN`, when set to an executable that accepts
//! `-b -r <raw> <deck>`, gets the same decks and checks. Both run with
//! `SPICE_ASCIIRAWFILE=1`. A missing simulator skips with a message unless
//! `SPARAM_REQUIRE_NGSPICE` is set.
//!
//! * Admittance AC uses `.ac dec 20 <band>`, the driven port at `AC 1` and
//!   the others at 0 V.
//! * The admittance step uses a 0 to 1 V source behind 50 Ω at the driven
//!   port and a 50 Ω load at the other port. One-port: 20 ps rise, 5 ps step, 0 to 5 ns,
//!   voltages in [−0.1, 1.5] V, end value within 1 mV. Two-port: 20 ps rise,
//!   2 ps step, 0 to 3 ns, voltages in [−0.3, 1.2] V, end values within 1 mV.
//! * Scattering decks drive each port through its reference with a 1 V source.
//!   Sweep 1 MHz to 10 GHz, then step from 0 to 1 V with a 20 ps rise and
//!   maximum time step of 20 ps. Over 25 ns every pin must stay in
//!   [−0.25, 1.05] V and settle within 1 mV of its terminated DC voltage.

#[path = "spice_synthesis/scattering.rs"]
mod scattering;

use std::collections::BTreeMap;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::process::Command;

use nalgebra::{DMatrix, DVector};
use sparam::network::{Complex, ComplexMatrix};
use sparam::passivity::{PassivityError, Unresolved, Verdict, MAX_STATES};
use sparam::spice::{emit_subcircuit, SpiceError};
use sparam::vecfit::{fit_admittance, FitSettings, RationalAdmittance, RealMatrix};

const TAU: f64 = 2.0 * std::f64::consts::PI;

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

struct Step {
    stop: f64,
    max_step: f64,
    minimum: f64,
    maximum: f64,
}

struct Fixture {
    name: &'static str,
    model: RationalAdmittance,
    band: (f64, f64),
    step: Step,
}

impl Fixture {
    fn emit(&self) -> String {
        emit_subcircuit(&self.model, self.name, self.band.1).unwrap()
    }

    /// Log-spaced frequencies over the band.
    fn frequencies(&self, count: usize) -> Vec<f64> {
        log_space(self.band.0, self.band.1, count)
    }
}

fn log_space(start: f64, stop: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|k| start * (stop / start).powf(k as f64 / (count - 1) as f64))
        .collect()
}

fn fit(
    ports: usize,
    band: (f64, f64),
    real_poles: usize,
    conjugate_pairs: usize,
    admittance: impl Fn(Complex<f64>) -> ComplexMatrix,
) -> RationalAdmittance {
    let frequencies = log_space(band.0, band.1, 81);
    let samples: Vec<ComplexMatrix> = frequencies
        .iter()
        .map(|&f| admittance(c(0.0, TAU * f)))
        .collect();
    let y = sparam::network::YParameters::new(frequencies, samples).unwrap();
    let settings = FitSettings {
        real_poles,
        conjugate_pairs,
        max_iterations: 100,
        tolerance: 1.0e-9,
        reciprocity_tolerance: 1.0e-12,
    };
    let fitted = fit_admittance(&y, &settings).unwrap();
    let model = fitted.model().clone();
    assert_eq!(model.ports(), ports);
    // The fit reproduces the circuit it was sampled from.
    for f in log_space(band.0, band.1, 37) {
        let expected = admittance(c(0.0, TAU * f));
        compare(&model.evaluate(f), &expected, 1.0e-8, 1.0e-6).unwrap();
    }
    model
}

fn one_port() -> Fixture {
    let band = (1.0e8, 1.0e10);
    let model = fit(1, band, 0, 1, |s| {
        let branch = Complex::from(1.0) / (c(10.0, 0.0) + s * 5.0e-9 + (s * 2.0e-12).inv());
        ComplexMatrix::from_element(1, 1, c(2.0e-3, 0.0) + s * 0.2e-12 + branch)
    });
    Fixture {
        name: "rlc_one_port",
        model,
        band,
        step: Step {
            stop: 5.0e-9,
            max_step: 5.0e-12,
            minimum: -0.1,
            maximum: 1.5,
        },
    }
}

fn spiral() -> Fixture {
    let band = (1.0e8, 2.0e10);
    let model = fit(2, band, 3, 0, |s| {
        let series = (c(3.0, 0.0) + s * 4.0e-9).inv() + s * 20.0e-15;
        let shunt = |capacitance: f64, resistance: f64| {
            (Complex::from(resistance) + (s * capacitance).inv()).inv()
        };
        ComplexMatrix::from_row_slice(
            2,
            2,
            &[
                series + shunt(150.0e-15, 200.0),
                -series,
                -series,
                series + shunt(100.0e-15, 350.0),
            ],
        )
    });
    Fixture {
        name: "spiral_two_port",
        model,
        band,
        step: Step {
            stop: 3.0e-9,
            max_step: 2.0e-12,
            minimum: -0.3,
            maximum: 1.2,
        },
    }
}

/// A hand-written two-port with a real pole and a conjugate pair, all coupled.
fn coupled_resonant() -> RationalAdmittance {
    let pair = ComplexMatrix::from_row_slice(
        2,
        2,
        &[
            c(2.0e8, 1.0e7),
            c(-0.5e8, 0.2e7),
            c(-0.5e8, 0.2e7),
            c(1.0e8, -0.5e7),
        ],
    );
    let real = ComplexMatrix::from_row_slice(
        2,
        2,
        &[c(1.0e7, 0.0), c(4.0e6, 0.0), c(4.0e6, 0.0), c(3.0e7, 0.0)],
    );
    RationalAdmittance::new(
        vec![c(-1.0e9, 6.0e9), c(-2.0e9, 0.0), c(-1.0e9, -6.0e9)],
        vec![pair.clone(), real, pair.conjugate()],
        RealMatrix::from_row_slice(2, 2, &[5.0e-2, -1.0e-2, -1.0e-2, 8.0e-2]),
        RealMatrix::from_row_slice(2, 2, &[3.0e-13, -1.0e-13, -1.0e-13, 2.0e-13]),
    )
    .unwrap()
}

fn compare(
    actual: &ComplexMatrix,
    expected: &ComplexMatrix,
    absolute: f64,
    relative: f64,
) -> Result<(), String> {
    assert_eq!(actual.shape(), expected.shape());
    for row in 0..actual.nrows() {
        for column in 0..actual.ncols() {
            let (a, e) = (actual[(row, column)], expected[(row, column)]);
            let error = (a - e).norm();
            let bound = absolute + relative * e.norm();
            if error.is_nan() || error > bound {
                return Err(format!("Y({row}, {column}) is {a}, expected {e}"));
            }
        }
    }
    Ok(())
}

/// Stamp the elements in the text, with pin rows first and `ref` grounded.
fn nodal_matrix(text: &str, frequency: f64, pins: &[&str]) -> ComplexMatrix {
    let s = c(0.0, TAU * frequency);
    let elements: Vec<Vec<&str>> = text
        .lines()
        .filter(|line| !line.starts_with('.'))
        .map(|line| line.split_whitespace().collect())
        .collect();
    let mut internal = BTreeMap::new();
    for element in &elements {
        for &node in &element[1..element.len() - 1] {
            if node != "ref" && !pins.contains(&node) {
                let next = internal.len();
                internal.entry(node).or_insert(next);
            }
        }
    }
    let ports = pins.len();
    let index = |node: &str| {
        pins.iter()
            .position(|&pin| pin == node)
            .or_else(|| internal.get(node).map(|&at| ports + at))
    };
    let size = ports + internal.len();
    let mut matrix = DMatrix::<Complex<f64>>::zeros(size, size);
    for element in &elements {
        let value: f64 = element[element.len() - 1].parse().unwrap();
        // Current `gain·(v(c) − v(d))` leaves node `a` and enters node `b`.
        let mut stamp = |a: &str, b: &str, control: (&str, &str), gain: Complex<f64>| {
            for (node, sign) in [(a, 1.0), (b, -1.0)] {
                for (other, polarity) in [(control.0, 1.0), (control.1, -1.0)] {
                    if let (Some(row), Some(column)) = (index(node), index(other)) {
                        matrix[(row, column)] += gain * sign * polarity;
                    }
                }
            }
        };
        let (a, b) = (element[1], element[2]);
        match element[0].as_bytes()[0] {
            b'R' => stamp(a, b, (a, b), c(1.0 / value, 0.0)),
            b'C' => stamp(a, b, (a, b), s * value),
            b'G' => stamp(a, b, (element[3], element[4]), c(value, 0.0)),
            _ => panic!("unexpected element {element:?}"),
        }
    }
    matrix
}

/// The port admittance with each port voltage fixed in turn.
fn solve(text: &str, frequency: f64, pins: &[&str]) -> ComplexMatrix {
    let matrix = nodal_matrix(text, frequency, pins);
    let ports = pins.len();
    let size = matrix.nrows();
    let states = size - ports;
    let mut admittance = ComplexMatrix::zeros(ports, ports);
    for port in 0..ports {
        let mut voltages = DVector::<Complex<f64>>::zeros(size);
        voltages[port] = c(1.0, 0.0);
        if states > 0 {
            let system = matrix.view((ports, ports), (states, states)).into_owned();
            let drive = -matrix.view((ports, port), (states, 1)).into_owned();
            let solution = system.lu().solve(&drive).unwrap();
            voltages.rows_mut(ports, states).copy_from(&solution);
        }
        let currents = &matrix * &voltages;
        admittance
            .column_mut(port)
            .copy_from(&currents.rows(0, ports));
    }
    admittance
}

fn pins(ports: usize) -> Vec<&'static str> {
    ["p1", "p2", "p3", "p4"][..ports].to_vec()
}

fn check_nodal(text: &str, model: &RationalAdmittance, frequencies: &[f64], pins: &[&str]) {
    for &f in frequencies {
        compare(&solve(text, f, pins), &model.evaluate(f), 1.0e-10, 1.0e-8)
            .unwrap_or_else(|error| panic!("at {f:e} Hz: {error}"));
    }
}

#[test]
fn emitted_fixtures_reproduce_the_fitted_admittance() {
    for fixture in [one_port(), spiral()] {
        let ports = fixture.model.ports();
        let frequencies = fixture.frequencies(101);
        check_nodal(&fixture.emit(), &fixture.model, &frequencies, &pins(ports));
    }
    let model = coupled_resonant();
    let text = emit_subcircuit(&model, "coupled", 1.0e10).unwrap();
    check_nodal(&text, &model, &log_space(1.0e6, 1.0e11, 101), &pins(2));
}

#[test]
fn the_spiral_couples_both_ways_and_a_port_swap_is_detected() {
    let fixture = spiral();
    let text = fixture.emit();
    for f in fixture.frequencies(11) {
        let expected = fixture.model.evaluate(f);
        assert!(expected[(0, 1)].norm() > 1.0e-5 && expected[(1, 0)].norm() > 1.0e-5);
        let swapped = solve(&text, f, &["p2", "p1"]);
        assert!(compare(&swapped, &expected, 1.0e-10, 1.0e-8).is_err());
    }
}

#[test]
fn output_is_deterministic_and_uses_only_primitives() {
    for fixture in [one_port(), spiral()] {
        let text = fixture.emit();
        assert_eq!(text, fixture.emit());
        assert_eq!(text, {
            let copy = fixture.model.clone();
            emit_subcircuit(&copy, fixture.name, fixture.band.1).unwrap()
        });
        check_primitives(&text, fixture.name, &pins(fixture.model.ports()));
    }
}

fn check_primitives(text: &str, name: &str, pins: &[&str]) {
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], format!(".SUBCKT {name} {} ref", pins.join(" ")));
    assert_eq!(lines[lines.len() - 1], format!(".ENDS {name}"));
    for line in &lines[1..lines.len() - 1] {
        let words: Vec<&str> = line.split(' ').collect();
        let expected = match &line[..1] {
            "R" | "C" => 4,
            "G" => 6,
            _ => panic!("unexpected card {line}"),
        };
        assert_eq!(words.len(), expected, "{line}");
        let value: f64 = words[expected - 1].parse().unwrap();
        assert!(value.is_finite() && value != 0.0, "{line}");
        if expected == 4 {
            assert!(value > 0.0, "{line}");
        }
    }
}

fn direct_only(direct: &[f64], proportional: &[f64]) -> RationalAdmittance {
    let ports = if direct.len() == 1 { 1 } else { 2 };
    RationalAdmittance::new(
        Vec::new(),
        Vec::new(),
        RealMatrix::from_row_slice(ports, ports, direct),
        RealMatrix::from_row_slice(ports, ports, proportional),
    )
    .unwrap()
}

fn one_port_terms(direct: f64, terms: &[(f64, f64)]) -> RationalAdmittance {
    RationalAdmittance::new(
        terms.iter().map(|&(pole, _)| c(pole, 0.0)).collect(),
        terms
            .iter()
            .map(|&(_, residue)| ComplexMatrix::from_element(1, 1, c(residue, 0.0)))
            .collect(),
        RealMatrix::from_element(1, 1, direct),
        RealMatrix::zeros(1, 1),
    )
    .unwrap()
}

fn refusal(model: &RationalAdmittance) -> SpiceError {
    emit_subcircuit(model, "refused", 1.0e9).unwrap_err()
}

#[test]
fn only_a_passive_verdict_permits_emission() {
    let violating = direct_only(&[-1.0e-3], &[0.0]);
    assert_eq!(
        refusal(&violating),
        SpiceError::NotPassive(Verdict::Violating)
    );
    let unstable = one_port_terms(1.0e-3, &[(1.0e9, 1.0e6)]);
    assert_eq!(
        refusal(&unstable),
        SpiceError::NotPassive(Verdict::Unstable)
    );
    let cancelling = one_port_terms(1.0e-3, &[(-1.0e9, 1.0e20), (-1.0e9, -1.0e20)]);
    assert_eq!(
        refusal(&cancelling),
        SpiceError::NotPassive(Verdict::Inconclusive(Unresolved::Rounding))
    );
    let spread = one_port_terms(1.0e-3, &[(-1.0, 1.0), (-1.0e9, 1.0e6)]);
    assert_eq!(
        refusal(&spread),
        SpiceError::NotPassive(Verdict::Inconclusive(Unresolved::PoleSpread))
    );
    let large = one_port_terms(1.0e-3, &vec![(-1.0e9, 1.0); MAX_STATES + 1]);
    assert_eq!(
        refusal(&large),
        SpiceError::NotPassive(Verdict::Unsupported)
    );
}

#[test]
fn verifier_errors_and_bad_names_are_rejected() {
    let model = direct_only(&[1.0e-3], &[0.0]);
    for frequency in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(
            emit_subcircuit(&model, "m", frequency),
            Err(SpiceError::Verification(PassivityError::MaxFrequency(
                frequency
            )))
        );
    }
    for name in ["", "1m", "a b", "a\n.include x", "é"] {
        assert_eq!(
            emit_subcircuit(&model, name, 1.0e9),
            Err(SpiceError::Name(name.to_string()))
        );
    }
}

#[test]
fn a_passive_model_needing_a_negative_capacitor_is_refused() {
    let direct = [1.0e-3, 0.0, 0.0, 1.0e-3];
    // Positive semidefinite, but the branch between the ports is −1 pF.
    let coupled = direct_only(&direct, &[2.0e-12, 1.0e-12, 1.0e-12, 2.0e-12]);
    assert_eq!(
        refusal(&coupled),
        SpiceError::Capacitance {
            row: 0,
            column: 1,
            value: -1.0e-12
        }
    );
    // Positive semidefinite, but the first row sums to −1 pF.
    let shunt = direct_only(&direct, &[1.0e-12, -2.0e-12, -2.0e-12, 5.0e-12]);
    assert!(matches!(
        refusal(&shunt),
        SpiceError::Capacitance {
            row: 0,
            column: 0,
            ..
        }
    ));
    // Rounding noise of either sign next to zero is not a refusal.
    let noise = direct_only(&direct, &[1.0e-12, 1.0e-27, 1.0e-27, 1.0e-12]);
    let text = emit_subcircuit(&noise, "noise", 1.0e9).unwrap();
    check_nodal(&text, &noise, &[1.0e8, 1.0e9], &pins(2));
}

#[test]
fn a_slow_pole_does_not_excuse_a_negative_capacitor() {
    let identity = ComplexMatrix::identity(2, 2);
    // A residue of 1e9 also makes the admittance near the pole huge.
    for residue in [1.0e-2, 1.0e9] {
        let model = RationalAdmittance::new(
            vec![c(-1.0, 0.0)],
            vec![&identity * c(residue, 0.0)],
            RealMatrix::from_diagonal_element(2, 2, 1.0e-2),
            RealMatrix::from_row_slice(2, 2, &[2.0e-12, 1.0e-12, 1.0e-12, 2.0e-12]),
        )
        .unwrap();
        assert_eq!(
            refusal(&model),
            SpiceError::Capacitance {
                row: 0,
                column: 1,
                value: -1.0e-12
            }
        );
    }
}

#[test]
fn rounding_noise_in_an_otherwise_zero_e_is_left_out() {
    let model = direct_only(&[1.0e-3], &[-1.0e-27]);
    let text = emit_subcircuit(&model, "noise", 1.0e9).unwrap();
    assert!(!text.lines().any(|line| line.starts_with('C')));
    check_nodal(&text, &model, &[1.0e8, 1.0e9], &pins(1));
}

/// The vectors of an ASCII raw file, by lower-case name.
fn read_raw(text: &str) -> BTreeMap<String, Vec<Complex<f64>>> {
    let header = |key: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(key))
            .unwrap_or_else(|| panic!("no {key} in the raw file"))
            .trim()
    };
    let variables: usize = header("No. Variables:").parse().unwrap();
    let points: usize = header("No. Points:").parse().unwrap();
    let names: Vec<String> = text
        .lines()
        .skip_while(|line| !line.starts_with("Variables:"))
        .skip(1)
        .take(variables)
        .map(|line| line.split_whitespace().nth(1).unwrap().to_lowercase())
        .collect();
    let mut values = text.split_once("Values:").unwrap().1.split_whitespace();
    let mut vectors = vec![Vec::with_capacity(points); variables];
    for point in 0..points {
        assert_eq!(values.next().unwrap().parse(), Ok(point));
        for vector in &mut vectors {
            let value = values.next().unwrap();
            let (re, im) = value.split_once(',').unwrap_or((value, "0"));
            vector.push(c(re.parse().unwrap(), im.parse().unwrap()));
        }
    }
    names.into_iter().zip(vectors).collect()
}

/// A new directory for the decks and results of one simulator check, so that
/// overlapping runs of this test never share a file.
fn scratch_directory() -> PathBuf {
    let parent = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("spice_synthesis");
    std::fs::create_dir_all(&parent).unwrap();
    for attempt in 0.. {
        let directory = parent.join(format!("{}_{attempt}", std::process::id()));
        match std::fs::create_dir(&directory) {
            Ok(()) => return directory,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => panic!("cannot create {}: {error}", directory.display()),
        }
    }
    unreachable!()
}

/// Runs a deck in `directory`; `None` when the executable does not exist.
fn simulate(
    program: &str,
    options: &[&str],
    directory: &Path,
    label: &str,
    deck: &str,
) -> Option<BTreeMap<String, Vec<Complex<f64>>>> {
    let path = directory.join(format!("{label}.cir"));
    let raw = directory.join(format!("{label}.raw"));
    std::fs::write(&path, deck).unwrap();
    let output = Command::new(program)
        .args(options)
        .args(["-b", "-r"])
        .arg(&raw)
        .arg(&path)
        .env("SPICE_ASCIIRAWFILE", "1")
        .current_dir(directory)
        .output();
    let output = match output {
        Ok(output) => output,
        Err(error) if error.kind() == ErrorKind::NotFound => return None,
        Err(error) => panic!("cannot run {program}: {error}"),
    };
    assert!(
        output.status.success() && raw.exists(),
        "{program} failed on {label}:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Some(read_raw(&std::fs::read_to_string(&raw).unwrap()))
}

/// The AC and step checks of one fixture; `false` when the simulator is absent.
fn check_admittance(fixture: &Fixture, tag: &str, program: &str, options: &[&str]) -> bool {
    let subcircuit = fixture.emit();
    let ports = fixture.model.ports();
    let nodes: Vec<String> = (1..=ports).map(|port| format!("n{port}")).collect();
    let instance = format!("X1 {} 0 {}", nodes.join(" "), fixture.name);
    // Kept when a check fails, for inspection.
    let directory = scratch_directory();
    let mut columns = Vec::new();
    for driven in 0..ports {
        let sources: String = (0..ports)
            .map(|port| {
                let ac = u8::from(port == driven);
                format!("V{0} n{0} 0 DC 0 AC {ac}\n", port + 1)
            })
            .collect();
        let deck = format!(
            "* AC, port {}\n{subcircuit}{instance}\n{sources}.ac dec 20 {:e} {:e}\n.end\n",
            driven + 1,
            fixture.band.0,
            fixture.band.1
        );
        let label = format!("{tag}_{}_ac{}", fixture.name, driven + 1);
        let Some(vectors) = simulate(program, options, &directory, &label, &deck) else {
            std::fs::remove_dir_all(&directory).unwrap();
            return false;
        };
        columns.push(vectors);
    }
    let frequencies: Vec<f64> = columns[0]["frequency"].iter().map(|f| f.re).collect();
    assert!(frequencies.len() > 30);
    assert!((frequencies[0] / fixture.band.0 - 1.0).abs() < 1.0e-9);
    assert!(*frequencies.last().unwrap() > 0.85 * fixture.band.1);
    for (point, &f) in frequencies.iter().enumerate() {
        // A source current flows from n+ into the source: the port current
        // is its negative.
        let measured = ComplexMatrix::from_fn(ports, ports, |row, column| {
            -columns[column][&format!("i(v{})", row + 1)][point]
        });
        compare(&measured, &fixture.model.evaluate(f), 1.0e-9, 1.0e-6)
            .unwrap_or_else(|error| panic!("{tag} {} at {f:e} Hz: {error}", fixture.name));
    }

    let step = &fixture.step;
    for driven in 0..ports {
        let terminations: String = (0..ports)
            .map(|port| {
                let n = port + 1;
                if port == driven {
                    format!("V1 in 0 PULSE(0 1 0 20p 20p 1 2)\nRS in n{n} 50\n")
                } else {
                    format!("RL{n} n{n} 0 50\n")
                }
            })
            .collect();
        let deck = format!(
            "* step, port {}\n{subcircuit}{instance}\n{terminations}.tran {:e} {:e} 0 {:e}\n.end\n",
            driven + 1,
            step.max_step,
            step.stop,
            step.max_step
        );
        let label = format!("{tag}_{}_step{}", fixture.name, driven + 1);
        let vectors = simulate(program, options, &directory, &label, &deck).unwrap();
        let time = &vectors["time"];
        assert!((time.last().unwrap().re / step.stop - 1.0).abs() < 1.0e-6);

        // The DC solution of the terminated model: (Y(0) + T)·v = b.
        let mut system = fixture.model.evaluate(0.0);
        let mut drive = DVector::<Complex<f64>>::zeros(ports);
        for port in 0..ports {
            system[(port, port)] += c(1.0 / 50.0, 0.0);
        }
        drive[driven] = c(1.0 / 50.0, 0.0);
        let settled = system.lu().solve(&drive).unwrap();
        for (port, node) in nodes.iter().enumerate() {
            let samples = &vectors[&format!("v({node})")];
            for sample in samples {
                assert!(
                    sample.re.is_finite() && sample.re >= step.minimum && sample.re <= step.maximum,
                    "{label}: v({node}) = {}",
                    sample.re
                );
            }
            let last = samples.last().unwrap().re;
            assert!(
                (last - settled[port].re).abs() <= 1.0e-3,
                "{label}: v({node}) ends at {last}, expected {}",
                settled[port].re
            );
        }
    }
    std::fs::remove_dir_all(&directory).unwrap();
    true
}

fn skip(message: &str) {
    // Written to the handle directly so that a skip is not captured.
    #[allow(clippy::explicit_write)]
    writeln!(std::io::stderr(), "SKIPPED {message}").unwrap();
}

fn check_simulator(tag: &str, program: &str, options: &[&str]) -> bool {
    for fixture in [one_port(), spiral()] {
        if !check_admittance(&fixture, tag, program, options) {
            return false;
        }
    }
    scattering::check_simulator(tag, program, options);
    true
}

#[test]
fn ngspice_reproduces_the_fitted_response() {
    let program = std::env::var("SPARAM_NGSPICE").unwrap_or_else(|_| "ngspice".into());
    if !check_simulator("ngspice", &program, &["-n"]) {
        assert!(
            std::env::var_os("SPARAM_REQUIRE_NGSPICE").is_none(),
            "SPARAM_REQUIRE_NGSPICE is set but {program} was not found"
        );
        skip("ngspice_reproduces_the_fitted_response: ngspice is not available");
    }
}

#[test]
fn capsaicin_reproduces_the_fitted_response() {
    let Ok(program) = std::env::var("SPARAM_CAPSAICIN") else {
        skip("capsaicin_reproduces_the_fitted_response: SPARAM_CAPSAICIN is not set");
        return;
    };
    assert!(
        check_simulator("capsaicin", &program, &[]),
        "SPARAM_CAPSAICIN names {program}, which was not found"
    );
}
