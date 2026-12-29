//! An independent nodal solve of an emitted subcircuit, and simulator runs.

use std::collections::BTreeMap;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::process::Command;

use nalgebra::{DMatrix, DVector};
use sparam::network::{Complex, ComplexMatrix};

use super::c;

const TAU: f64 = 2.0 * std::f64::consts::PI;

/// Stamp the elements in the text, with pin rows first and `ref` grounded.
/// `pins[k]` is the pin that port `k` is wired to.
pub fn nodal_matrix(text: &str, frequency: f64, pins: &[&str]) -> ComplexMatrix {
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

/// The port admittance of an emitted subcircuit at `frequency`, by nodal
/// analysis of the text alone, with each port voltage fixed in turn.
pub fn solve(text: &str, frequency: f64, pins: &[&str]) -> ComplexMatrix {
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

/// The vectors of an ASCII raw file, by lower-case name.
pub fn read_raw(text: &str) -> BTreeMap<String, Vec<Complex<f64>>> {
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
pub fn scratch_directory(suite: &str) -> PathBuf {
    let parent = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(suite);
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
pub fn simulate(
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

pub fn skip(message: &str) {
    // Written to the handle directly so that a skip is not captured.
    #[allow(clippy::explicit_write)]
    writeln!(std::io::stderr(), "SKIPPED {message}").unwrap();
}
