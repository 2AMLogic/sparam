use super::{c, check_primitives, log_space, nodal_matrix, pins, scratch_directory, simulate};
use sparam::network::ComplexMatrix;
use sparam::passivity::{Unresolved, Verdict, MAX_STATES};
use sparam::spice::{emit_scattering_subcircuit, SpiceError};
use sparam::vecfit::{RationalScattering, RealMatrix};

fn constant(direct: &[f64], references: &[f64]) -> RationalScattering {
    let ports = references.len();
    RationalScattering::new(
        vec![],
        vec![],
        RealMatrix::from_row_slice(ports, ports, direct),
        references.to_vec(),
    )
    .unwrap()
}

fn directional() -> RationalScattering {
    // From each input, feed the next port directly, the second via a real
    // pole and the third via a damped resonance. The real pole also reflects
    // some of the incident wave back to the driven port.
    let mut direct = RealMatrix::zeros(4, 4);
    let mut real = ComplexMatrix::zeros(4, 4);
    let mut pair = ComplexMatrix::zeros(4, 4);
    for k in 0..4 {
        let scale = (k + 1) as f64;
        direct[(k, k)] = 0.05 * scale;
        direct[((k + 1) % 4, k)] = 0.2;
        real[(k, k)] = c(-8e7, 0.0);
        real[((k + 2) % 4, k)] = c(5e7 * scale, 0.0);
        pair[((k + 3) % 4, k)] = c(-2e7, 3e7) * scale;
    }
    RationalScattering::new(
        vec![c(-1e9, 0.0), c(-1.5e9, 4e9), c(-1.5e9, -4e9)],
        vec![real, pair.clone(), pair.conjugate()],
        direct,
        vec![25.0, 50.0, 75.0, 100.0],
    )
    .unwrap()
}

fn fixtures() -> [(&'static str, RationalScattering); 4] {
    [
        ("open", constant(&[1.0], &[75.0])),
        ("short", constant(&[-1.0], &[25.0])),
        ("through", constant(&[0.0, 1.0, 1.0, 0.0], &[50.0; 2])),
        ("directional", directional()),
    ]
}

#[test]
fn terminated_nodal_solve_recovers_every_scattering_entry() {
    for (name, model) in fixtures() {
        let text = emit_scattering_subcircuit(&model, name).unwrap();
        let pins = pins(model.ports());
        check_primitives(&text, name, &pins);
        assert_eq!(emit_scattering_subcircuit(&model, name).unwrap(), text);
        let references = model.reference_impedances();
        for f in [0.0].into_iter().chain(log_space(1e6, 1e10, 81)) {
            let mut matrix = nodal_matrix(&text, f, &pins);
            let mut drive = ComplexMatrix::zeros(matrix.nrows(), model.ports());
            // One column per unit incident wave: a Norton source of 2/√Z₀,
            // with a parallel Z₀ termination present at every port.
            for (k, &z) in references.iter().enumerate() {
                matrix[(k, k)] += 1.0 / z;
                drive[(k, k)] = c(2.0 / z.sqrt(), 0.0);
            }
            let voltages = matrix.lu().solve(&drive).unwrap();
            let expected = model.evaluate(f);
            for (i, &z) in references.iter().enumerate() {
                for j in 0..model.ports() {
                    let measured = voltages[(i, j)] / z.sqrt() - f64::from(i == j);
                    assert!(
                        (measured - expected[(i, j)]).norm() <= 1e-8,
                        "{name} at {f} Hz: S({i},{j}) = {measured}, expected {}",
                        expected[(i, j)]
                    );
                }
            }
        }
    }
}

#[test]
fn scattering_checks_the_name_and_returns_the_verifiers_verdict() {
    let model = constant(&[0.0], &[50.0]);
    for name in ["", "1m", "a b", "a\n.include x", "é"] {
        assert_eq!(
            emit_scattering_subcircuit(&model, name),
            Err(SpiceError::Name(name.to_string()))
        );
    }
    let with_poles = |poles: &[f64]| {
        RationalScattering::new(
            poles.iter().map(|&p| c(p, 0.0)).collect(),
            vec![ComplexMatrix::from_element(1, 1, c(0.1, 0.0)); poles.len()],
            RealMatrix::zeros(1, 1),
            vec![50.0],
        )
        .unwrap()
    };
    for (model, verdict) in [
        (constant(&[1.1], &[50.0]), Verdict::Violating),
        (with_poles(&[1.0]), Verdict::Unstable),
        (
            with_poles(&[-1.0, -1e9]),
            Verdict::Inconclusive(Unresolved::PoleSpread),
        ),
        (with_poles(&vec![-1.0; MAX_STATES]), Verdict::Unsupported),
    ] {
        assert_eq!(
            emit_scattering_subcircuit(&model, "refused"),
            Err(SpiceError::NotPassive(verdict))
        );
    }
}

pub(super) fn check_simulator(tag: &str, program: &str, options: &[&str]) {
    let directory = scratch_directory("spice_synthesis");
    for (name, model) in fixtures() {
        let subcircuit = emit_scattering_subcircuit(&model, name).unwrap();
        let pins = pins(model.ports());
        let references = model.reference_impedances();
        for (j, &zj) in references.iter().enumerate() {
            let mut circuit = format!(
                "* {name}, drive {}\n{subcircuit}X1 {} 0 {name}\n",
                pins[j],
                pins.join(" ")
            );
            for (i, &zi) in references.iter().enumerate() {
                let other = if i == j { "src" } else { "0" };
                circuit.push_str(&format!("RT{i} {} {other} {zi:e}\n", pins[i]));
            }
            let run = |suffix: &str, analysis: &str| {
                let label = format!("{tag}_{name}_{suffix}_{}", pins[j]);
                simulate(
                    program,
                    options,
                    &directory,
                    &label,
                    &format!("{circuit}{analysis}\n.end\n"),
                )
                .unwrap()
            };
            let ac = run("ac", "VS src 0 DC 0 AC 1\n.ac dec 20 1e6 1e10");
            let frequencies = &ac["frequency"];
            assert!(frequencies.len() >= 80);
            assert!((frequencies[0].re / 1e6 - 1.0).abs() < 1e-9);
            assert!(frequencies.last().unwrap().re >= 0.99e10);
            for (point, frequency) in frequencies.iter().enumerate() {
                let expected = model.evaluate(frequency.re);
                for (i, &zi) in references.iter().enumerate() {
                    let v = ac[&format!("v({})", pins[i])][point];
                    let measured = v * (2.0 * (zj / zi).sqrt()) - f64::from(i == j);
                    assert!(
                        (measured - expected[(i, j)]).norm() <= 1e-6,
                        "{tag} {name} at {} Hz: S({i},{j}) = {measured}, expected {}",
                        frequency.re,
                        expected[(i, j)]
                    );
                }
            }

            let step = run(
                "step",
                "VS src 0 PULSE(0 1 200p 20p 20p 1 2)\n.tran 20p 25n 0 20p",
            );
            assert!((step["time"].last().unwrap().re / 25e-9 - 1.0).abs() < 1e-6);
            let dc = model.evaluate(0.0);
            for (i, &zi) in references.iter().enumerate() {
                let voltage = &step[&format!("v({})", pins[i])];
                for v in voltage {
                    assert!(
                        (-0.25..=1.05).contains(&v.re),
                        "{tag} {name}, drive {j}: V({i}) = {v}"
                    );
                }
                let last = voltage.last().unwrap().re;
                let settled = 0.5 * (f64::from(i == j) + dc[(i, j)].re * (zi / zj).sqrt());
                assert!(
                    (last - settled).abs() <= 1e-3,
                    "{tag} {name}, drive {j}: V({i}) ends at {last}, expected {settled}"
                );
            }
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}
