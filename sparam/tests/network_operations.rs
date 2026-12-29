//! Two-port parameters and composition, N-port connections, termination and mixed-mode
//! transforms of `sparam::network`.
//!
//! Expected values come from circuit analysis written out here (nodal, mesh and
//! voltage/current definitions) and turned into scattering matrices by this
//! file's own `S = F⁻¹ (Z − Z0) (Z + Z0)⁻¹ F`, not by the library's conversions.

mod common;

use common::{assert_close, c, from_rows, real};
use sparam::network::mixed_mode::{mixed_mode_n_s, mixed_mode_s, single_ended_s, PortPair};
use sparam::network::resample::{CommonAxis, Interpolation};
use sparam::network::termination::{terminate_s, Load};
use sparam::network::twoport::{abcd_to_s, abcd_to_t, s_to_abcd, s_to_t, t_to_abcd, t_to_s};
use sparam::network::{Complex, ComplexMatrix, ConversionStep, Network, NetworkError};

type C = Complex<f64>;

const FREQUENCIES: [f64; 2] = [1.0e9, 2.0e9];

fn diag(values: &[C]) -> ComplexMatrix {
    ComplexMatrix::from_fn(values.len(), values.len(), |i, j| {
        if i == j {
            values[i]
        } else {
            real(0.0)
        }
    })
}

/// `S` of a circuit with impedance matrix `z` against `references`.
fn s_of_z(z: &ComplexMatrix, references: &[f64]) -> ComplexMatrix {
    let z0 = diag(&references.iter().map(|&r| real(r)).collect::<Vec<_>>());
    let f = diag(
        &references
            .iter()
            .map(|&r| real(r.sqrt()))
            .collect::<Vec<_>>(),
    );
    f.clone().try_inverse().unwrap() * (z - &z0) * (z + &z0).try_inverse().unwrap() * f
}

fn s_of_y(y: &ComplexMatrix, references: &[f64]) -> ComplexMatrix {
    s_of_z(&y.clone().try_inverse().unwrap(), references)
}

/// A network with the same matrix at every frequency.
fn network(references: &[f64], matrix: ComplexMatrix) -> Network {
    Network::new(
        FREQUENCIES.to_vec(),
        references.to_vec(),
        vec![matrix; FREQUENCIES.len()],
    )
    .unwrap()
}

fn assert_network(actual: &Network, references: &[f64], expected: &ComplexMatrix, what: &str) {
    assert_eq!(actual.frequencies(), FREQUENCIES, "{what}");
    assert_eq!(actual.reference_impedances(), references, "{what}");
    for matrix in actual.matrices() {
        assert_close(matrix, expected, what);
    }
}

/// Π network with shunt admittances `ya`, `yc`, series `yb`, and a current
/// source `gm·V1` drawn out of node 2, which makes it non-reciprocal.
#[derive(Clone, Copy)]
struct Pi {
    ya: C,
    yb: C,
    yc: C,
    gm: C,
}

impl Pi {
    fn y(self) -> ComplexMatrix {
        from_rows(&[
            [self.ya + self.yb, -self.yb],
            [self.gm - self.yb, self.yb + self.yc],
        ])
    }

    /// From `I = Y·V` solved for `V1`, `I1` in terms of `V2`, `−I2`.
    fn abcd(self) -> ComplexMatrix {
        let y = self.y();
        let [y11, y12, y21, y22] = [y[(0, 0)], y[(0, 1)], y[(1, 0)], y[(1, 1)]];
        from_rows(&[
            [-y22 / y21, -real(1.0) / y21],
            [-(y11 * y22 - y12 * y21) / y21, -y11 / y21],
        ])
    }
}

fn first_pi() -> Pi {
    Pi {
        ya: c(0.01, 0.004),
        yb: c(0.02, -0.01),
        yc: c(0.003, 0.012),
        gm: c(0.05, -0.002),
    }
}

fn second_pi() -> Pi {
    Pi {
        ya: c(0.007, -0.003),
        yb: c(0.011, 0.015),
        yc: c(0.025, 0.001),
        gm: c(-0.008, 0.006),
    }
}

#[test]
fn abcd_and_t_round_trip_an_asymmetric_non_reciprocal_two_port() {
    for references in [[50.0, 50.0], [50.0, 75.0], [120.0, 10.0]] {
        let pi = first_pi();
        let s = s_of_y(&pi.y(), &references);
        assert!((s[(0, 1)] - s[(1, 0)]).norm() > 0.1);

        let abcd = s_to_abcd(&s, &references).unwrap();
        assert_close(&abcd, &pi.abcd(), "S → ABCD against nodal analysis");
        assert_close(
            &abcd_to_s(&pi.abcd(), &references).unwrap(),
            &s,
            "ABCD → S against nodal analysis",
        );
        let t = s_to_t(&s).unwrap();
        assert_close(&t_to_s(&t).unwrap(), &s, "S → T → S");
        assert_close(&abcd_to_t(&abcd, &references).unwrap(), &t, "ABCD → T");
        assert_close(&t_to_abcd(&t, &references).unwrap(), &abcd, "T → ABCD");

        // The defining relation [b1; a1] = T·[a2; b2].
        let a = from_rows(&[[c(0.3, -0.2)], [c(-0.5, 0.7)]]);
        let b = &s * &a;
        let port1 = from_rows(&[[b[0]], [a[0]]]);
        let port2 = from_rows(&[[a[1]], [b[1]]]);
        assert_close(&(&t * port2), &port1, "T wave ordering");
    }
}

#[test]
fn thru_series_impedance_and_shunt_admittance_have_textbook_abcd() {
    let (z, y) = (c(30.0, 40.0), c(0.01, -0.02));
    for [z1, z2] in [[50.0, 50.0], [50.0, 75.0]] {
        let root = f64::sqrt(z1 * z2);
        // Matched-source analysis of each element between the two references.
        let sum = real(z1 + z2);
        let thru = from_rows(&[
            [real(z2 - z1) / sum, real(2.0 * root) / sum],
            [real(2.0 * root) / sum, real(z1 - z2) / sum],
        ]);
        let total = z + z1 + z2;
        let series = from_rows(&[
            [(z + z2 - z1) / total, real(2.0 * root) / total],
            [real(2.0 * root) / total, (z + z1 - z2) / total],
        ]);
        let (g1, g2) = (1.0 / z1, 1.0 / z2);
        let total = y + g1 + g2;
        let through = real(2.0 / root) / total;
        let shunt = from_rows(&[
            [(real(g1 - g2) - y) / total, through],
            [through, (real(g2 - g1) - y) / total],
        ]);
        let (one, zero) = (real(1.0), real(0.0));
        for (s, abcd) in [
            (thru, from_rows(&[[one, zero], [zero, one]])),
            (series, from_rows(&[[one, z], [zero, one]])),
            (shunt, from_rows(&[[one, zero], [y, one]])),
        ] {
            assert_close(&s_to_abcd(&s, &[z1, z2]).unwrap(), &abcd, "element ABCD");
            assert_close(&abcd_to_s(&abcd, &[z1, z2]).unwrap(), &s, "element S");
        }
    }
}

#[test]
fn cascade_matches_nodal_analysis_and_the_abcd_product() {
    let (a, b) = (first_pi(), second_pi());
    // The facing references are equal in the first case only.
    for (ra, rb) in [([50.0, 75.0], [75.0, 25.0]), ([50.0, 75.0], [60.0, 25.0])] {
        let first = network(&ra, s_of_y(&a.y(), &ra));
        let second = network(&rb, s_of_y(&b.y(), &rb));
        let chain = first.cascade(&second).unwrap();
        let connected = first.connect(&second, &[(1, 0)]).unwrap();
        assert_network(
            &connected,
            chain.reference_impedances(),
            &chain.matrices()[0],
            "connect vs cascade",
        );

        // Nodes [input, joint, output]; the joint carries no external current.
        let (ya, yb) = (a.y(), b.y());
        let joint = ya[(1, 1)] + yb[(0, 0)];
        let column = [ya[(0, 1)], yb[(1, 0)]];
        let row = [ya[(1, 0)], yb[(0, 1)]];
        let ends = diag(&[ya[(0, 0)], yb[(1, 1)]]);
        let total = ComplexMatrix::from_fn(2, 2, |i, j| ends[(i, j)] - column[i] * row[j] / joint);
        let references = [ra[0], rb[1]];
        assert_network(&chain, &references, &s_of_y(&total, &references), "cascade");

        let product = s_to_abcd(&first.matrices()[0], &ra).unwrap()
            * s_to_abcd(&second.matrices()[0], &rb).unwrap();
        assert_close(
            &s_to_abcd(&chain.matrices()[0], &references).unwrap(),
            &product,
            "ABCD of the chain",
        );
        if ra[1] == rb[0] {
            let product =
                s_to_t(&first.matrices()[0]).unwrap() * s_to_t(&second.matrices()[0]).unwrap();
            assert_close(
                &s_to_t(&chain.matrices()[0]).unwrap(),
                &product,
                "T of the chain",
            );
        }
    }
}

#[test]
fn cascade_needs_no_transmission() {
    // Two isolated one-ports side by side: S21 = 0 in both stages.
    let first = network(&[50.0, 50.0], diag(&[c(0.2, 0.1), real(0.5)]));
    let second = network(&[50.0, 50.0], diag(&[real(0.25), c(0.0, -0.4)]));
    let chain = first.cascade(&second).unwrap();
    assert_network(
        &chain,
        &[50.0, 50.0],
        &diag(&[c(0.2, 0.1), c(0.0, -0.4)]),
        "isolating cascade",
    );
    // Facing opens with nothing coupled to the joint do not matter.
    let open = network(&[50.0, 50.0], diag(&[real(1.0), real(1.0)]));
    assert_network(
        &open.cascade(&open).unwrap(),
        &[50.0, 50.0],
        &diag(&[real(1.0), real(1.0)]),
        "floating joint",
    );
}

#[test]
fn parallel_composition_matches_the_summed_circuit() {
    let (a, b) = (first_pi(), second_pi());
    let total = Pi {
        ya: a.ya + b.ya,
        yb: a.yb + b.yb,
        yc: a.yc + b.yc,
        gm: a.gm + b.gm,
    };
    let (ra, rb) = ([50.0, 75.0], [30.0, 90.0]);
    let combined = network(&ra, s_of_y(&a.y(), &ra))
        .parallel(&network(&rb, s_of_y(&b.y(), &rb)))
        .unwrap();
    assert_network(&combined, &ra, &s_of_y(&total.y(), &ra), "parallel");
}

#[test]
fn series_composition_matches_the_circuit_with_a_common_leg() {
    // A T network with a transresistance, in series with a shunt impedance:
    // the latter joins the common leg of the T.
    let (za, zb, zc, rm, zs) = (
        c(20.0, 5.0),
        c(35.0, -10.0),
        c(60.0, 15.0),
        c(25.0, 3.0),
        c(12.0, 40.0),
    );
    let tee = from_rows(&[[za + zc, zc], [zc + rm, zb + zc]]);
    let leg = from_rows(&[[zs, zs], [zs, zs]]);
    let total = from_rows(&[[za + zc + zs, zc + zs], [zc + rm + zs, zb + zc + zs]]);
    let (ra, rb) = ([50.0, 75.0], [30.0, 90.0]);
    let combined = network(&ra, s_of_z(&tee, &ra))
        .series(&network(&rb, s_of_z(&leg, &rb)))
        .unwrap();
    assert_network(&combined, &ra, &s_of_z(&total, &ra), "series");
}

/// A non-reciprocal 4-port with no symmetry at all.
fn four_port_z() -> ComplexMatrix {
    let mut z = ComplexMatrix::from_fn(4, 4, |i, j| {
        c(3.0 + (2 * i + j) as f64, (i as f64 - 1.5 * j as f64) * 2.0)
    });
    for (i, extra) in [60.0, 85.0, 45.0, 110.0].into_iter().enumerate() {
        z[(i, i)] += real(extra);
    }
    z
}

const REFERENCES: [f64; 4] = [50.0, 75.0, 30.0, 100.0];

/// For external currents I and one loop current J per wire, the original
/// port currents are E·I + L·J. Voltage continuity gives Lᵀ·Z·(E·I + L·J) = 0.
fn wired_z(z: &ComplexMatrix, kept: &[usize], pairs: &[(usize, usize)]) -> ComplexMatrix {
    let mut external = ComplexMatrix::zeros(z.nrows(), kept.len());
    for (column, &port) in kept.iter().enumerate() {
        external[(port, column)] = real(1.0);
    }
    let mut loops = ComplexMatrix::zeros(z.nrows(), pairs.len());
    for (column, &(p, q)) in pairs.iter().enumerate() {
        loops[(p, column)] = real(1.0);
        loops[(q, column)] = real(-1.0);
    }
    let loop_voltages = loops.transpose() * z;
    let loop_currents = (&loop_voltages * &loops)
        .lu()
        .solve(&(loop_voltages * &external))
        .unwrap();
    external.transpose() * z * (external - loops * loop_currents)
}

#[test]
fn crossed_four_port_connections_match_voltage_and_current_continuity() {
    let za = four_port_z();
    let zb = za.transpose().scale(1.5);
    let a = network(&REFERENCES, s_of_z(&za, &REFERENCES));
    let mut z = ComplexMatrix::zeros(8, 8);
    z.view_mut((0, 0), (4, 4)).copy_from(&za);
    z.view_mut((4, 4), (4, 4)).copy_from(&zb);

    // Join A3 to B0 and A0 to B2. Keep A1, A2, B1, B3.
    let refs = [75.0, 30.0, 80.0, 20.0];
    let expected = s_of_z(&wired_z(&z, &[1, 2, 5, 7], &[(3, 4), (0, 6)]), &refs);
    for rb in [[35.0, 80.0, 60.0, 20.0], [0.1, 80.0, 60.0, 20.0]] {
        let b = network(&rb, s_of_z(&zb, &rb));
        for pairs in [[(3, 0), (0, 2)], [(0, 2), (3, 0)]] {
            assert_network(
                &a.connect(&b, &pairs).unwrap(),
                &refs,
                &expected,
                "crossed joints",
            );
        }
    }
}

#[test]
fn inner_connection_matches_voltage_and_current_continuity() {
    let z = four_port_z();
    let whole = network(&REFERENCES, s_of_z(&z, &REFERENCES));
    let refs = [75.0, 100.0];
    let expected = s_of_z(&wired_z(&z, &[1, 3], &[(2, 0)]), &refs);
    for (p, q) in [(2, 0), (0, 2)] {
        assert_network(
            &whole.inner_connect(p, q).unwrap(),
            &refs,
            &expected,
            "inner joint",
        );
    }
}

#[test]
fn an_empty_connection_is_disjoint_and_one_side_can_be_fully_connected() {
    let z = four_port_z();
    let s = s_of_z(&z, &REFERENCES);
    let a = network(&REFERENCES, s.clone());
    let matched = network(&[30.0], ComplexMatrix::zeros(1, 1));
    let mut disjoint = ComplexMatrix::zeros(5, 5);
    disjoint.view_mut((0, 0), (4, 4)).copy_from(&s);
    assert_network(
        &a.connect(&matched, &[]).unwrap(),
        &[50.0, 75.0, 30.0, 100.0, 30.0],
        &disjoint,
        "disjoint",
    );
    let kept = [0, 1, 3];
    let expected = ComplexMatrix::from_fn(3, 3, |i, j| s[(kept[i], kept[j])]);
    for reduced in [
        a.connect(&matched, &[(2, 0)]),
        matched.connect(&a, &[(0, 2)]),
    ] {
        assert_network(
            &reduced.unwrap(),
            &[50.0, 75.0, 100.0],
            &expected,
            "matched load",
        );
    }
}

#[test]
fn an_open_load_reflects_fully_across_a_large_reference_step() {
    let (o, one) = (real(0.0), real(1.0));
    let thru = network(&[50.0; 2], from_rows(&[[o, one], [one, o]]));
    for reference in [1e-20, f64::from_bits(1), f64::MAX] {
        let open = network(&[reference], diag(&[one]));
        let both = thru.connect(&open, &[]).unwrap();
        for result in [
            thru.connect(&open, &[(1, 0)]),
            open.connect(&thru, &[(0, 1)]),
            both.inner_connect(1, 2),
            both.inner_connect(2, 1),
        ] {
            assert_network(
                &result.unwrap(),
                &[50.0],
                &diag(&[one]),
                "open through a wire",
            );
        }
    }
}

#[test]
fn only_feedback_on_a_path_between_surviving_ports_can_be_singular() {
    let (o, one) = (real(0.0), real(1.0));
    // The A1–B1 wire closes a floating loop of two open ports. A separate
    // wire between A0 and B0 still carries power between the external ports.
    let stage = network(
        &[50.0; 3],
        from_rows(&[[o, o, one], [o, one, o], [one, o, o]]),
    );
    let thru = from_rows(&[[o, one], [one, o]]);
    assert_network(
        &stage.connect(&stage, &[(1, 1), (0, 0)]).unwrap(),
        &[50.0; 2],
        &thru,
        "isolated loop",
    );
    let mut s = ComplexMatrix::identity(4, 4);
    s.view_mut((0, 0), (2, 2)).copy_from(&thru);
    assert_network(
        &network(&[50.0; 4], s).inner_connect(3, 2).unwrap(),
        &[50.0; 2],
        &thru,
        "isolated inner loop",
    );

    let left = network(&[50.0; 2], from_rows(&[[o, one], [one, one]]));
    for joint_reference in [50.0, 75.0, 1e-20] {
        let right = Network::new(
            FREQUENCIES.to_vec(),
            vec![joint_reference, 50.0],
            vec![thru.clone(), from_rows(&[[one, one], [one, o]])],
        )
        .unwrap();
        let both = left.connect(&right, &[]).unwrap();
        for result in [left.connect(&right, &[(1, 0)]), both.inner_connect(1, 2)] {
            assert_eq!(
                result.unwrap_err(),
                NetworkError::Singular {
                    step: ConversionStep::Connection,
                    sample: Some(1),
                }
            );
        }
    }
}

/// Impedance matrix of the ports `kept` when each port of `loaded` carries an
/// impedance, so that `V_t = −Z_L·I_t`.
fn reduced_z(z: &ComplexMatrix, kept: &[usize], loaded: &[(usize, C)]) -> ComplexMatrix {
    let ports: Vec<_> = loaded.iter().map(|&(p, _)| p).collect();
    let block = |rows: &[usize], columns: &[usize]| {
        ComplexMatrix::from_fn(rows.len(), columns.len(), |i, j| z[(rows[i], columns[j])])
    };
    let loads = diag(&loaded.iter().map(|&(_, z)| z).collect::<Vec<_>>());
    block(kept, kept)
        - block(kept, &ports)
            * (block(&ports, &ports) + loads).try_inverse().unwrap()
            * block(&ports, kept)
}

/// Loads to apply, the ports they leave, and the same loads in ohms.
type Case<'a> = (&'a [(usize, Load)], &'a [usize], &'a [(usize, C)]);

#[test]
fn termination_matches_circuit_analysis_and_keeps_port_order() {
    let z = four_port_z();
    let whole = network(&REFERENCES, s_of_z(&z, &REFERENCES));
    let load = c(15.0, -55.0);
    // Matched, short and an arbitrary impedance, two ports at once and in
    // either order.
    let cases: [Case; 4] = [
        (
            &[(2, Load::Matched), (0, Load::Matched)],
            &[1, 3],
            &[(2, real(30.0)), (0, real(50.0))],
        ),
        (&[(1, Load::Short)], &[0, 2, 3], &[(1, real(0.0))]),
        (
            &[(3, Load::Impedance(load)), (1, Load::Short)],
            &[0, 2],
            &[(3, load), (1, real(0.0))],
        ),
        (&[(0, Load::Impedance(load))], &[1, 2, 3], &[(0, load)]),
    ];
    for (loads, kept, impedances) in cases {
        let references: Vec<_> = kept.iter().map(|&p| REFERENCES[p]).collect();
        let expected = s_of_z(&reduced_z(&z, kept, impedances), &references);
        let reduced = whole.terminate(loads).unwrap();
        assert_network(&reduced, &references, &expected, "termination");
    }

    // An open port carries no current: its row and column of Z just drop out.
    let kept = [0, 1, 3];
    let open = ComplexMatrix::from_fn(3, 3, |i, j| z[(kept[i], kept[j])]);
    let references = [50.0, 75.0, 100.0];
    assert_network(
        &whole.terminate(&[(2, Load::Open)]).unwrap(),
        &references,
        &s_of_z(&open, &references),
        "open",
    );

    // A reflection coefficient is the same load as its impedance.
    let gamma = (load - 30.0) / (load + 30.0);
    let by_gamma = whole.terminate(&[(2, Load::Reflection(gamma))]).unwrap();
    let by_impedance = whole.terminate(&[(2, Load::Impedance(load))]).unwrap();
    for (a, b) in by_gamma.matrices().iter().zip(by_impedance.matrices()) {
        assert_close(a, b, "Γ and Z_L");
    }
    assert_eq!(whole.terminate(&[]).unwrap(), whole);
}

#[test]
fn termination_of_a_resistive_divider() {
    // The 6 dB divider: three Z0/3 resistors in a star.
    let (o, h) = (real(0.0), real(0.5));
    let divider = from_rows(&[[o, h, h], [h, o, h], [h, h, o]]);
    let open = terminate_s(&divider, &[(2, real(1.0))]).unwrap();
    let (q, t) = (real(0.25), real(0.75));
    assert_close(&open, &from_rows(&[[q, t], [t, q]]), "open third arm");
    let one = terminate_s(&divider, &[(2, real(1.0)), (1, real(-1.0))]).unwrap();
    // Port 0 sees Z0/3 + (Z0/3 ∥ ∞) with port 1 shorted: 2·Z0/3, Γ = −1/5.
    assert_close(&one, &from_rows(&[[real(-0.2)]]), "one port left");
}

/// Mixed-mode impedance matrix from the voltage and current definitions.
fn mixed_z(z: &ComplexMatrix, pairs: [PortPair; 2]) -> ComplexMatrix {
    // V_m = P·V and I_m = Q·I, so Z_m = P·Z·Q⁻¹.
    let (mut p, mut q) = (ComplexMatrix::zeros(4, 4), ComplexMatrix::zeros(4, 4));
    for (k, pair) in pairs.into_iter().enumerate() {
        let (plus, minus) = (pair.positive, pair.negative);
        p[(k, plus)] = real(1.0);
        p[(k, minus)] = real(-1.0);
        q[(k, plus)] = real(0.5);
        q[(k, minus)] = real(-0.5);
        p[(k + 2, plus)] = real(0.5);
        p[(k + 2, minus)] = real(0.5);
        q[(k + 2, plus)] = real(1.0);
        q[(k + 2, minus)] = real(1.0);
    }
    p * z * q.try_inverse().unwrap()
}

#[test]
fn mixed_mode_matches_voltage_and_current_definitions() {
    let z = four_port_z();
    for (pairs, references, modes) in [
        (
            [(0, 1), (2, 3)],
            [50.0, 50.0, 75.0, 75.0],
            [100.0, 150.0, 25.0, 37.5],
        ),
        (
            [(3, 1), (0, 2)],
            [30.0, 80.0, 30.0, 80.0],
            [160.0, 60.0, 40.0, 15.0],
        ),
    ] {
        let pairs = pairs.map(|(positive, negative)| PortPair { positive, negative });
        let single = network(&references, s_of_z(&z, &references));
        let mixed = single.to_mixed_mode(pairs).unwrap();
        assert_network(
            &mixed,
            &modes,
            &s_of_z(&mixed_z(&z, pairs), &modes),
            "mixed mode",
        );
    }
}

fn port_pairs(pairs: &[(usize, usize)]) -> Vec<PortPair> {
    pairs
        .iter()
        .map(|&(positive, negative)| PortPair { positive, negative })
        .collect()
}

/// A dense, non-reciprocal, diagonally dominant impedance matrix.
fn dense_z(ports: usize) -> ComplexMatrix {
    ComplexMatrix::from_fn(ports, ports, |i, j| {
        let coupling = c((3 * i + j) as f64 % 7.0, (i + 2 * j) as f64 % 5.0 - 2.0);
        if i == j {
            coupling + 80.0
        } else {
            coupling
        }
    })
}

/// Two pairs out of port order, one with swapped polarity, and three
/// single-ended ports listed out of order, with its single-ended references and
/// the references of modes `[d1, d2, c1, c2, s1, s2, s3]`.
const LANE_PAIRS: [(usize, usize); 2] = [(5, 1), (2, 4)];
const LANE_SINGLES: [usize; 3] = [6, 0, 3];
const LANE_REFERENCES: [f64; 7] = [10.0, 30.0, 80.0, 120.0, 80.0, 30.0, 65.0];
const LANE_MODES: [f64; 7] = [60.0, 160.0, 15.0, 40.0, 65.0, 10.0, 120.0];

#[test]
fn mixed_mode_with_single_ended_ports_matches_voltage_and_current_definitions() {
    let z = dense_z(7);
    // V_m = P·V and I_m = Q·I, written out row by row.
    let (mut p, mut q) = (ComplexMatrix::zeros(7, 7), ComplexMatrix::zeros(7, 7));
    let rows: [&[(usize, f64, f64)]; 7] = [
        &[(5, 1.0, 0.5), (1, -1.0, -0.5)],
        &[(2, 1.0, 0.5), (4, -1.0, -0.5)],
        &[(5, 0.5, 1.0), (1, 0.5, 1.0)],
        &[(2, 0.5, 1.0), (4, 0.5, 1.0)],
        &[(6, 1.0, 1.0)],
        &[(0, 1.0, 1.0)],
        &[(3, 1.0, 1.0)],
    ];
    for (row, terms) in rows.into_iter().enumerate() {
        for &(port, voltage, current) in terms {
            p[(row, port)] = real(voltage);
            q[(row, port)] = real(current);
        }
    }
    let expected = s_of_z(&(p * &z * q.try_inverse().unwrap()), &LANE_MODES);

    let single = network(&LANE_REFERENCES, s_of_z(&z, &LANE_REFERENCES));
    let mixed = single
        .to_mixed_mode_n(&port_pairs(&LANE_PAIRS), &LANE_SINGLES)
        .unwrap();
    assert_network(&mixed, &LANE_MODES, &expected, "mixed mode");
}

#[test]
fn the_inverse_recovers_the_single_ended_network() {
    let pairs = port_pairs(&LANE_PAIRS);
    let s = s_of_z(&dense_z(7), &LANE_REFERENCES);
    let single = network(&LANE_REFERENCES, s.clone());

    let mixed = single.to_mixed_mode_n(&pairs, &LANE_SINGLES).unwrap();
    let back = mixed.to_single_ended(&pairs, &LANE_SINGLES).unwrap();
    assert_network(&back, &LANE_REFERENCES, &s, "round trip");

    let (matrix, modes) = mixed_mode_n_s(&s, &LANE_REFERENCES, &pairs, &LANE_SINGLES).unwrap();
    assert_eq!(modes, LANE_MODES);
    let (matrix, references) = single_ended_s(&matrix, &modes, &pairs, &LANE_SINGLES).unwrap();
    assert_eq!(references, LANE_REFERENCES);
    assert_close(&matrix, &s, "round trip");

    // The existing 4-port transform is inverted too.
    let four = network(
        &[30.0, 80.0, 30.0, 80.0],
        s_of_z(&four_port_z(), &[30.0, 80.0, 30.0, 80.0]),
    );
    let pairs = port_pairs(&[(3, 1), (0, 2)]);
    let mixed = four.to_mixed_mode([pairs[0], pairs[1]]).unwrap();
    assert_network(
        &mixed.to_single_ended(&pairs, &[]).unwrap(),
        four.reference_impedances(),
        four.matrix(0).unwrap(),
        "4-port round trip",
    );
}

#[test]
fn zero_pairs_only_reorders_and_any_port_count_is_accepted() {
    let references = [20.0, 50.0, 90.0];
    let s = s_of_z(&dense_z(3), &references);
    let (reordered, modes) = mixed_mode_n_s(&s, &references, &[], &[2, 0, 1]).unwrap();
    assert_eq!(modes, [90.0, 20.0, 50.0]);
    let order = [2, 0, 1];
    assert_eq!(
        reordered,
        ComplexMatrix::from_fn(3, 3, |i, j| s[(order[i], order[j])])
    );

    let one = from_rows(&[[c(0.3, -0.2)]]);
    let (same, modes) = mixed_mode_n_s(&one, &[75.0], &[], &[0]).unwrap();
    assert_eq!((same, modes), (one, vec![75.0]));
}

#[test]
fn a_port_used_twice_out_of_range_or_left_out_is_an_error() {
    let network = network(&[50.0; 5], ComplexMatrix::zeros(5, 5));
    let pairs = port_pairs(&[(0, 1), (2, 3)]);
    for (singles, expected) in [
        (vec![], NetworkError::UnassignedPort { port: 4 }),
        (vec![4, 1], NetworkError::DuplicatePort { port: 1 }),
        (vec![4, 4], NetworkError::DuplicatePort { port: 4 }),
        (
            vec![5],
            NetworkError::PortIndex {
                port: 5,
                port_count: 5,
            },
        ),
    ] {
        assert_eq!(
            network.to_mixed_mode_n(&pairs, &singles).unwrap_err(),
            expected
        );
        assert_eq!(
            network.to_single_ended(&pairs, &singles).unwrap_err(),
            expected
        );
    }
    assert_eq!(
        network
            .to_mixed_mode_n(&port_pairs(&[(2, 2)]), &[0, 1, 3, 4])
            .unwrap_err(),
        NetworkError::DuplicatePort { port: 2 }
    );
}

#[test]
fn the_inverse_rejects_references_the_transform_cannot_produce() {
    let pairs = port_pairs(&[(0, 1)]);
    let invert = |modes: &[f64]| {
        single_ended_s(&ComplexMatrix::zeros(3, 3), modes, &pairs, &[2])
            .map(|(_, references)| references)
    };
    for (differential, common) in [(100.0, 50.0), (100.0, 25.0 * (1.0 + 1e-12)), (25.0, 100.0)] {
        assert_eq!(
            invert(&[differential, common, 50.0]).unwrap_err(),
            NetworkError::ModeReference {
                pair: 0,
                differential,
                common
            }
        );
    }
    // Within rounding.
    assert_eq!(
        invert(&[100.0, 25.0 * (1.0 + f64::EPSILON), 7.0]).unwrap(),
        [50.0, 50.0, 7.0]
    );
}

#[test]
fn the_mode_ratio_is_enforced_on_subnormal_references() {
    let pairs = port_pairs(&[(0, 1)]);
    let zero = ComplexMatrix::zeros(2, 2);
    // The smallest positive f64.
    let u = f64::from_bits(1);
    for scale in [1.0, u] {
        let (differential, common) = (6.0 * scale, 2.0 * scale);
        assert_eq!(
            single_ended_s(&zero, &[differential, common], &pairs, &[]).unwrap_err(),
            NetworkError::ModeReference {
                pair: 0,
                differential,
                common
            }
        );
    }
    // Half of 3u rounds to 2u, so the forward references would be 3:1.
    assert_eq!(
        mixed_mode_n_s(&zero, &[3.0 * u; 2], &pairs, &[]).unwrap_err(),
        NetworkError::ModeReference {
            pair: 0,
            differential: 6.0 * u,
            common: 2.0 * u
        }
    );
    // Exactly representable extremes come back.
    for reference in [2.0 * u, f64::MAX / 2.0] {
        let (mixed, modes) = mixed_mode_n_s(&zero, &[reference; 2], &pairs, &[]).unwrap();
        assert_eq!(modes, [2.0 * reference, 0.5 * reference]);
        let (_, references) = single_ended_s(&mixed, &modes, &pairs, &[]).unwrap();
        assert_eq!(references, [reference; 2]);
    }
}

#[test]
fn invalid_matrices_and_extreme_references_are_errors() {
    let pairs = port_pairs(&[(0, 1)]);
    let zero = ComplexMatrix::zeros(2, 2);
    let mut nan = zero.clone();
    nan[(1, 0)] = real(f64::NAN);
    for (matrix, expected) in [
        (ComplexMatrix::zeros(0, 0), NetworkError::NoPorts),
        (
            ComplexMatrix::zeros(2, 3),
            NetworkError::MatrixShape {
                sample: None,
                expected: 2,
                rows: 2,
                columns: 3,
            },
        ),
        (
            nan,
            NetworkError::MatrixValue {
                sample: None,
                row: 1,
                column: 0,
            },
        ),
    ] {
        assert_eq!(
            mixed_mode_n_s(&matrix, &[50.0; 2], &pairs, &[]).unwrap_err(),
            expected
        );
        assert_eq!(
            single_ended_s(&matrix, &[100.0, 25.0], &pairs, &[]).unwrap_err(),
            expected
        );
    }

    let count = NetworkError::ReferenceCount {
        expected: 2,
        actual: 1,
    };
    assert_eq!(
        mixed_mode_n_s(&zero, &[50.0], &pairs, &[]).unwrap_err(),
        count
    );
    assert_eq!(
        single_ended_s(&zero, &[50.0], &pairs, &[]).unwrap_err(),
        count
    );
    // 2·Z overflows, Z/2 underflows, or a reference is not usable at all.
    for reference in [f64::MAX, 5e-324, 0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(matches!(
            mixed_mode_n_s(&zero, &[reference; 2], &pairs, &[]).unwrap_err(),
            NetworkError::ReferenceValue { .. }
        ));
    }
    for modes in [[f64::INFINITY, 25.0], [100.0, f64::NAN], [100.0, 0.0]] {
        assert!(matches!(
            single_ended_s(&zero, &modes, &pairs, &[]).unwrap_err(),
            NetworkError::ReferenceValue { .. }
        ));
    }
    for modes in [[f64::MAX, f64::MIN_POSITIVE], [5e-324, f64::MAX]] {
        assert!(matches!(
            single_ended_s(&zero, &modes, &pairs, &[]).unwrap_err(),
            NetworkError::ModeReference { .. }
        ));
    }
    // The largest references that the transform can produce come back.
    let largest = [f64::MAX, f64::MAX / 4.0];
    assert_eq!(
        single_ended_s(&zero, &largest, &pairs, &[]).unwrap().1,
        [f64::MAX / 2.0; 2]
    );

    // Entries whose combination leaves the f64 range.
    let huge = network(
        &[50.0; 3],
        ComplexMatrix::from_element(3, 3, real(f64::MAX)),
    );
    let overflow = NetworkError::NonFiniteResult {
        step: ConversionStep::MixedMode,
        sample: Some(0),
    };
    assert_eq!(huge.to_mixed_mode_n(&pairs, &[2]).unwrap_err(), overflow);
    assert_eq!(
        huge.to_single_ended(&[], &[0, 1, 2])
            .map(|n| n.port_count()),
        Ok(3)
    );
    let mixed = Network::new(
        FREQUENCIES.to_vec(),
        vec![100.0, 25.0, 50.0],
        huge.matrices().to_vec(),
    )
    .unwrap();
    assert_eq!(mixed.to_single_ended(&pairs, &[2]).unwrap_err(), overflow);
}

/// Series impedances `zp` from port 0 to 2 and `zn` from port 1 to 3, uncoupled.
fn two_lines(zp: C, zn: C) -> (ComplexMatrix, ComplexMatrix, ComplexMatrix) {
    let line = |z: C| {
        let total = z + 100.0;
        from_rows(&[
            [z / total, real(100.0) / total],
            [real(100.0) / total, z / total],
        ])
    };
    let (p, n) = (line(zp), line(zn));
    let mut s = ComplexMatrix::zeros(4, 4);
    for i in 0..2 {
        for j in 0..2 {
            s[(2 * i, 2 * j)] = p[(i, j)];
            s[(2 * i + 1, 2 * j + 1)] = n[(i, j)];
        }
    }
    (s, p, n)
}

#[test]
fn mixed_mode_conversion_appears_only_with_asymmetry() {
    let pairs = [(0, 1), (2, 3)].map(|(positive, negative)| PortPair { positive, negative });
    for (zp, zn) in [
        (c(20.0, 30.0), c(20.0, 30.0)),
        (c(20.0, 30.0), c(5.0, 90.0)),
    ] {
        let (s, p, n) = two_lines(zp, zn);
        let mixed = mixed_mode_s(&s, &[50.0; 4], pairs).unwrap();
        let block = |row, column| mixed.view((row, column), (2, 2)).into_owned();
        let mean = (&p + &n).scale(0.5);
        let difference = (&p - &n).scale(0.5);
        assert_close(&block(0, 0), &mean, "Sdd");
        assert_close(&block(2, 2), &mean, "Scc");
        assert_close(&block(0, 2), &difference, "Sdc");
        assert_close(&block(2, 0), &difference, "Scd");
        assert_eq!(difference.norm() > 0.1, zp != zn);
    }
}

#[test]
fn invalid_ports_counts_and_axes_are_errors() {
    let two = network(&[50.0, 50.0], diag(&[real(0.1), real(0.2)]));
    let four = network(&REFERENCES, s_of_z(&four_port_z(), &REFERENCES));
    let count = |expected, actual| NetworkError::PortCount { expected, actual };

    assert_eq!(two.cascade(&four).unwrap_err(), count(2, 4));
    assert_eq!(four.series(&two).unwrap_err(), count(2, 4));
    assert_eq!(four.parallel(&two).unwrap_err(), count(2, 4));
    let three = ComplexMatrix::identity(3, 3);
    assert_eq!(s_to_abcd(&three, &[50.0; 3]).unwrap_err(), count(2, 3));
    assert_eq!(abcd_to_s(&three, &[50.0; 3]).unwrap_err(), count(2, 3));
    assert_eq!(s_to_t(&three).unwrap_err(), count(2, 3));
    assert_eq!(t_to_s(&three).unwrap_err(), count(2, 3));

    let matrices = two.matrices().to_vec();
    let shifted = Network::new(vec![1.0e9, 3.0e9], vec![50.0; 2], matrices.clone()).unwrap();
    let short = Network::new(vec![1.0e9], vec![50.0; 2], matrices[..1].to_vec()).unwrap();
    for other in [shifted, short] {
        for result in [
            two.connect(&other, &[(0, 1)]),
            two.cascade(&other),
            two.series(&other),
            two.parallel(&other),
        ] {
            assert_eq!(
                result.unwrap_err(),
                NetworkError::FrequencyAxis { sample: 1 }
            );
        }
    }

    let out_of_range = NetworkError::PortIndex {
        port: 4,
        port_count: 4,
    };
    let duplicate = NetworkError::DuplicatePort { port: 1 };
    assert_eq!(
        four.terminate(&[(4, Load::Open)]).unwrap_err(),
        out_of_range
    );
    assert_eq!(
        four.terminate(&[(1, Load::Open), (1, Load::Short)])
            .unwrap_err(),
        duplicate
    );
    assert_eq!(
        two.terminate(&[(0, Load::Open), (1, Load::Open)])
            .unwrap_err(),
        NetworkError::NoPorts
    );
    for result in [
        four.connect(&two, &[(4, 0)]),
        two.connect(&four, &[(0, 4)]),
        four.inner_connect(1, 4),
    ] {
        assert_eq!(result.unwrap_err(), out_of_range);
    }
    for result in [
        four.connect(&two, &[(1, 0), (1, 1)]),
        two.connect(&four, &[(0, 1), (1, 1)]),
        four.inner_connect(1, 1),
    ] {
        assert_eq!(result.unwrap_err(), duplicate);
    }
    assert_eq!(two.inner_connect(0, 1).unwrap_err(), NetworkError::NoPorts);
    assert_eq!(
        two.connect(&two, &[(0, 1), (1, 0)]).unwrap_err(),
        NetworkError::NoPorts
    );
    for load in [
        Load::Impedance(c(f64::INFINITY, 0.0)),
        Load::Reflection(c(0.0, f64::NAN)),
    ] {
        assert_eq!(
            four.terminate(&[(2, load)]).unwrap_err(),
            NetworkError::LoadValue { port: 2 }
        );
    }
    assert_eq!(
        terminate_s(&three, &[(0, real(f64::NAN))]).unwrap_err(),
        NetworkError::LoadValue { port: 0 }
    );

    let pairs =
        |a, b, c, d| [(a, b), (c, d)].map(|(positive, negative)| PortPair { positive, negative });
    let good = pairs(0, 1, 2, 3);
    assert_eq!(two.to_mixed_mode(good).unwrap_err(), count(4, 2));
    assert_eq!(
        mixed_mode_s(&three, &[50.0; 3], good).unwrap_err(),
        count(4, 3)
    );
    assert_eq!(
        four.to_mixed_mode(pairs(0, 1, 2, 4)).unwrap_err(),
        out_of_range
    );
    assert_eq!(
        four.to_mixed_mode(pairs(0, 1, 1, 3)).unwrap_err(),
        duplicate
    );
    assert_eq!(
        four.to_mixed_mode(good).unwrap_err(),
        NetworkError::PairReference {
            pair: 0,
            positive: 50.0,
            negative: 75.0
        }
    );
    let huge = network(&[f64::MAX; 4], ComplexMatrix::zeros(4, 4));
    assert!(matches!(
        huge.to_mixed_mode(good).unwrap_err(),
        NetworkError::ReferenceValue { port: 0, .. }
    ));
}

#[test]
fn singular_and_overflowing_operations_are_errors() {
    let singular = |step, sample| NetworkError::Singular { step, sample };
    let isolated = diag(&[real(0.0), real(0.0)]);
    assert_eq!(
        s_to_abcd(&isolated, &[50.0; 2]).unwrap_err(),
        singular(ConversionStep::ScatteringToAbcd, None)
    );
    assert_eq!(
        s_to_t(&isolated).unwrap_err(),
        singular(ConversionStep::ScatteringToTransfer, None)
    );
    assert_eq!(
        t_to_s(&isolated).unwrap_err(),
        singular(ConversionStep::TransferToScattering, None)
    );
    assert_eq!(
        abcd_to_s(&isolated, &[50.0; 2]).unwrap_err(),
        singular(ConversionStep::AbcdToScattering, None)
    );

    // Forward transmission so small that the results leave the f64 range.
    let faint = from_rows(&[[real(0.0), real(0.0)], [real(5e-324), real(0.0)]]);
    for error in [
        s_to_abcd(&faint, &[50.0; 2]).unwrap_err(),
        s_to_t(&faint).unwrap_err(),
    ] {
        assert!(matches!(error, NetworkError::NonFiniteResult { .. }));
    }
    // A small but representable transmission is not lost in |S21|².
    let small = from_rows(&[[real(0.0), real(0.0)], [real(1e-200), real(0.0)]]);
    let t = s_to_t(&small).unwrap();
    assert!((t[(1, 1)].re * 1e-200 - 1.0).abs() < 1e-12);

    // Matched at the outer ports, total reflection on both sides of the joint,
    // and transmission into it: the wave there grows without bound.
    let (o, h, one) = (real(0.0), real(0.5), real(1.0));
    let left = network(&[50.0; 2], from_rows(&[[o, h], [h, one]]));
    let right = network(&[50.0; 2], from_rows(&[[one, h], [h, o]]));
    assert_eq!(
        left.cascade(&right).unwrap_err(),
        singular(ConversionStep::Cascade, Some(0))
    );
    assert_eq!(
        left.terminate(&[(1, Load::Open)]).unwrap_err(),
        singular(ConversionStep::Termination, Some(0))
    );
    assert_eq!(
        left.terminate(&[(1, Load::Impedance(real(-50.0)))])
            .unwrap_err(),
        singular(ConversionStep::LoadReflection, None)
    );

    // A thru has neither Z nor Y.
    let thru = network(&[50.0; 2], from_rows(&[[o, one], [one, o]]));
    assert_eq!(
        thru.series(&thru).unwrap_err(),
        singular(ConversionStep::ScatteringToImpedance, Some(0))
    );
    assert_eq!(
        thru.parallel(&thru).unwrap_err(),
        singular(ConversionStep::ScatteringToAdmittance, Some(0))
    );
    assert_network(
        &thru.cascade(&thru).unwrap(),
        &[50.0; 2],
        &from_rows(&[[o, one], [one, o]]),
        "thru cascade",
    );

    let huge = network(&[50.0; 2], from_rows(&[[o, real(1e200)], [real(1e200), o]]));
    assert!(matches!(
        huge.cascade(&huge).unwrap_err(),
        NetworkError::NonFiniteResult { .. }
    ));
    assert!(matches!(
        huge.terminate(&[(1, Load::Reflection(one))]).unwrap_err(),
        NetworkError::NonFiniteResult { .. }
    ));
    for result in [
        huge.connect(&huge, &[(1, 0)]),
        huge.connect(&huge, &[]).unwrap().inner_connect(1, 2),
    ] {
        assert_eq!(
            result.unwrap_err(),
            NetworkError::NonFiniteResult {
                step: ConversionStep::Connection,
                sample: Some(0),
            }
        );
    }
    let message = left.cascade(&right).unwrap_err().to_string();
    assert!(message.contains("cascade") && message.contains("sample 0"));
}

/// A 2-port whose entries turn with frequency: a delay on each path and a
/// one-pole roll-off on the transmission, so that no two samples coincide.
fn turning(f: f64) -> ComplexMatrix {
    let turn = |n: f64| Complex::from_polar(1.0, -std::f64::consts::TAU * f * 2.0e-10 * n);
    let through = 0.8 / (c(1.0, f / 3.0e9)) * turn(1.0);
    from_rows(&[[0.3 * turn(2.0), through], [through, 0.2 * turn(3.0)]])
}

/// An ideal delay line, `S21 = exp(−j·2π·f·τ)`, everything else zero.
fn delay_line(f: f64, delay: f64) -> ComplexMatrix {
    let s21 = Complex::from_polar(1.0, -std::f64::consts::TAU * f * delay);
    from_rows(&[[real(0.0), real(0.0)], [s21, real(0.0)]])
}

#[test]
fn resample_returns_stored_samples_exactly_in_any_order() {
    let axis = [0.0, 1.0e9, 1.5e9, 2.0e9, 4.0e9, 7.0e9];
    let matrices: Vec<ComplexMatrix> = (0..axis.len()).map(|k| turning(k as f64)).collect();
    let network = Network::new(axis.to_vec(), vec![50.0, 75.0], matrices.clone()).unwrap();
    let method = Interpolation::Linear;

    // First, last, interior, repeats, and the other zero for the 0 Hz sample.
    let request = [7.0e9, 0.0, 4.0e9, 7.0e9, -0.0, 1.5e9];
    let result = network.resample(&request, method).unwrap();
    assert_eq!(result.frequencies(), request);
    assert_eq!(result.port_count(), 2);
    assert_eq!(result.reference_impedances(), [50.0, 75.0]);
    for (matrix, &f) in result.matrices().iter().zip(&request) {
        let stored = axis.iter().position(|&x| x == f).unwrap();
        assert_eq!(matrix, &matrices[stored]);
    }
    for (index, &f) in axis.iter().enumerate() {
        let result = network.resample(&[f], method).unwrap();
        assert_eq!(result.matrices()[0], matrices[index]);
    }
}

#[test]
fn linear_resample_blends_the_two_neighbouring_samples() {
    let axis = [1.0e9, 2.0e9, 5.0e9];
    let matrices: Vec<ComplexMatrix> = axis.iter().map(|&f| turning(f)).collect();
    let network = Network::new(axis.to_vec(), vec![50.0, 75.0], matrices.clone()).unwrap();

    // A quarter into the first interval and halfway through the second.
    let result = network
        .resample(&[1.25e9, 3.5e9], Interpolation::Linear)
        .unwrap();
    assert_eq!(result.frequencies(), [1.25e9, 3.5e9]);
    for ((matrix, t), pair) in result
        .matrices()
        .iter()
        .zip([0.25, 0.5])
        .zip(matrices.windows(2))
    {
        let expected = pair[0].scale(1.0 - t) + pair[1].scale(t);
        assert_close(matrix, &expected, "linear blend");
        // S11 by hand: real and imaginary parts blended separately.
        let (a, b) = (pair[0][(0, 0)], pair[1][(0, 0)]);
        let expected_s11 = c(a.re + t * (b.re - a.re), a.im + t * (b.im - a.im));
        assert!((matrix[(0, 0)] - expected_s11).norm() <= 1e-15);
        assert!(matrix[(0, 0)].norm() < a.norm().max(b.norm()));
    }
    assert_eq!(result.port_count(), 2);
    assert_eq!(result.reference_impedances(), [50.0, 75.0]);
}

#[test]
fn resampling_preserves_a_constant_singular_matrix() {
    // Both rows sum to one, so I − S is singular and no impedance matrix
    // exists, at the samples or between them.
    let matrix = from_rows(&[[real(0.25), real(0.75)], [real(0.75), real(0.25)]]);
    let network = Network::new(
        vec![1.0e9, 2.0e9],
        vec![50.0; 2],
        vec![matrix.clone(), matrix.clone()],
    )
    .unwrap();
    let result = network.resample(&[1.3e9], Interpolation::Linear).unwrap();
    assert_eq!(result.matrices()[0], matrix);
    assert!(matches!(
        result.to_impedance(),
        Err(NetworkError::Singular { .. })
    ));
}

#[test]
fn resampling_next_to_a_sample_keeps_the_small_weight() {
    // (f − f₀)/(f₁ − f₀) rounds to one here, although f is below f₁.
    let network = Network::new(
        vec![0.3, 1.0],
        vec![50.0],
        vec![diag(&[real(-1.0)]), diag(&[real(1.0)])],
    )
    .unwrap();
    let result = network
        .resample(&[1.0_f64.next_down()], Interpolation::Linear)
        .unwrap();
    assert_eq!(result.matrices()[0][(0, 0)], real(0.999_999_999_999_999_7));
    let z11 = result.to_impedance().unwrap().matrices()[0][(0, 0)];
    assert!((z11.re / 3.0024e17 - 1.0).abs() < 1e-4, "{z11}");
    assert_eq!(z11.im, 0.0);
}

#[test]
fn resampling_keeps_what_cancels_between_samples() {
    let resample = |axis: [f64; 2], values: [ComplexMatrix; 2], frequency: f64| {
        let references = vec![50.0; values[0].nrows()];
        Network::new(axis.to_vec(), references, values.to_vec())
            .unwrap()
            .resample(&[frequency], Interpolation::Linear)
            .unwrap()
    };

    // A quarter of the way, S21 is −2⁻⁵⁵; the difference of the two samples
    // is not representable.
    let thru = |x: f64| from_rows(&[[real(0.0), real(x)], [real(x), real(0.0)]]);
    let result = resample(
        [1.0e9, 5.0e9],
        [thru(0.25), thru(-0.750_000_000_000_000_1)],
        2.0e9,
    );
    let s21 = -(2.0_f64.powi(-55));
    assert_eq!(result.matrices()[0], thru(s21));
    assert_eq!(
        s_to_abcd(&result.matrices()[0], &[50.0; 2]).unwrap(),
        s_to_abcd(&thru(s21), &[50.0; 2]).unwrap()
    );

    // The midpoint is just below one, so an impedance exists.
    let result = resample(
        [1.0e9, 3.0e9],
        [diag(&[real(2.0)]), diag(&[real(-f64::EPSILON)])],
        2.0e9,
    );
    assert_eq!(result.matrices()[0][(0, 0)], real(1.0_f64.next_down()));
    let z11 = result.to_impedance().unwrap().matrices()[0][(0, 0)];
    assert!(
        (z11.re / 9.007_199_254_740_992e17 - 1.0).abs() < 1e-12,
        "{z11}"
    );

    // A third of the way from 1 to −2 is zero, although 1/3 is rounded.
    let result = resample([0.0, 3.0], [diag(&[real(1.0)]), diag(&[real(-2.0)])], 1.0);
    assert_eq!(result.matrices()[0][(0, 0)], real(0.0));

    // Frequencies and values at the ends of the range stay finite.
    let huge = diag(&[real(f64::MAX)]);
    let small = diag(&[real(-f64::MAX)]);
    for axis in [[0.0, f64::MAX], [0.0, 1.0e-300]] {
        let result = resample(axis, [huge.clone(), small.clone()], axis[1] / 2.0);
        assert_eq!(result.matrices()[0][(0, 0)], real(0.0));
    }
}

#[test]
fn resample_needs_a_strictly_increasing_source_axis() {
    let matrix = turning(1.0e9);
    let order = |sample| NetworkError::FrequencyOrder { sample };
    for (axis, sample) in [
        (vec![1.0e9, 3.0e9, 2.0e9, 4.0e9], 2),
        (vec![1.0e9, 2.0e9, 2.0e9], 2),
        (vec![4.0e9, 3.0e9, 2.0e9, 1.0e9], 1),
        (vec![1.0e9, 2.0e9, 2.0e9, 5.0e9, 5.0e9, 6.0e9], 2),
        (vec![0.0, -0.0, 1.0e9], 1),
    ] {
        let broken = Network::new(
            axis.clone(),
            vec![50.0; 2],
            vec![matrix.clone(); axis.len()],
        )
        .unwrap();
        // The source is checked before the request, whatever the request is.
        for request in [&[2.0e9][..], &[], &[f64::NAN]] {
            assert_eq!(
                broken.resample(request, Interpolation::Linear).unwrap_err(),
                order(sample),
                "{axis:?}"
            );
        }
        let good = network(&[50.0, 50.0], matrix.clone());
        assert_eq!(good.common_axis(&broken).unwrap_err(), order(sample));
        assert_eq!(broken.common_axis(&good).unwrap_err(), order(sample));
    }
}

#[test]
fn resample_does_not_extrapolate() {
    let axis = [1.0e9, 2.0e9, 4.0e9];
    let network = Network::new(
        axis.to_vec(),
        vec![50.0; 2],
        axis.iter().map(|&f| turning(f)).collect(),
    )
    .unwrap();
    let next = |f: f64, step: i64| f64::from_bits((f.to_bits() as i64 + step) as u64);
    for (request, sample, value) in [
        (vec![0.1e9], 0, 0.1e9),
        (vec![8.0e9], 0, 8.0e9),
        (vec![next(1.0e9, -1)], 0, next(1.0e9, -1)),
        (vec![next(4.0e9, 1)], 0, next(4.0e9, 1)),
        (vec![2.0e9, 3.0e9, 8.0e9, 0.0], 2, 8.0e9),
    ] {
        assert_eq!(
            network
                .resample(&request, Interpolation::Linear)
                .unwrap_err(),
            NetworkError::FrequencyRange {
                sample,
                value,
                lowest: 1.0e9,
                highest: 4.0e9
            }
        );
    }
    let message = network
        .resample(&[8.0e9], Interpolation::Linear)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("sample 0") && message.contains("8000000000 Hz"),
        "{message}"
    );
}

#[test]
fn resample_rejects_invalid_and_empty_requests() {
    let network = Network::new(
        vec![1.0e9, 2.0e9, 4.0e9],
        vec![50.0; 2],
        (0..3).map(|k| turning(k as f64 * 1e9)).collect(),
    )
    .unwrap();
    for (sample, value) in [
        (0, f64::NAN),
        (1, f64::INFINITY),
        (2, f64::NEG_INFINITY),
        (3, -1.0),
    ] {
        let mut request = vec![1.5e9; 4];
        request[sample] = value;
        let error = network
            .resample(&request, Interpolation::Linear)
            .unwrap_err();
        assert!(
            matches!(error, NetworkError::FrequencyValue { sample: s, value: v }
                if s == sample && (v == value || v.is_nan())),
            "{error}"
        );
    }
    assert_eq!(
        network.resample(&[], Interpolation::Linear).unwrap_err(),
        NetworkError::NoSamples
    );
}

#[test]
fn resampling_huge_entries_stays_finite() {
    let huge = |sign: f64| {
        from_rows(&[
            [
                real(sign * f64::MAX),
                c(sign * f64::MAX / 4.0, sign * f64::MAX / 2.0),
            ],
            [real(sign * f64::MAX / 8.0), real(0.0)],
        ])
    };
    let network = Network::new(
        vec![1.0e9, 2.0e9],
        vec![50.0; 2],
        vec![huge(1.0), huge(-1.0)],
    )
    .unwrap();
    let request = [1.0e9, 1.5e9, 1.99999999999999e9, 2.0e9];
    let result = network.resample(&request, Interpolation::Linear).unwrap();
    assert_eq!(result.frequencies(), request);
    for matrix in result.matrices() {
        assert!(matrix.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn linear_resampling_keeps_unitary_samples_passive() {
    // A lossless circulator with a delay on each path: unitary, so its
    // largest singular value is 1 at every sample.
    let circulator = |f: f64| {
        let turn = |n: f64| Complex::from_polar(1.0, -std::f64::consts::TAU * f * 1.0e-10 * n);
        from_rows(&[
            [real(0.0), real(0.0), turn(3.0)],
            [turn(1.0), real(0.0), real(0.0)],
            [real(0.0), turn(2.0), real(0.0)],
        ])
    };
    let axis: Vec<f64> = (0..=12).map(|k| k as f64 * 0.5e9).collect();
    let network = Network::new(
        axis.clone(),
        vec![50.0; 3],
        axis.iter().map(|&f| circulator(f)).collect(),
    )
    .unwrap();
    let between: Vec<f64> = axis
        .windows(2)
        .flat_map(|pair| {
            [
                pair[0] + 0.3 * (pair[1] - pair[0]),
                pair[0] + 0.7 * (pair[1] - pair[0]),
            ]
        })
        .collect();
    let result = network.resample(&between, Interpolation::Linear).unwrap();
    let mut largest_between = 0.0_f64;
    for (matrix, &f) in result.matrices().iter().zip(&between) {
        let largest = matrix.clone().svd(false, false).singular_values[0];
        assert!(largest <= 1.0 + 1e-12, "{f} Hz: σ_max = {largest}");
        largest_between = largest_between.max(largest);
    }
    // The blend is a chord, so it is strictly lossy between samples.
    assert!(largest_between < 1.0);
    let samples = network.resample(&axis, Interpolation::Linear).unwrap();
    for matrix in samples.matrices() {
        assert!((matrix.clone().svd(false, false).singular_values[0] - 1.0).abs() <= 1e-12);
    }
}

#[test]
fn delay_line_error_at_midpoints_follows_the_spacing_formula() {
    // Between samples spaced Δf, the blend at a midpoint has magnitude
    // |cos(π·τ·Δf)| against a true |S21| of 1: an error of 1 − cos(π·τ·Δf).
    let tau = 1.0e-9;
    let midpoint_error = |spacing: f64| {
        let step = spacing / tau;
        let axis: Vec<f64> = (0..=8).map(|k| k as f64 * step).collect();
        let network = Network::new(
            axis.clone(),
            vec![50.0; 2],
            axis.iter().map(|&f| delay_line(f, tau)).collect(),
        )
        .unwrap();
        let samples = network.resample(&axis, Interpolation::Linear).unwrap();
        assert!(samples
            .matrices()
            .iter()
            .all(|m| (m[(1, 0)].norm() - 1.0).abs() <= 1e-15));
        let midpoints: Vec<f64> = (0..8).map(|k| (k as f64 + 0.5) * step).collect();
        let result = network.resample(&midpoints, Interpolation::Linear).unwrap();
        let mut worst = 0.0_f64;
        for (matrix, &f) in result.matrices().iter().zip(&midpoints) {
            let true_value = Complex::from_polar(1.0, -std::f64::consts::TAU * f * tau);
            let error = (matrix[(1, 0)] - true_value).norm();
            let expected = 1.0 - (std::f64::consts::PI * spacing).cos();
            worst = worst.max((error - expected).abs());
        }
        worst
    };
    for spacing in [0.5_f64, 0.25, 0.1, 0.01, 0.005] {
        let worst = midpoint_error(spacing);
        let expected = 1.0 - (std::f64::consts::PI * spacing).cos();
        assert!(
            worst <= 1e-12,
            "τ·Δf = {spacing}: error differs from 1 − cos(π·τ·Δf) = {expected} by {worst}"
        );
    }
    // Once the phase step is small the error is quadratic in the spacing:
    // halving the spacing quarters it.
    let (coarse, fine) = (
        1.0 - (std::f64::consts::PI * 0.01).cos(),
        1.0 - (std::f64::consts::PI * 0.005).cos(),
    );
    assert!(
        (coarse / fine - 4.0).abs() <= 4e-3,
        "ratio {}",
        coarse / fine
    );
}

#[test]
fn common_axis_merges_both_axes_within_the_shared_range() {
    let two_port = |axis: &[f64]| {
        Network::new(
            axis.to_vec(),
            vec![50.0, 75.0],
            vec![turning(1.0e9); axis.len()],
        )
        .unwrap()
    };
    let three_port = |axis: &[f64]| {
        Network::new(
            axis.to_vec(),
            vec![50.0; 3],
            vec![ComplexMatrix::zeros(3, 3); axis.len()],
        )
        .unwrap()
    };
    let a = two_port(&[1.0e9, 2.0e9, 3.0e9, 4.0e9, 5.0e9]);
    let b = three_port(&[1.5e9, 2.0e9, 3.5e9, 6.0e9]);
    let expected = CommonAxis {
        start: 1.5e9,
        stop: 5.0e9,
        frequencies: vec![1.5e9, 2.0e9, 3.0e9, 3.5e9, 4.0e9, 5.0e9],
    };
    assert_eq!(a.common_axis(&b).unwrap(), expected);
    assert_eq!(b.common_axis(&a).unwrap(), expected);
    assert_eq!(
        a.common_axis(&a).unwrap(),
        CommonAxis {
            start: 1.0e9,
            stop: 5.0e9,
            frequencies: a.frequencies().to_vec(),
        }
    );
    // A sample inside the other's range, and ranges that touch, give one sample.
    assert_eq!(
        a.common_axis(&three_port(&[3.5e9])).unwrap().frequencies,
        [3.5e9]
    );
    assert_eq!(
        a.common_axis(&three_port(&[5.0e9, 6.0e9])).unwrap(),
        CommonAxis {
            start: 5.0e9,
            stop: 5.0e9,
            frequencies: vec![5.0e9],
        }
    );

    // Frequencies that differ only by rounding both stay, and each network
    // is evaluated at the other's.
    let twin = 2.0e9_f64;
    let next = f64::from_bits(twin.to_bits() + 1);
    let c = three_port(&[1.0e9, next, 3.0e9, 5.0e9]);
    let axis = a.common_axis(&c).unwrap();
    assert_eq!(axis.frequencies, [1.0e9, 2.0e9, next, 3.0e9, 4.0e9, 5.0e9]);
    let onto = a
        .resample(&axis.frequencies, Interpolation::Linear)
        .unwrap();
    assert_eq!(onto.matrices()[1], a.matrices()[1]);
    assert_close(
        &onto.matrices()[2],
        &a.matrices()[1],
        "next to its rounded twin",
    );

    // No shared frequency is an error, from either side.
    let disjoint = three_port(&[6.0e9, 7.0e9]);
    assert_eq!(
        a.common_axis(&disjoint).unwrap_err(),
        NetworkError::NoOverlap {
            first: (1.0e9, 5.0e9),
            second: (6.0e9, 7.0e9),
        }
    );
    assert_eq!(
        disjoint.common_axis(&a).unwrap_err(),
        NetworkError::NoOverlap {
            first: (6.0e9, 7.0e9),
            second: (1.0e9, 5.0e9),
        }
    );
    let message = a.common_axis(&disjoint).unwrap_err().to_string();
    assert!(message.contains("share no frequency"), "{message}");
}

#[test]
fn resampling_onto_the_common_axis_makes_networks_composable() {
    let build = |axis: &[f64]| {
        Network::new(
            axis.to_vec(),
            vec![50.0; 2],
            axis.iter().map(|&f| turning(f)).collect(),
        )
        .unwrap()
    };
    let first = build(&[1.0e9, 2.0e9, 3.0e9]);
    let second = build(&[1.2e9, 1.8e9, 2.6e9, 3.0e9]);
    assert_eq!(
        first.cascade(&second).unwrap_err(),
        NetworkError::FrequencyAxis { sample: 0 }
    );

    let axis = first.common_axis(&second).unwrap();
    assert_eq!(axis.frequencies, [1.2e9, 1.8e9, 2.0e9, 2.6e9, 3.0e9]);
    let a = first
        .resample(&axis.frequencies, Interpolation::Linear)
        .unwrap();
    let b = second
        .resample(&axis.frequencies, Interpolation::Linear)
        .unwrap();
    let cascaded = a.cascade(&b).unwrap();
    assert_eq!(cascaded.frequencies(), axis.frequencies.as_slice());

    // Each network keeps its own samples exactly.
    for (index, &f) in axis.frequencies.iter().enumerate() {
        for (resampled, source) in [(&a, &first), (&b, &second)] {
            if let Some(position) = source.frequencies().iter().position(|&x| x == f) {
                assert_eq!(resampled.matrices()[index], source.matrices()[position]);
            }
        }
    }
    // At 3 GHz both are stored samples, so the cascade there is the cascade
    // of the stored matrices, bit for bit.
    let other = Network::new(
        vec![3.0e9],
        vec![50.0; 2],
        vec![second.matrices()[3].clone()],
    )
    .unwrap();
    assert_eq!(
        cascaded.matrices()[4],
        build(&[3.0e9]).cascade(&other).unwrap().matrices()[0]
    );
}
