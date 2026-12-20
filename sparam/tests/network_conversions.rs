//! Analytical N-port fixtures for `sparam::network`.
//!
//! Every fixture is a small circuit whose impedance matrix follows from KVL
//! and whose admittance matrix follows from nodal analysis, written out here
//! without any conversion machinery. The expected scattering matrices are
//! either derived from matched-source circuit analysis or evaluated offline
//! in 60-digit decimal arithmetic as `S = F⁻¹ (Z − Z0) (Z + Z0)⁻¹ F` from the
//! KVL impedance matrix, a different arrangement from the library's
//! normalized-impedance path. Non-reciprocal elements (a controlled source, an
//! ideal gyrator) keep `S12 ≠ S21`, which a reciprocal network cannot show
//! with real reference impedances.

mod common;

use common::{assert_close, c, from_pairs, from_rows, real, TOLERANCE};
use sparam::network::{self, Complex, ComplexMatrix, Network, YParameters, ZParameters};

const GHZ: f64 = 1.0e9;
const FREQUENCIES: [f64; 3] = [0.5 * GHZ, 1.0 * GHZ, 2.0 * GHZ];
const ONE_GHZ: usize = 1;

fn reactance(sample: usize, ohms_per_ghz: f64) -> Complex<f64> {
    c(0.0, ohms_per_ghz * FREQUENCIES[sample] / GHZ)
}

struct Fixture {
    references: Vec<f64>,
    new_references: Vec<f64>,
    impedance: Vec<ComplexMatrix>,
    admittance: Vec<ComplexMatrix>,
}

fn samples(matrices: impl Fn(usize) -> ComplexMatrix) -> Vec<ComplexMatrix> {
    (0..FREQUENCIES.len()).map(matrices).collect()
}

/// Drives every conversion chain of the library over a fixture and compares
/// each link with the independent circuit data.
fn exercise(fixture: &Fixture) -> (Network, Network) {
    let Fixture {
        references,
        new_references,
        impedance,
        admittance,
    } = fixture;

    let network = ZParameters::new(FREQUENCIES.to_vec(), impedance.clone())
        .unwrap()
        .to_scattering(references)
        .unwrap();
    let from_admittance = YParameters::new(FREQUENCIES.to_vec(), admittance.clone())
        .unwrap()
        .to_scattering(references)
        .unwrap();
    let back_to_impedance = network.to_impedance().unwrap();
    let back_to_admittance = network.to_admittance().unwrap();
    let via_impedance = back_to_impedance.to_admittance().unwrap();
    let back_to_scattering = back_to_admittance.to_scattering(references).unwrap();
    let via_impedance_scattering = via_impedance.to_scattering(references).unwrap();
    let back_to_z = YParameters::new(FREQUENCIES.to_vec(), admittance.clone())
        .unwrap()
        .to_impedance()
        .unwrap();
    let renormalized = network.renormalize(new_references).unwrap();
    let restored = renormalized.renormalize(references).unwrap();

    assert_eq!(network.port_count(), references.len());
    assert_eq!(network.sample_count(), FREQUENCIES.len());
    assert_eq!(network.frequencies(), FREQUENCIES);
    assert_eq!(network.reference_impedances(), references.as_slice());
    assert_eq!(
        renormalized.reference_impedances(),
        new_references.as_slice()
    );
    assert_eq!(renormalized.frequencies(), FREQUENCIES);
    assert!(network.matrix(FREQUENCIES.len()).is_none());

    for sample in 0..FREQUENCIES.len() {
        let scattering = &network.matrices()[sample];
        let impedance = &impedance[sample];
        let admittance = &admittance[sample];

        assert_close(
            scattering,
            &from_admittance.matrices()[sample],
            "Z → S equals Y → S",
        );
        assert_close(
            scattering,
            &back_to_scattering.matrices()[sample],
            "S → Z → Y → S",
        );
        assert_close(
            scattering,
            &via_impedance_scattering.matrices()[sample],
            "S → Y → Z → S",
        );
        assert_close(
            &back_to_impedance.matrices()[sample],
            impedance,
            "S → Z against KVL",
        );
        assert_close(
            &back_to_z.matrices()[sample],
            impedance,
            "Y → Z against KVL",
        );
        assert_close(
            &back_to_admittance.matrices()[sample],
            admittance,
            "S → Y against nodal analysis",
        );
        assert_close(
            &via_impedance.matrices()[sample],
            admittance,
            "Z → Y against nodal analysis",
        );
        assert_close(
            &restored.matrices()[sample],
            scattering,
            "renormalization to new references and back",
        );
        assert_close(
            &renormalized.to_impedance().unwrap().matrices()[sample],
            impedance,
            "renormalization preserves the represented network",
        );

        assert_close(
            &network::s_to_z(scattering, references).unwrap(),
            impedance,
            "s_to_z",
        );
        assert_close(
            &network::s_to_y(scattering, references).unwrap(),
            admittance,
            "s_to_y",
        );
        assert_close(
            &network::z_to_s(impedance, references).unwrap(),
            scattering,
            "z_to_s",
        );
        assert_close(
            &network::y_to_s(admittance, references).unwrap(),
            scattering,
            "y_to_s",
        );
        assert_close(&network::z_to_y(impedance).unwrap(), admittance, "z_to_y");
        assert_close(&network::y_to_z(admittance).unwrap(), impedance, "y_to_z");

        let direct = &renormalized.matrices()[sample];
        assert_close(
            &network::renormalize_s(scattering, references, new_references).unwrap(),
            direct,
            "renormalize_s",
        );
        let via_z = network::z_to_s(
            &network::s_to_z(scattering, references).unwrap(),
            new_references,
        )
        .unwrap();
        assert_close(direct, &via_z, "renormalization equals S → Z → S′");
    }
    (network, renormalized)
}

fn one_port() -> Fixture {
    let impedance = |sample| c(50.0, 0.0) + reactance(sample, 100.0);
    Fixture {
        references: vec![50.0],
        new_references: vec![75.0],
        impedance: samples(|sample| from_rows(&[[impedance(sample)]])),
        admittance: samples(|sample| from_rows(&[[real(1.0) / impedance(sample)]])),
    }
}

#[test]
fn one_port_matches_closed_forms() {
    // S = (Z − Z0)/(Z + Z0) = j·f/(1 + j·f) and Y = 1/Z for Z = 50 + j·100·f Ω.
    let expected_scattering = [c(0.2, 0.4), c(0.5, 0.5), c(0.8, 0.4)];
    let expected_admittance = [
        c(1.0 / 100.0, -1.0 / 100.0),
        c(1.0 / 250.0, -1.0 / 125.0),
        c(1.0 / 850.0, -4.0 / 850.0),
    ];
    let (network, _) = exercise(&one_port());
    for sample in 0..FREQUENCIES.len() {
        assert_close(
            &network.matrices()[sample],
            &from_rows(&[[expected_scattering[sample]]]),
            "Z → S against (Z − Z0)/(Z + Z0)",
        );
        assert_close(
            &network.to_admittance().unwrap().matrices()[sample],
            &from_rows(&[[expected_admittance[sample]]]),
            "S → Y against 1/Z",
        );
    }
}

#[test]
fn one_port_renormalization_matches_closed_forms() {
    // Γ(Z0′) = (Z − Z0′)/(Z + Z0′) for Z = 50 + j100 Ω at 1 GHz:
    // 11/41 + j·24/41 for 75 Ω and 1/13 + j·8/13 for 100 Ω.
    let network = ZParameters::new(FREQUENCIES.to_vec(), one_port().impedance)
        .unwrap()
        .to_scattering(&[50.0])
        .unwrap();
    let renormalized = network.renormalize(&[75.0]).unwrap();
    assert_close(
        &renormalized.matrices()[ONE_GHZ],
        &from_rows(&[[c(11.0 / 41.0, 24.0 / 41.0)]]),
        "renormalize 50 Ω → 75 Ω",
    );
    assert_close(
        &network.renormalize(&[100.0]).unwrap().matrices()[ONE_GHZ],
        &from_rows(&[[c(1.0 / 13.0, 8.0 / 13.0)]]),
        "renormalize 50 Ω → 100 Ω",
    );
    assert_close(
        &network.renormalize(&[50.0]).unwrap().matrices()[ONE_GHZ],
        &from_rows(&[[c(0.5, 0.5)]]),
        "unchanged reference leaves S unchanged",
    );
}

const TWO_PORT_SCATTERING: [[[f64; 2]; 2]; 2] = [
    [
        [-0.20056316395750673, 0.07039549468833994],
        [0.5862723434026037, 0.20064935816987509],
    ],
    [
        [0.8602841231533394, 0.2420332882924118],
        [-0.5842826059132216, 0.03532573915269423],
    ],
];
const TWO_PORT_RENORMALIZED: [[[f64; 2]; 2]; 2] = [
    [
        [-0.47540983606557374, 0.0],
        [0.6023335433073389, 0.20077784776911295],
    ],
    [
        [0.883422530184097, 0.24093341732293555],
        [-0.32786885245901637, 0.11475409836065574],
    ],
];

/// Series–shunt section: `series` between port 1 and the shunt node, `shunt`
/// from that node to ground, and a controlled voltage source `g·I1` in series
/// with port 2.
fn controlled_source_parts(sample: usize) -> (Complex<f64>, Complex<f64>, Complex<f64>) {
    (
        real(10.0),
        real(40.0) + reactance(sample, 30.0),
        real(20.0) + reactance(sample, 10.0),
    )
}

fn two_port_impedance(
    (series, shunt, g): (Complex<f64>, Complex<f64>, Complex<f64>),
) -> ComplexMatrix {
    from_rows(&[[series + shunt, shunt], [shunt + g, shunt]])
}

fn two_port_admittance(
    (series, shunt, g): (Complex<f64>, Complex<f64>, Complex<f64>),
) -> ComplexMatrix {
    let denominator = series - g;
    from_rows(&[
        [real(1.0) / denominator, -real(1.0) / denominator],
        [
            -(g + shunt) / shunt / denominator,
            (series + shunt) / shunt / denominator,
        ],
    ])
}

/// Matched-source analysis: port 1 (then port 2) driven by a source of its own
/// reference impedance while the other port is terminated in its reference.
fn two_port_scattering(
    (series, shunt, g): (Complex<f64>, Complex<f64>, Complex<f64>),
    references: [f64; 2],
) -> ComplexMatrix {
    let (r1, r2) = (real(references[0]), real(references[1]));
    let node = shunt * (r2 - g) / (shunt + r2);
    let drive_1 = series + r1 + node;
    let s11 = real(1.0) - 2.0 * r1 / drive_1;
    let s21 = 2.0 * (node + g) / drive_1 * real((references[0] / references[1]).sqrt());
    let current = real(1.0) / shunt + real(1.0) / (series + r1);
    let drive_2 = real(1.0) - g / (series + r1) + r2 * current;
    let s22 = real(1.0) - 2.0 * r2 * current / drive_2;
    let s12 = 2.0 * r1 / (series + r1) / drive_2 * real((references[1] / references[0]).sqrt());
    from_rows(&[[s11, s12], [s21, s22]])
}

fn two_port() -> Fixture {
    Fixture {
        references: vec![50.0, 75.0],
        new_references: vec![75.0, 50.0],
        impedance: samples(|sample| two_port_impedance(controlled_source_parts(sample))),
        admittance: samples(|sample| two_port_admittance(controlled_source_parts(sample))),
    }
}

#[test]
fn two_port_matches_circuit_analysis_at_unequal_references() {
    let fixture = two_port();
    let (network, renormalized) = exercise(&fixture);
    for sample in 0..FREQUENCIES.len() {
        let parts = controlled_source_parts(sample);
        assert_close(
            &network.matrices()[sample],
            &two_port_scattering(parts, [50.0, 75.0]),
            "Z → S against matched-source circuit analysis",
        );
        assert_close(
            &renormalized.matrices()[sample],
            &two_port_scattering(parts, [75.0, 50.0]),
            "renormalize against matched-source circuit analysis",
        );
    }

    assert_close(
        &network.matrices()[ONE_GHZ],
        &from_pairs(&TWO_PORT_SCATTERING),
        "Z → S against the exact-arithmetic reference",
    );
    assert_close(
        &renormalized.matrices()[ONE_GHZ],
        &from_pairs(&TWO_PORT_RENORMALIZED),
        "renormalize against the exact-arithmetic reference",
    );

    let scattering = &network.matrices()[ONE_GHZ];
    assert!((scattering[(0, 1)] - scattering[(1, 0)]).norm() > 0.1);
    let renormalized = &renormalized.matrices()[ONE_GHZ];
    assert!((renormalized[(0, 1)] - renormalized[(1, 0)]).norm() > 0.1);
}

const THREE_PORT_SCATTERING: [[[f64; 2]; 3]; 3] = [
    [
        [-0.08511035580581056, 0.22450491097176023],
        [0.25063905023099814, 0.0916532430243245],
        [0.3734593219326744, 0.09815971346951001],
    ],
    [
        [0.5447329483044719, -0.008332524613642726],
        [-0.24826289348241054, 0.07382746985208104],
        [0.17618592234525954, 0.09076228314828633],
    ],
    [
        [0.2716067795873996, 0.07138888252328002],
        [0.30092930122082956, 0.12354972105257277],
        [-0.3120444201422994, -0.10924843843331591],
    ],
];
const THREE_PORT_RENORMALIZED: [[[f64; 2]; 3]; 3] = [
    [
        [-0.4523017182732594, 0.16974346882773939],
        [0.21553708170218566, 0.08607310546506848],
        [0.33415132397795144, 0.11292595953719632],
    ],
    [
        [0.5019118975672601, 0.013331977229083658],
        [-0.013292873164562109, 0.08595353638988884],
        [0.25468419128803993, 0.11704263868875175],
    ],
    [
        [0.21621556257396857, 0.07306973852406821],
        [0.3380773679211949, 0.14522524283960442],
        [-0.15812788378063186, -0.11105990883095553],
    ],
];

/// Star: each port feeds a common node through its own series impedance, the
/// common node is shunted by `common`, and an ideal gyrator with gyration
/// resistance `gyration` links ports 1 and 2 (`V1 −= R·I2`, `V2 += R·I1`).
fn star_impedance(series: &[Complex<f64>], common: Complex<f64>, gyration: f64) -> ComplexMatrix {
    let ports = series.len();
    let mut impedance = ComplexMatrix::from_fn(ports, ports, |row, column| {
        common
            + if row == column {
                series[row]
            } else {
                real(0.0)
            }
    });
    impedance[(0, 1)] -= real(gyration);
    impedance[(1, 0)] += real(gyration);
    impedance
}

fn star_admittance(series: &[Complex<f64>], common: Complex<f64>, gyration: f64) -> ComplexMatrix {
    let ports = series.len();
    let determinant = series[0] * series[1] + real(gyration * gyration);
    let mut branch = ComplexMatrix::zeros(ports, ports);
    branch[(0, 0)] = series[1] / determinant;
    branch[(0, 1)] = real(gyration) / determinant;
    branch[(1, 0)] = -real(gyration) / determinant;
    branch[(1, 1)] = series[0] / determinant;
    for port in 2..ports {
        branch[(port, port)] = real(1.0) / series[port];
    }
    let row_sums: Vec<Complex<f64>> = (0..ports)
        .map(|row| (0..ports).map(|column| branch[(row, column)]).sum())
        .collect();
    let column_sums: Vec<Complex<f64>> = (0..ports)
        .map(|column| (0..ports).map(|row| branch[(row, column)]).sum())
        .collect();
    let total = real(1.0) / common + row_sums.iter().sum::<Complex<f64>>();
    ComplexMatrix::from_fn(ports, ports, |row, column| {
        branch[(row, column)] - row_sums[row] * column_sums[column] / total
    })
}

fn three_port_parts(sample: usize) -> (Vec<Complex<f64>>, Complex<f64>) {
    (
        vec![
            real(10.0) + reactance(sample, 10.0),
            real(20.0),
            real(30.0) + reactance(sample, -20.0),
        ],
        real(40.0) + reactance(sample, 30.0),
    )
}

fn three_port() -> Fixture {
    const GYRATION: f64 = 15.0;
    Fixture {
        references: vec![50.0, 75.0, 100.0],
        new_references: vec![100.0, 50.0, 75.0],
        impedance: samples(|sample| {
            let (series, common) = three_port_parts(sample);
            star_impedance(&series, common, GYRATION)
        }),
        admittance: samples(|sample| {
            let (series, common) = three_port_parts(sample);
            star_admittance(&series, common, GYRATION)
        }),
    }
}

#[test]
fn three_port_star_round_trips_and_matches_exact_reference() {
    let fixture = three_port();
    let (network, renormalized) = exercise(&fixture);
    assert_close(
        &network.matrices()[ONE_GHZ],
        &from_pairs(&THREE_PORT_SCATTERING),
        "Z → S against the exact-arithmetic reference",
    );
    assert_close(
        &renormalized.matrices()[ONE_GHZ],
        &from_pairs(&THREE_PORT_RENORMALIZED),
        "renormalize against the exact-arithmetic reference",
    );
    let scattering = &network.matrices()[ONE_GHZ];
    assert!((scattering[(0, 1)] - scattering[(1, 0)]).norm() > 0.1);
    assert!((scattering[(0, 2)] - scattering[(2, 0)]).norm() > 0.05);
}

const FOUR_PORT_SCATTERING: [[[f64; 2]; 4]; 4] = [
    [
        [-0.1101482364723811, 0.11991647037504853],
        [0.07500965650461175, 0.09193652495628811],
        [0.3733812267418232, 0.03830227181271396],
        [0.32817032332851664, -0.006038697219919216],
    ],
    [
        [0.6148188992023965, 0.037419125579640916],
        [-0.2224633052282957, -0.06520280859630302],
        [0.12780803421142617, 0.04338693282106986],
        [0.11551824069665469, 0.024216264903456283],
    ],
    [
        [0.22019941815254165, 0.009577841174976348],
        [0.3154166686716368, 0.07856703192828243],
        [-0.32521454170413067, 0.035675281867888875],
        [0.1888780845429555, 0.00853116005084926],
    ],
    [
        [0.19216747584016772, -0.014856144002315287],
        [0.2820870306526625, 0.03501538762896414],
        [0.1888780845429555, 0.00853116005084926],
        [-0.32834602474635743, 0.1685265272240489],
    ],
];
const FOUR_PORT_RENORMALIZED: [[[f64; 2]; 4]; 4] = [
    [
        [-0.5490112859230913, 0.09402986711927194],
        [0.008563666821297148, 0.06962849251105159],
        [0.2998994034549515, 0.050866296417630005],
        [0.2824951934956935, -0.014322526371350012],
    ],
    [
        [0.4847526960828953, 0.049458300588183415],
        [-0.3723961839177515, -0.04713880062176079],
        [0.19796243861068358, 0.05741653199678301],
        [0.19128303261873358, 0.012186461826176699],
    ],
    [
        [0.1981792838412434, 0.02631101354163979],
        [0.2889436794649479, 0.07937944468376328],
        [-0.1725940111572065, 0.049881120218989515],
        [0.24242618687132936, -0.006356761174481753],
    ],
    [
        [0.1852051856363111, -0.01609337988877293],
        [0.2783018610607607, 0.013770361363437601],
        [0.24242618687132936, -0.006356761174481753],
        [0.15995704331560362, 0.18062089320433766],
    ],
];

fn four_port_parts(sample: usize) -> (Vec<Complex<f64>>, Complex<f64>) {
    (
        vec![
            real(10.0) + reactance(sample, 5.0),
            real(20.0) + reactance(sample, -10.0),
            real(30.0),
            real(40.0) + reactance(sample, 20.0),
        ],
        real(50.0) + reactance(sample, 25.0),
    )
}

fn four_port() -> Fixture {
    const GYRATION: f64 = 25.0;
    Fixture {
        references: vec![50.0, 75.0, 100.0, 125.0],
        new_references: vec![125.0, 100.0, 75.0, 50.0],
        impedance: samples(|sample| {
            let (series, common) = four_port_parts(sample);
            star_impedance(&series, common, GYRATION)
        }),
        admittance: samples(|sample| {
            let (series, common) = four_port_parts(sample);
            star_admittance(&series, common, GYRATION)
        }),
    }
}

#[test]
fn four_port_star_round_trips_and_matches_exact_reference() {
    let fixture = four_port();
    let (network, renormalized) = exercise(&fixture);
    assert_close(
        &network.matrices()[ONE_GHZ],
        &from_pairs(&FOUR_PORT_SCATTERING),
        "Z → S against the exact-arithmetic reference",
    );
    assert_close(
        &renormalized.matrices()[ONE_GHZ],
        &from_pairs(&FOUR_PORT_RENORMALIZED),
        "renormalize against the exact-arithmetic reference",
    );
    let scattering = &network.matrices()[ONE_GHZ];
    assert!((scattering[(0, 1)] - scattering[(1, 0)]).norm() > 0.1);
    assert!((scattering[(0, 3)] - scattering[(3, 0)]).norm() > 0.05);
}

#[test]
fn reciprocal_six_port_star_round_trips() {
    let parts = |sample: usize| {
        (
            vec![
                real(10.0) + reactance(sample, 5.0),
                real(20.0),
                real(30.0) + reactance(sample, -10.0),
                real(40.0) + reactance(sample, 15.0),
                real(50.0),
                real(60.0) + reactance(sample, -20.0),
            ],
            real(45.0) + reactance(sample, 25.0),
        )
    };
    let fixture = Fixture {
        references: vec![50.0, 75.0, 100.0, 125.0, 50.0, 75.0],
        new_references: vec![75.0, 50.0, 125.0, 100.0, 100.0, 50.0],
        impedance: samples(|sample| {
            let (series, common) = parts(sample);
            star_impedance(&series, common, 0.0)
        }),
        admittance: samples(|sample| {
            let (series, common) = parts(sample);
            star_admittance(&series, common, 0.0)
        }),
    };
    let (network, _) = exercise(&fixture);
    assert_eq!(network.port_count(), 6);
    for scattering in network.matrices() {
        for row in 0..6 {
            for column in 0..6 {
                assert!(
                    (scattering[(row, column)] - scattering[(column, row)]).norm() <= TOLERANCE,
                    "reciprocal network with real references must have a symmetric S matrix"
                );
            }
        }
    }
}
