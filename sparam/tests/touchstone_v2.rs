//! Touchstone 2.0 reader and writer. Expected values are worked out by hand
//! from the IBIS Touchstone 2.0 specification.

mod common;

use std::path::PathBuf;

use common::{assert_close, c, from_rows, real, TOLERANCE};
use sparam::network::{ComplexMatrix, Network};
use sparam::touchstone::{
    parse, parse_declared, read_file, write_file, write_string, Format, FrequencyUnit, Touchstone,
    TouchstoneError, Version, WriteOptions,
};

const FIXTURES: [(&str, usize); 6] = [
    ("load.s1p", 1),
    ("order_12_21.s2p", 2),
    ("noise_21_12.s2p", 2),
    ("admittance.s3p", 3),
    ("declared.ts", 3),
    ("impedance.s4p", 4),
];

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/touchstone_v2")
        .join(name)
}

fn fixture(name: &str) -> Touchstone {
    read_file(fixture_path(name), None).unwrap()
}

fn assert_network(actual: &Network, hertz: &[f64], references: &[f64], s: &[ComplexMatrix]) {
    assert_eq!(actual.frequencies(), hertz);
    assert_eq!(actual.reference_impedances(), references);
    assert_eq!(actual.sample_count(), s.len());
    for (actual, expected) in actual.matrices().iter().zip(s) {
        assert_close(actual, expected, "S");
    }
}

#[test]
fn s_fixtures_read_the_expected_values() {
    assert_network(
        &fixture("load.s1p").network,
        &[1e8, 2e8],
        &[75.0],
        &[
            from_rows(&[[c(0.5, -0.25)]]),
            from_rows(&[[c(-0.125, 0.375)]]),
        ],
    );
    assert_network(
        &fixture("order_12_21.s2p").network,
        &[1.5e9],
        &[50.0, 25.0],
        &[from_rows(&[
            [real(0.5), c(0.0, 0.25)],
            [real(-0.75), c(0.0, -0.125)],
        ])],
    );
    let db = from_rows(&[[real(0.1), real(-0.01)], [c(0.0, 1.0), c(0.0, -0.1)]]);
    assert_network(
        &fixture("noise_21_12.s2p").network,
        &[1e9, 2e9],
        &[25.0, 100.0],
        &[db.clone(), db],
    );
    let row = |a: f64, b: f64, last| [real(a), real(b), last];
    assert_network(
        &fixture("declared.ts").network,
        &[5e6],
        &[50.0; 3],
        &[from_rows(&[
            row(0.125, 0.25, real(0.375)),
            row(0.5, 0.625, real(0.75)),
            row(0.875, 0.0625, c(0.1875, 0.5)),
        ])],
    );
}

#[test]
fn y_data_are_siemens_whatever_the_references() {
    let network = fixture("admittance.s3p").network;
    assert_eq!(network.reference_impedances(), [50.0, 75.0, 10.0]);
    let expected = from_rows(&[
        [c(0.04, 0.01), real(-0.01), c(-0.005, 0.002)],
        [real(-0.01), c(0.03, -0.02), real(-0.004)],
        [c(-0.005, 0.002), real(-0.004), c(0.05, 0.005)],
    ]);
    let y = network.to_admittance().unwrap();
    assert_close(&y.matrices()[0], &expected, "Y");
}

#[test]
fn z_data_are_ohms_whatever_the_references() {
    let network = fixture("impedance.s4p").network;
    assert_eq!(network.reference_impedances(), [10.0, 20.0, 40.0, 80.0]);
    assert_eq!(network.frequencies(), [1e3, 2e3]);
    let o = real(0.0);
    let expected = [
        from_rows(&[
            [c(60.0, 5.0), c(10.0, -1.0), c(2.0, 0.0), c(1.0, 1.0)],
            [c(10.0, -1.0), c(70.0, -3.0), c(8.0, 0.0), c(3.0, 0.0)],
            [c(2.0, 0.0), c(8.0, 0.0), c(80.0, 2.0), c(9.0, -4.0)],
            [c(1.0, 1.0), c(3.0, 0.0), c(9.0, -4.0), c(90.0, 10.0)],
        ]),
        from_rows(&[
            [real(30.0), o, o, o],
            [o, real(40.0), o, o],
            [o, o, c(55.0, -5.0), o],
            [o, o, o, c(65.0, 15.0)],
        ]),
    ];
    let z = network.to_impedance().unwrap();
    for (actual, expected) in z.matrices().iter().zip(&expected) {
        assert_close(actual, expected, "Z");
    }
}

#[test]
fn noise_uses_ohms_and_the_option_line_resistance() {
    let noise = fixture("noise_21_12.s2p").noise;
    // Γ relative to R = 50, re-expressed for the 25 Ω port 1: 0 is a 50 Ω
    // source, (50−25)/75 = 1/3; 0.5 is 150 Ω, (150−25)/175 = 5/7.
    let expected = [(5e8, 1.25, 1.0 / 3.0, 12.5), (1.5e9, 2.5, 5.0 / 7.0, 30.0)];
    assert_eq!(noise.len(), expected.len());
    for (point, (hertz, nf, gamma, rn)) in noise.iter().zip(expected) {
        assert_eq!(point.frequency_hz, hertz);
        assert_eq!(point.nf_min_db, nf);
        assert!((point.gamma_opt - real(gamma)).norm() <= TOLERANCE);
        assert_eq!(point.rn_ohms, rn);
    }
}

fn assert_same(actual: &Touchstone, expected: &Touchstone) {
    let (a, e) = (&actual.network, &expected.network);
    assert_eq!(a.reference_impedances(), e.reference_impedances());
    assert_eq!(a.sample_count(), e.sample_count());
    for (a, e) in a.frequencies().iter().zip(e.frequencies()) {
        assert!((a - e).abs() <= TOLERANCE * e);
    }
    for (a, e) in a.matrices().iter().zip(e.matrices()) {
        assert_close(a, e, "S");
    }
    assert_eq!(actual.noise.len(), expected.noise.len());
    for (a, e) in actual.noise.iter().zip(&expected.noise) {
        assert!((a.frequency_hz - e.frequency_hz).abs() <= TOLERANCE * e.frequency_hz);
        assert_eq!(a.nf_min_db, e.nf_min_db);
        assert!((a.gamma_opt - e.gamma_opt).norm() <= TOLERANCE);
        assert!((a.rn_ohms - e.rn_ohms).abs() <= TOLERANCE);
    }
}

#[test]
fn written_files_read_back() {
    for (name, ports) in FIXTURES {
        let original = fixture(name);
        for format in [Format::Ri, Format::Ma, Format::Db] {
            let options = WriteOptions {
                format,
                unit: FrequencyUnit::GHz,
                version: Version::V2,
            };
            let text = write_string(&original, options).unwrap();
            assert_same(&parse_declared(&text).unwrap(), &original);
            assert_same(&parse(&text, ports).unwrap(), &original);
        }
    }
}

#[test]
fn a_written_ts_file_needs_no_port_count() {
    let original = fixture("noise_21_12.s2p");
    let path = std::env::temp_dir().join(format!("sparam-v2-{}.ts", std::process::id()));
    let options = WriteOptions {
        version: Version::V2,
        ..Default::default()
    };
    write_file(&path, &original, options).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let back = read_file(&path, None);
    std::fs::remove_file(&path).unwrap();
    assert_same(&back.unwrap(), &original);
    assert!(text.contains("\n[Reference] 25.0 100.0\n"), "{text}");
    assert!(text.contains("\n# Hz S RI R 25.0\n"), "{text}");

    let equal = write_string(&fixture("declared.ts"), options).unwrap();
    assert!(!equal.contains("[Reference]"), "{equal}");
}

#[test]
fn s_z_y_s_agree() {
    for (name, _) in FIXTURES {
        let network = fixture(name).network;
        let references = network.reference_impedances();
        let back = network
            .to_impedance()
            .unwrap()
            .to_admittance()
            .unwrap()
            .to_scattering(references)
            .unwrap();
        for (a, e) in back.matrices().iter().zip(network.matrices()) {
            assert_close(a, e, name);
        }
    }
}

#[test]
fn the_port_count_must_agree() {
    let path = fixture_path("load.s1p");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(matches!(
        parse(&text, 2),
        Err(TouchstoneError::PortCountMismatch {
            declared: 1,
            expected: 2,
            ..
        })
    ));
    assert!(matches!(
        read_file(fixture_path("declared.ts"), Some(2)),
        Err(TouchstoneError::PortCountMismatch { declared: 3, .. })
    ));
    let wrong = std::env::temp_dir().join(format!("sparam-v2-{}.s2p", std::process::id()));
    std::fs::write(&wrong, text).unwrap();
    let result = read_file(&wrong, None);
    std::fs::remove_file(&wrong).unwrap();
    assert!(matches!(
        result,
        Err(TouchstoneError::PortCountMismatch {
            declared: 1,
            expected: 2,
            ..
        })
    ));
}

const ONE_PORT: &str = "[Version] 2.0
# Hz S RI
[Number of Ports] 1
[Number of Frequencies] 2
[Network Data]
1 0 0
2 0 0
[End]
";

const TWO_PORT: &str = "[Version] 2.0
# Hz S RI
[Number of Ports] 2
[Two-Port Data Order] 12_21
[Number of Frequencies] 1
[Number of Noise Frequencies] 1
[Network Data]
1 0 0 0 0 0 0 0 0
[Noise Data]
1 1 0 0 5
[End]
";

#[test]
fn each_defect_has_its_own_error() {
    parse_declared(ONE_PORT).unwrap();
    parse_declared(TWO_PORT).unwrap();
    // Base file, text to replace, replacement and a part of the message.
    let cases = [
        (ONE_PORT, "2 0 0\n", "", "is 2 but the data has 1"),
        (
            ONE_PORT,
            "2 0 0\n",
            "2 0 0\n3 0 0\n",
            "is 2 but the data has 3",
        ),
        (
            TWO_PORT,
            "1 1 0 0 5\n",
            "",
            "[Number of Noise Frequencies] is 1",
        ),
        (
            TWO_PORT,
            "1 1 0 0 5\n",
            "1 1 0 0 5\n2 1 0 0 5\n",
            "data has 2",
        ),
        (ONE_PORT, "Ports] 1", "Ports] 0", "positive integer"),
        (
            ONE_PORT,
            "[Number of Ports] 1\n",
            "",
            "missing [Number of Ports]",
        ),
        (
            ONE_PORT,
            "[Number of Frequencies] 2\n",
            "",
            "missing [Number of Frequencies]",
        ),
        (ONE_PORT, "[Network Data]\n", "", "missing [Network Data]"),
        (ONE_PORT, "# Hz S RI\n", "", "option line"),
        (ONE_PORT, "[End]\n", "", "missing [End]"),
        (ONE_PORT, "[End]\n", "[End]\n3 0 0\n", "text after [End]"),
        (
            ONE_PORT,
            "[Network Data]",
            "[Reference] 50 50\n[Network Data]",
            "lists 2 values for a 1-port",
        ),
        (
            TWO_PORT,
            "[Network Data]",
            "[Reference] 50\n[Network Data]",
            "lists 1 values for a 2-port",
        ),
        (
            ONE_PORT,
            "[Network Data]",
            "[Reference] -1\n[Network Data]",
            "positive",
        ),
        (
            ONE_PORT,
            "# Hz S RI\n[Number of Ports] 1\n",
            "[Number of Ports] 1\n# Hz S RI\n",
            "data before",
        ),
        (
            ONE_PORT,
            "[Network Data]\n1 0 0\n",
            "1 0 0\n[Network Data]\n",
            "missing [Network Data]",
        ),
        (
            ONE_PORT,
            "[End]",
            "[Reference] 50\n[End]",
            "[Reference] must come before",
        ),
        (
            ONE_PORT,
            "[End]",
            "[Number of Ports] 1\n[End]",
            "more than once",
        ),
        (
            ONE_PORT,
            "[Network Data]",
            "[Number of Frequencies] 2\n[Network Data]",
            "more than once",
        ),
        (
            ONE_PORT,
            "[Network Data]",
            "[Two-Port Data Order] 12_21\n[Network Data]",
            "only permitted for two ports",
        ),
        (
            ONE_PORT,
            "[Network Data]",
            "[Number of Noise Frequencies] 1\n[Network Data]",
            "only permitted for two ports",
        ),
        (
            TWO_PORT,
            "[Two-Port Data Order] 12_21\n",
            "",
            "missing [Two-Port Data Order]",
        ),
        (TWO_PORT, "12_21", "11_22", "12_21 or 21_12"),
        (
            TWO_PORT,
            "[Number of Noise Frequencies] 1\n",
            "",
            "missing [Number of Noise Frequencies]",
        ),
        (
            TWO_PORT,
            "[Noise Data]\n1 1 0 0 5\n",
            "",
            "missing [Noise Data]",
        ),
        (TWO_PORT, "1 1 0 0 5", "2 1 0 0 5", "above the highest"),
        (TWO_PORT, "1 1 0 0 5", "1 1 0 0", "five noise"),
        (
            ONE_PORT,
            "[Version] 2.0",
            "[Version] 2.1",
            "unsupported: [Version]",
        ),
        (ONE_PORT, "# Hz S RI", "# Hz H RI", "hybrid"),
        (ONE_PORT, "# Hz S RI", "# Hz S RI R 50 50", "single R"),
        (
            ONE_PORT,
            "[Network Data]",
            "[Matrix Format] Lower\n[Network Data]",
            "[Matrix Format] Lower",
        ),
        (
            ONE_PORT,
            "[Network Data]",
            "[Mixed-Mode Order] S1\n[Network Data]",
            "[Mixed-Mode Order]",
        ),
        (
            ONE_PORT,
            "[Network Data]",
            "[Frobnicate]\n[Network Data]",
            "unsupported: keyword [Frobnicate]",
        ),
        (
            ONE_PORT,
            "[Network Data]",
            "[Begin Information]\n[Network Data]",
            "missing [End Information]",
        ),
        (
            ONE_PORT,
            "1 0 0\n2 0 0\n",
            "1 0 0 2 0 0\n",
            "start on a new line",
        ),
        (ONE_PORT, "2 0 0\n", "2 0\n", "ends inside the record"),
        (ONE_PORT, "2 0 0\n", "1 0 0\n", "strictly increasing"),
    ];
    for (base, old, new, expected) in cases {
        assert!(base.contains(old), "{old:?}");
        let text = base.replacen(old, new, 1);
        let message = parse_declared(&text).unwrap_err().to_string();
        assert!(message.contains(expected), "{text:?}: {message}");
    }
}

#[test]
fn damaged_files_never_panic() {
    for (name, _) in FIXTURES {
        let text = std::fs::read_to_string(fixture_path(name)).unwrap();
        let lines: Vec<_> = text.lines().collect();
        for at in 0..lines.len() {
            for keep in [false, true] {
                // Drop, then repeat, one line.
                let mut damaged = lines.clone();
                if keep {
                    damaged.insert(at, lines[at]);
                } else {
                    damaged.remove(at);
                }
                let _ = parse_declared(&damaged.join("\n"));
            }
        }
        for end in 0..text.len() {
            if let Some(prefix) = text.get(..end) {
                let _ = parse_declared(prefix);
            }
        }
    }
}
