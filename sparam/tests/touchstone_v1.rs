//! Touchstone 1.x reader and writer. Expected values are worked out by hand
//! from the fixture text and the format rules.

mod common;

use std::path::PathBuf;

use common::{assert_close, c, from_rows, real, TOLERANCE};
use sparam::network::{Complex, ComplexMatrix, Network, NetworkError};
use sparam::touchstone::{
    parse, port_count_from_path, read_file, write_file, write_string, Format, FrequencyUnit,
    NoisePoint, Touchstone, TouchstoneError, WriteOptions,
};

const FORMATS: [Format; 3] = [Format::Ri, Format::Ma, Format::Db];
const UNITS: [FrequencyUnit; 4] = [
    FrequencyUnit::Hz,
    FrequencyUnit::KHz,
    FrequencyUnit::MHz,
    FrequencyUnit::GHz,
];

const FIXTURES: [&str; 11] = [
    "load.s1p",
    "amplifier.s2p",
    "circulator.s3p",
    "coupler.s4p",
    "normalized_z.s1p",
    "normalized_z.s2p",
    "normalized_y.s2p",
    "normalized_y.s3p",
    "noise_ri.s2p",
    "noise_ma.s2p",
    "noise_db.s2p",
];

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/touchstone_v1")
        .join(name)
}

fn fixture(name: &str) -> Touchstone {
    read_file(fixture_path(name), None).unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn assert_network(file: &Touchstone, hertz: &[f64], references: &[f64], s: &[ComplexMatrix]) {
    assert_eq!(file.network.frequencies(), hertz);
    assert_eq!(file.network.reference_impedances(), references);
    assert_eq!(file.network.matrices().len(), s.len());
    for (actual, expected) in file.network.matrices().iter().zip(s) {
        assert_close(actual, expected, "S");
    }
}

fn diagonal(values: &[Complex<f64>]) -> ComplexMatrix {
    ComplexMatrix::from_fn(values.len(), values.len(), |i, j| {
        if i == j {
            values[i]
        } else {
            real(0.0)
        }
    })
}

#[test]
fn one_port_ri_hz_with_defaults_and_comments() {
    assert_network(
        &fixture("load.s1p"),
        &[1e6, 2.5e6, 4e6],
        &[50.0],
        &[
            from_rows(&[[c(0.25, -0.5)]]),
            from_rows(&[[c(-0.125, 0.0625)]]),
            from_rows(&[[c(0.0, 0.0)]]),
        ],
    );
}

#[test]
fn two_port_db_mhz_reads_s21_before_s12() {
    assert_network(
        &fixture("amplifier.s2p"),
        &[1e8, 2e8],
        &[50.0, 50.0],
        &[
            from_rows(&[[real(0.1), real(-0.01)], [c(0.0, 0.5), c(0.0, -1.0)]]),
            from_rows(&[[real(-1.0), c(0.0, 0.1)], [real(10.0), real(0.5)]]),
        ],
    );
}

#[test]
fn three_port_ma_khz_is_row_major() {
    let o = real(0.0);
    assert_network(
        &fixture("circulator.s3p"),
        &[1e4, 2e4],
        &[75.0; 3],
        &[
            from_rows(&[
                [real(0.1), c(0.0, 0.2), real(-0.9)],
                [real(0.8), c(0.0, -0.1), real(0.3)],
                [c(0.0, 0.4), real(-0.7), c(0.0, -0.5)],
            ]),
            from_rows(&[
                [real(-0.5), o, c(0.0, 1.0)],
                [real(1.0), real(0.25), o],
                [o, real(-1.0), c(0.0, 0.75)],
            ]),
        ],
    );
}

#[test]
fn four_port_ri_ghz_with_wrapped_rows_and_per_port_references() {
    let tenth = |k: usize| (k + 1) as f64 / 10.0;
    assert_network(
        &fixture("coupler.s4p"),
        &[1e9, 2.5e9],
        &[50.0, 75.0, 25.0, 100.0],
        &[
            ComplexMatrix::from_fn(4, 4, |i, j| c(tenth(i), tenth(j))),
            ComplexMatrix::from_fn(4, 4, |i, j| c(-tenth(j), tenth(i))),
        ],
    );
}

#[test]
fn rows_longer_than_four_pairs_continue_on_the_next_line() {
    let mut text = String::from("# Hz S RI\n");
    for row in 1..=5 {
        let frequency = if row == 1 { "7 " } else { "" };
        text += &format!("{frequency}{row} 1 {row} 2 {row} 3 {row} 4\n{row} 5\n");
    }
    let file = parse(&text, 5).unwrap();
    let expected = ComplexMatrix::from_fn(5, 5, |i, j| c((i + 1) as f64, (j + 1) as f64));
    assert_network(&file, &[7.0], &[50.0; 5], &[expected]);
}

#[test]
fn normalized_z_data_with_75_ohm_reference() {
    let o = real(0.0);
    assert_network(
        &fixture("normalized_z.s2p"),
        &[1e9, 2e9],
        &[75.0, 75.0],
        &[
            from_rows(&[[o, o], [real(1.0), o]]),
            diagonal(&[real(0.5), real(-0.5)]),
        ],
    );
    assert_network(
        &fixture("normalized_z.s1p"),
        &[1e3, 2e3],
        &[10.0],
        &[diagonal(&[real(0.5)]), diagonal(&[real(-9.0 / 11.0)])],
    );
}

#[test]
fn normalized_y_data_with_20_and_200_ohm_references() {
    let o = real(0.0);
    assert_network(
        &fixture("normalized_y.s2p"),
        &[1e6, 2e6],
        &[20.0, 20.0],
        &[
            from_rows(&[[o, o], [real(-1.0), o]]),
            // (1 − j)/(1 + j) = −j
            diagonal(&[c(0.0, -1.0), real(-0.5)]),
        ],
    );
    assert_network(
        &fixture("normalized_y.s3p"),
        &[5.0],
        &[200.0; 3],
        &[diagonal(&[real(-0.5), o, real(0.5)])],
    );
}

#[test]
fn singular_conversions_agree_in_ri_ma_and_db() {
    for (format, pair) in [("RI", "-1 0"), ("MA", "1 180"), ("DB", "0 -180")] {
        for parameter in ["Y", "Z"] {
            let text = format!("# Hz {parameter} {format} R 50\n1 {pair}");
            assert!(
                matches!(
                    parse(&text, 1),
                    Err(TouchstoneError::Conversion {
                        line: 2,
                        error: NetworkError::Singular { .. }
                    })
                ),
                "{text}"
            );
        }
        let text = format!("# Hz S {format} R 50\n1 {pair}");
        let short = parse(&text, 1).unwrap().network;
        assert!(
            matches!(short.to_admittance(), Err(NetworkError::Singular { .. })),
            "{text}"
        );
    }
}

#[test]
fn polar_angles_preserve_exact_axes_and_nearby_phases() {
    for (angle, expected) in [
        (360, real(1.0)),
        (-270, c(0.0, 1.0)),
        (540, real(-1.0)),
        (270, c(0.0, -1.0)),
    ] {
        let text = format!("# Hz S MA\n1 1 {angle}");
        assert_eq!(
            parse(&text, 1).unwrap().network.matrices()[0][(0, 0)],
            expected
        );
    }
    for angle in [180.0_f64.next_down(), 180.0_f64.next_up()] {
        let text = format!("# Hz S MA\n1 1 {angle}");
        let value = parse(&text, 1).unwrap().network.matrices()[0][(0, 0)];
        assert_eq!(value.re, -1.0);
        assert!((180.0 - angle) * value.im > 0.0, "{angle}: {value}");
    }
}

fn point(frequency_hz: f64, nf_min_db: f64, gamma_opt: Complex<f64>, rn_ohms: f64) -> NoisePoint {
    NoisePoint {
        frequency_hz,
        nf_min_db,
        gamma_opt,
        rn_ohms,
    }
}

fn assert_noise(actual: &[NoisePoint], expected: &[NoisePoint]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a.frequency_hz / e.frequency_hz - 1.0).abs() <= TOLERANCE);
        assert!((a.nf_min_db - e.nf_min_db).abs() <= TOLERANCE);
        assert!((a.gamma_opt - e.gamma_opt).norm() <= TOLERANCE, "{a:?}");
        assert!((a.rn_ohms / e.rn_ohms - 1.0).abs() <= TOLERANCE, "{a:?}");
    }
}

/// Noise data is magnitude/angle whatever the network format, so the RI and MA
/// fixtures carry the same noise lines.
fn ghz_noise() -> [NoisePoint; 3] {
    [
        point(0.5e9, 0.7, c(0.0, 0.64), 9.5),
        point(3e9, 2.7, real(-0.46), 10.0),
        point(4e9, 3.5, real(0.3), 37.5),
    ]
}

fn db_noise() -> [NoisePoint; 2] {
    let half = 0.5 * std::f64::consts::FRAC_1_SQRT_2;
    [
        point(1e8, 1.25, c(half, half), 4.0),
        point(2e8, 1.5, c(0.0, -0.25), 2.0),
    ]
}

#[test]
fn noise_data_round_trips_in_every_network_format() {
    let ghz = ghz_noise();
    let db = db_noise();
    for (name, expected) in [
        ("noise_ri.s2p", &ghz[..]),
        ("noise_ma.s2p", &ghz[..]),
        ("noise_db.s2p", &db[..]),
    ] {
        let file = fixture(name);
        assert_eq!(file.network.sample_count(), 2, "{name}");
        assert_noise(&file.noise, expected);
        for format in FORMATS {
            for unit in UNITS {
                let text = write_string(
                    &file,
                    WriteOptions {
                        format,
                        unit,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_noise(&parse(&text, 2).unwrap().noise, expected);
            }
        }
    }
    assert_eq!(
        fixture("noise_db.s2p").network.reference_impedances(),
        [20.0, 80.0]
    );
}

fn assert_round_trip(original: &Touchstone, name: &str) {
    let ports = original.network.port_count();
    for format in FORMATS {
        for unit in UNITS {
            let what = format!("{name} {format:?} {unit:?}");
            let text = write_string(
                original,
                WriteOptions {
                    format,
                    unit,
                    ..Default::default()
                },
            )
            .unwrap();
            let back = parse(&text, ports).unwrap_or_else(|e| panic!("{what}: {e}\n{text}"));
            let (a, b) = (&back.network, &original.network);
            assert_eq!(a.sample_count(), b.sample_count(), "{what}");
            for (x, y) in a.frequencies().iter().zip(b.frequencies()) {
                assert!((x - y).abs() <= TOLERANCE * y, "{what}: {x} {y}");
            }
            for (x, y) in a
                .reference_impedances()
                .iter()
                .zip(b.reference_impedances())
            {
                assert!((x - y).abs() <= TOLERANCE * y, "{what}");
            }
            for (x, y) in a.matrices().iter().zip(b.matrices()) {
                assert_close(x, y, &what);
            }
            assert_eq!(back.noise.len(), original.noise.len(), "{what}");
            for line in text.lines().skip(1) {
                assert!(line.split_whitespace().count() <= 9, "{what}: {line}");
            }
        }
    }
}

#[test]
fn every_fixture_round_trips_in_every_format_and_unit() {
    for name in FIXTURES {
        assert_round_trip(&fixture(name), name);
    }
}

#[test]
fn large_networks_round_trip_with_unequal_references() {
    for ports in [1, 2, 3, 4, 5, 9] {
        let matrices = (0..3)
            .map(|k| {
                ComplexMatrix::from_fn(ports, ports, |i, j| {
                    let x = (1 + i + ports * j + 100 * k) as f64;
                    c((1.3 * x).sin(), (0.7 * x).cos()) * 0.6
                })
            })
            .collect();
        let references = (0..ports).map(|p| 10.0 + 7.3 * p as f64).collect();
        let network = Network::new(vec![0.0, 1.0 / 3.0, 67.1e9], references, matrices).unwrap();
        assert_round_trip(&network.into(), "generated");
    }
}

fn one_port(frequencies: &[f64], value: Complex<f64>) -> Touchstone {
    let matrices = vec![diagonal(&[value]); frequencies.len()];
    Network::new(frequencies.to_vec(), vec![50.0], matrices)
        .unwrap()
        .into()
}

#[test]
fn option_line_uses_one_r_for_equal_references_and_all_for_unequal() {
    let options = WriteOptions::default();
    let text = write_string(&fixture("circulator.s3p"), options).unwrap();
    assert_eq!(text.lines().next(), Some("# Hz S RI R 75.0"));
    let text = write_string(&fixture("coupler.s4p"), options).unwrap();
    assert_eq!(
        text.lines().next(),
        Some("# Hz S RI R 50.0 75.0 25.0 100.0")
    );
}

#[test]
fn zero_entries_written_as_db_stay_finite() {
    let data = one_port(&[1.0], c(0.0, 0.0));
    let options = WriteOptions {
        format: Format::Db,
        unit: FrequencyUnit::Hz,
        ..Default::default()
    };
    let text = write_string(&data, options).unwrap();
    for token in text.lines().nth(1).unwrap().split_whitespace() {
        assert!(token.parse::<f64>().unwrap().is_finite(), "{token}");
    }
    assert_eq!(
        parse(&text, 1).unwrap().network.matrices()[0][(0, 0)],
        c(0.0, 0.0)
    );
}

#[test]
fn largest_finite_magnitude_round_trips_in_db() {
    let data = one_port(&[1.0], real(f64::MAX));
    let options = WriteOptions {
        format: Format::Db,
        unit: FrequencyUnit::Hz,
        ..Default::default()
    };
    let text = write_string(&data, options).unwrap();
    let back = parse(&text, 1).unwrap().network.matrices()[0][(0, 0)];
    assert!((back.re / f64::MAX - 1.0).abs() <= TOLERANCE);
    assert_eq!(back.im, 0.0);
}

#[test]
fn first_noise_frequency_is_checked_in_hertz_for_every_output_unit() {
    let mut file = parse("# Hz S RI\n1000000 0 0 0 0 0 0 0 0\n1000000 1 0 0 1", 2).unwrap();
    let highest = file.network.frequencies()[0];
    for unit in UNITS {
        let options = WriteOptions {
            format: Format::Ri,
            unit,
            ..Default::default()
        };
        file.noise[0].frequency_hz = highest;
        let text = write_string(&file, options).unwrap();
        assert_eq!(parse(&text, 2).unwrap().noise, file.noise);

        file.noise[0].frequency_hz = highest.next_up();
        assert!(refused(&file, options).contains("above the highest"));
    }
}

fn refused(data: &Touchstone, options: WriteOptions) -> String {
    match write_string(data, options) {
        Err(error @ TouchstoneError::Unwritable { .. }) => error.to_string(),
        other => panic!("expected Unwritable, got {other:?}"),
    }
}

#[test]
fn writer_rejects_what_1x_cannot_express() {
    let options = WriteOptions::default();
    for frequencies in [[2.0, 1.0], [1.0, 1.0]] {
        let message = refused(&one_port(&frequencies, real(0.0)), options);
        assert!(message.contains("strictly increasing"), "{message}");
    }

    let mut data = one_port(&[1e9], real(0.0));
    data.noise = vec![ghz_noise()[0]];
    assert!(refused(&data, options).contains("two-ports"));

    let mut data = fixture("noise_ri.s2p");
    data.noise = vec![ghz_noise()[2]];
    assert!(refused(&data, options).contains("above the highest"));
    data.noise = vec![ghz_noise()[0], ghz_noise()[0]];
    assert!(refused(&data, options).contains("strictly increasing"));
    data.noise = vec![point(1e9, f64::NAN, real(0.0), 1.0)];
    assert!(refused(&data, options).contains("not finite"));

    let huge = one_port(&[1.0], c(f64::MAX, f64::MAX));
    let options = WriteOptions {
        format: Format::Ma,
        unit: FrequencyUnit::Hz,
        ..Default::default()
    };
    assert!(refused(&huge, options).contains("out of range"));
}

fn error(text: &str, ports: usize) -> TouchstoneError {
    match parse(text, ports) {
        Err(error) => error,
        Ok(file) => panic!("accepted {text:?}: {file:?}"),
    }
}

#[test]
fn malformed_input_gives_descriptive_errors() {
    let cases: &[(&str, usize, &str)] = &[
        // Value counts and truncation.
        (
            "# S RI\n1 0\n",
            1,
            "line 2: expected a frequency and 2 values",
        ),
        ("# S RI\n1 0 0 0\n", 1, "found 4 values"),
        (
            "# S RI\n1 0 0 0 0 0 0\n",
            2,
            "expected a frequency and 8 values",
        ),
        ("# S RI\n1 0 0 0 0\n0 0 0 0\n", 2, "found 5 values"),
        ("# S RI\n1 0 0 0 0 0 0 0 0\n", 3, "1 to 3 value pairs"),
        ("# S RI\n1 0 0 0 0\n0 0 0 0\n", 3, "1 to 1 value pairs"),
        ("# S RI\n1 0 0 0 0 0\n", 3, "found 6 values"),
        ("# S RI\n1\n", 3, "found 1 values"),
        ("# S RI\n1 0 0 0 0 0 0 0 0 0 0\n", 5, "1 to 4 value pairs"),
        (
            "# S RI\n1 0 0 0 0 0 0\n0 0 0 0 0 0\n",
            3,
            "starts at line 2",
        ),
        // Option line.
        ("# S RI THz\n1 0 0\n", 1, "unknown parameter \"THz\""),
        ("# S RI S\n", 1, "repeats"),
        ("# MHz GHz\n", 1, "repeats"),
        ("# R\n", 1, "not followed by a number"),
        ("# R -50\n", 1, "positive and finite"),
        ("# R 0\n", 1, "positive and finite"),
        ("# R inf\n", 1, "positive and finite"),
        ("# R 50 75 S\n", 2, "must end the line"),
        ("# R 50 75\n", 3, "R lists 2 values for a 3-port"),
        ("# R 50 75 100\n", 2, "R lists 3 values for a 2-port"),
        ("1 0 0\n# S RI\n", 1, "data before the option line"),
        ("! nothing\n", 1, "no option line"),
        ("", 1, "no option line"),
        ("# S RI\n! no data\n", 1, "no network data"),
        // Numbers and frequencies.
        ("# S RI\n1 0 zero\n", 1, "\"zero\" is not a finite number"),
        ("# S RI\n1 0 nan\n", 1, "not a finite number"),
        ("# S MA\n1 -1 0\n", 1, "negative magnitude"),
        ("# S DB\n1 1e9 0\n", 1, "outside the finite range"),
        ("# S RI\n-1 0 0\n", 1, "negative or out of range"),
        ("# S RI\n1e308 0 0\n", 1, "negative or out of range"),
        ("# S RI\n2 0 0\n1 0 0\n", 1, "strictly increasing"),
        ("# S RI\n2 0 0\n2 0 0\n", 1, "strictly increasing"),
        // Noise.
        (
            "# S RI\n2 0 0 0 0 0 0 0 0\n3 1 0 0 1\n",
            2,
            "found 5 values",
        ),
        (
            "# S RI\n2 0 0 0 0 0 0 0 0\n1 1 0 0 1\n1 1 0 0 1\n",
            2,
            "increasing",
        ),
        (
            "# S RI\n2 0 0 0 0 0 0 0 0\n1 1 0 0 1\n3 0 0\n",
            2,
            "five noise",
        ),
        (
            "# S RI\n2 0 0 0 0 0 0 0 0\n1 1 -1 0 1\n",
            2,
            "negative magnitude",
        ),
        (
            "# S RI\n2 0 0\n1 1 0 0 1\n",
            1,
            "only defined for two-ports",
        ),
        // Unsupported content.
        ("# H RI\n", 2, "H (hybrid)"),
        ("# g\n", 2, "G (hybrid)"),
        ("# S\n[Version] 2.0\n", 2, "2.x keyword [Version]"),
        ("# S\n[Number of Ports] 2\n", 2, "[Number of Ports]"),
        (
            "# Z R 50 75\n1 0 0 0 0 0 0 0 0\n",
            2,
            "unequal per-port references",
        ),
        ("# Y R 50 75\n", 2, "unequal per-port references"),
        // z = −1 and y = −1 have no S representation.
        ("# Z RI\n1 -1 0\n", 1, "singular"),
        ("# Y RI\n1 -1 0\n", 1, "singular"),
        ("# S\n", 0, "at least one port"),
    ];
    for &(text, ports, expected) in cases {
        let message = error(text, ports).to_string();
        assert!(message.contains(expected), "{text:?}: {message}");
    }
}

#[test]
fn later_option_lines_line_endings_and_equal_r_lists_are_accepted() {
    let text = "\u{feff}! bom\r\n#hz s ri r 60 60\r\n# GHz Z MA R 1\r\n5 0.5 0 0 0 0 0 0.5 0\r\n";
    let file = parse(text, 2).unwrap();
    let half = diagonal(&[real(0.5), real(0.5)]);
    assert_network(&file, &[5.0], &[60.0, 60.0], &[half]);
    assert_eq!(
        parse("# Z RI R 5 5\r1 1 0 0 0 0 0 1 0\r", 2)
            .unwrap()
            .network
            .sample_count(),
        1
    );
}

#[test]
fn an_empty_option_line_means_ghz_s_ma_50_ohm() {
    let file = parse("#\n2 0.5 90\n", 1).unwrap();
    assert_network(&file, &[2e9], &[50.0], &[diagonal(&[c(0.0, 0.5)])]);
}

#[test]
fn damaged_files_never_panic() {
    for name in FIXTURES {
        let text = std::fs::read_to_string(fixture_path(name)).unwrap();
        for ports in [1, 2, 3, 4, 7, usize::MAX] {
            for end in 0..=text.len() {
                let _ = parse(&text[..end], ports);
            }
            let lines: Vec<_> = text.lines().collect();
            for skip in 0..lines.len() {
                let mut damaged = lines.clone();
                damaged.remove(skip);
                let _ = parse(&damaged.join("\n"), ports);
            }
        }
    }
    error("# R 50\n1 0 0\n", usize::MAX);
}

#[test]
fn port_count_comes_from_the_file_name_or_the_caller() {
    for (name, ports) in [("a.s1p", Some(1)), ("b.c.S12P", Some(12))] {
        assert_eq!(port_count_from_path(name.as_ref()), ports);
    }
    for name in ["a.ts", "a.sp", "a.s0p", "a.s+2p", "a.s2", "s2p"] {
        assert_eq!(port_count_from_path(name.as_ref()), None, "{name}");
    }

    let path = fixture_path("amplifier.s2p");
    assert!(read_file(&path, Some(2)).is_ok());
    assert_eq!(
        read_file(&path, Some(3)),
        Err(TouchstoneError::FileNamePortCount { name: 2, ports: 3 })
    );

    let dir = std::env::temp_dir().join(format!("sparam-ts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = fixture("amplifier.s2p");
    let options = WriteOptions::default();
    assert_eq!(
        write_file(dir.join("x.s3p"), &data, options),
        Err(TouchstoneError::FileNamePortCount { name: 3, ports: 2 })
    );
    assert!(!dir.join("x.s3p").exists());

    let unnamed = dir.join("x.dat");
    write_file(&unnamed, &data, options).unwrap();
    assert!(matches!(
        read_file(&unnamed, None),
        Err(TouchstoneError::UnknownPortCount { .. })
    ));
    assert_eq!(
        read_file(&unnamed, Some(2)).unwrap().network.port_count(),
        2
    );
    assert!(matches!(
        read_file(dir.join("missing.s2p"), None),
        Err(TouchstoneError::Io { .. })
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}
