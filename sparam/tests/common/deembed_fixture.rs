//! Lumped pad and lead fixtures around a known Π-model DUT, written from the
//! circuit elements.

#![allow(dead_code)]

use std::f64::consts::TAU;

use sparam::network::{y_to_z, z_to_y, Complex, ComplexMatrix, Network, YParameters, ZParameters};

use super::common::{c, from_rows};

pub const FREQUENCIES: [f64; 5] = [2e9, 5e9, 10e9, 20e9, 40e9];
/// References of the measurement, and so of every corrected DUT.
pub const REFERENCES: [f64; 2] = [50.0, 75.0];
/// Substrate shunt of the DUT at each port.
pub const SUBSTRATE_F: f64 = 5e-15;
const PAD_F: f64 = 200e-15;

fn capacitor(farad: f64, hertz: f64) -> Complex<f64> {
    c(0.0, TAU * hertz * farad)
}

/// The series branch of the DUT.
pub fn series_ohm(hertz: f64) -> Complex<f64> {
    c(12.0, TAU * hertz * 1.5e-9)
}

pub fn dut_y(hertz: f64) -> ComplexMatrix {
    let series = series_ohm(hertz).inv();
    let shunt = capacitor(SUBSTRATE_F, hertz);
    from_rows(&[[shunt + series, -series], [-series, shunt + series]])
}

/// Shunt pads at both ports.
fn pads_y(hertz: f64) -> ComplexMatrix {
    let pad = capacitor(PAD_F, hertz);
    let zero = c(0.0, 0.0);
    from_rows(&[[pad, zero], [zero, pad]])
}

/// Unequal series leads in both ports and a ground return they share.
fn leads_z(hertz: f64) -> ComplexMatrix {
    let omega = TAU * hertz;
    let ground = c(0.2, omega * 15e-12);
    let first = c(1.5, omega * 80e-12) + ground;
    let second = c(2.5, omega * 130e-12) + ground;
    from_rows(&[[first, ground], [ground, second]])
}

fn inverse_y(z: &ComplexMatrix) -> ComplexMatrix {
    z_to_y(z).unwrap()
}

fn inverse_z(y: &ComplexMatrix) -> ComplexMatrix {
    y_to_z(y).unwrap()
}

fn from_y(matrix: impl Fn(f64) -> ComplexMatrix) -> Network {
    let matrices = FREQUENCIES.iter().map(|&f| matrix(f)).collect();
    YParameters::new(FREQUENCIES.to_vec(), matrices)
        .unwrap()
        .to_scattering(&REFERENCES)
        .unwrap()
}

fn from_z(matrix: impl Fn(f64) -> ComplexMatrix) -> Network {
    let matrices = FREQUENCIES.iter().map(|&f| matrix(f)).collect();
    ZParameters::new(FREQUENCIES.to_vec(), matrices)
        .unwrap()
        .to_scattering(&REFERENCES)
        .unwrap()
}

/// What one method is given, for the fixture topology it assumes.
pub struct Fixture {
    pub method: &'static str,
    pub measured: Network,
    pub open: Option<Network>,
    pub short: Option<Network>,
}

/// The open, short, open-short and short-open fixtures, in that order.
pub fn fixtures() -> [Fixture; 4] {
    [
        Fixture {
            method: "open",
            measured: from_y(|f| pads_y(f) + dut_y(f)),
            open: Some(from_y(pads_y)),
            short: None,
        },
        Fixture {
            method: "short",
            measured: from_z(|f| leads_z(f) + inverse_z(&dut_y(f))),
            open: None,
            short: Some(from_z(leads_z)),
        },
        Fixture {
            method: "open-short",
            measured: from_y(|f| pads_y(f) + inverse_y(&(leads_z(f) + inverse_z(&dut_y(f))))),
            open: Some(from_y(pads_y)),
            short: Some(from_y(|f| pads_y(f) + inverse_y(&leads_z(f)))),
        },
        Fixture {
            method: "short-open",
            measured: from_z(|f| leads_z(f) + inverse_z(&(pads_y(f) + dut_y(f)))),
            open: Some(from_z(|f| leads_z(f) + inverse_z(&pads_y(f)))),
            short: Some(from_z(leads_z)),
        },
    ]
}
