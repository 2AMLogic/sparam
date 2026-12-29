//! Analytical distributed line and two asymmetric fixtures used in the TRL checks.
use std::f64::consts::TAU;

use crate::common::{c, from_rows, real};
use sparam::network::twoport::abcd_to_s;
use sparam::network::{Complex, ComplexMatrix, Network};
use sparam::trl::{Line, TrlReference};

pub const VELOCITY: f64 = 2.0e8;
pub const LINE_Z: f64 = 62.0;
pub const REFLECT_HINT: Complex<f64> = Complex::new(-1.0, 0.0);

pub fn reference(hint: Complex<f64>) -> TrlReference {
    TrlReference {
        reflect_estimate: hint,
        line_impedance: LINE_Z,
    }
}

pub fn gamma(f: f64) -> Complex<f64> {
    c(0.4 + 0.06 * (f / 1e9), TAU * (f / VELOCITY))
}

fn network(axis: &[f64], refs: [f64; 2], matrix: impl Fn(f64) -> ComplexMatrix) -> Network {
    Network::new(
        axis.to_vec(),
        refs.to_vec(),
        axis.iter().copied().map(matrix).collect(),
    )
    .unwrap()
}

pub fn ideal_line(axis: &[f64], length: f64) -> Network {
    network(axis, [LINE_Z; 2], |f| {
        let p = (-gamma(f) * length).exp();
        from_rows(&[[real(0.0), p], [p, real(0.0)]])
    })
}

pub fn reciprocal_dut(axis: &[f64]) -> Network {
    network(axis, [LINE_Z; 2], |f| {
        let t = c(0.72, 0.24) * Complex::from_polar(1.0, -TAU * f * 46e-12);
        from_rows(&[[c(-0.2, 0.1), t], [t, c(0.14, -0.08)]])
    })
}

pub struct Fixtures {
    left: Network,
    right: Network,
}

impl Fixtures {
    pub fn new(axis: &[f64]) -> Self {
        // Series R + jωL and shunt G + jωC on the left, in reverse order on
        // the right. External instrument references differ from the line.
        let left_refs = [47.0, LINE_Z];
        let right_refs = [LINE_Z, 73.0];
        let left = network(axis, left_refs, |f| {
            let z = c(4.2, TAU * f * 0.13e-9);
            let y = c(0.0015, TAU * f * 0.16e-12);
            let abcd = from_rows(&[[real(1.0) + z * y, z], [y, real(1.0)]]);
            abcd_to_s(&abcd, &left_refs).unwrap()
        });
        let right = network(axis, right_refs, |f| {
            let z = c(9.7, TAU * f * 0.08e-9);
            let y = c(0.0007, TAU * f * 0.25e-12);
            let abcd = from_rows(&[[real(1.0), z], [y, real(1.0) + y * z]]);
            let mut s = abcd_to_s(&abcd, &right_refs).unwrap();
            // Include directional tracking in the error boxes.
            s[(0, 1)] *= c(0.88, -0.05);
            s
        });
        Self { left, right }
    }

    pub fn embed(&self, network: &Network) -> Network {
        self.left
            .cascade(network)
            .unwrap()
            .cascade(&self.right)
            .unwrap()
    }

    pub fn reflect(&self, hint: Complex<f64>) -> Network {
        let reflect = network(self.left.frequencies(), [LINE_Z; 2], |f| {
            let g = hint * Complex::from_polar(0.87, 0.17 + f * 2e-12);
            from_rows(&[[g, real(0.0)], [real(0.0), g]])
        });
        self.embed(&reflect)
    }

    pub fn line(&self, length: f64) -> Network {
        self.embed(&ideal_line(self.left.frequencies(), length))
    }
}

pub fn standard(measured: &Network, length_m: f64) -> Line<'_> {
    Line { measured, length_m }
}
