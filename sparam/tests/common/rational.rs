//! Pole-residue fixture builders shared by the passivity test suites.

use super::c;
use sparam::network::{Complex, ComplexMatrix};
use sparam::vecfit::{RationalAdmittance, RationalScattering, RealMatrix};

pub const TAU: f64 = 2.0 * std::f64::consts::PI;

pub fn square(rows: &[f64]) -> RealMatrix {
    let ports = if rows.len() == 1 { 1 } else { 2 };
    RealMatrix::from_row_slice(ports, ports, rows)
}

pub fn complex(rows: &[f64], factor: Complex<f64>) -> ComplexMatrix {
    square(rows).map(|value| factor * value)
}

pub fn model(
    terms: Vec<(Complex<f64>, ComplexMatrix)>,
    direct: &[f64],
    proportional: &[f64],
) -> RationalAdmittance {
    let (poles, residues) = terms.into_iter().unzip();
    RationalAdmittance::new(poles, residues, square(direct), square(proportional)).unwrap()
}

pub fn scattering(terms: Vec<(Complex<f64>, ComplexMatrix)>, d: &[f64]) -> RationalScattering {
    let (poles, residues) = terms.into_iter().unzip();
    let direct = square(d);
    let z0 = [75.0, 50.0][..direct.nrows()].to_vec();
    RationalScattering::new(poles, residues, direct, z0).unwrap()
}

/// The two terms of `weights · 2σs/(s² + 2σs + ω₀²)`, whose real part on the
/// axis is `weights · u(ω)`, `u = 4σ²ω²/((ω₀² − ω²)² + 4σ²ω²)`, `u(ω₀) = 1`.
pub fn resonance(f0: f64, width_hz: f64, weights: &[f64]) -> Vec<(Complex<f64>, ComplexMatrix)> {
    let (w0, sigma) = (TAU * f0, TAU * width_hz);
    let pole = c(-sigma, (w0 * w0 - sigma * sigma).sqrt());
    let factor = pole * (2.0 * sigma) / (pole - pole.conj());
    vec![
        (pole, complex(weights, factor)),
        (pole.conj(), complex(weights, factor.conj())),
    ]
}
