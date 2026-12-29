//! Inductor and resonator figures from sampled one- and two-port data.
//!
//! # Input impedance
//!
//! | ports | [`Mode`] | impedance |
//! |---|---|---|
//! | 1 | single-ended | `Z11` |
//! | 2 | single-ended, port 2 shorted | `1 / Y11` |
//! | 2 | differential | `4 / (Y11 + Y22 − Y12 − Y21)` |
//!
//! The differential figure is that of a **balanced voltage drive**,
//! `V2 = −V1`, with the differential current `(I1 − I2)/2`. A floating drive,
//! `I2 = −I1`, gives `Z11 + Z22 − Z12 − Z21` instead. The two agree for a
//! network symmetric between its ports and differ otherwise.
//!
//! # Figures
//!
//! `R = Re Z`, `L = Im Z / 2πf` and `Q = Im Z / Re Z`. `L` is the apparent
//! series inductance: it is negative where the device is capacitive.
//!
//! * `Q_max` is the largest `Q` among the samples with `Im Z > 0` and
//!   `Re Z ≥ 0`, and `f_Qmax` its frequency. It is a sample value, not
//!   interpolated. Samples with `Re Z < 0` (not passive) are not candidates.
//! * The self-resonant frequency is the first sign change of `Im Z` from
//!   positive (inductive) to negative (capacitive), interpolated linearly in
//!   frequency between the two samples, or the first sample with `Im Z = 0` in
//!   between. Its error is bounded by the grid spacing. Samples without an
//!   impedance are stepped over.
//!
//! Samples are taken in the order given, which is increasing frequency in a
//! Touchstone file.
//!
//! # Undefined values
//!
//! A sample has no impedance if the needed matrix does not exist (`S = 1` for
//! a one-port, a short-circuit mode for `Y`) or if the admittance to be
//! inverted is zero. `L` is NaN at `f = 0`. `Q` is `±∞` when `Re Z = 0` and
//! `Im Z ≠ 0`, and NaN when both are zero.

use std::f64::consts::PI;

use crate::network::{s_to_y, s_to_z, Complex, ComplexMatrix, Network, NetworkError};

/// How a two-port is driven; see the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Port 1 driven, port 2 (if any) shorted.
    #[default]
    SingleEnded,
    /// Balanced drive between the two ports.
    Differential,
}

/// The figures of one sample. Undefined values are NaN.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// Input impedance in ohms, `None` if the sample has none.
    pub impedance: Option<Complex<f64>>,
    /// `Im Z / 2πf` in henries.
    pub inductance_h: f64,
    /// `Re Z` in ohms.
    pub resistance_ohm: f64,
    /// `Im Z / Re Z`.
    pub q: f64,
}

/// Result of [`extract`].
#[derive(Debug, Clone, PartialEq)]
pub struct Extraction {
    /// One per sample.
    pub points: Vec<Point>,
    /// `(Q_max, f_Qmax)`, `None` if no sample is inductive.
    pub q_max: Option<(f64, f64)>,
    /// Self-resonant frequency, `None` if there is no crossing in the sweep.
    pub srf_hz: Option<f64>,
}

/// The input impedance of one scattering matrix, `Ok(None)` if it has none.
/// Fails with [`NetworkError::PortCount`] unless the matrix is a one- or
/// two-port for [`Mode::SingleEnded`] and a two-port for
/// [`Mode::Differential`].
pub fn input_impedance(
    scattering: &ComplexMatrix,
    references: &[f64],
    mode: Mode,
) -> Result<Option<Complex<f64>>, NetworkError> {
    let ports = scattering.nrows();
    let one_port = ports == 1 && mode == Mode::SingleEnded;
    if !one_port && ports != 2 {
        return Err(NetworkError::PortCount {
            expected: 2,
            actual: ports,
        });
    }
    let converted = if one_port {
        s_to_z(scattering, references)
    } else {
        s_to_y(scattering, references)
    };
    let matrix = match converted {
        Ok(matrix) => matrix,
        Err(NetworkError::Singular { .. } | NetworkError::NonFiniteResult { .. }) => {
            return Ok(None)
        }
        Err(error) => return Err(error),
    };
    let impedance = if one_port {
        matrix[(0, 0)]
    } else if mode == Mode::SingleEnded {
        matrix[(0, 0)].finv()
    } else {
        (matrix[(0, 0)] + matrix[(1, 1)] - matrix[(0, 1)] - matrix[(1, 0)]).finv() * 4.0
    };
    Ok(impedance.is_finite().then_some(impedance))
}

fn point(frequency_hz: f64, impedance: Option<Complex<f64>>) -> Point {
    let z = impedance.unwrap_or(Complex::new(f64::NAN, f64::NAN));
    Point {
        frequency_hz,
        impedance,
        inductance_h: if frequency_hz > 0.0 {
            z.im / (2.0 * PI * frequency_hz)
        } else {
            f64::NAN
        },
        resistance_ohm: z.re,
        // The sign of a zero real part carries no information.
        q: z.im / if z.re == 0.0 { 0.0 } else { z.re },
    }
}

fn self_resonance(points: &[Point]) -> Option<f64> {
    // The last inductive sample and the first zero after it.
    let mut inductive: Option<(f64, f64)> = None;
    let mut zero = None;
    for p in points {
        let Some(z) = p.impedance else { continue };
        if z.im > 0.0 {
            inductive = Some((p.frequency_hz, z.im));
            zero = None;
        } else if let Some((f0, x0)) = inductive {
            if z.im < 0.0 {
                let fraction = x0 / (x0 - z.im);
                return Some(zero.unwrap_or(f0 + (p.frequency_hz - f0) * fraction));
            }
            zero.get_or_insert(p.frequency_hz);
        }
    }
    None
}

/// Extracts the figures of every sample, `Q_max` and the self-resonant
/// frequency. Fails as [`input_impedance`] does.
pub fn extract(network: &Network, mode: Mode) -> Result<Extraction, NetworkError> {
    let references = network.reference_impedances();
    let points = network
        .frequencies()
        .iter()
        .zip(network.matrices())
        .map(|(&hertz, s)| Ok(point(hertz, input_impedance(s, references, mode)?)))
        .collect::<Result<Vec<_>, NetworkError>>()?;
    let mut q_max: Option<(f64, f64)> = None;
    for p in &points {
        let inductive = p.impedance.is_some_and(|z| z.im > 0.0 && z.re >= 0.0);
        if inductive && q_max.is_none_or(|(q, _)| p.q > q) {
            q_max = Some((p.q, p.frequency_hz));
        }
    }
    let srf_hz = self_resonance(&points);
    Ok(Extraction {
        points,
        q_max,
        srf_hz,
    })
}
