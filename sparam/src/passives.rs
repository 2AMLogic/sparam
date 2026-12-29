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
//!   between. An undefined impedance breaks the bracket. The search resumes
//!   at the next inductive sample.
//!
//! Extraction requires strictly increasing frequencies so each interpolation
//! bracket has a unique lower and upper sample.
//!
//! # Undefined values
//!
//! The impedance is evaluated exactly from the binary scattering entries and
//! rounded once.
//!
//! A sample has no impedance if the needed matrix does not exist (`S = 1` for
//! a one-port, a short-circuit mode for `Y`) or if the admittance to be
//! inverted is zero. `L` is NaN at `f = 0`. `Q` is `±∞` when `Re Z = 0` and
//! `Im Z ≠ 0`, and NaN when both are zero.

use std::f64::consts::PI;

use num_traits::ToPrimitive;

use crate::network::{
    driving_point_impedance, rational, Complex, ComplexMatrix, Network, NetworkError,
};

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
    /// Number of samples in the full sweep.
    pub total_points: usize,
    /// Per-sample figures, in frequency order, up to the requested limit.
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
    driving_point_impedance(scattering, references, mode == Mode::Differential)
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

/// The last inductive sample and the first zero after it.
#[derive(Default)]
struct ResonanceBracket {
    inductive: Option<(f64, f64)>,
    zero: Option<f64>,
}

impl ResonanceBracket {
    fn crossing(&mut self, p: &Point) -> Option<f64> {
        let Some(z) = p.impedance else {
            *self = Self::default();
            return None;
        };
        if z.im > 0.0 {
            self.inductive = Some((p.frequency_hz, z.im));
            self.zero = None;
        } else if let Some((f0, x0)) = self.inductive {
            if z.im < 0.0 {
                return self.zero.or_else(|| {
                    // Form the single interpolation in exact arithmetic. Even
                    // two finite reactances of opposite sign can overflow x0−x1.
                    let x0 = rational(x0);
                    let f0 = rational(f0);
                    let offset = (rational(p.frequency_hz) - &f0) * &x0 / (&x0 - rational(z.im));
                    (f0 + offset).to_f64()
                });
            }
            self.zero.get_or_insert(p.frequency_hz);
        }
        None
    }
}

/// Extracts the figures of every sample, `Q_max` and the self-resonant
/// frequency. Returns [`NetworkError::FrequencyOrder`] at the first
/// non-increasing frequency, or an error from [`input_impedance`].
pub fn extract(network: &Network, mode: Mode) -> Result<Extraction, NetworkError> {
    extract_with_limit(network, mode, network.sample_count())
}

/// As [`extract`], retaining only the first `max_points` samples. The peak Q
/// and first resonance always use the full sweep, even for a limit of zero.
pub fn extract_with_limit(
    network: &Network,
    mode: Mode,
    max_points: usize,
) -> Result<Extraction, NetworkError> {
    if let Some(i) = network.frequencies().windows(2).position(|f| f[1] <= f[0]) {
        return Err(NetworkError::FrequencyOrder { sample: i + 1 });
    }
    let references = network.reference_impedances();
    let mut points = Vec::with_capacity(max_points.min(network.sample_count()));
    let mut q_max: Option<(f64, f64)> = None;
    let mut bracket = ResonanceBracket::default();
    let mut srf_hz = None;
    for (&hertz, s) in network.frequencies().iter().zip(network.matrices()) {
        let p = point(hertz, input_impedance(s, references, mode)?);
        let inductive = p.impedance.is_some_and(|z| z.im > 0.0 && z.re >= 0.0);
        if inductive && q_max.is_none_or(|(q, _)| p.q > q) {
            q_max = Some((p.q, p.frequency_hz));
        }
        srf_hz = srf_hz.or_else(|| bracket.crossing(&p));
        if points.len() < max_points {
            points.push(p);
        }
    }
    Ok(Extraction {
        total_points: network.sample_count(),
        points,
        q_max,
        srf_hz,
    })
}
