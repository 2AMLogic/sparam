//! Two-port thru-reflect-line calibration of distributed fixtures.
//!
//! Measure a thru, the same high reflection at both fixture ends, and one or
//! more lengths of the thru's transmission line. [`TrlCalibration::solve`]
//! places the DUT ports at the two fixture ends. De-embedding a non-zero thru
//! therefore retains its delay and loss. All lengths are in metres. For a flush thru and a
//! line of unknown length, use [`TrlCalibration::unknown_line`].
//!
//! For example, calibrate once for a flush thru and a 12 mm line, then reuse
//! the result for any DUT measured with the same fixtures and frequencies.
//!
//! ```
//! use sparam::network::{Complex, Network};
//! use sparam::trl::{Line, TrlCalibration, TrlError, TrlReference};
//!
//! # fn correct(thru: &Network, short: &Network, line: &Network, dut: &Network) -> Result<Network, TrlError> {
//! let calibration = TrlCalibration::solve(
//!     Line { measured: thru, length_m: 0.0 },
//!     short,
//!     &[Line { measured: line, length_m: 0.012 }],
//!     1.8e8,
//!     TrlReference { reflect_estimate: Complex::new(-1.0, 0.0), line_impedance: 50.0 },
//! )?;
//! calibration.deembed(dut)
//! # }
//! ```
//!
//! # Measurement model
//!
//! In the [wave transfer convention](crate::network::twoport), the measurement
//! of line `i` is `Hᵢ = A diag(pᵢ, qᵢ) B`, where `pᵢ = exp(−γℓᵢ)` and
//! `qᵢ = 1/pᵢ`. The two fixtures may be different, lossy and non-reciprocal.
//! Thru and line measurements must transmit in both directions.
//! This eight-term model assumes switch terms and leakage are negligible or
//! have already been removed. Only S11 and S22 of the measured reflect enter
//! the solve, each renormalized on its own. Its two terminations must be equal at the fixture ends.
//!
//! The standards establish the wave impedance of the line. Supply its real,
//! positive characteristic impedance to label the recovered S parameters in
//! ohms. It cannot be inferred from these measurements. Use
//! [`Network::renormalize`] to express the DUT with other real references.
//!
//! # Multiline solve
//!
//! * The eigenvalues of `Hᵢ H₀⁻¹` are `exp(∓γ(ℓᵢ−ℓ₀))`. Choose the pair with
//!   the best phase separation from the thru among those whose direction
//!   the phase estimate resolves. This gives an initial wave basis.
//!   To pick the forward eigenvalue and logarithm branch, the velocity
//!   estimate must predict a phase closer to the intended root than to the
//!   reverse root for that pair, and within π of the true unwrapped phase
//!   difference for every line. No continuity between samples is assumed.
//! * In this basis the diagonal entries give forward and reverse propagation
//!   for every line, including ones at a half-wave. Regress their unwrapped
//!   log ratios against length with a free intercept. Independent, equal-variance
//!   log transmission errors give correlated differences when all ratios share
//!   a thru. Centering the lengths accounts for that covariance (Marks §III-A).
//! * Fit all measured matrices to `Hᵢ = pᵢ P + qᵢ Q` by complex least squares.
//!   In the line's own wave basis, independent, equal-variance connector
//!   reflection errors at its ends perturb an off-diagonal entry in proportion
//!   to `pᵢ` and `qᵢ`. Its first-order variance is proportional to
//!   `|pᵢ|² + |qᵢ|²` (Marks §III-B). Weight each undifferenced observation by
//!   the inverse variance. `P+Q = AB` estimates the zero-length thru and
//!   `P (P+Q)⁻¹` is the forward-wave projector of A. Its two eigendirections
//!   fix A up to column scales. The unknown reflect fixes their ratio up to a
//!   sign, chosen by the supplied reflection phase (within 90°). A common
//!   multiplier on A with its inverse on B cancels from the corrected DUT.
//!
//! A [`TrlError::LinePhase`] at the first unusable sample rejects the solve if
//! all thru/line pairs coincide in phase modulo π, within a first-order bound
//! on the rounding error of their eigenphases. Weak or strongly mismatched
//! fixtures widen that bound. It does not cover measurement noise.
//! [`TrlCalibration::sample`]
//! reports propagation and phase separation one frequency at a time.
//!
//! G. F. Engen and C. A. Hoer, “Thru-Reflect-Line: An Improved Technique for
//! Calibrating the Dual Six-Port Automatic Network Analyzer,” IEEE Trans. MTT,
//! 27, 987–993 (1979). R. B. Marks, “A Multiline Method of Network Analyzer
//! Calibration,” IEEE Trans. MTT, 39, 1205–1215 (1991), §§II–III. [Paper](https://doi.org/10.1109/22.85388).

use crate::network::twoport::s_to_t;
use crate::network::{Complex, ComplexMatrix, Network, NetworkError};
use nalgebra::{Matrix2, Vector2};
use std::{borrow::Cow, f64::consts::TAU, fmt, ops::MulAssign};

type Complex64 = Complex<f64>;
type Matrix = Matrix2<Complex64>;

/// A measured transmission standard with its physical length between fixture ends.
#[derive(Clone, Copy, Debug)]
pub struct Line<'a> {
    /// Measured two-port including both fixtures.
    pub measured: &'a Network,
    /// Total length in metres (zero for a flush thru).
    pub length_m: f64,
}

/// Reference information shared by single-line and multiline calibration.
#[derive(Clone, Copy, Debug)]
pub struct TrlReference {
    /// Approximate reflection at the fixture ends. Only the phase matters.
    /// Use −1 for a short-like termination or +1 for an open-like one.
    pub reflect_estimate: Complex<f64>,
    /// Real characteristic impedance of the standards in ohms, at both DUT ports.
    pub line_impedance: f64,
}

/// Calibration results at one frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrlSample {
    /// α + jβ, in Np/m and rad/m. Absent for an unknown line length.
    pub gamma: Option<Complex<f64>>,
    /// Measured |sin(β Δℓ)| of the thru/line pair used for the initial basis.
    /// One is a quarter-wave, zero a multiple of a half-wave.
    pub phase_margin: f64,
}

/// A thru/line pair needs more phase separation than this, beyond its estimated
/// rounding error, to establish the wave basis.
pub const MIN_PHASE_MARGIN: f64 = 1e-7;

/// Why the inputs or one calibration frequency could not be used.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum TrlError {
    /// A measurement is not a two-port.
    PortCount { actual: usize },
    /// All measurements must use the calibration frequency axis exactly.
    FrequencyGrid,
    /// At least one line is required in addition to the thru.
    MissingLine,
    /// A length is negative or non-finite, or the velocity estimate is not positive and finite.
    Geometry,
    /// A phase estimate is missing or non-finite.
    PhaseEstimate,
    /// The reflect estimate must be finite and nonzero and the impedance positive and finite.
    Reference,
    /// A line measurement (including the thru) has unusable transmission.
    Transmission { sample: usize },
    /// No thru/line pair exceeds [`MIN_PHASE_MARGIN`] by more than its
    /// estimated rounding error.
    LinePhase { sample: usize },
    /// The phase hint is equidistant from the two wave directions for every usable pair.
    Direction { sample: usize },
    /// The reflect measurement or its root choice is indeterminate.
    Reflect { sample: usize },
    /// A wave transform is singular or outside the finite floating-point range.
    WaveTransform { sample: usize },
    /// A network could not be renormalized or constructed.
    Network(NetworkError),
}

impl fmt::Display for TrlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PortCount { actual } => write!(f, "TRL needs two ports, found {actual}"),
            Self::FrequencyGrid => write!(f, "frequency axis differs from the calibration axis"),
            Self::MissingLine => write!(f, "TRL needs a line in addition to the thru"),
            Self::Geometry => write!(f, "invalid line length or phase velocity"),
            Self::PhaseEstimate => {
                write!(f, "supply a finite line phase estimate at each frequency")
            }
            Self::Reference => write!(f, "invalid reflection estimate or line impedance"),
            Self::Transmission { sample } => {
                write!(f, "unusable transmission standard at sample {sample}")
            }
            Self::LinePhase { sample } => write!(
                f,
                "insufficient thru/line phase separation at sample {sample}"
            ),
            Self::Direction { sample } => write!(f, "ambiguous line direction at sample {sample}"),
            Self::Reflect { sample } => write!(f, "indeterminate reflect at sample {sample}"),
            Self::WaveTransform { sample } => write!(
                f,
                "singular or non-finite wave transform at sample {sample}"
            ),
            Self::Network(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for TrlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Network(err) => Some(err),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
struct ErrorBoxes {
    left_inverse: Matrix,
    right: Matrix,
    report: TrlSample,
}

/// Reusable fixture removal on the calibration frequency axis.
#[derive(Clone, Debug)]
pub struct TrlCalibration {
    frequencies: Vec<f64>,
    instrument_references: [f64; 2],
    line_impedance: f64,
    boxes: Vec<ErrorBoxes>,
}

fn measurement<'a>(
    net: &'a Network,
    axis: &[f64],
    references: &[f64],
) -> Result<Cow<'a, Network>, TrlError> {
    if net.port_count() != 2 {
        return Err(TrlError::PortCount {
            actual: net.port_count(),
        });
    }
    if net.frequencies() != axis {
        return Err(TrlError::FrequencyGrid);
    }
    if net.reference_impedances() == references {
        Ok(Cow::Borrowed(net))
    } else {
        net.renormalize(references)
            .map(Cow::Owned)
            .map_err(TrlError::Network)
    }
}

// Each reflection is a one-port measurement. Drop the transmission entries
// first, so that a change of reference impedance cannot couple them into it.
fn reflections(net: &Network, axis: &[f64], references: &[f64]) -> Result<Network, TrlError> {
    if net.port_count() != 2 {
        return Err(TrlError::PortCount {
            actual: net.port_count(),
        });
    }
    let diagonal = net
        .matrices()
        .iter()
        .map(|s| {
            let mut s = s.clone();
            s[(0, 1)] = Complex64::ZERO;
            s[(1, 0)] = Complex64::ZERO;
            s
        })
        .collect();
    let diagonal = Network::new(
        net.frequencies().to_vec(),
        net.reference_impedances().to_vec(),
        diagonal,
    )
    .map_err(TrlError::Network)?;
    measurement(&diagonal, axis, references).map(Cow::into_owned)
}

impl TrlCalibration {
    /// Solves TRL with one line, or multiline TRL with several. The thru can
    /// have any known non-negative length. Every standard uses the same line
    /// cross section. `velocity_estimate` (m/s) supplies an approximate β at
    /// each frequency for the branch choice described in the [module](self).
    pub fn solve(
        thru: Line<'_>,
        reflect: &Network,
        lines: &[Line<'_>],
        velocity_estimate: f64,
        reference: TrlReference,
    ) -> Result<Self, TrlError> {
        if !(velocity_estimate.is_finite() && velocity_estimate > 0.0) {
            return Err(TrlError::Geometry);
        }
        Self::build(thru, reflect, lines, reference, true, |i| {
            TAU * (thru.measured.frequencies()[i] / velocity_estimate)
        })
    }

    /// Solves single-line TRL with a flush thru and no physical length.
    /// `phase_estimate` gives the approximate one-way phase delay in radians
    /// at each frequency (positive for an ordinary short delay line). Each
    /// value picks the closer of the forward and reverse roots on the unit
    /// circle. Only the electrical length is identifiable.
    pub fn unknown_line(
        thru: &Network,
        reflect: &Network,
        line: &Network,
        phase_estimate: &[f64],
        reference: TrlReference,
    ) -> Result<Self, TrlError> {
        if phase_estimate.len() != thru.sample_count()
            || !phase_estimate.iter().all(|x| x.is_finite())
        {
            return Err(TrlError::PhaseEstimate);
        }
        // One unit of length is the entire line, so β per unit is its phase delay.
        Self::build(
            Line {
                measured: thru,
                length_m: 0.0,
            },
            reflect,
            &[Line {
                measured: line,
                length_m: 1.0,
            }],
            reference,
            false,
            |i| phase_estimate[i],
        )
    }

    fn build(
        thru: Line<'_>,
        reflect: &Network,
        lines: &[Line<'_>],
        reference: TrlReference,
        lengths_known: bool,
        beta_estimate: impl Fn(usize) -> f64,
    ) -> Result<Self, TrlError> {
        if lines.is_empty() {
            return Err(TrlError::MissingLine);
        }
        if !reference.reflect_estimate.is_finite()
            || reference.reflect_estimate == Complex64::ZERO
            || !reference.line_impedance.is_finite()
            || reference.line_impedance <= 0.0
        {
            return Err(TrlError::Reference);
        }
        let axis = thru.measured.frequencies();
        let refs = thru.measured.reference_impedances();
        let mut lengths = Vec::with_capacity(lines.len() + 1);
        let mut standards = Vec::with_capacity(lines.len() + 1);
        for line in std::iter::once(&thru).chain(lines) {
            if !line.length_m.is_finite() || line.length_m < 0.0 {
                return Err(TrlError::Geometry);
            }
            lengths.push(line.length_m);
            standards.push(measurement(line.measured, axis, refs)?);
        }
        let reflect = reflections(reflect, axis, refs)?;
        let mut boxes = Vec::with_capacity(axis.len());
        for (sample, refl) in reflect.matrices().iter().enumerate() {
            let measured = standards
                .iter()
                .map(|net| {
                    let s = &net.matrices()[sample];
                    if s[(0, 1)] == Complex64::ZERO {
                        return Err(TrlError::Transmission { sample });
                    }
                    s_to_t(s)
                        .map(|t| t.fixed_view::<2, 2>(0, 0).into_owned())
                        .map_err(|_| TrlError::Transmission { sample })
                })
                .collect::<Result<Vec<_>, _>>()?;
            // det T = S12/S21, free of the cancellation in the matrix entries.
            let determinants: Vec<_> = standards
                .iter()
                .map(|net| {
                    let s = &net.matrices()[sample];
                    s[(0, 1)] / s[(1, 0)]
                })
                .collect();
            let (gamma, phase_margin) = propagation(
                &measured,
                &determinants,
                &lengths,
                beta_estimate(sample),
                sample,
            )?;
            let (forward, reverse) =
                fit_lines(&measured, &lengths, gamma).ok_or(TrlError::WaveTransform { sample })?;
            let thru_zero = forward + reverse;
            let projector =
                forward * inverse(thru_zero).ok_or(TrlError::WaveTransform { sample })?;
            let [a, b] = eigenvalues(&projector, projector.determinant());
            let roots = if a.re >= b.re { [a, b] } else { [b, a] };
            let basis = eigenbasis(&projector, roots).ok_or(TrlError::WaveTransform { sample })?;
            let (left_inverse, right) =
                scale_reflect(basis, thru_zero, refl, reference.reflect_estimate)
                    .ok_or(TrlError::Reflect { sample })?;
            boxes.push(ErrorBoxes {
                left_inverse,
                right,
                report: TrlSample {
                    gamma: lengths_known.then_some(gamma),
                    phase_margin,
                },
            });
        }
        Ok(Self {
            frequencies: axis.to_vec(),
            instrument_references: [refs[0], refs[1]],
            line_impedance: reference.line_impedance,
            boxes,
        })
    }

    /// Frequencies in hertz, in measurement order.
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }

    /// Propagation and conditioning at one zero-based index. Returns `None`
    /// for an index outside the calibration axis.
    pub fn sample(&self, index: usize) -> Option<TrlSample> {
        self.boxes.get(index).map(|b| b.report)
    }

    /// Removes both fixtures. Incoming and outgoing DUT waves are constructed
    /// for two independent external excitations, so a DUT can have zero S21
    /// or S12. The returned references are the supplied line impedance.
    pub fn deembed(&self, measured: &Network) -> Result<Network, TrlError> {
        let measured = measurement(measured, &self.frequencies, &self.instrument_references)?;
        let mut result = Vec::with_capacity(self.boxes.len());
        for (sample, (s, boxes)) in measured.matrices().iter().zip(&self.boxes).enumerate() {
            let left = boxes.left_inverse
                * Matrix::new(s[(0, 0)], s[(0, 1)], Complex64::ONE, Complex64::ZERO);
            let right =
                boxes.right * Matrix::new(Complex64::ZERO, Complex64::ONE, s[(1, 0)], s[(1, 1)]);
            let incident = Matrix::from_rows(&[left.row(1), right.row(0)]);
            let outgoing = Matrix::from_rows(&[left.row(0), right.row(1)]);
            let dut = outgoing * inverse(incident).ok_or(TrlError::WaveTransform { sample })?;
            result.push(ComplexMatrix::from_column_slice(2, 2, dut.as_slice()));
        }
        Network::new(
            self.frequencies.clone(),
            vec![self.line_impedance; 2],
            result,
        )
        .map_err(TrlError::Network)
    }
}

// Scale before taking the determinant. Reject a result dominated by rounding.
fn inverse(matrix: Matrix) -> Option<Matrix> {
    let scale = matrix.iter().map(|v| v.norm()).fold(0.0, f64::max);
    if !scale.is_finite() || scale == 0.0 {
        return None;
    }
    let scaled = matrix.unscale(scale);
    if scaled.determinant().norm() <= 8.0 * f64::EPSILON {
        return None;
    }
    let inv = scaled.try_inverse()?.unscale(scale);
    inv.iter().all(|v| v.is_finite()).then_some(inv)
}

fn eigenvalues(m: &Matrix, determinant: Complex64) -> [Complex64; 2] {
    // The traceless part preserves the small gap near a scalar matrix.
    let center = (m[(0, 0)] + m[(1, 1)]) * 0.5;
    let half_diff = (m[(0, 0)] - m[(1, 1)]) * 0.5;
    let gap = (half_diff * half_diff + m[(0, 1)] * m[(1, 0)]).sqrt();
    // At high attenuation one root can be much smaller than the other.
    // Recover it from the product to avoid subtracting nearly equal terms.
    let (plus, minus) = (center + gap, center - gap);
    let larger = if plus.norm() >= minus.norm() {
        plus
    } else {
        minus
    };
    if larger == Complex64::ZERO {
        [plus, minus]
    } else {
        [larger, determinant / larger]
    }
}

fn eigenbasis(m: &Matrix, [forward, reverse]: [Complex64; 2]) -> Option<Matrix> {
    // Each column of the matrix minus λ_other I lies on the desired eigendirection.
    let direction = |other| {
        let shifted: Matrix = m - Matrix::identity() * other;
        let a = shifted.column(0);
        let b = shifted.column(1);
        let column = if a.norm() >= b.norm() { a } else { b };
        let v = column.unscale(column.norm());
        v.iter().all(|z| z.is_finite()).then_some(v)
    };
    Some(Matrix::from_columns(&[
        direction(reverse)?,
        direction(forward)?,
    ]))
}

fn log_near(value: Complex64, phase: f64) -> Complex64 {
    let arg = value.arg();
    Complex64::new(value.norm().ln(), arg + TAU * ((phase - arg) / TAU).round())
}

// Rounding allowance, in units of machine epsilon, for each entry of the
// measured transfer matrices and of their ratio.
const ROUNDING: f64 = 16.0 * f64::EPSILON;

// First-order bound on the rounding error of |sin(Δarg/2)| for the eigenvalues
// of `ratio = line · thru⁻¹`. Weak or mismatched fixtures make the transfer
// matrices ill-conditioned, which can separate the phases of an exact
// half-wave by far more than MIN_PHASE_MARGIN.
fn phase_uncertainty(
    line: &Matrix,
    thru: &Matrix,
    thru_inv: &Matrix,
    ratio: &Matrix,
    roots: [Complex64; 2],
) -> Option<f64> {
    let magnitude = |m: &Matrix| m.map(|v| v.norm());
    let error = (magnitude(line) + magnitude(ratio) * magnitude(thru)) * magnitude(thru_inv);
    let basis = eigenbasis(ratio, roots)?;
    let left = magnitude(&inverse(basis)?);
    let first_order = left * error * magnitude(&basis);
    let relative = first_order[(0, 0)] / roots[0].norm() + first_order[(1, 1)] / roots[1].norm();
    Some(ROUNDING * relative * 0.5)
}

fn propagation(
    measured: &[Matrix],
    determinants: &[Complex64],
    lengths: &[f64],
    beta: f64,
    sample: usize,
) -> Result<(Complex64, f64), TrlError> {
    let thru_inv = inverse(measured[0]).ok_or(TrlError::Transmission { sample })?;
    let mut margin = MIN_PHASE_MARGIN;
    let mut best = None;
    let mut failure = TrlError::LinePhase { sample };
    for ((line, &det), &length) in measured[1..]
        .iter()
        .zip(&determinants[1..])
        .zip(&lengths[1..])
    {
        let delta = length - lengths[0];
        if delta == 0.0 {
            continue;
        }
        let ratio = line * thru_inv;
        let [a, b] = eigenvalues(&ratio, det / determinants[0]);
        if !a.is_finite() || !b.is_finite() || a == Complex64::ZERO || b == Complex64::ZERO {
            return Err(TrlError::Transmission { sample });
        }
        let separation = ((a.arg() - b.arg()) * 0.5).sin().abs();
        let resolved = separation > margin
            && phase_uncertainty(line, &measured[0], &thru_inv, &ratio, [a, b])
                .is_some_and(|error| separation - error > MIN_PHASE_MARGIN);
        if resolved {
            let phase = -beta * delta;
            if !phase.is_finite() {
                return Err(TrlError::PhaseEstimate);
            }
            let preference = (a.arg() - phase).cos() - (b.arg() - phase).cos();
            if preference.abs() <= 32.0 * f64::EPSILON {
                failure = TrlError::Direction { sample };
                continue;
            }
            let roots = if preference > 0.0 { [a, b] } else { [b, a] };
            best = Some((ratio, roots));
            margin = separation;
        }
    }
    let (ratio, roots) = best.ok_or(failure)?;
    let basis = eigenbasis(&ratio, roots).ok_or(TrlError::WaveTransform { sample })?;
    let basis_inv = inverse(basis).ok_or(TrlError::WaveTransform { sample })?;
    // With equal independent per-line log errors, subtracting the mean length
    // gives the least-squares slope even though every ratio shares the thru.
    let mean_delta = lengths.iter().map(|l| l - lengths[0]).sum::<f64>() / lengths.len() as f64;
    let mut sum = Complex64::ZERO;
    let mut variance = 0.0;
    for ((line, &det), &length) in measured.iter().zip(determinants).zip(lengths) {
        let delta = length - lengths[0];
        let waves = basis_inv * (line * thru_inv) * basis;
        // Cancellation can destroy the decaying wave of an attenuated line.
        // Recover the smaller entry from the determinant and the larger one.
        let (mut forward, mut reverse) = (waves[(0, 0)], waves[(1, 1)]);
        let product = det / determinants[0] + waves[(0, 1)] * waves[(1, 0)];
        if forward.norm() >= reverse.norm() {
            reverse = product / forward;
        } else {
            forward = product / reverse;
        }
        let log = (log_near(reverse, beta * delta) - log_near(forward, -beta * delta)) * 0.5;
        sum += log * (delta - mean_delta);
        variance += (delta - mean_delta).powi(2);
    }
    let gamma = sum / variance;
    if gamma.is_finite() {
        Ok((gamma, margin))
    } else {
        Err(TrlError::WaveTransform { sample })
    }
}

// Weighted least squares with two complex columns. Orthogonalizing q against
// p avoids taking the difference of two nearly equal Gram determinants.
fn fit_lines(measured: &[Matrix], lengths: &[f64], gamma: Complex64) -> Option<(Matrix, Matrix)> {
    let mut rows = Vec::with_capacity(lengths.len());
    let mut p_norm_sq = 0.0;
    let mut p_dot_q = Complex64::ZERO;
    let mut p_dot_data = Matrix::zeros();
    for (&length, h) in lengths.iter().zip(measured) {
        let p = (-gamma * length).exp();
        let q = (gamma * length).exp();
        let weight = 1.0 / p.norm().hypot(q.norm());
        let (p, q) = (p * weight, q * weight);
        p_norm_sq += p.norm_sqr();
        p_dot_q += p.conj() * q;
        let h = h.scale(weight);
        p_dot_data += h * p.conj();
        rows.push((p, q, h));
    }
    let projection = p_dot_q / p_norm_sq;
    let along_p = p_dot_data.unscale(p_norm_sq);
    let mut residual_norm_sq = 0.0;
    let mut residual_h = Matrix::zeros();
    for (p, q, h) in rows {
        let residual = q - p * projection;
        residual_norm_sq += residual.norm_sqr();
        residual_h += (h - along_p * p) * residual.conj();
    }
    // Each weighted row has unit norm. Reject a numerically rank-one design.
    if residual_norm_sq <= (8.0 * f64::EPSILON).powi(2) * lengths.len() as f64 {
        return None;
    }
    let reverse = residual_h.unscale(residual_norm_sq);
    let forward = along_p - reverse * projection;
    forward
        .iter()
        .chain(reverse.iter())
        .all(|x| x.is_finite())
        .then_some((forward, reverse))
}

fn scale_reflect(
    basis: Matrix,
    thru_zero: Matrix,
    refl: &ComplexMatrix,
    hint: Complex64,
) -> Option<(Matrix, Matrix)> {
    let mut left_inverse = inverse(basis)?;
    let mut right = left_inverse * thru_zero;
    let left_waves = left_inverse * Vector2::new(refl[(0, 0)], Complex64::ONE);
    let right_waves = right * Vector2::new(Complex64::ONE, refl[(1, 1)]);
    // One unknown scales the first column of A and inversely scales the first
    // row of B. The apparent left and right reflections are kΓ and Γ/k.
    let x = left_waves[0] / left_waves[1];
    let y = right_waves[1] / right_waves[0];
    let mut reflect = x.sqrt() * y.sqrt();
    let alignment = (reflect.arg() - hint.arg()).cos();
    if reflect.norm() <= 32.0 * f64::EPSILON || alignment.abs() <= 32.0 * f64::EPSILON {
        return None;
    }
    if alignment < 0.0 {
        reflect = -reflect;
    }
    let inv_scale = reflect / x;
    if !inv_scale.is_finite() || inv_scale == Complex64::ZERO {
        return None;
    }
    left_inverse.row_mut(0).mul_assign(inv_scale);
    right.row_mut(0).mul_assign(inv_scale);
    left_inverse
        .iter()
        .chain(right.iter())
        .all(|x| x.is_finite())
        .then_some((left_inverse, right))
}
