//! N-port network model with exact S ↔ Z ↔ Y conversion and reference
//! renormalization for real per-port reference impedances.
//!
//! A [`Network`] is a sequence of frequency samples that share one reference
//! impedance per port, one scattering matrix per sample. [`ZParameters`] and
//! [`YParameters`] hold the impedance and admittance matrices of the same
//! network on the same frequency axis.
//!
//! # Wave convention
//!
//! Port `i` (0-based) is described by its terminal voltage `V_i` and the current
//! `I_i` flowing *into* the network; for the usual common-node N-port, `V_i` is
//! the voltage of terminal `i` against that node. For a real, positive
//! reference impedance `Z0_i` the incident and reflected waves are
//!
//! ```text
//! a_i = (V_i + Z0_i·I_i) / (2·√Z0_i)        b_i = (V_i − Z0_i·I_i) / (2·√Z0_i)
//! ```
//!
//! These are Kurokawa's power waves; the pseudo-waves of Marks and Williams
//! reduce to the same definition for a real reference. `|a_i|²` is the power of
//! the incident wave and `|b_i|²` that of the reflected wave in watts for RMS
//! phasors (half as much for peak phasors), and `|a_i|² − |b_i|²` is the power
//! entering the network through port `i`.
//!
//! # Matrix indexing
//!
//! `b = S·a`. Entry `(i, j)` is the wave leaving port `i` in response to a unit
//! wave entering port `j` while every other port is matched: rows are response
//! ports, columns are excitation ports. `S[(0, 0)]` is `S11`, `S[(1, 0)]` is
//! `S21` and `S[(0, 1)]` is `S12`, the Touchstone naming. `V = Z·I` and
//! `I = Y·V` use the same indexing. Every matrix is square with `N ≥ 1` rows and
//! is stored as [`ComplexMatrix`], nalgebra's column-major `DMatrix`. Because
//! the references are real, a reciprocal network (symmetric `Z`) keeps a
//! symmetric `S` even when the references differ from port to port; `S12 ≠ S21`
//! needs a non-reciprocal network.
//!
//! # Units
//!
//! Frequencies are hertz, reference impedances and impedance matrices ohms,
//! admittance matrices siemens.
//!
//! # Validation
//!
//! Every constructor checks its input and returns a [`NetworkError`] naming
//! the first offender: the frequency and matrix sample counts must agree and
//! be non-empty, frequencies finite and non-negative, matrices square with at
//! least one port and one shape for every sample, every entry finite, and one
//! finite, strictly positive reference per port. A conversion applies the
//! reference rules to the references it is given.
//!
//! # Conversions and their domain
//!
//! With `F = diag(√Z0_i)` and the normalized matrices `Ẑ = F⁻¹·Z·F⁻¹` and
//! `Ỹ = F·Y·F` (Pozar §4.2–4.3, Kurokawa, Marks and Williams):
//!
//! ```text
//! Ẑ = (I + S)·(I − S)⁻¹        S = (Ẑ − I)·(Ẑ + I)⁻¹
//! Ỹ = (I − S)·(I + S)⁻¹        S = (I − Ỹ)·(Ỹ + I)⁻¹
//! Y = Z⁻¹                      Z = Y⁻¹
//! ```
//!
//! The formulas are exact for real positive references, any `N ≥ 1`, and
//! references that differ from port to port. Each needs the inverse of a matrix
//! that a network can make singular at some frequency:
//!
//! * `I − S` singular means an excitation with `a = b`, hence `I = 0`: an
//!   open-circuit mode, for example `S = 1` for a one-port. `Z` does not exist
//!   there; `Y` may.
//! * `I + S` singular means `a = −b`, hence `V = 0`: a short-circuit mode, for
//!   example `S = −1`. `Y` does not exist there; `Z` may.
//! * `Z + diag(Z0)` singular, equivalently `Ẑ + I`, means `S` does not exist
//!   for those references; likewise `Y + diag(1/Z0)`, equivalently `Ỹ + I`.
//! * `Z` or `Y` singular denies the other one.
//!
//! Ordinarily each matrix quotient is evaluated by a transposed linear solve.
//! Its equations are equilibrated by powers of two before LU factorization
//! with partial pivoting. A pivot at or below `N·ε·max|entry|` of that scaled
//! matrix counts as singular (`ε` is machine epsilon). Renormalization with
//! large reference ratios, conversions involving extreme normalized entries,
//! and Z/Y inversion with widely separated components use a more expensive
//! exact rational solve to retain terms that could disappear during scaling
//! or cancellation.
//! In that solve only a zero pivot counts as singular. A singular inversion is
//! reported as [`NetworkError::Singular`], a result outside the finite `f64`
//! range as [`NetworkError::NonFiniteResult`]. No conversion panics or returns
//! non-finite data.
//!
//! Renormalization re-expresses `S` for new references `Z0′` of the *same*
//! network, i.e. the same `V` and `I`, so the same `Z`. Eliminating `Z` between
//! the two scattering descriptions gives the closed form used here (Frickey):
//!
//! ```text
//! S′ = G·(A·S + B)·(B·S + A)⁻¹·G⁻¹
//! r = Z0′/Z0 per port,  A = diag((1 + r)/2),  B = diag((1 − r)/2),  G = diag(1/√r)
//! ```
//!
//! It needs `B·S + A` nonsingular, the same condition as `Ẑ′ + I` wherever `Z`
//! exists, and stays defined where `Z` does not: an open (`S = I`) renormalizes
//! to `S′ = I`.
//!
//! # References
//!
//! * D. M. Pozar, *Microwave Engineering*, 4th ed. Wiley, 2012, §4.1–4.3.
//! * K. Kurokawa, "Power waves and the scattering matrix," *IEEE Trans.
//!   Microw. Theory Techn.*, vol. 13, no. 2, pp. 194–202, 1965.
//! * R. B. Marks and D. F. Williams, "A general waveguide circuit theory,"
//!   *J. Res. Natl. Inst. Stand. Technol.*, vol. 97, no. 5, pp. 533–562, 1992.
//! * D. A. Frickey, "Conversions between S, Z, Y, h, ABCD, and T parameters
//!   which are valid for complex source impedances," *IEEE Trans. Microw. Theory
//!   Techn.*, vol. 42, no. 2, pp. 205–211, 1994. Only the real-reference case is
//!   implemented.

use std::fmt;

use libm::{frexp, scalbn};
pub use nalgebra::Complex;
use nalgebra::DMatrix;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

/// A dense complex matrix, nalgebra's column-major `DMatrix<Complex<f64>>`.
pub type ComplexMatrix = DMatrix<Complex<f64>>;

const ZERO: Complex<f64> = Complex::new(0.0, 0.0);

/// The conversion whose linear solve failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConversionStep {
    /// Scattering to impedance parameters; inverts `I − S`.
    ScatteringToImpedance,
    /// Scattering to admittance parameters; inverts `I + S`.
    ScatteringToAdmittance,
    /// Impedance to scattering parameters; inverts `Ẑ + I`.
    ImpedanceToScattering,
    /// Admittance to scattering parameters; inverts `Ỹ + I`.
    AdmittanceToScattering,
    /// Impedance to admittance parameters; inverts `Z`.
    ImpedanceToAdmittance,
    /// Admittance to impedance parameters; inverts `Y`.
    AdmittanceToImpedance,
    /// Renormalization to new references; inverts `B·S + A`.
    Renormalization,
}

impl ConversionStep {
    fn description(self) -> &'static str {
        match self {
            Self::ScatteringToImpedance => "S → Z conversion",
            Self::ScatteringToAdmittance => "S → Y conversion",
            Self::ImpedanceToScattering => "Z → S conversion",
            Self::AdmittanceToScattering => "Y → S conversion",
            Self::ImpedanceToAdmittance => "Z → Y conversion",
            Self::AdmittanceToImpedance => "Y → Z conversion",
            Self::Renormalization => "reference renormalization",
        }
    }

    fn inverted_matrix(self) -> &'static str {
        match self {
            Self::ScatteringToImpedance => "I − S",
            Self::ScatteringToAdmittance => "I + S",
            Self::ImpedanceToScattering => "Ẑ + I",
            Self::AdmittanceToScattering => "Ỹ + I",
            Self::ImpedanceToAdmittance => "Z",
            Self::AdmittanceToImpedance => "Y",
            Self::Renormalization => "B·S + A",
        }
    }
}

/// Everything that can go wrong while building or converting a network.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum NetworkError {
    /// A network needs at least one port; a matrix without rows was supplied.
    NoPorts,
    /// A network has no frequency samples.
    NoSamples,
    /// The frequency and matrix sample counts differ.
    SampleCount {
        /// Number of frequencies.
        frequencies: usize,
        /// Number of matrices.
        matrices: usize,
    },
    /// A frequency is not a finite, non-negative number of hertz.
    FrequencyValue {
        /// 0-based index of the offending sample.
        sample: usize,
        /// The offending value.
        value: f64,
    },
    /// The number of reference impedances differs from the number of ports.
    ReferenceCount {
        /// One per port.
        expected: usize,
        /// How many were supplied.
        actual: usize,
    },
    /// A reference impedance is not a finite, strictly positive real number.
    ReferenceValue {
        /// 0-based index of the offending port.
        port: usize,
        /// The offending value in ohms.
        value: f64,
    },
    /// A matrix is not square with the port count on both sides.
    MatrixShape {
        /// 0-based index of the offending sample, if the data is sampled.
        sample: Option<usize>,
        /// Rows and columns the matrix should have.
        expected: usize,
        /// Rows the matrix has.
        rows: usize,
        /// Columns the matrix has.
        columns: usize,
    },
    /// A matrix entry is not finite.
    MatrixValue {
        /// 0-based index of the offending sample, if the data is sampled.
        sample: Option<usize>,
        /// Row of the offending entry.
        row: usize,
        /// Column of the offending entry.
        column: usize,
    },
    /// A conversion needs the inverse of a singular matrix.
    Singular {
        /// The failing conversion.
        step: ConversionStep,
        /// 0-based index of the offending sample, if the data is sampled.
        sample: Option<usize>,
    },
    /// A conversion produced a value outside the finite `f64` range.
    NonFiniteResult {
        /// The failing conversion.
        step: ConversionStep,
        /// 0-based index of the offending sample, if the data is sampled.
        sample: Option<usize>,
    },
}

impl NetworkError {
    fn at_sample(self, sample: usize) -> Self {
        match self {
            Self::Singular { step, .. } => Self::Singular {
                step,
                sample: Some(sample),
            },
            Self::NonFiniteResult { step, .. } => Self::NonFiniteResult {
                step,
                sample: Some(sample),
            },
            other => other,
        }
    }
}

fn count(value: usize, singular: &str, plural: &str) -> String {
    if value == 1 {
        format!("{value} {singular}")
    } else {
        format!("{value} {plural}")
    }
}

fn at_sample(sample: Option<usize>) -> String {
    match sample {
        Some(sample) => format!(" at frequency sample {sample}"),
        None => String::new(),
    }
}

impl fmt::Display for NetworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoPorts => write!(f, "a network needs at least one port"),
            Self::NoSamples => write!(f, "a network needs at least one frequency sample"),
            Self::SampleCount { frequencies, matrices } => write!(
                f,
                "frequency and matrix sample counts differ: {}, {}",
                count(*frequencies, "frequency", "frequencies"),
                count(*matrices, "matrix", "matrices")
            ),
            Self::FrequencyValue { sample, value } => write!(
                f,
                "frequency sample {sample} is not a finite non-negative number of hertz: {value}"
            ),
            Self::ReferenceCount { expected, actual } => write!(
                f,
                "expected {}, one per port, but received {actual}",
                count(*expected, "reference impedance", "reference impedances")
            ),
            Self::ReferenceValue { port, value } => write!(
                f,
                "reference impedance of port {port} is not a finite positive real number of ohms: {value}"
            ),
            Self::MatrixShape { sample, expected, rows, columns } => write!(
                f,
                "matrix{} has shape {rows}x{columns}, expected {expected}x{expected}",
                at_sample(*sample)
            ),
            Self::MatrixValue { sample, row, column } => write!(
                f,
                "entry ({row}, {column}) of the matrix{} is not finite",
                at_sample(*sample)
            ),
            Self::Singular { step, sample } => write!(
                f,
                "{} needs the inverse of a singular matrix ({}){}",
                step.description(),
                step.inverted_matrix(),
                at_sample(*sample)
            ),
            Self::NonFiniteResult { step, sample } => write!(
                f,
                "{} produced a value outside the finite f64 range{}",
                step.description(),
                at_sample(*sample)
            ),
        }
    }
}

impl std::error::Error for NetworkError {}

#[derive(Debug, Clone, PartialEq)]
struct Samples {
    frequencies: Vec<f64>,
    matrices: Vec<ComplexMatrix>,
}

impl Samples {
    fn new(frequencies: Vec<f64>, matrices: Vec<ComplexMatrix>) -> Result<Self, NetworkError> {
        if frequencies.len() != matrices.len() {
            return Err(NetworkError::SampleCount {
                frequencies: frequencies.len(),
                matrices: matrices.len(),
            });
        }
        if matrices.is_empty() {
            return Err(NetworkError::NoSamples);
        }
        let ports = matrices[0].nrows();
        if ports == 0 {
            return Err(NetworkError::NoPorts);
        }
        for (sample, (frequency, matrix)) in frequencies.iter().zip(&matrices).enumerate() {
            if !frequency.is_finite() || *frequency < 0.0 {
                return Err(NetworkError::FrequencyValue {
                    sample,
                    value: *frequency,
                });
            }
            if matrix.nrows() != ports || matrix.ncols() != ports {
                return Err(NetworkError::MatrixShape {
                    sample: Some(sample),
                    expected: ports,
                    rows: matrix.nrows(),
                    columns: matrix.ncols(),
                });
            }
            if let Some((row, column)) = first_non_finite(matrix) {
                return Err(NetworkError::MatrixValue {
                    sample: Some(sample),
                    row,
                    column,
                });
            }
        }
        Ok(Self {
            frequencies,
            matrices,
        })
    }

    fn convert(
        &self,
        conversion: impl Fn(&ComplexMatrix, usize) -> Result<ComplexMatrix, NetworkError>,
    ) -> Result<Self, NetworkError> {
        let matrices = self
            .matrices
            .iter()
            .enumerate()
            .map(|(sample, matrix)| conversion(matrix, sample))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            frequencies: self.frequencies.clone(),
            matrices,
        })
    }
}

macro_rules! sampled_accessors {
    ($type:ty) => {
        impl $type {
            /// Number of ports `N`.
            pub fn port_count(&self) -> usize {
                self.samples.matrices[0].nrows()
            }

            /// Number of frequency samples.
            pub fn sample_count(&self) -> usize {
                self.samples.matrices.len()
            }

            /// Sample frequencies in hertz.
            pub fn frequencies(&self) -> &[f64] {
                &self.samples.frequencies
            }

            /// The matrices, one per frequency sample in [`Self::frequencies`] order.
            pub fn matrices(&self) -> &[ComplexMatrix] {
                &self.samples.matrices
            }

            /// The matrix of frequency sample `sample`, or `None` if out of range.
            pub fn matrix(&self, sample: usize) -> Option<&ComplexMatrix> {
                self.samples.matrices.get(sample)
            }
        }
    };
}

/// Scattering parameters of an N-port at each frequency sample, relative to
/// [`Self::reference_impedances`]. Invariants are enforced by [`Self::new`]:
/// finite non-negative frequencies, positive finite references, and finite
/// square matrices of matching shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Network {
    samples: Samples,
    references: Vec<f64>,
}

/// Impedance (Z) parameters of an N-port in ohms at each frequency sample,
/// `V = Z·I`. Invariants are those of [`Network`] minus the references.
#[derive(Debug, Clone, PartialEq)]
pub struct ZParameters {
    samples: Samples,
}

/// Admittance (Y) parameters of an N-port in siemens at each frequency sample,
/// `I = Y·V`. Invariants are those of [`Network`] minus the references.
#[derive(Debug, Clone, PartialEq)]
pub struct YParameters {
    samples: Samples,
}

sampled_accessors!(Network);
sampled_accessors!(ZParameters);
sampled_accessors!(YParameters);

fn validate_references(references: &[f64], ports: usize) -> Result<(), NetworkError> {
    if references.len() != ports {
        return Err(NetworkError::ReferenceCount {
            expected: ports,
            actual: references.len(),
        });
    }
    for (port, value) in references.iter().enumerate() {
        if !value.is_finite() || *value <= 0.0 {
            return Err(NetworkError::ReferenceValue {
                port,
                value: *value,
            });
        }
    }
    Ok(())
}

fn validate_matrix(matrix: &ComplexMatrix) -> Result<usize, NetworkError> {
    let ports = matrix.nrows();
    if ports == 0 {
        return Err(NetworkError::NoPorts);
    }
    if matrix.ncols() != ports {
        return Err(NetworkError::MatrixShape {
            sample: None,
            expected: ports,
            rows: ports,
            columns: matrix.ncols(),
        });
    }
    if let Some((row, column)) = first_non_finite(matrix) {
        return Err(NetworkError::MatrixValue {
            sample: None,
            row,
            column,
        });
    }
    Ok(ports)
}

fn first_non_finite(matrix: &ComplexMatrix) -> Option<(usize, usize)> {
    (0..matrix.nrows())
        .flat_map(|row| (0..matrix.ncols()).map(move |column| (row, column)))
        .find(|&(row, column)| !matrix[(row, column)].is_finite())
}

/// Return √(a·b) as a significand and a binary exponent. Keeping the
/// exponent separate retains precision even for subnormal reference units.
fn geometric_mean(a: f64, b: f64) -> (f64, i32) {
    if a == b {
        return frexp(a);
    }
    let (x, xe) = frexp(a.sqrt());
    let (y, ye) = frexp(b.sqrt());
    (x * y, xe + ye)
}

/// Multiply by a power of two without having to represent that power itself.
fn scale_pow2(value: Complex<f64>, exponent: i32) -> Complex<f64> {
    Complex::new(scalbn(value.re, exponent), scalbn(value.im, exponent))
}

fn max_component(value: Complex<f64>) -> f64 {
    value.re.abs().max(value.im.abs())
}

/// Solve X·D = N as Dᵀ·Xᵀ = Nᵀ. Equilibrate each equation by a power of
/// two, then scale each right-hand side independently. This keeps the LU
/// pivots and complex divisions in ordinary units even for subnormal inputs.
/// Restore the RHS exponent together with the conversion's output units.
fn right_solve(
    mut numerator: ComplexMatrix,
    mut denominator: ComplexMatrix,
    step: ConversionStep,
    restore: impl Fn(usize, usize, Complex<f64>, i32) -> Complex<f64>,
) -> Result<ComplexMatrix, NetworkError> {
    let ports = denominator.nrows();
    let mut column_exponents = Vec::with_capacity(ports);
    for mut column in denominator.column_iter_mut() {
        let peak = column.iter().map(|&v| max_component(v)).fold(0.0, f64::max);
        if peak == 0.0 {
            return Err(NetworkError::Singular { step, sample: None });
        }
        let (_, exponent) = frexp(peak);
        column.apply(|v| *v = scale_pow2(*v, -exponent));
        column_exponents.push(exponent);
    }
    let mut rhs_exponents = Vec::with_capacity(ports);
    for mut row in numerator.row_iter_mut() {
        let exponent = row
            .iter()
            .zip(&column_exponents)
            .filter(|(v, _)| **v != ZERO)
            .map(|(&v, &e)| frexp(max_component(v)).1 - e)
            .max()
            .unwrap_or(0);
        for (v, &e) in row.iter_mut().zip(&column_exponents) {
            *v = scale_pow2(*v, -e - exponent);
        }
        rhs_exponents.push(exponent);
    }
    denominator.transpose_mut();
    numerator.transpose_mut();
    let tolerance =
        ports as f64 * f64::EPSILON * denominator.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let lu = denominator.lu();
    if lu
        .u()
        .diagonal()
        .iter()
        .any(|pivot| pivot.norm() <= tolerance)
        || !lu.solve_mut(&mut numerator)
    {
        return Err(NetworkError::Singular { step, sample: None });
    }
    numerator.transpose_mut();
    for (row, &exponent) in rhs_exponents.iter().enumerate() {
        for column in 0..ports {
            let value = &mut numerator[(row, column)];
            *value = restore(row, column, *value, exponent);
        }
    }
    if numerator.iter().all(|v| v.is_finite()) {
        Ok(numerator)
    } else {
        Err(NetworkError::NonFiniteResult { step, sample: None })
    }
}

fn scattering_to_physical(
    scattering: &ComplexMatrix,
    references: &[f64],
    step: ConversionStep,
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(scattering)?;
    validate_references(references, ports)?;
    if extreme_scattering(scattering) {
        return scattering_to_physical_exact(scattering, references, step);
    }
    let identity = ComplexMatrix::identity(ports, ports);
    let voltage = &identity + scattering;
    let current = identity - scattering;
    let impedance = step == ConversionStep::ScatteringToImpedance;
    let (mut numerator, denominator) = if impedance {
        (voltage, current)
    } else {
        (current, voltage)
    };
    // For large reflections N and −D can round to the same row. Use
    // N = 2I − D there to retain coupling; near an open/short keep I ± S.
    let large: Vec<_> = scattering
        .diagonal()
        .iter()
        .map(|&s| max_component(s) > 2.0)
        .collect();
    for (row, &use_identity) in large.iter().enumerate() {
        if use_identity {
            numerator.row_mut(row).fill(ZERO);
            numerator[(row, row)].re = 2.0;
        }
    }
    right_solve(
        numerator,
        denominator,
        step,
        |row, column, mut value, mut exp| {
            if row == column && large[row] {
                // Subtract the unit diagonal in a binary scale that holds both terms.
                let common = if value == ZERO {
                    0
                } else {
                    (frexp(max_component(value)).1 + exp).max(0)
                };
                value = scale_pow2(value, exp - common) - scalbn(1.0, -common);
                exp = common;
            }
            let (unit, shift) = geometric_mean(references[row], references[column]);
            if impedance {
                scale_pow2(value * unit, exp + shift)
            } else {
                scale_pow2(value / unit, exp - shift)
            }
        },
    )
}

/// Converts one scattering matrix to impedance parameters in ohms.
/// Fails with [`NetworkError::Singular`] when `I − S` is singular.
pub fn s_to_z(
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    scattering_to_physical(
        scattering,
        references,
        ConversionStep::ScatteringToImpedance,
    )
}

/// Converts one scattering matrix to admittance parameters in siemens.
/// Fails with [`NetworkError::Singular`] when `I + S` is singular.
pub fn s_to_y(
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    scattering_to_physical(
        scattering,
        references,
        ConversionStep::ScatteringToAdmittance,
    )
}

fn physical_to_scattering(
    matrix: &ComplexMatrix,
    references: &[f64],
    step: ConversionStep,
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(matrix)?;
    validate_references(references, ports)?;
    let impedance = step == ConversionStep::ImpedanceToScattering;
    if extreme_normalized_physical(matrix, references, impedance) {
        return physical_to_scattering_exact(matrix, references, step);
    }
    let mut outgoing = ComplexMatrix::zeros(ports, ports);
    let mut incoming = ComplexMatrix::zeros(ports, ports);
    let mut identity_terms = vec![None; ports];
    for column in 0..ports {
        // Normalize by the physical reference in each entry, after shifting
        // the diagonal. A shared binary scale on the incident and reflected
        // waves in a column cancels, so even Z/Z0 > f64::MAX is admissible.
        let units: Vec<_> = (0..ports)
            .map(|row| {
                let (unit, exponent) = geometric_mean(references[row], references[column]);
                if impedance {
                    (unit, exponent)
                } else if row == column && references[row].recip().is_finite() {
                    // Shift by the physical reference admittance as stored in f64.
                    frexp(references[row].recip())
                } else {
                    (unit.recip(), -exponent)
                }
            })
            .collect();
        let exponent = matrix
            .column(column)
            .iter()
            .zip(&units)
            .filter(|(v, _)| **v != ZERO)
            .map(|(&v, &(_, e))| frexp(max_component(v)).1 - e)
            .fold(0, i32::max);
        for (row, &(unit, unit_exp)) in units.iter().enumerate() {
            let entry = scale_pow2(matrix[(row, column)], -unit_exp - exponent);
            let diagonal = if row == column {
                scalbn(unit, -exponent)
            } else {
                0.0
            };
            if row == column && max_component(entry) > 2.0 * diagonal {
                // S = ±(I − 2·D⁻¹). Keep the small correction explicitly
                // when the reflected and incident rows approach equality.
                identity_terms[row] = Some(scalbn(2.0, -exponent));
            }
            incoming[(row, column)] = (entry + diagonal) / unit;
            outgoing[(row, column)] = if impedance {
                entry - diagonal
            } else {
                diagonal - entry
            } / unit;
        }
    }
    let sign = if impedance { 1.0 } else { -1.0 };
    for (row, term) in identity_terms.iter().enumerate() {
        if let Some(twice_identity) = term {
            outgoing.row_mut(row).fill(ZERO);
            outgoing[(row, row)].re = -sign * twice_identity;
        }
    }
    right_solve(outgoing, incoming, step, |row, col, v, e| {
        let offset = if row == col && identity_terms[row].is_some() {
            sign
        } else {
            0.0
        };
        scale_pow2(v, e) + offset
    })
}

/// Converts one impedance matrix in ohms to scattering parameters.
/// Fails with [`NetworkError::Singular`] when `Z + diag(Z0)` is singular.
pub fn z_to_s(
    impedance: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    physical_to_scattering(impedance, references, ConversionStep::ImpedanceToScattering)
}

/// Converts one admittance matrix in siemens to scattering parameters.
/// Fails with [`NetworkError::Singular`] when `Y + diag(1/Z0)` is singular.
pub fn y_to_s(
    admittance: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    physical_to_scattering(
        admittance,
        references,
        ConversionStep::AdmittanceToScattering,
    )
}

/// Converts one impedance matrix in ohms to admittance parameters in siemens,
/// `Y = Z⁻¹`. Fails with [`NetworkError::Singular`] when `Z` is singular.
pub fn z_to_y(impedance: &ComplexMatrix) -> Result<ComplexMatrix, NetworkError> {
    invert(impedance, ConversionStep::ImpedanceToAdmittance)
}

/// Converts one admittance matrix in siemens to impedance parameters in ohms,
/// `Z = Y⁻¹`. Fails with [`NetworkError::Singular`] when `Y` is singular.
pub fn y_to_z(admittance: &ComplexMatrix) -> Result<ComplexMatrix, NetworkError> {
    invert(admittance, ConversionStep::AdmittanceToImpedance)
}

type ExactComplex = Complex<BigRational>;
type ExactMatrix = DMatrix<ExactComplex>;

fn rational(value: f64) -> BigRational {
    // All callers use validated finite data or finite scale significands.
    BigRational::from_float(value).unwrap()
}

fn exact_geometric_mean(a: f64, b: f64) -> BigRational {
    let (unit, exponent) = geometric_mean(a, b);
    rational(unit) * rational(2.0).pow(exponent)
}

// Limit the amplification of cancellation in the floating-point quotient.
const MAX_FAST_MAGNITUDE: f64 = 32.0;

fn extreme_scattering(matrix: &ComplexMatrix) -> bool {
    // Compare small components to the implicit unit incident wave too.
    let min_component = scalbn(1.0, -500);
    matrix.iter().any(|&s| {
        max_component(s) > MAX_FAST_MAGNITUDE
            || [s.re, s.im]
                .iter()
                .any(|&part| part != 0.0 && part.abs() < min_component)
    })
}

fn extreme_normalized_physical(
    matrix: &ComplexMatrix,
    references: &[f64],
    impedance: bool,
) -> bool {
    for (col, &column_ref) in references.iter().enumerate() {
        for (row, &row_ref) in references.iter().enumerate() {
            let (_, exponent) = geometric_mean(row_ref, column_ref);
            let unit_exponent = if impedance { exponent } else { -exponent };
            let entry = matrix[(row, col)];
            // The implicit unit reference shift participates in elimination,
            // so keep headroom on both sides of it in the fast solve.
            if [entry.re, entry.im].iter().any(|&part| {
                part != 0.0 && !(-250..=250).contains(&(frexp(part).1 - unit_exponent))
            }) {
                return true;
            }
        }
    }
    false
}

fn exact_matrix(matrix: &ComplexMatrix) -> ExactMatrix {
    matrix.map(|v| Complex::new(rational(v.re), rational(v.im)))
}

/// The binary exponent span of nonzero real and imaginary components. A wide
/// span can lose a component when equilibrating a column or right-hand side,
/// even if the final inverse element is representable.
fn wide_component_range(matrix: &ComplexMatrix) -> bool {
    let mut smallest = i32::MAX;
    let mut largest = i32::MIN;
    for value in matrix.iter() {
        for component in [value.re, value.im] {
            if component != 0.0 {
                let (_, exponent) = frexp(component);
                smallest = smallest.min(exponent);
                largest = largest.max(exponent);
            }
        }
    }
    // Allow exponent headroom for multiplication during elimination as well
    // as normalization. Ordinary networks stay on the floating-point path.
    smallest <= largest && largest - smallest > 500
}

/// Exact column elimination for X·D = N. Applying the same column operations
/// to both matrices transforms D into I and N into X. All pivots and updates
/// use rational arithmetic, so a small wave cannot round away even when
/// the dominant part of the incident matrix is rank-deficient.
fn exact_right_solve(
    mut numerator: ExactMatrix,
    mut denominator: ExactMatrix,
    step: ConversionStep,
) -> Result<ExactMatrix, NetworkError> {
    let ports = denominator.nrows();
    for k in 0..ports {
        let pivot_col = (k..ports)
            .find(|&col| !denominator[(k, col)].is_zero())
            .ok_or(NetworkError::Singular { step, sample: None })?;
        denominator.swap_columns(k, pivot_col);
        numerator.swap_columns(k, pivot_col);
        let pivot = denominator[(k, k)].clone();
        for row in 0..ports {
            denominator[(row, k)] /= pivot.clone();
            numerator[(row, k)] /= pivot.clone();
        }
        for col in 0..ports {
            let factor = denominator[(k, col)].clone();
            if col == k || factor.is_zero() {
                continue;
            }
            for row in 0..ports {
                let d = denominator[(row, k)].clone() * factor.clone();
                let n = numerator[(row, k)].clone() * factor.clone();
                denominator[(row, col)] -= d;
                numerator[(row, col)] -= n;
            }
        }
    }
    Ok(numerator)
}

fn rounded_exact(
    matrix: &ExactMatrix,
    step: ConversionStep,
) -> Result<ComplexMatrix, NetworkError> {
    let result = matrix.map(|value| {
        Complex::new(
            value.re.to_f64().unwrap_or(f64::NAN),
            value.im.to_f64().unwrap_or(f64::NAN),
        )
    });
    if result.iter().all(|v| v.is_finite()) {
        Ok(result)
    } else {
        Err(NetworkError::NonFiniteResult { step, sample: None })
    }
}

fn scattering_to_physical_exact(
    scattering: &ComplexMatrix,
    references: &[f64],
    step: ConversionStep,
) -> Result<ComplexMatrix, NetworkError> {
    let ports = scattering.nrows();
    let waves = exact_matrix(scattering);
    let identity = exact_matrix(&ComplexMatrix::identity(ports, ports));
    let voltage = &identity + &waves;
    let current = identity - waves;
    let impedance = step == ConversionStep::ScatteringToImpedance;
    let (numerator, denominator) = if impedance {
        (voltage, current)
    } else {
        (current, voltage)
    };
    let mut result = exact_right_solve(numerator, denominator, step)?;
    for (row, &row_ref) in references.iter().enumerate() {
        for (col, &col_ref) in references.iter().enumerate() {
            let units = exact_geometric_mean(row_ref, col_ref);
            if impedance {
                result[(row, col)] *= units;
            } else {
                result[(row, col)] /= units;
            }
        }
    }
    rounded_exact(&result, step)
}

fn physical_to_scattering_exact(
    matrix: &ComplexMatrix,
    references: &[f64],
    step: ConversionStep,
) -> Result<ComplexMatrix, NetworkError> {
    let impedance = step == ConversionStep::ImpedanceToScattering;
    let mut denominator = exact_matrix(matrix);
    let mut numerator = denominator.clone();
    let mut roots = Vec::with_capacity(references.len());
    for (port, &reference) in references.iter().enumerate() {
        // Shift in physical units. Use the stored f64 reference admittance
        // where representable, matching the singularity convention of the
        // floating-point solve; use its exact reciprocal otherwise.
        let reference_value = if impedance {
            rational(reference)
        } else if reference.recip().is_finite() {
            rational(reference.recip())
        } else {
            rational(reference).recip()
        };
        denominator[(port, port)].re += reference_value.clone();
        numerator[(port, port)].re -= reference_value;
        roots.push(rational(reference.sqrt()));
    }
    if !impedance {
        numerator = -numerator;
    }
    let mut result = exact_right_solve(numerator, denominator, step)?;
    // The physical quotient is F·S·F⁻¹ for impedance and F⁻¹·S·F for
    // admittance, where F = diag(√Z0). Restore those factors before rounding.
    for (row, row_root) in roots.iter().enumerate() {
        for (col, col_root) in roots.iter().enumerate() {
            let scale = if impedance {
                col_root / row_root
            } else {
                row_root / col_root
            };
            result[(row, col)] *= scale;
        }
    }
    rounded_exact(&result, step)
}

fn invert(matrix: &ComplexMatrix, step: ConversionStep) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(matrix)?;
    if wide_component_range(matrix) {
        let identity = exact_matrix(&ComplexMatrix::identity(ports, ports));
        let inverse = exact_right_solve(identity, exact_matrix(matrix), step)?;
        return rounded_exact(&inverse, step);
    }
    right_solve(
        ComplexMatrix::identity(ports, ports),
        matrix.clone(),
        step,
        |_, _, value, exp| scale_pow2(value, exp),
    )
}

/// Both parts of 1 + x. The low part matters when a change of reference almost
/// matches an open or short and the leading voltage and current terms cancel.
fn wave_sum(x: f64) -> (f64, f64) {
    let sum = 1.0 + x;
    let error = if x.abs() <= 1.0 {
        x - (sum - 1.0)
    } else {
        1.0 - (sum - x)
    };
    (sum, error)
}

/// A large reference ratio or reflection can make the numerator and
/// denominator nearly proportional. Evaluate the original voltage and current
/// waves as rationals in that case, keeping both until after elimination.
fn renormalize_exact(
    scattering: &ComplexMatrix,
    references: &[f64],
    new_references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = scattering.nrows();
    let waves = exact_matrix(scattering);
    let identity = exact_matrix(&ComplexMatrix::identity(ports, ports));
    let mut voltage = &identity + &waves;
    let mut current = identity - waves;
    let mut scales = Vec::with_capacity(ports);
    for row in 0..ports {
        let old = references[row];
        let new = new_references[row];
        let old_exact = rational(old);
        let new_exact = rational(new);
        for col in 0..ports {
            voltage[(row, col)] *= old_exact.clone();
            current[(row, col)] *= new_exact.clone();
        }
        scales.push(exact_geometric_mean(old, new));
    }
    let incoming = &voltage + &current;
    let outgoing = voltage - current;
    let step = ConversionStep::Renormalization;
    let mut result = exact_right_solve(outgoing, incoming, step)?;
    // Restore the similarity transform from physical waves to power waves
    // before rounding. The ratio of the geometric means can itself exceed
    // the range of f64, while the final scattering entry remains finite.
    for (row, row_scale) in scales.iter().enumerate() {
        for (col, col_scale) in scales.iter().enumerate() {
            result[(row, col)] *= col_scale / row_scale;
        }
    }
    rounded_exact(&result, step)
}

/// Re-expresses one scattering matrix for new per-port references. Per row,
/// the voltage wave is proportional to `Z0·(I + S)` and the current wave
/// to `Z0′·(I − S)`. Their difference and sum give the new outgoing and
/// incident waves after division by the common `2√(Z0·Z0′)`.
pub fn renormalize_s(
    scattering: &ComplexMatrix,
    references: &[f64],
    new_references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(scattering)?;
    validate_references(references, ports)?;
    validate_references(new_references, ports)?;
    if references == new_references {
        return Ok(scattering.clone());
    }
    // Even a perfectly lossless network can have nearly dependent incident
    // rows after a large reference change. Preserve the small wave in that
    // case and whenever scattering entries are outside the fast range.
    if references
        .iter()
        .zip(new_references)
        .any(|(&old, &new)| old / new > MAX_FAST_MAGNITUDE || new / old > MAX_FAST_MAGNITUDE)
        || extreme_scattering(scattering)
    {
        return renormalize_exact(scattering, references, new_references);
    }

    let mut outgoing = ComplexMatrix::zeros(ports, ports);
    let mut incoming = ComplexMatrix::zeros(ports, ports);
    let mut row_scales = Vec::with_capacity(ports);
    for row in 0..ports {
        let old = references[row];
        let new = new_references[row];
        let (old_m, old_e) = frexp(old);
        let (new_m, new_e) = frexp(new);
        let diagonal = scattering[(row, row)];
        let (v, v_low) = wave_sum(diagonal.re);
        let (i, i_low) = wave_sum(-diagonal.re);
        let peak = scattering
            .row(row)
            .iter()
            .enumerate()
            .filter(|(col, _)| *col != row)
            .map(|(_, &s)| max_component(s))
            .fold(diagonal.im.abs(), f64::max);
        // Choose the binary unit from the waves that actually occur. For an
        // ideal open or short one entire term can vanish even at extreme Z0.
        let wave_exponent = |magnitude: f64, reference_exponent| {
            (magnitude != 0.0).then(|| frexp(magnitude).1 + reference_exponent)
        };
        let voltage_exponent = wave_exponent(peak.max(v.abs()), old_e);
        let current_exponent = wave_exponent(peak.max(i.abs()), new_e);
        let exponent = voltage_exponent.max(current_exponent).unwrap();
        let voltage = |x| scalbn(x, old_e - exponent);
        let current = |x| scalbn(x, new_e - exponent);
        // Keep the rounding residual of the current product as well as the low
        // parts of 1 ± S. Only the diagonal has an incident unit wave.
        let current_high = current(i) * new_m;
        let current_low = current(i).mul_add(new_m, -current_high) + current(i_low) * new_m;
        let reflected =
            voltage(v).mul_add(old_m, -current_high) + (voltage(v_low) * old_m - current_low);
        let incident =
            voltage(v).mul_add(old_m, current_high) + (voltage(v_low) * old_m + current_low);
        let ref_exp = old_e.max(new_e);
        let a = scalbn(old, -ref_exp);
        let b = scalbn(new, -ref_exp);
        for column in 0..ports {
            let mut s = scattering[(row, column)];
            if column == row {
                s.re = 0.0; // The compensated diagonal is filled below.
            }
            let scaled = scale_pow2(s, ref_exp - exponent);
            outgoing[(row, column)] = scaled * (a + b);
            incoming[(row, column)] = scaled * (a - b);
        }
        outgoing[(row, row)].re = reflected;
        incoming[(row, row)].re = incident;

        let (unit, unit_exp) = geometric_mean(old, new);
        row_scales.push((unit.recip(), exponent - unit_exp));
    }
    right_solve(
        outgoing,
        incoming,
        ConversionStep::Renormalization,
        |r, c, value, exp| {
            let (outgoing_unit, outgoing_exponent) = row_scales[r];
            let (incoming_unit, incoming_exponent) = row_scales[c];
            scale_pow2(
                value * (outgoing_unit / incoming_unit),
                exp + outgoing_exponent - incoming_exponent,
            )
        },
    )
}

impl Network {
    /// Validates and builds a network from one scattering matrix per frequency.
    ///
    /// `frequencies` are hertz, `references` the per-port reference impedances
    /// in ohms and `scattering` the scattering matrices in sample order.
    ///
    /// # Examples
    ///
    /// A 75 Ω load seen through a 50 Ω reference, then through a 75 Ω one:
    ///
    /// ```
    /// use sparam::network::{Complex, ComplexMatrix, Network};
    ///
    /// let scattering = ComplexMatrix::from_fn(1, 1, |_, _| Complex::new(0.2, 0.0));
    /// let network = Network::new(vec![1.0e9], vec![50.0], vec![scattering]).unwrap();
    ///
    /// let impedance = network.to_impedance().unwrap().matrices()[0][(0, 0)].re;
    /// assert!((impedance - 75.0).abs() < 1e-12);
    ///
    /// let renormalized = network.renormalize(&[75.0]).unwrap().matrices()[0][(0, 0)];
    /// assert!(renormalized.norm() < 1e-12);
    /// ```
    pub fn new(
        frequencies: Vec<f64>,
        references: Vec<f64>,
        scattering: Vec<ComplexMatrix>,
    ) -> Result<Self, NetworkError> {
        let samples = Samples::new(frequencies, scattering)?;
        validate_references(&references, samples.matrices[0].nrows())?;
        Ok(Self {
            samples,
            references,
        })
    }

    /// Reference impedance of each port in ohms.
    pub fn reference_impedances(&self) -> &[f64] {
        &self.references
    }

    /// Impedance parameters in ohms of every sample; see [`s_to_z`].
    pub fn to_impedance(&self) -> Result<ZParameters, NetworkError> {
        let references = &self.references;
        let samples = self.samples.convert(|scattering, sample| {
            s_to_z(scattering, references).map_err(|error| error.at_sample(sample))
        })?;
        Ok(ZParameters { samples })
    }

    /// Admittance parameters in siemens of every sample; see [`s_to_y`].
    pub fn to_admittance(&self) -> Result<YParameters, NetworkError> {
        let references = &self.references;
        let samples = self.samples.convert(|scattering, sample| {
            s_to_y(scattering, references).map_err(|error| error.at_sample(sample))
        })?;
        Ok(YParameters { samples })
    }

    /// The same network described for new per-port references in ohms; see
    /// [`renormalize_s`].
    pub fn renormalize(&self, references: &[f64]) -> Result<Network, NetworkError> {
        let ports = self.port_count();
        validate_references(references, ports)?;
        let old = &self.references;
        let samples = self.samples.convert(|scattering, sample| {
            renormalize_s(scattering, old, references).map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references: references.to_vec(),
        })
    }
}

impl ZParameters {
    /// Validates and builds impedance parameters from one matrix per frequency.
    pub fn new(frequencies: Vec<f64>, matrices: Vec<ComplexMatrix>) -> Result<Self, NetworkError> {
        Ok(Self {
            samples: Samples::new(frequencies, matrices)?,
        })
    }

    /// Admittance parameters in siemens; see [`z_to_y`].
    pub fn to_admittance(&self) -> Result<YParameters, NetworkError> {
        let samples = self.samples.convert(|impedance, sample| {
            z_to_y(impedance).map_err(|error| error.at_sample(sample))
        })?;
        Ok(YParameters { samples })
    }

    /// Scattering parameters for per-port references in ohms; see [`z_to_s`].
    pub fn to_scattering(&self, references: &[f64]) -> Result<Network, NetworkError> {
        validate_references(references, self.port_count())?;
        let samples = self.samples.convert(|impedance, sample| {
            z_to_s(impedance, references).map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references: references.to_vec(),
        })
    }
}

impl YParameters {
    /// Validates and builds admittance parameters from one matrix per frequency.
    pub fn new(frequencies: Vec<f64>, matrices: Vec<ComplexMatrix>) -> Result<Self, NetworkError> {
        Ok(Self {
            samples: Samples::new(frequencies, matrices)?,
        })
    }

    /// Impedance parameters in ohms; see [`y_to_z`].
    pub fn to_impedance(&self) -> Result<ZParameters, NetworkError> {
        let samples = self.samples.convert(|admittance, sample| {
            y_to_z(admittance).map_err(|error| error.at_sample(sample))
        })?;
        Ok(ZParameters { samples })
    }

    /// Scattering parameters for per-port references in ohms; see [`y_to_s`].
    pub fn to_scattering(&self, references: &[f64]) -> Result<Network, NetworkError> {
        validate_references(references, self.port_count())?;
        let samples = self.samples.convert(|admittance, sample| {
            y_to_s(admittance, references).map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references: references.to_vec(),
        })
    }
}
