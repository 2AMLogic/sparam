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
//! A matrix counts as singular when Gaussian elimination with partial pivoting
//! finds no pivot above `N·ε·max|entry|` (`ε` the machine epsilon); the test is
//! relative, so it is immune to the scale of the data. A singular inversion is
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

pub use nalgebra::Complex;
use nalgebra::DMatrix;

/// A dense complex matrix, nalgebra's column-major `DMatrix<Complex<f64>>`.
pub type ComplexMatrix = DMatrix<Complex<f64>>;

const ZERO: Complex<f64> = Complex::new(0.0, 0.0);
const ONE: Complex<f64> = Complex::new(1.0, 0.0);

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

/// √(Z0_i·Z0_j), the geometric mean scaling the `(i, j)` entry between
/// physical and normalized matrices. Equal references return that reference
/// exactly, so a normalized diagonal entry is exact. Otherwise the two square
/// roots are multiplied instead of forming the product, which would overflow or
/// underflow for references near the ends of the `f64` range even when the
/// geometric mean is representable.
fn reference_product(references: &[f64], row: usize, column: usize) -> f64 {
    let (first, second) = (references[row], references[column]);
    if first == second {
        first
    } else {
        first.sqrt() * second.sqrt()
    }
}

fn checked(
    matrix: ComplexMatrix,
    step: ConversionStep,
    sample: Option<usize>,
) -> Result<ComplexMatrix, NetworkError> {
    if matrix.iter().all(|value| value.is_finite()) {
        Ok(matrix)
    } else {
        Err(NetworkError::NonFiniteResult { step, sample })
    }
}

/// Smith's complex division: scaling by the larger component keeps `|b|²`
/// from overflowing or vanishing for extreme denominators. The divisor
/// `re·(1 + ratio²)` is applied as a division by `re` followed by a division by
/// `1 + ratio²` (at most 2), so it never overflows when the quotient is
/// representable.
fn divide(numerator: Complex<f64>, denominator: Complex<f64>) -> Complex<f64> {
    if denominator.re.abs() >= denominator.im.abs() {
        let ratio = denominator.im / denominator.re;
        let correction = 1.0 + ratio * ratio;
        Complex::new(
            (numerator.re / denominator.re + (numerator.im / denominator.re) * ratio) / correction,
            (numerator.im / denominator.re - (numerator.re / denominator.re) * ratio) / correction,
        )
    } else {
        let ratio = denominator.re / denominator.im;
        let correction = 1.0 + ratio * ratio;
        Complex::new(
            ((numerator.re / denominator.im) * ratio + numerator.im / denominator.im) / correction,
            ((numerator.im / denominator.im) * ratio - numerator.re / denominator.im) / correction,
        )
    }
}

/// Inverts a square matrix by Gauss–Jordan elimination with partial pivoting.
/// A pivot no larger than `N·ε·max|entry|` of the original matrix is singular.
fn invert(
    matrix: &ComplexMatrix,
    step: ConversionStep,
    sample: Option<usize>,
) -> Result<ComplexMatrix, NetworkError> {
    let ports = matrix.nrows();
    let scale = matrix.iter().map(|value| value.norm()).fold(0.0, f64::max);
    let tolerance = ports as f64 * f64::EPSILON * scale;
    let mut work = matrix.clone();
    let mut inverse = ComplexMatrix::identity(ports, ports);

    for column in 0..ports {
        let pivot_row = (column..ports)
            .max_by(|&a, &b| {
                work[(a, column)]
                    .norm()
                    .total_cmp(&work[(b, column)].norm())
            })
            .unwrap_or(column);
        let pivot = work[(pivot_row, column)];
        if pivot.norm() <= tolerance {
            return Err(NetworkError::Singular { step, sample });
        }
        work.swap_rows(column, pivot_row);
        inverse.swap_rows(column, pivot_row);
        for index in column..ports {
            work[(column, index)] = divide(work[(column, index)], pivot);
        }
        for index in 0..ports {
            inverse[(column, index)] = divide(inverse[(column, index)], pivot);
        }
        work[(column, column)] = ONE;
        let work_pivot_row: Vec<Complex<f64>> =
            (column..ports).map(|index| work[(column, index)]).collect();
        let inverse_pivot_row: Vec<Complex<f64>> =
            (0..ports).map(|index| inverse[(column, index)]).collect();
        for row in 0..ports {
            if row == column {
                continue;
            }
            let factor = work[(row, column)];
            for (offset, value) in work_pivot_row.iter().enumerate() {
                work[(row, column + offset)] -= factor * *value;
            }
            for (offset, value) in inverse_pivot_row.iter().enumerate() {
                inverse[(row, offset)] -= factor * *value;
            }
            work[(row, column)] = ZERO;
        }
    }
    checked(inverse, step, sample)
}

/// Converts one scattering matrix to impedance parameters in ohms.
///
/// `Z = F·(2·(I − S)⁻¹ − I)·F` with `F = diag(√Z0_i)`. Fails with
/// [`NetworkError::Singular`] when `I − S` is singular.
pub fn s_to_z(
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(scattering)?;
    validate_references(references, ports)?;
    let step = ConversionStep::ScatteringToImpedance;
    let shifted = ComplexMatrix::from_fn(ports, ports, |row, column| {
        if row == column {
            ONE - scattering[(row, column)]
        } else {
            -scattering[(row, column)]
        }
    });
    let inverse = invert(&shifted, step, None)?;
    let impedance = ComplexMatrix::from_fn(ports, ports, |row, column| {
        let normalized = if row == column {
            inverse[(row, column)] * 2.0 - ONE
        } else {
            inverse[(row, column)] * 2.0
        };
        normalized * reference_product(references, row, column)
    });
    checked(impedance, step, None)
}

/// Converts one scattering matrix to admittance parameters in siemens.
///
/// `Y = F⁻¹·(2·(I + S)⁻¹ − I)·F⁻¹` with `F = diag(√Z0_i)`. Fails with
/// [`NetworkError::Singular`] when `I + S` is singular.
pub fn s_to_y(
    scattering: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(scattering)?;
    validate_references(references, ports)?;
    let step = ConversionStep::ScatteringToAdmittance;
    let shifted = ComplexMatrix::from_fn(ports, ports, |row, column| {
        scattering[(row, column)] + if row == column { ONE } else { ZERO }
    });
    let inverse = invert(&shifted, step, None)?;
    let admittance = ComplexMatrix::from_fn(ports, ports, |row, column| {
        let normalized = if row == column {
            inverse[(row, column)] * 2.0 - ONE
        } else {
            inverse[(row, column)] * 2.0
        };
        normalized / reference_product(references, row, column)
    });
    checked(admittance, step, None)
}

/// Converts one impedance matrix in ohms to scattering parameters.
///
/// `S = I − 2·(Ẑ + I)⁻¹` with `Ẑ = F⁻¹·Z·F⁻¹` and `F = diag(√Z0_i)`. Fails
/// with [`NetworkError::Singular`] when `Z + diag(Z0)` is singular.
pub fn z_to_s(
    impedance: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(impedance)?;
    validate_references(references, ports)?;
    let step = ConversionStep::ImpedanceToScattering;
    let shifted = ComplexMatrix::from_fn(ports, ports, |row, column| {
        impedance[(row, column)] / reference_product(references, row, column)
            + if row == column { ONE } else { ZERO }
    });
    let inverse = invert(&shifted, step, None)?;
    let scattering = ComplexMatrix::from_fn(ports, ports, |row, column| {
        if row == column {
            ONE - inverse[(row, column)] * 2.0
        } else {
            inverse[(row, column)] * -2.0
        }
    });
    checked(scattering, step, None)
}

/// Converts one admittance matrix in siemens to scattering parameters.
///
/// `S = 2·(Ỹ + I)⁻¹ − I` with `Ỹ = F·Y·F` and `F = diag(√Z0_i)`. Fails with
/// [`NetworkError::Singular`] when `Y + diag(1/Z0)` is singular.
pub fn y_to_s(
    admittance: &ComplexMatrix,
    references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(admittance)?;
    validate_references(references, ports)?;
    let step = ConversionStep::AdmittanceToScattering;
    let shifted = ComplexMatrix::from_fn(ports, ports, |row, column| {
        admittance[(row, column)] * reference_product(references, row, column)
            + if row == column { ONE } else { ZERO }
    });
    let inverse = invert(&shifted, step, None)?;
    let scattering = ComplexMatrix::from_fn(ports, ports, |row, column| {
        if row == column {
            inverse[(row, column)] * 2.0 - ONE
        } else {
            inverse[(row, column)] * 2.0
        }
    });
    checked(scattering, step, None)
}

/// Converts one impedance matrix in ohms to admittance parameters in siemens,
/// `Y = Z⁻¹`. Fails with [`NetworkError::Singular`] when `Z` is singular.
pub fn z_to_y(impedance: &ComplexMatrix) -> Result<ComplexMatrix, NetworkError> {
    validate_matrix(impedance)?;
    invert(impedance, ConversionStep::ImpedanceToAdmittance, None)
}

/// Converts one admittance matrix in siemens to impedance parameters in ohms,
/// `Z = Y⁻¹`. Fails with [`NetworkError::Singular`] when `Y` is singular.
pub fn y_to_z(admittance: &ComplexMatrix) -> Result<ComplexMatrix, NetworkError> {
    validate_matrix(admittance)?;
    invert(admittance, ConversionStep::AdmittanceToImpedance, None)
}

/// Re-expresses one scattering matrix for new per-port references while
/// keeping the network it describes: `S′ = G·(A·S + B)·(B·S + A)⁻¹·G⁻¹` with
/// `r = Z0′/Z0`, `A = diag((1 + r)/2)`, `B = diag((1 − r)/2)` and
/// `G = diag(1/√r)`. Fails with [`NetworkError::Singular`] when `B·S + A` is
/// singular.
///
/// The evaluation never forms `r`. Multiplying row `i` of `B·S + A` and of
/// `A·S + B` by `2·Z0_i` gives `P = diag(Z0 + Z0′)·S + diag(Z0 − Z0′)` and
/// `M = diag(Z0 − Z0′)·S + diag(Z0 + Z0′)`, whose entries are exact when the
/// references are, so a load that cancels exactly (such as −25 Ω renormalized
/// to 25 Ω) leaves an exactly zero pivot instead of a rounding residual. The
/// row scalings cancel to `S′ = H⁻¹·P·M⁻¹·H` with `H = diag(√Z0·√Z0′)`.
pub fn renormalize_s(
    scattering: &ComplexMatrix,
    references: &[f64],
    new_references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(scattering)?;
    validate_references(references, ports)?;
    validate_references(new_references, ports)?;
    let step = ConversionStep::Renormalization;
    let sums: Vec<f64> = references
        .iter()
        .zip(new_references)
        .map(|(a, b)| a + b)
        .collect();
    let differences: Vec<f64> = references
        .iter()
        .zip(new_references)
        .map(|(a, b)| a - b)
        .collect();
    let numerator = ComplexMatrix::from_fn(ports, ports, |row, column| {
        scattering[(row, column)] * sums[row]
            + if row == column {
                Complex::new(differences[row], 0.0)
            } else {
                ZERO
            }
    });
    let denominator = ComplexMatrix::from_fn(ports, ports, |row, column| {
        scattering[(row, column)] * differences[row]
            + if row == column {
                Complex::new(sums[row], 0.0)
            } else {
                ZERO
            }
    });
    let inverse = invert(&denominator, step, None)?;
    let product = &numerator * &inverse;
    let geometric: Vec<f64> = references
        .iter()
        .zip(new_references)
        .map(|(old, new)| old.sqrt() * new.sqrt())
        .collect();
    let renormalized = ComplexMatrix::from_fn(ports, ports, |row, column| {
        product[(row, column)] * (geometric[column] / geometric[row])
    });
    checked(renormalized, step, None)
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
