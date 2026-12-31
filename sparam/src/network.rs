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
//! with partial pivoting and residual refinement for multiport systems. The
//! floating-point solve rejects pivots at or below `N·ε·max|entry|` of its
//! scaled matrix. S-to-physical conversions and renormalization retry with
//! exact rational arithmetic when that solve fails or the estimated loss
//! of precision is large. Extreme normalized entries and Z/Y inversion with
//! widely separated components can also require the exact solve.
//! When a port has no return path through other changed references, its
//! scalar reflection preserves opens, shorts and the adjacent finite loads.
//! In the rational solve only a zero pivot counts as singular. A singular
//! inversion is reported as [`NetworkError::Singular`], a result outside the finite `f64`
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
//! # Operations on networks
//!
//! [`Network::connect`] wires port pairs across two networks.
//! [`Network::inner_connect`] wires two ports of the same network.
//! [`noise`] adds two-port noise correlation matrices, noise figure and noisy
//! composition.
//! [`twoport`] covers ABCD and T parameters and cascade, series and parallel
//! composition. [`termination`] reduces loaded ports and [`mixed_mode`]
//! converts single-ended ports to differential and common modes and back, for
//! any number of pairs and single-ended ports. Operations that combine two
//! networks require matching frequency axes. Use [`resample`] to align them.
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

mod connection;
pub mod mixed_mode;
pub mod noise;
pub mod resample;
pub mod termination;
pub mod twoport;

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
    /// Scattering to chain (ABCD) parameters; divides by `S21`.
    ScatteringToAbcd,
    /// Chain (ABCD) to scattering parameters; divides by the reference-weighted
    /// sum of `A`, `B`, `C` and `D`.
    AbcdToScattering,
    /// Scattering to wave transfer (T) parameters; divides by `S21`.
    ScatteringToTransfer,
    /// Wave transfer (T) to scattering parameters; divides by `T22`.
    TransferToScattering,
    /// Cascade of two 2-ports; inverts `I − S_tt·Γ` over the joined ports.
    Cascade,
    /// Port connection with a physical wire at each joined pair.
    Connection,
    /// Sum of the impedance matrices of a series composition; inverts nothing.
    SeriesComposition,
    /// Sum of the admittance matrices of a parallel composition; inverts nothing.
    ParallelComposition,
    /// Reflection coefficient of a load impedance; divides by `Z_L + Z0`.
    LoadReflection,
    /// Port termination; inverts `I − S_tt·Γ` over the terminated ports.
    Termination,
    /// Single-ended to mixed-mode transform or its inverse; inverts nothing.
    MixedMode,
    /// Frequency resampling; interpolates between samples and inverts nothing.
    Resampling,
    /// Arithmetic on noise parameters and correlation matrices.
    NoiseCorrelation,
    /// Admittance to chain noise correlation; divides by `Y21`.
    AdmittanceToChain,
    /// Impedance to chain noise correlation; divides by `Z21`.
    ImpedanceToChain,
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
            Self::ScatteringToAbcd => "S → ABCD conversion",
            Self::AbcdToScattering => "ABCD → S conversion",
            Self::ScatteringToTransfer => "S → T conversion",
            Self::TransferToScattering => "T → S conversion",
            Self::Cascade => "cascade",
            Self::Connection => "port connection",
            Self::SeriesComposition => "series composition",
            Self::ParallelComposition => "parallel composition",
            Self::LoadReflection => "load reflection coefficient",
            Self::Termination => "port termination",
            Self::MixedMode => "mixed-mode transform",
            Self::Resampling => "frequency resampling",
            Self::NoiseCorrelation => "noise correlation arithmetic",
            Self::AdmittanceToChain => "admittance to chain noise correlation",
            Self::ImpedanceToChain => "impedance to chain noise correlation",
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
            Self::ScatteringToAbcd | Self::ScatteringToTransfer => "S21",
            Self::AbcdToScattering => "A·√(Z2/Z1) + B/√(Z1·Z2) + C·√(Z1·Z2) + D·√(Z1/Z2)",
            Self::TransferToScattering => "T22",
            Self::Cascade | Self::Connection | Self::Termination => "I − S_tt·Γ",
            Self::LoadReflection => "Z_L + Z0",
            Self::AdmittanceToChain => "Y21",
            Self::ImpedanceToChain => "Z21",
            // These only add or blend, so they never report a singular matrix.
            Self::SeriesComposition
            | Self::ParallelComposition
            | Self::MixedMode
            | Self::Resampling
            | Self::NoiseCorrelation => "none",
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
    /// An operation needs a network with a particular number of ports.
    PortCount {
        /// Ports the operation needs.
        expected: usize,
        /// Ports the network or matrix has.
        actual: usize,
    },
    /// A port index is not smaller than the port count.
    PortIndex {
        /// The offending 0-based index.
        port: usize,
        /// Number of ports.
        port_count: usize,
    },
    /// A port is listed more than once.
    DuplicatePort {
        /// 0-based index of the repeated port.
        port: usize,
    },
    /// Two networks to be composed are not sampled at the same frequencies.
    FrequencyAxis {
        /// 0-based index of the first sample that differs, or that only one
        /// of the two networks has.
        sample: usize,
    },
    /// A frequency axis is not strictly increasing.
    FrequencyOrder {
        /// 0-based index of the first sample that is not above the one
        /// before it.
        sample: usize,
    },
    /// A requested frequency lies outside the sampled range.
    FrequencyRange {
        /// 0-based index of the offending request.
        sample: usize,
        /// The requested frequency in hertz.
        value: f64,
        /// Lowest sampled frequency in hertz.
        lowest: f64,
        /// Highest sampled frequency in hertz.
        highest: f64,
    },
    /// Two networks have no frequency in common.
    NoOverlap {
        /// The lowest and the highest sampled frequency of the first network,
        /// in hertz.
        first: (f64, f64),
        /// Those of the second network.
        second: (f64, f64),
    },
    /// A load is not finite.
    LoadValue {
        /// 0-based index of the port the load was meant for.
        port: usize,
    },
    /// The two ports of a mixed-mode pair have different references.
    PairReference {
        /// 0-based index of the offending pair.
        pair: usize,
        /// Reference of the positive port in ohms.
        positive: f64,
        /// Reference of the negative port in ohms.
        negative: f64,
    },
    /// A port is neither in a mixed-mode pair nor listed as single-ended.
    UnassignedPort {
        /// 0-based index of the lowest such port.
        port: usize,
    },
    /// The mode references of a pair are not those of equal single-ended
    /// references: the differential one is not 4 × the common one. The forward
    /// transform reports it when rounding prevents that ratio.
    ModeReference {
        /// 0-based index of the offending pair.
        pair: usize,
        /// Reference of the differential mode in ohms.
        differential: f64,
        /// Reference of the common mode in ohms.
        common: f64,
    },
    /// Noise data that no physical network can have: a correlation matrix
    /// that is not Hermitian positive semidefinite, or noise parameters with
    /// none.
    NonPhysicalNoise {
        /// 0-based index of the offending sample, if the data is sampled.
        sample: Option<usize>,
    },
    /// The noise has no finite `(F_min, Γ_opt, R_n)`.
    NoNoiseParameters {
        /// 0-based index of the offending sample, if the data is sampled.
        sample: Option<usize>,
    },
    /// Thermal noise was asked of a network that is not passive.
    NonPassive {
        /// 0-based index of the offending sample, if the data is sampled.
        sample: Option<usize>,
    },
    /// A source reflection coefficient is not inside the unit circle.
    SourceReflection {
        /// Its magnitude.
        magnitude: f64,
    },
    /// There is no circle of constant noise figure at the requested level.
    NoNoiseCircle {
        /// Requested noise figure in dB.
        nf_db: f64,
        /// Minimum noise figure in dB.
        nf_min_db: f64,
    },
    /// A temperature is not a finite, non-negative number of kelvin.
    TemperatureValue {
        /// The offending value.
        value: f64,
    },
    /// A sample index is not smaller than the sample count.
    SampleIndex {
        /// The offending 0-based index.
        sample: usize,
        /// Number of samples.
        sample_count: usize,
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
            Self::NonPhysicalNoise { .. } => Self::NonPhysicalNoise {
                sample: Some(sample),
            },
            Self::NoNoiseParameters { .. } => Self::NoNoiseParameters {
                sample: Some(sample),
            },
            Self::NonPassive { .. } => Self::NonPassive {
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
            Self::PortCount { expected, actual } => write!(
                f,
                "the operation needs {}, but received {actual}",
                count(*expected, "port", "ports")
            ),
            Self::PortIndex { port, port_count } => write!(
                f,
                "port index {port} is out of range for {}",
                count(*port_count, "port", "ports")
            ),
            Self::DuplicatePort { port } => write!(f, "port {port} is listed more than once"),
            Self::FrequencyAxis { sample } => {
                write!(f, "frequency axes differ at frequency sample {sample}")
            }
            Self::FrequencyOrder { sample } => write!(
                f,
                "frequencies must be strictly increasing at sample {sample}"
            ),
            Self::FrequencyRange {
                sample,
                value,
                lowest,
                highest,
            } => write!(
                f,
                "requested frequency sample {sample} ({value} Hz) is outside the sampled range {lowest} to {highest} Hz; nothing is extrapolated"
            ),
            Self::NoOverlap { first, second } => write!(
                f,
                "the networks share no frequency: {} to {} Hz and {} to {} Hz",
                first.0, first.1, second.0, second.1
            ),
            Self::LoadValue { port } => write!(f, "the load of port {port} is not finite"),
            Self::PairReference { pair, positive, negative } => write!(
                f,
                "ports of mixed-mode pair {pair} have different references: {positive} and {negative} ohms; renormalize first"
            ),
            Self::UnassignedPort { port } => write!(
                f,
                "port {port} is neither in a mixed-mode pair nor listed as single-ended"
            ),
            Self::ModeReference { pair, differential, common } => write!(
                f,
                "mixed-mode pair {pair} has differential reference {differential} ohms, not 4 times its common reference {common} ohms; renormalize first"
            ),
            Self::NonPhysicalNoise { sample } => {
                write!(f, "noise data is not physical{}", at_sample(*sample))
            }
            Self::NoNoiseParameters { sample } => write!(
                f,
                "the noise has no finite minimum noise figure, optimum source and noise resistance{}",
                at_sample(*sample)
            ),
            Self::NonPassive { sample } => {
                write!(f, "the network is not passive{}", at_sample(*sample))
            }
            Self::SourceReflection { magnitude } => write!(
                f,
                "source reflection coefficient must be inside the unit circle, its magnitude is {magnitude}"
            ),
            Self::NoNoiseCircle { nf_db, nf_min_db } => write!(
                f,
                "no noise circle at {nf_db} dB (minimum noise figure {nf_min_db} dB)"
            ),
            Self::TemperatureValue { value } => write!(
                f,
                "temperature is not a finite non-negative number of kelvin: {value}"
            ),
            Self::SampleIndex { sample, sample_count } => write!(
                f,
                "sample index {sample} is out of range for {}",
                count(*sample_count, "sample", "samples")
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

/// Without both incoming and outgoing coupling to the selected ports, the
/// diagonal entry of a wave quotient depends only on this port.
fn scalar_diagonal(
    matrix: &ComplexMatrix,
    port: usize,
    ports: impl Iterator<Item = usize> + Clone,
) -> bool {
    let mut others = ports.filter(|&j| j != port);
    others.clone().all(|j| matrix[(port, j)] == ZERO) || others.all(|j| matrix[(j, port)] == ZERO)
}

/// Solve X·D = N as Dᵀ·Xᵀ = Nᵀ. Equilibrate each equation by a power of
/// two, then scale each right-hand side independently. This keeps the LU
/// pivots and complex divisions in ordinary units even for subnormal inputs.
/// Restore the RHS exponent together with the conversion's output units.
fn right_solve(
    mut numerator: ComplexMatrix,
    mut denominator: ComplexMatrix,
    step: ConversionStep,
    mut restore: impl FnMut(usize, usize, Complex<f64>, i32) -> Complex<f64>,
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
    // The numerator may have any number of rows.
    let mut numerator = numerator.transpose();
    let tolerance =
        ports as f64 * f64::EPSILON * denominator.iter().map(|v| v.norm()).fold(0.0, f64::max);
    // Only coupled refinement needs the originals after factorization.
    let (lu, refinement) = if ports > 1 {
        let lu = denominator.clone().lu();
        (lu, Some((denominator, numerator.clone())))
    } else {
        (denominator.lu(), None)
    };
    if lu
        .u()
        .diagonal()
        .iter()
        .any(|pivot| pivot.norm() <= tolerance)
        || !lu.solve_mut(&mut numerator)
    {
        return Err(NetworkError::Singular { step, sample: None });
    }
    // Refine in the equilibrated units. A large transmission can amplify
    // substitution error, including a small load lost in a pivot exchange.
    if let Some((denominator, rhs)) = refinement {
        let mut residual = rhs - denominator * &numerator;
        // The first solve succeeded with this factorization.
        lu.solve_mut(&mut residual);
        numerator += residual;
    }
    let mut numerator = numerator.transpose();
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
    let impedance = step == ConversionStep::ScatteringToImpedance;
    let endpoint = Complex::from(if impedance { 1.0 } else { -1.0 });
    if (0..ports)
        .any(|i| scattering[(i, i)] == endpoint && scalar_diagonal(scattering, i, 0..ports))
    {
        return Err(NetworkError::Singular { step, sample: None });
    }
    if tiny_scattering_components(scattering) {
        return scattering_to_physical_exact(scattering, references, step);
    }
    let identity = ComplexMatrix::identity(ports, ports);
    let voltage = &identity + scattering;
    let current = identity - scattering;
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
    let denominator_norm = denominator
        .row_iter()
        .map(|row| row.iter().map(|v| v.norm()).sum())
        .fold(1.0, f64::max);
    let mut inverse_row_bounds = vec![0.5; ports];
    let result = right_solve(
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
            // In normalized units X = 2D⁻¹ − I. Accumulate a bound for
            // ‖D⁻¹‖∞ before applying the physical reference units.
            inverse_row_bounds[row] += scalbn(value.norm(), exp - 1);
            let (unit, shift) = geometric_mean(references[row], references[column]);
            if impedance {
                scale_pow2(value * unit, exp + shift)
            } else {
                scale_pow2(value / unit, exp - shift)
            }
        },
    );
    let inverse_bound = inverse_row_bounds.into_iter().fold(0.0, f64::max);
    if result.is_err() || denominator_norm * inverse_bound * f64::EPSILON > f64::EPSILON.sqrt() {
        return scattering_to_physical_exact(scattering, references, step);
    }
    result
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
    // A measured scalar −1/Z0 (stored as f64) denotes a cancelling load.
    // An uncoupled row or column at that load is a singular port even when
    // the reciprocal is not exactly representable.
    if !impedance
        && references.iter().enumerate().any(|(i, r)| {
            matrix[(i, i)] == Complex::new(-r.recip(), 0.0) && scalar_diagonal(matrix, i, 0..ports)
        })
    {
        return Err(NetworkError::Singular { step, sample: None });
    }
    if extreme_normalized_physical(matrix, references, impedance) {
        return physical_to_scattering_exact(matrix, references, step);
    }

    // Factor each reference as G²·u, with G a power of two and u near one.
    // Balance in this binary basis and defer the square roots to the output:
    // rounding the entries by independent geometric means can destroy rank.
    let units: Vec<_> = references
        .iter()
        .map(|&r| {
            let exponent = frexp(r).1.div_euclid(2);
            (exponent, scalbn(r, -2 * exponent))
        })
        .collect();
    let mut incoming = ComplexMatrix::from_fn(ports, ports, |row, col| {
        let exponent = units[row].0 + units[col].0;
        scale_pow2(
            matrix[(row, col)],
            if impedance { -exponent } else { exponent },
        )
    });
    let mut outgoing = incoming.clone();
    let mut offsets = vec![0.0; ports];
    for (i, &(_, unit)) in units.iter().enumerate() {
        let entry = incoming[(i, i)].re;
        let diagonal_magnitude = max_component(incoming[(i, i)]);
        let shift = if impedance {
            incoming[(i, i)].re = entry + unit;
            outgoing[(i, i)].re = entry - unit;
            unit
        } else {
            // G(Y ± D⁻¹)G. Apply the reference before the diagonal
            // addition so a rounded reciprocal cannot change its rank.
            incoming[(i, i)].re = entry.mul_add(unit, 1.0) / unit;
            outgoing[(i, i)].re = entry.mul_add(unit, -1.0) / unit;
            unit.recip()
        };
        // When the two rows nearly coincide, solve for their difference
        // and restore the identity term after elimination.
        if max_component(incoming[(i, i)]) > 3.0 * shift {
            outgoing.row_mut(i).fill(ZERO);
            outgoing[(i, i)].re = -2.0 * shift;
            offsets[i] = 1.0;
        } else if diagonal_magnitude <= 0.5 * shift {
            // Near a short (Z) or open (Y), preserve the small physical
            // load by solving N = 2M − D as 2M first, then subtracting I.
            outgoing[(i, i)].re = entry;
            outgoing.row_mut(i).scale_mut(2.0);
            offsets[i] = -1.0;
        }
    }
    let sign = if impedance { 1.0 } else { -1.0 };
    right_solve(outgoing, incoming, step, |row, col, value, exponent| {
        if row == col {
            (scale_pow2(value, exponent) + offsets[row]) * sign
        } else {
            let ratio = units[col].1 / units[row].1;
            let factor = if impedance {
                ratio.sqrt()
            } else {
                ratio.recip().sqrt()
            };
            scale_pow2(value * (sign * factor), exponent)
        }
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

pub(crate) type ExactComplex = Complex<BigRational>;
pub(crate) type ExactMatrix = DMatrix<ExactComplex>;

pub(crate) fn rational(value: f64) -> BigRational {
    // All callers use validated finite data or finite scale significands.
    BigRational::from_float(value).unwrap()
}

fn exact_geometric_mean(a: f64, b: f64) -> BigRational {
    let (unit, exponent) = geometric_mean(a, b);
    rational(unit) * rational(2.0).pow(exponent)
}

fn tiny_scattering_components(matrix: &ComplexMatrix) -> bool {
    // Compare small components to the implicit unit incident wave too.
    let min_component = scalbn(1.0, -500);
    matrix.iter().any(|s| {
        [s.re, s.im]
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

pub(crate) fn exact_complex(value: Complex<f64>) -> ExactComplex {
    Complex::new(rational(value.re), rational(value.im))
}

pub(crate) fn exact_matrix(matrix: &ComplexMatrix) -> ExactMatrix {
    matrix.map(exact_complex)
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
    #[cfg(test)]
    tests::USED_EXACT_SOLVE.set(true);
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
        }
        for row in 0..numerator.nrows() {
            numerator[(row, k)] /= pivot.clone();
        }
        for col in 0..ports {
            let factor = denominator[(k, col)].clone();
            if col == k || factor.is_zero() {
                continue;
            }
            for row in 0..ports {
                let d = denominator[(row, k)].clone() * factor.clone();
                denominator[(row, col)] -= d;
            }
            for row in 0..numerator.nrows() {
                let n = numerator[(row, k)].clone() * factor.clone();
                numerator[(row, col)] -= n;
            }
        }
    }
    Ok(numerator)
}

pub(crate) fn rounded_complex(value: &ExactComplex) -> Complex<f64> {
    Complex::new(
        value.re.to_f64().unwrap_or(f64::NAN),
        value.im.to_f64().unwrap_or(f64::NAN),
    )
}

fn rounded_exact(
    matrix: &ExactMatrix,
    step: ConversionStep,
) -> Result<ComplexMatrix, NetworkError> {
    let result = matrix.map(|value| rounded_complex(&value));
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

fn rounded_impedance(numerator: ExactComplex, denominator: ExactComplex) -> Option<Complex<f64>> {
    if denominator.is_zero() {
        return None;
    }
    let z = rounded_complex(&(numerator / denominator));
    z.is_finite().then_some(z)
}

/// N / (A + B √r) for a balanced drive with r = R1/R2. The coefficients
/// are complex rationals. Keeping the radical symbolic preserves zeros in
/// either impedance component as well as an exactly open drive.
pub(crate) fn balanced_impedance(
    numerator: ExactComplex,
    diagonal: ExactComplex,
    cross: ExactComplex,
    ratio: BigRational,
) -> Option<Complex<f64>> {
    if cross.is_zero() {
        return rounded_impedance(numerator, diagonal);
    }
    // √(p/q) = √(pq)/q. Detect a rational root exactly before multiplying
    // by the algebraic conjugate, which could itself be zero in that case.
    let radicand = ratio.numer() * ratio.denom();
    let root = radicand.sqrt();
    if &root * &root == radicand {
        let t = BigRational::new(root, ratio.denom().clone());
        return rounded_impedance(numerator, diagonal + cross * t);
    }
    let factor = numerator / (&diagonal * &diagonal - &cross * &cross * &ratio);
    let a = &factor * diagonal;
    let b = -factor * cross;
    rounded_surd(&a, &b, &ratio)
}

/// `p + q √ratio` for complex rationals `p` and `q` and a positive rational
/// `ratio`, each component rounded once. `None` if it is not finite.
pub(crate) fn rounded_surd(
    p: &ExactComplex,
    q: &ExactComplex,
    ratio: &BigRational,
) -> Option<Complex<f64>> {
    // √(n/d) = √(nd)/d. A rational root leaves a rational sum, which the
    // interval refinement below could not resolve if it were exactly zero.
    let radicand = ratio.numer() * ratio.denom();
    let root = radicand.sqrt();
    // Each component is a + b √ratio. Bound the irrational square root
    // between adjacent fixed-point values until both endpoints round alike.
    // With b ≠ 0 the exact component cannot tie at a rational midpoint.
    let component = |a: &BigRational, b: &BigRational| {
        if b.is_zero() {
            return a.to_f64().unwrap();
        }
        if &root * &root == radicand {
            let t = BigRational::new(root.clone(), ratio.denom().clone());
            return (a + b * t).to_f64().unwrap();
        }
        let mut bits = 64usize;
        loop {
            let floor = (&radicand << (2 * bits)).sqrt();
            let step = b / (ratio.denom() << bits);
            let first = a + &step * floor;
            let last = &first + step;
            let x = first.to_f64().unwrap();
            if x.to_bits() == last.to_f64().unwrap().to_bits() {
                return x;
            }
            bits *= 2;
        }
    };
    let z = Complex::new(component(&p.re, &q.re), component(&p.im, &q.im));
    z.is_finite().then_some(z)
}

/// The driving-point impedance of a one-port, or of a two-port with port 2
/// shorted or, if `differential`, under a balanced voltage drive. `Ok(None)`
/// if the needed matrix does not exist or the driving-point admittance is zero.
/// The caller checks that the port count suits the drive.
///
/// The quotient uses the exact scattering entries and reference impedances.
/// Only its final real and imaginary components are rounded to `f64`.
pub(crate) fn driving_point_impedance(
    scattering: &ComplexMatrix,
    references: &[f64],
    differential: bool,
) -> Result<Option<Complex<f64>>, NetworkError> {
    let ports = validate_matrix(scattering)?;
    validate_references(references, ports)?;
    let s = exact_matrix(scattering);
    let one = Complex::new(rational(1.0), rational(0.0));
    let reference = rational(references[0]);
    if ports == 1 {
        let s11 = &s[(0, 0)];
        return Ok(rounded_impedance((&one + s11) * reference, &one - s11));
    }

    let (s11, s12, s21, s22) = (&s[(0, 0)], &s[(0, 1)], &s[(1, 0)], &s[(1, 1)]);
    let coupling = s12 * s21;
    let determinant = (&one + s11) * (&one + s22) - &coupling;
    if determinant.is_zero() {
        return Ok(None);
    }
    // det(I + S) times the diagonal of (I − S)(I + S)⁻¹.
    let n11 = (&one - s11) * (&one + s22) + &coupling;
    if !differential {
        return Ok(rounded_impedance(determinant * reference, n11));
    }
    let n22 = (&one + s11) * (&one - s22) + coupling;
    let ratio = &reference / rational(references[1]);
    Ok(balanced_impedance(
        determinant * (reference * rational(4.0)),
        n11 + n22 * &ratio,
        (s12 + s21) * rational(2.0),
        ratio,
    ))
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
        let reference_value = if impedance {
            rational(reference)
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

/// Evaluate the voltage and current waves as rationals when a floating-point
/// solve would lose a small wave or cannot determine the incident rank.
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

/// With no return path the port reflection is a scalar wave quotient,
/// even if the port transmits to other ports or receives from them.
fn scalar_reflection(
    scattering: Complex<f64>,
    old: f64,
    new: f64,
) -> Result<Complex<f64>, NetworkError> {
    if old == new {
        return Ok(scattering);
    }
    let scalar = ComplexMatrix::from_element(1, 1, scattering);
    Ok(renormalize_exact(&scalar, &[old], &[new])?[(0, 0)])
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
    // An independent port has a scalar wave quotient. Evaluate it exactly
    // to preserve opens, shorts and near matches without making the coupled
    // ports pay for rational elimination.
    let (coupled, independent): (Vec<_>, Vec<_>) = (0..ports).partition(|&i| {
        (0..ports).any(|j| j != i && (scattering[(i, j)] != ZERO || scattering[(j, i)] != ZERO))
    });
    if independent.is_empty() {
        return renormalize_block(scattering, references, new_references);
    }

    let mut result = scattering.clone();
    for port in independent {
        result[(port, port)] = scalar_reflection(
            scattering[(port, port)],
            references[port],
            new_references[port],
        )?;
    }
    if !coupled.is_empty() {
        let n = coupled.len();
        let block = ComplexMatrix::from_fn(n, n, |i, j| scattering[(coupled[i], coupled[j])]);
        let old: Vec<_> = coupled.iter().map(|&i| references[i]).collect();
        let new: Vec<_> = coupled.iter().map(|&i| new_references[i]).collect();
        let changed = renormalize_block(&block, &old, &new)?;
        for (i, &row) in coupled.iter().enumerate() {
            for (j, &col) in coupled.iter().enumerate() {
                result[(row, col)] = changed[(i, j)];
            }
        }
    }
    Ok(result)
}

fn renormalize_block(
    scattering: &ComplexMatrix,
    references: &[f64],
    new_references: &[f64],
) -> Result<ComplexMatrix, NetworkError> {
    if references == new_references {
        return Ok(scattering.clone());
    }
    if let Some(changed) = renormalize_f64(scattering, references, new_references) {
        return Ok(changed);
    }
    renormalize_exact(scattering, references, new_references)
}

/// Reflection looking from `from` into `to`, and the power-wave transmission
/// as a significand and exponent so it can be applied before rounding.
fn reference_step(from: f64, to: f64) -> (f64, (f64, i32)) {
    let common = frexp(from.max(to)).1;
    let a = scalbn(to, -common);
    let b = scalbn(from, -common);
    let (unit, exponent) = geometric_mean(to, from);
    ((a - b) / (a + b), (2.0 * unit / (a + b), exponent - common))
}

/// Returns None when cancellation or scaling calls for exact arithmetic.
fn renormalize_f64(
    scattering: &ComplexMatrix,
    references: &[f64],
    new_references: &[f64],
) -> Option<ComplexMatrix> {
    // Retain components that might disappear during equilibration. Large
    // gain alone does not require exact arithmetic: the condition of the
    // incident wave matrix below determines the amplification of roundoff.
    if tiny_scattering_components(scattering) || wide_component_range(scattering) {
        return None;
    }
    let ports = scattering.nrows();

    // Γ = (old − new)/(old + new), T = 2√(old·new)/(old + new).
    // The new scattering matrix is Γ + T·W·T, W = S·(I + Γ·S)⁻¹.
    // Keeping the transmitted term separate from the reflected unit wave
    // avoids subtracting nearly equal rows, even when Γ rounds to ±1.
    let mut reflection = Vec::with_capacity(ports);
    let mut transmission = Vec::with_capacity(ports);
    let mut incident = scattering.clone();
    for (row, (&old, &new)) in references.iter().zip(new_references).enumerate() {
        let (gamma, through) = reference_step(new, old);
        reflection.push(gamma);
        transmission.push(through);
        incident.row_mut(row).scale_mut(gamma);
        incident[(row, row)].re = gamma.mul_add(scattering[(row, row)].re, 1.0);
    }

    let incident_scale = incident
        .row_iter()
        .map(|row| row.iter().map(|v| v.norm()).sum())
        .fold(1.0, f64::max);
    let mut result = right_solve(
        scattering.clone(),
        incident,
        ConversionStep::Renormalization,
        |_, _, value, exp| scale_pow2(value, exp),
    )
    .ok()?;
    // (I + Γ·S)⁻¹ = I − Γ·W. Bound its norm from the computed W. Include
    // the unit incident wave in the scale even if the entire diagonal has
    // cancelled. Retry when roundoff could consume half the significand.
    let inverse_bound = result
        .row_iter()
        .zip(&reflection)
        .map(|(row, gamma)| 1.0 + gamma.abs() * row.iter().map(|v| v.norm()).sum::<f64>())
        .fold(1.0, f64::max);
    let precision_limit = f64::EPSILON.sqrt();
    if incident_scale * inverse_bound * f64::EPSILON > precision_limit {
        return None;
    }

    // Compute diagonal entries before rescaling W in place. If a port has
    // no incoming or no outgoing link through a changed reference, its
    // reflection is independent of the other ports. The scalar quotient
    // correctly rounds even a load one representable step from an endpoint.
    let mut diagonal = Vec::with_capacity(ports);
    for i in 0..ports {
        let changed_ports = (0..ports).filter(|&j| references[j] != new_references[j]);
        if scalar_diagonal(scattering, i, changed_ports) {
            diagonal.push(
                scalar_reflection(scattering[(i, i)], references[i], new_references[i]).ok()?,
            );
            continue;
        }
        let (unit, exp) = transmission[i];
        let mut value = scale_pow2(result[(i, i)] * (unit * unit), 2 * exp);
        value.re += reflection[i];
        if value.re.abs() < precision_limit * reflection[i].abs() {
            // A component near a match can cancel in Γ + TWT. Evaluate the
            // diagonal of (S + Γ)(I − ΓW) instead, using D⁻¹ = I − ΓW.
            // The diagonal similarity factors cancel. Only this dot product
            // needs re-evaluation, not the factorization for all ports.
            let mut direct = (scattering[(i, i)] + reflection[i])
                * (Complex::from(1.0) - result[(i, i)] * reflection[i]);
            for j in 0..ports {
                if i != j {
                    direct -= scattering[(i, j)] * reflection[j] * result[(j, i)];
                }
            }
            value.re = direct.re;
        }
        diagonal.push(value);
    }
    for (col, &(col_unit, col_exp)) in transmission.iter().enumerate() {
        for (row, &(row_unit, row_exp)) in transmission.iter().enumerate() {
            result[(row, col)] = if row == col {
                diagonal[row]
            } else {
                scale_pow2(
                    result[(row, col)] * (row_unit * col_unit),
                    row_exp + col_exp,
                )
            };
        }
    }
    result.iter().all(|v| v.is_finite()).then_some(result)
}

impl Network {
    fn check_frequency_axis(&self, other: &Network) -> Result<(), NetworkError> {
        let (ours, theirs) = (self.frequencies(), other.frequencies());
        let differing = ours.iter().zip(theirs).position(|(a, b)| a != b);
        let shorter = ours.len().min(theirs.len());
        match differing.or((ours.len() != theirs.len()).then_some(shorter)) {
            Some(sample) => Err(NetworkError::FrequencyAxis { sample }),
            None => Ok(()),
        }
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        pub(super) static USED_EXACT_SOLVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn dense_sample() -> ComplexMatrix {
        ComplexMatrix::from_fn(16, 16, |row, col| {
            let k = (1 + row + 16 * col) as f64;
            Complex::new((1.7 * k).sin(), (2.3 * k).cos()) * 0.01
        })
    }

    #[test]
    fn dense_reference_change_stays_on_the_floating_point_solve() {
        let s = dense_sample();
        let intermediate = renormalize_s(&s, &[50.0; 16], &[10.0; 16]).unwrap();
        for reference in [1.5625, 1.5] {
            let direct = renormalize_f64(&s, &[50.0; 16], &[reference; 16])
                .expect("well-conditioned sample should use the floating-point solve");
            let via = renormalize_s(&intermediate, &[10.0; 16], &[reference; 16]).unwrap();
            for (a, b) in direct.iter().zip(via.iter()) {
                assert!((a - b).norm() <= 1e-12);
            }
        }
    }

    #[test]
    fn well_conditioned_dense_gain_uses_the_floating_point_solve() {
        let mut s = dense_sample();
        let gamma = -1.0 / 101.0;
        let identity = ComplexMatrix::identity(16, 16);
        for gain in [32.0, 32.1] {
            s[(1, 0)] = Complex::new(gain, 0.0);
            let expected =
                (&s + identity.scale(gamma)) * (&identity + s.scale(gamma)).try_inverse().unwrap();
            let fast = renormalize_f64(&s, &[50.0; 16], &[51.0; 16])
                .expect("well-conditioned gain should use the floating-point solve");
            let start = std::time::Instant::now();
            let actual = renormalize_s(&s, &[50.0; 16], &[51.0; 16]).unwrap();
            eprintln!("gain {gain}: {:?}", start.elapsed());
            assert_eq!(actual, fast);
            for (a, b) in actual.iter().zip(expected.iter()) {
                assert!((a - b).norm() <= 1e-12);
            }
        }
    }

    #[test]
    fn dense_complex_reflections_stay_on_the_floating_point_solve() {
        let mut expected = dense_sample();
        for row in 0..16 {
            for col in 0..row {
                expected[(row, col)] = expected[(col, row)];
            }
        }
        for real in [0.01, 0.0] {
            expected[(0, 0)] = Complex::new(real, 0.15);
            let at_50 = renormalize_s(&expected, &[75.0; 16], &[50.0; 16]).unwrap();
            USED_EXACT_SOLVE.set(false);
            let actual = renormalize_s(&at_50, &[50.0; 16], &[75.0; 16]).unwrap();
            assert!(!USED_EXACT_SOLVE.get());
            assert!((&actual - &expected).iter().all(|v| v.norm() < 1e-12));
        }
    }

    #[test]
    fn dense_physical_conversions_with_gain_stay_on_the_floating_point_solve() {
        let mut s = dense_sample();
        let identity = ComplexMatrix::identity(16, 16);
        for gain in [32.0, 32.1] {
            s[(1, 0)] = Complex::new(gain, 0.0);
            let voltage = &identity + &s;
            let current = &identity - &s;
            USED_EXACT_SOLVE.set(false);
            let z = s_to_z(&s, &[50.0; 16]).unwrap();
            let y = s_to_y(&s, &[50.0; 16]).unwrap();
            assert!(!USED_EXACT_SOLVE.get());
            let expected_z =
                voltage.clone() * current.clone().try_inverse().unwrap() * Complex::from(50.0);
            let expected_y = current * voltage.try_inverse().unwrap() / Complex::from(50.0);
            assert!((z - expected_z).iter().all(|v| v.norm() < 1e-12));
            assert!((y - expected_y).iter().all(|v| v.norm() < 1e-12));
        }
    }

    #[test]
    fn independent_near_match_keeps_the_coupled_ports_on_the_fast_solve() {
        let mut s = dense_sample();
        s.row_mut(0).fill(ZERO);
        s.column_mut(0).fill(ZERO);
        let coupled = s.view((1, 1), (15, 15)).into_owned();
        let fast = renormalize_f64(&coupled, &[50.0; 15], &[75.0; 15])
            .expect("the coupled block should use the floating-point solve");
        for reflection in [0.21_f64, 0.2] {
            s[(0, 0)] = Complex::new(reflection, 0.0);
            let start = std::time::Instant::now();
            let actual = renormalize_s(&s, &[50.0; 16], &[75.0; 16]).unwrap();
            eprintln!("independent reflection {reflection}: {:?}", start.elapsed());
            // S' = (5S − 1)/(5 − S). FMA retains the residual of an almost
            // matched load, including the stored float's rounding error.
            let expected = reflection.mul_add(5.0, -1.0) / (5.0 - reflection);
            assert!((actual[(0, 0)].re / expected - 1.0).abs() <= 1e-12);
            assert_eq!(actual[(0, 0)].im, 0.0);
            for i in 1..16 {
                assert_eq!(actual[(0, i)], ZERO);
                assert_eq!(actual[(i, 0)], ZERO);
            }
            assert_eq!(actual.view((1, 1), (15, 15)), fast);
        }
    }
}
