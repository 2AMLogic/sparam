//! Rational models in pole-residue form and their identification from
//! frequency samples by vector fitting: admittance models, described here, and
//! scattering models ([`RationalScattering`], [`fit_scattering_direct`]).
//!
//! [`crate::passivity::verify_scattering_passivity`] checks a scattering fit
//! from DC to infinity. [`crate::passivity::enforce_scattering_passivity`]
//! repairs a violating scattering fit. To emit a verified passive fit as a
//! SPICE subcircuit, use [`crate::spice::emit_scattering_subcircuit`] for a
//! scattering model or [`crate::spice::emit_subcircuit`] for an admittance model.
//!
//! # Model
//!
//! [`RationalAdmittance`] is the N-port function
//!
//! ```text
//! Y(s) = D + s·E + Σ_m R_m / (s − p_m)
//! ```
//!
//! `D` and `E` are real symmetric matrices and every residue `R_m` is a
//! symmetric matrix. Real poles carry real residues. A complex pole is stored
//! together with its conjugate, whose residue is the entrywise conjugate, so
//! `Y(s̄) = Y(s)̅` for every `s` and `Y(jω)` is the response at `f = ω/2π`.
//! The symmetric matrices make `Y(s)` symmetric at every `s`, which is what a
//! reciprocal network has.
//!
//! Units: poles `p_m` in s⁻¹ (rad/s, the natural frequency of `s`), `D` and
//! `R_m` in siemens, `E` in farad. Frequencies given to
//! [`RationalAdmittance::evaluate`] are hertz like everywhere in this crate.
//!
//! Poles are stored in a canonical order: real poles first, ascending; then
//! each conjugate pair as `p` followed by `p̄`, the pairs ascending by
//! `(Re p, Im p)` with `Im p > 0` first. [`RationalAdmittance::new`] validates
//! its input and stores it in that order.
//!
//! The model type represents any finite pole, including poles in the closed
//! right half-plane, so that a caller can hold a model and ask
//! [`RationalAdmittance::is_stable`]. The fitter of this module only returns
//! models whose every pole has a strictly negative real part.
//!
//! # Scattering models
//!
//! [`RationalScattering`] is `S(s) = D + Σ_m R_m / (s − p_m)` with one real
//! reference impedance per port. `D` is dimensionless, `R_m` is in s⁻¹, and
//! there is no `s·E` term. The same pole rules and canonical order apply.
//! Only reciprocal models require symmetric matrices.
//! [`fit_scattering_direct`] fits it to `S(jω)` itself, with no conversion
//! through `Y` or `Z`, so it accepts networks that have no admittance matrix
//! and, with [`Reciprocity::General`], non-reciprocal ones. The fitter below
//! is shared, with these differences:
//!
//! * There is no `E`.
//! * [`Reciprocity::Reciprocal`] fits the responses `i ≤ j`, `C = N(N+1)/2`,
//!   under the symmetry rule of the input policy below, applied to `S`.
//!   [`Reciprocity::General`] fits all `C = N²` entries and ignores
//!   [`FitSettings::reciprocity_tolerance`], which must still be valid.
//! * The sample count must satisfy `2·N_s·C > C·(N_p + 1) + N_p` in both
//!   modes, otherwise [`FitError::TooFewSamples`].
//! * The weight of a response is the reciprocal of its peak magnitude, with
//!   that peak taken as at least `1e-6` times the largest sample magnitude, so
//!   that rounding noise in an entry that is zero is not fitted as a response.
//! * An exact time delay is not rational: a fit of a transmission line is an
//!   approximation on the sample band only. Check it at frequencies between
//!   the samples.
//!
//! # Fitter
//!
//! [`fit_admittance`] identifies a model from sampled admittance matrices by
//! vector fitting: the pole-relocation iteration of Gustavsen and Semlyen
//! (1999) with the relaxed scaling of Gustavsen (2006), in a real-valued
//! formulation, followed by one residue identification. Every entry `(i, j)`
//! with `i ≤ j` of the samples is one response; the lower triangle of the fit
//! is the mirror of the fitted upper triangle, which is how reciprocity is
//! enforced.
//!
//! # Fit order and starting poles
//!
//! The fit order is `real_poles + 2·conjugate_pairs` ([`FitSettings`]), the
//! number of pole terms. Starting poles are placed on the sample band, whose
//! edges are the smallest and the largest positive sample frequency in angular
//! units. Real poles start at `-γ` with `γ` log-spaced over the band; each
//! conjugate pair starts at `-β/100 ± jβ` with `β` log-spaced over the band.
//! The relocation may change the number of real poles and of pairs.
//!
//! # Relocation and convergence
//!
//! One relocation solves one linear least-squares problem for the residues of
//! the responses against the current poles and for the coefficients of a
//! common function `σ(s) = 1 + Σ x̃_m/(s − a_m)`. Its unknowns are real: a
//! real pole has a real residue, a conjugate pair has the real and the
//! imaginary part of the residue at the pole with positive imaginary part,
//! and `D` and `E` are real. The equations are the real and the imaginary
//! parts of the sampled equations, with each response's equations scaled by
//! the reciprocal of its peak magnitude so that the common `σ` is not
//! dominated by the largest response. The new poles are the zeros of `σ`,
//! the eigenvalues of a real state matrix, and a zero with a positive real
//! part is reflected into the open left half-plane. The pole shift of a
//! relocation is the largest distance from a pole of the old or the new set
//! to the nearest pole of the other set, relative to the largest pole
//! magnitude. The iteration stops when the shift is at most
//! [`FitSettings::tolerance`] and fails with [`FitError::NoConvergence`]
//! after [`FitSettings::max_iterations`] relocations.
//!
//! After convergence the residues, `D` and `E` are identified once more by a
//! least-squares solve with the poles held fixed. Both solves equilibrate the
//! columns of their design matrix and drop directions whose singular value is
//! at or below `1e-10` times the largest before returning the smallest
//! solution. A basis with coincident poles, or with more poles than the
//! samples can distinguish, has such directions: with shared poles the
//! responses add at most as many independent directions to the `σ` block as
//! the samples have poles, so an order above that leaves part of `σ`
//! undetermined. In the relocation the coefficients of `σ` are then made as
//! small as possible, which leaves poles the samples do not move where they
//! are; the extra poles come out with negligible residues. A solve that does
//! not converge fails with [`FitError::SolveFailed`] and one that produces a
//! non-finite value with [`FitError::NonFinite`].
//!
//! # Sample requirements and input policy
//!
//! * Each sample gives two real equations per response; the relocation has
//!   two more unknowns per response than the order and one per basis column.
//!   With `C = N(N+1)/2` responses for `N` ports and order `N_p`, the sample
//!   count must satisfy `2·N_s·C > C·(N_p + 2) + N_p`, otherwise
//!   [`FitError::TooFewSamples`].
//! * A sample at 0 Hz is fitted like any other; it does not define a band
//!   edge. Samples at the same frequency count as separate equations, so they
//!   weigh more, and the sample order does not matter.
//! * Every sample must be symmetric within [`FitSettings::reciprocity_tolerance`]:
//!   `|Y_ij − Y_ji| ≤ tolerance·max|Y|` over all samples and entries. Each
//!   fitted entry is the average of the two triangles. A larger asymmetry
//!   fails with [`FitError::NonReciprocal`]; the fit does not symmetrise
//!   such input silently.
//! * Samples all at 0 Hz fail with [`FitError::DegenerateBand`].
//! * The samples must exist: a network whose admittance is undefined at some
//!   frequency, a short for example, fails in [`Network::to_admittance`], and
//!   [`fit_scattering`] reports that as [`FitError::Network`].
//!
//! # References
//!
//! * B. Gustavsen and A. Semlyen, "Rational approximation of frequency
//!   domain responses by vector fitting," *IEEE Trans. Power Deliv.*, vol. 14,
//!   no. 3, pp. 1052–1061, 1999.
//! * B. Gustavsen, "Relaxed vector fitting," *IEEE Trans. Power Deliv.*,
//!   vol. 21, no. 1, pp. 497–504, 2006.

use std::fmt;

pub use nalgebra::Complex;
use nalgebra::{DMatrix, DVector, Schur, QR};

use crate::network::{ComplexMatrix, Network, NetworkError, YParameters};
use crate::svd::Factors;

mod scattering;
pub use scattering::{fit_scattering_direct, RationalScattering, Reciprocity};

/// A dense real matrix, nalgebra's column-major `DMatrix<f64>`.
pub type RealMatrix = DMatrix<f64>;

/// The matrix of a model that an error names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelMatrix {
    /// The direct term `D`.
    Direct,
    /// The proportional term `E`.
    Proportional,
    /// The residue of the pole at the given 0-based index.
    Residue(usize),
}

impl ModelMatrix {
    fn description(self) -> String {
        match self {
            Self::Direct => "the direct term D".to_string(),
            Self::Proportional => "the proportional term E".to_string(),
            Self::Residue(pole) => format!("the residue of pole {pole}"),
        }
    }
}

/// Everything that can go wrong while building a [`RationalAdmittance`] or a
/// [`RationalScattering`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ModelError {
    /// The pole and the residue counts differ.
    PoleCount {
        /// Number of poles.
        poles: usize,
        /// Number of residue matrices.
        residues: usize,
    },
    /// A model needs at least one port; `D` has no rows.
    NoPorts,
    /// A matrix is not square with the port count on both sides.
    Shape {
        /// The offending matrix.
        matrix: ModelMatrix,
        /// Rows the matrix has.
        rows: usize,
        /// Columns the matrix has.
        columns: usize,
        /// Rows and columns the matrix should have.
        expected: usize,
    },
    /// A pole is not finite.
    PoleValue {
        /// 0-based index of the offending pole.
        pole: usize,
        /// The offending value.
        value: Complex<f64>,
    },
    /// A scattering model needs one reference impedance per port.
    ReferenceCount {
        /// Number of reference impedances.
        references: usize,
        /// Number of ports.
        ports: usize,
    },
    /// A reference impedance is not a finite strictly positive number.
    Reference {
        /// 0-based port.
        port: usize,
        /// The offending value.
        value: f64,
    },
    /// A matrix entry is not finite.
    MatrixValue {
        /// The offending matrix.
        matrix: ModelMatrix,
        /// Row of the offending entry.
        row: usize,
        /// Column of the offending entry.
        column: usize,
    },
    /// A matrix is not symmetric.
    MatrixSymmetry {
        /// The offending matrix.
        matrix: ModelMatrix,
        /// Row of the offending pair of entries.
        row: usize,
        /// Column of the offending pair of entries.
        column: usize,
    },
    /// A complex pole has no unused conjugate partner.
    UnpairedPole {
        /// 0-based index of the offending pole.
        pole: usize,
        /// The offending value.
        value: Complex<f64>,
    },
    /// The conjugate partner of a complex pole does not carry the conjugate residue.
    UnpairedResidue {
        /// 0-based index of the pole.
        pole: usize,
        /// 0-based index of its partner.
        partner: usize,
    },
    /// A real pole carries a residue with a complex entry.
    ComplexResidue {
        /// 0-based index of the pole.
        pole: usize,
        /// Row of the complex entry.
        row: usize,
        /// Column of the complex entry.
        column: usize,
    },
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PoleCount { poles, residues } => write!(
                f,
                "the model has {poles} pole(s) but {residues} residue matrix(s)"
            ),
            Self::NoPorts => write!(f, "a model needs at least one port"),
            Self::Shape {
                matrix,
                rows,
                columns,
                expected,
            } => write!(
                f,
                "{} has shape {rows}x{columns}, expected {expected}x{expected}",
                matrix.description()
            ),
            Self::PoleValue { pole, value } => write!(f, "pole {pole} is not finite: {value}"),
            Self::ReferenceCount { references, ports } => write!(
                f,
                "the model has {ports} port(s) but {references} reference impedance(s)"
            ),
            Self::Reference { port, value } => write!(
                f,
                "the reference impedance of port {port} must be a finite positive number, got {value}"
            ),
            Self::MatrixValue {
                matrix,
                row,
                column,
            } => write!(
                f,
                "entry ({row}, {column}) of {} is not finite",
                matrix.description()
            ),
            Self::MatrixSymmetry {
                matrix,
                row,
                column,
            } => write!(
                f,
                "{} is not symmetric: entries ({row}, {column}) and ({column}, {row}) differ",
                matrix.description()
            ),
            Self::UnpairedPole { pole, value } => write!(
                f,
                "pole {pole} ({value}) is complex and has no conjugate partner"
            ),
            Self::UnpairedResidue { pole, partner } => write!(
                f,
                "the residue of pole {pole} is not the conjugate of the residue of its partner {partner}"
            ),
            Self::ComplexResidue { pole, row, column } => write!(
                f,
                "the real pole {pole} carries a complex residue entry ({row}, {column})"
            ),
        }
    }
}

impl std::error::Error for ModelError {}

/// A rational N-port admittance `Y(s) = D + s·E + Σ R_m/(s − p_m)`; see the
/// module documentation for the structure, the units and the pole order.
#[derive(Debug, Clone, PartialEq)]
pub struct RationalAdmittance {
    poles: Vec<Complex<f64>>,
    residues: Vec<ComplexMatrix>,
    direct: RealMatrix,
    proportional: RealMatrix,
}

fn shape_error(rows: usize, columns: usize, expected: usize, matrix: ModelMatrix) -> ModelError {
    ModelError::Shape {
        matrix,
        rows,
        columns,
        expected,
    }
}

fn find_entry<T>(matrix: &DMatrix<T>, bad: impl Fn(&T) -> bool) -> Option<(usize, usize)> {
    (0..matrix.nrows())
        .flat_map(|row| (0..matrix.ncols()).map(move |column| (row, column)))
        .find(|&(row, column)| bad(&matrix[(row, column)]))
}

fn first_asymmetric<T: PartialEq + Copy>(matrix: &DMatrix<T>) -> Option<(usize, usize)> {
    (0..matrix.nrows())
        .flat_map(|row| (row..matrix.ncols()).map(move |column| (row, column)))
        .find(|&(row, column)| matrix[(row, column)] != matrix[(column, row)])
}

fn first_complex_entry(matrix: &ComplexMatrix) -> Option<(usize, usize)> {
    (0..matrix.nrows())
        .flat_map(|row| (0..matrix.ncols()).map(move |column| (row, column)))
        .find(|&(row, column)| matrix[(row, column)].im != 0.0)
}

fn is_conjugate_of(matrix: &ComplexMatrix, other: &ComplexMatrix) -> bool {
    (0..matrix.nrows()).all(|row| {
        (0..matrix.ncols()).all(|column| matrix[(row, column)] == other[(row, column)].conj())
    })
}

/// Pairs every complex pole with its conjugate, checks the residues of real
/// and conjugate poles and returns both lists in the canonical order.
fn canonical_order(
    poles: &[Complex<f64>],
    mut residues: Vec<ComplexMatrix>,
) -> Result<(Vec<Complex<f64>>, Vec<ComplexMatrix>), ModelError> {
    let count = poles.len();
    let mut used = vec![false; count];
    let mut reals = Vec::new();
    let mut pairs = Vec::new();
    for pole in 0..count {
        if used[pole] {
            continue;
        }
        let value = poles[pole];
        if value.im == 0.0 {
            if let Some((row, column)) = first_complex_entry(&residues[pole]) {
                return Err(ModelError::ComplexResidue { pole, row, column });
            }
            used[pole] = true;
            reals.push(pole);
            continue;
        }
        let partner =
            (0..count).find(|&other| other != pole && !used[other] && poles[other] == value.conj());
        let partner = partner.ok_or(ModelError::UnpairedPole { pole, value })?;
        if !is_conjugate_of(&residues[partner], &residues[pole]) {
            return Err(ModelError::UnpairedResidue { pole, partner });
        }
        used[pole] = true;
        used[partner] = true;
        if value.im > 0.0 {
            pairs.push((pole, partner));
        } else {
            pairs.push((partner, pole));
        }
    }
    reals.sort_by(|&a, &b| poles[a].re.total_cmp(&poles[b].re));
    pairs.sort_by(|&(a, _), &(b, _)| {
        poles[a]
            .re
            .total_cmp(&poles[b].re)
            .then_with(|| poles[a].im.total_cmp(&poles[b].im))
    });

    let order = reals.into_iter().chain(
        pairs
            .into_iter()
            .flat_map(|(first, second)| [first, second]),
    );
    Ok(order
        .map(|pole| (poles[pole], std::mem::take(&mut residues[pole])))
        .unzip())
}

impl RationalAdmittance {
    /// Validates and builds a model from its poles, residues, `D` and `E`.
    ///
    /// Every matrix must be square with the port count of `D` on both sides,
    /// symmetric and finite, and the poles finite. A real pole needs a real
    /// residue. A complex pole needs an unused conjugate partner whose residue
    /// is the entrywise conjugate of its own. The first offender is reported.
    /// Valid input is stored in the canonical pole order of the module
    /// documentation, whatever order it was given in.
    ///
    /// # Examples
    ///
    /// A 1 nF capacitor in parallel with a 1 mS conductor, one port:
    ///
    /// ```
    /// use sparam::vecfit::{RationalAdmittance, RealMatrix};
    ///
    /// let model = RationalAdmittance::new(
    ///     Vec::new(),
    ///     Vec::new(),
    ///     RealMatrix::from_element(1, 1, 1.0e-3),
    ///     RealMatrix::from_element(1, 1, 1.0e-9),
    /// )
    /// .unwrap();
    ///
    /// let omega = 2.0 * std::f64::consts::PI * 1.0e3;
    /// let at_1khz = model.evaluate(1.0e3)[(0, 0)];
    /// assert!((at_1khz.re - 1.0e-3).abs() < 1e-18);
    /// assert!((at_1khz.im - omega * 1.0e-9).abs() < 1e-20);
    /// ```
    pub fn new(
        poles: Vec<Complex<f64>>,
        residues: Vec<ComplexMatrix>,
        direct: RealMatrix,
        proportional: RealMatrix,
    ) -> Result<Self, ModelError> {
        if poles.len() != residues.len() {
            return Err(ModelError::PoleCount {
                poles: poles.len(),
                residues: residues.len(),
            });
        }
        let ports = direct.nrows();
        if ports == 0 {
            return Err(ModelError::NoPorts);
        }
        if direct.ncols() != ports {
            return Err(shape_error(
                ports,
                direct.ncols(),
                ports,
                ModelMatrix::Direct,
            ));
        }
        if proportional.nrows() != ports || proportional.ncols() != ports {
            return Err(shape_error(
                proportional.nrows(),
                proportional.ncols(),
                ports,
                ModelMatrix::Proportional,
            ));
        }
        for (pole, residue) in residues.iter().enumerate() {
            if residue.nrows() != ports || residue.ncols() != ports {
                return Err(shape_error(
                    residue.nrows(),
                    residue.ncols(),
                    ports,
                    ModelMatrix::Residue(pole),
                ));
            }
        }
        for (pole, value) in poles.iter().enumerate() {
            if !value.is_finite() {
                return Err(ModelError::PoleValue {
                    pole,
                    value: *value,
                });
            }
        }
        for (matrix, which) in [
            (&direct, ModelMatrix::Direct),
            (&proportional, ModelMatrix::Proportional),
        ] {
            if let Some((row, column)) = find_entry(matrix, |value| !value.is_finite()) {
                return Err(ModelError::MatrixValue {
                    matrix: which,
                    row,
                    column,
                });
            }
        }
        for (pole, residue) in residues.iter().enumerate() {
            if let Some((row, column)) = find_entry(residue, |value| !value.is_finite()) {
                return Err(ModelError::MatrixValue {
                    matrix: ModelMatrix::Residue(pole),
                    row,
                    column,
                });
            }
        }
        for (matrix, which) in [
            (&direct, ModelMatrix::Direct),
            (&proportional, ModelMatrix::Proportional),
        ] {
            if let Some((row, column)) = first_asymmetric(matrix) {
                return Err(ModelError::MatrixSymmetry {
                    matrix: which,
                    row,
                    column,
                });
            }
        }
        for (pole, residue) in residues.iter().enumerate() {
            if let Some((row, column)) = first_asymmetric(residue) {
                return Err(ModelError::MatrixSymmetry {
                    matrix: ModelMatrix::Residue(pole),
                    row,
                    column,
                });
            }
        }

        let (ordered_poles, ordered_residues) = canonical_order(&poles, residues)?;
        Ok(Self {
            poles: ordered_poles,
            residues: ordered_residues,
            direct,
            proportional,
        })
    }

    /// Number of ports `N`.
    pub fn ports(&self) -> usize {
        self.direct.nrows()
    }

    /// Poles in the canonical order of the module documentation.
    pub fn poles(&self) -> &[Complex<f64>] {
        &self.poles
    }

    /// Residue matrices, one per pole in [`Self::poles`] order.
    pub fn residues(&self) -> &[ComplexMatrix] {
        &self.residues
    }

    /// The direct term `D` in siemens.
    pub fn direct(&self) -> &RealMatrix {
        &self.direct
    }

    /// The proportional term `E` in farad.
    pub fn proportional(&self) -> &RealMatrix {
        &self.proportional
    }

    /// Whether every pole has a strictly negative real part.
    pub fn is_stable(&self) -> bool {
        self.poles.iter().all(|pole| pole.re < 0.0)
    }

    /// `Y(s)` at a complex Laplace variable. An `s` equal to a pole gives
    /// entries that are not finite.
    pub fn evaluate_at(&self, s: Complex<f64>) -> ComplexMatrix {
        let ports = self.ports();
        let mut admittance = ComplexMatrix::from_fn(ports, ports, |row, column| {
            Complex::from(self.direct[(row, column)]) + s * self.proportional[(row, column)]
        });
        for (pole, residue) in self.poles.iter().zip(&self.residues) {
            admittance += residue * (Complex::from(1.0) / (s - *pole));
        }
        admittance
    }

    /// `Y(j·2πf)` at a frequency in hertz.
    pub fn evaluate(&self, frequency: f64) -> ComplexMatrix {
        self.evaluate_at(Complex::new(0.0, 2.0 * std::f64::consts::PI * frequency))
    }

    /// The model sampled into admittance parameters; see [`YParameters::new`]
    /// for the validation of the result.
    pub fn to_admittance(&self, frequencies: &[f64]) -> Result<YParameters, NetworkError> {
        let matrices = frequencies
            .iter()
            .map(|&frequency| self.evaluate(frequency))
            .collect();
        YParameters::new(frequencies.to_vec(), matrices)
    }
}

/// Settings of a fit; see the module documentation for each.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitSettings {
    /// Number of real starting poles. Zero is allowed if
    /// [`Self::conjugate_pairs`] is not.
    pub real_poles: usize,
    /// Number of conjugate-pair starting poles. Zero is allowed if
    /// [`Self::real_poles`] is not.
    pub conjugate_pairs: usize,
    /// Maximum number of pole relocations, at least one.
    pub max_iterations: usize,
    /// Convergence threshold on the pole shift, a finite strictly positive
    /// number.
    pub tolerance: f64,
    /// Largest tolerated sample asymmetry `|Y_ij − Y_ji| / max|Y|`, a finite
    /// non-negative number.
    pub reciprocity_tolerance: f64,
}

/// The least-squares solve that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStep {
    /// The pole-relocation solve of one iteration.
    PoleRelocation,
    /// The final residue identification with the poles held fixed.
    ResidueIdentification,
}

impl FitStep {
    fn description(self) -> &'static str {
        match self {
            Self::PoleRelocation => "pole relocation",
            Self::ResidueIdentification => "residue identification",
        }
    }
}

/// Everything that can go wrong while fitting; see the module documentation
/// for the sample requirements and the reciprocity policy.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum FitError {
    /// The network has no admittance at some sample; see [`Network::to_admittance`].
    Network(NetworkError),
    /// `real_poles` and `conjugate_pairs` are both zero.
    NoPoles,
    /// The requested order or least-squares dimensions cannot be represented.
    Dimensions,
    /// `max_iterations` is zero.
    IterationLimit {
        /// The offending limit.
        limit: usize,
    },
    /// `tolerance` is not a finite strictly positive number.
    Tolerance {
        /// The offending value.
        value: f64,
    },
    /// `reciprocity_tolerance` is not a finite non-negative number.
    ReciprocityTolerance {
        /// The offending value.
        value: f64,
    },
    /// Every sample is at 0 Hz, so there is no band to place starting poles on.
    DegenerateBand {
        /// Number of samples.
        samples: usize,
    },
    /// The samples give no more equations than the relocation has unknowns.
    TooFewSamples {
        /// Number of samples.
        samples: usize,
        /// Smallest sample count accepted for this order and port count.
        required: usize,
    },
    /// A sample is not symmetric within the reciprocity tolerance.
    NonReciprocal {
        /// 0-based index of the offending sample.
        sample: usize,
        /// Row of the offending pair of entries.
        row: usize,
        /// Column of the offending pair of entries.
        column: usize,
        /// `|M_ij − M_ji| / max|M|` of the pair, `M` being the sampled matrix
        /// (`Y` or `S`).
        asymmetry: f64,
        /// The tolerance it exceeds.
        tolerance: f64,
    },
    /// A relocated pole could not be given a strictly negative real part.
    UnstablePole {
        /// 1-based relocation that produced it.
        iteration: usize,
        /// The pole on the imaginary axis.
        pole: Complex<f64>,
    },
    /// The pole shift did not fall to the tolerance within the iteration limit.
    NoConvergence {
        /// Relocations performed.
        iterations: usize,
        /// Pole shift of the last relocation.
        shift: f64,
        /// The threshold it exceeded.
        tolerance: f64,
    },
    /// The zeros of `σ`, the new poles, could not be computed.
    PoleRelocationFailed {
        /// 1-based relocation.
        iteration: usize,
    },
    /// The least-squares decomposition of a solve did not converge.
    SolveFailed {
        /// The failing solve.
        step: FitStep,
        /// 1-based relocation, or the number of relocations performed for the
        /// residue identification.
        iteration: usize,
    },
    /// A solve produced a value outside the finite `f64` range.
    NonFinite {
        /// The failing solve.
        step: FitStep,
        /// 1-based relocation, or the number of relocations performed for the
        /// residue identification.
        iteration: usize,
    },
}

impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Network(error) => write!(f, "the input has no admittance: {error}"),
            Self::NoPoles => write!(
                f,
                "a fit needs at least one pole: real_poles and conjugate_pairs are both zero"
            ),
            Self::Dimensions => write!(f, "the requested fit dimensions are too large"),
            Self::IterationLimit { limit } => {
                write!(f, "max_iterations must be at least one, got {limit}")
            }
            Self::Tolerance { value } => {
                write!(f, "tolerance must be a finite positive number, got {value}")
            }
            Self::ReciprocityTolerance { value } => write!(
                f,
                "reciprocity_tolerance must be a finite non-negative number, got {value}"
            ),
            Self::DegenerateBand { samples } => write!(
                f,
                "every one of the {samples} sample(s) is at 0 Hz; a fit needs a positive frequency"
            ),
            Self::TooFewSamples {
                samples,
                required,
            } => write!(
                f,
                "{samples} sample(s) cannot identify the requested order; at least {required} are required"
            ),
            Self::NonReciprocal {
                sample,
                row,
                column,
                asymmetry,
                tolerance,
            } => write!(
                f,
                "sample {sample} is not reciprocal: |M({row}, {column}) − M({column}, {row})| / max|M| is {asymmetry:e}, above the tolerance {tolerance:e}"
            ),
            Self::UnstablePole { iteration, pole } => write!(
                f,
                "relocation {iteration} put a pole on the imaginary axis: {pole}"
            ),
            Self::NoConvergence {
                iterations,
                shift,
                tolerance,
            } => write!(
                f,
                "pole relocation did not converge in {iterations} relocation(s): the pole shift is {shift:e}, above the tolerance {tolerance:e}"
            ),
            Self::PoleRelocationFailed { iteration } => write!(
                f,
                "the new poles of relocation {iteration} could not be computed"
            ),
            Self::SolveFailed { step, iteration } => write!(
                f,
                "the least-squares solve of the {} of iteration {iteration} did not converge",
                step.description()
            ),
            Self::NonFinite { step, iteration } => write!(
                f,
                "the {} of iteration {iteration} produced a value outside the finite f64 range",
                step.description()
            ),
        }
    }
}

impl std::error::Error for FitError {}

/// The outcome of a successful fit.
#[derive(Debug, Clone, PartialEq)]
pub struct FitResult<M = RationalAdmittance> {
    model: M,
    iterations: usize,
    pole_shift: f64,
    rms_error: f64,
}

impl<M> FitResult<M> {
    /// The identified model; every pole has a strictly negative real part.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Pole relocations performed, including the one that converged.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Pole shift of the last relocation, at most the tolerance.
    pub fn pole_shift(&self) -> f64 {
        self.pole_shift
    }

    /// Root mean square of the deviation of the fitted from the sampled
    /// matrices (admittance or scattering, as the model) over all samples and
    /// matrix entries, relative to the largest sample magnitude; dimensionless.
    pub fn rms_error(&self) -> f64 {
        self.rms_error
    }
}

fn validate_settings(settings: &FitSettings) -> Result<(), FitError> {
    if settings.real_poles == 0 && settings.conjugate_pairs == 0 {
        return Err(FitError::NoPoles);
    }
    if settings.max_iterations == 0 {
        return Err(FitError::IterationLimit {
            limit: settings.max_iterations,
        });
    }
    if !settings.tolerance.is_finite() || settings.tolerance <= 0.0 {
        return Err(FitError::Tolerance {
            value: settings.tolerance,
        });
    }
    if !settings.reciprocity_tolerance.is_finite() || settings.reciprocity_tolerance < 0.0 {
        return Err(FitError::ReciprocityTolerance {
            value: settings.reciprocity_tolerance,
        });
    }
    Ok(())
}

/// A pole term of the partial-fraction basis: a real pole `-γ`, or a conjugate
/// pair `-α ± jβ` with `β > 0` whose unknowns are the real and the imaginary
/// part of the residue at `-α + jβ`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Term {
    Real(f64),
    Pair(f64, f64),
}

impl Term {
    fn width(self) -> usize {
        match self {
            Self::Real(_) => 1,
            Self::Pair(_, _) => 2,
        }
    }

    fn poles(self) -> Vec<Complex<f64>> {
        match self {
            Self::Real(decay) => vec![Complex::new(-decay, 0.0)],
            Self::Pair(decay, frequency) => vec![
                Complex::new(-decay, frequency),
                Complex::new(-decay, -frequency),
            ],
        }
    }
}

fn basis_width(terms: &[Term]) -> usize {
    terms.iter().map(|term| term.width()).sum()
}

fn flat_poles(terms: &[Term]) -> Vec<Complex<f64>> {
    terms.iter().flat_map(|term| term.poles()).collect()
}

/// The basis values of the terms at `s`: for a real pole `1/(s − p)`, for a
/// pair the values that the real and the imaginary part of its residue
/// multiply.
fn fill_basis(terms: &[Term], s: Complex<f64>, basis: &mut [Complex<f64>]) {
    let mut index = 0;
    for term in terms {
        match *term {
            Term::Real(decay) => {
                basis[index] = Complex::from(1.0) / (s + decay);
                index += 1;
            }
            Term::Pair(decay, frequency) => {
                let at_up = Complex::from(1.0) / (s - Complex::new(-decay, frequency));
                let at_down = Complex::from(1.0) / (s - Complex::new(-decay, -frequency));
                basis[index] = at_up + at_down;
                basis[index + 1] = Complex::new(0.0, 1.0) * (at_up - at_down);
                index += 2;
            }
        }
    }
}

fn geometric_spacing(low: f64, high: f64, index: usize, count: usize) -> f64 {
    low * (high / low).powf((2 * index + 1) as f64 / (2 * count) as f64)
}

fn initial_terms(band: (f64, f64), settings: &FitSettings) -> Vec<Term> {
    let (low, high) = band;
    let mut terms = Vec::with_capacity(settings.real_poles + settings.conjugate_pairs);
    for index in 0..settings.real_poles {
        terms.push(Term::Real(geometric_spacing(
            low,
            high,
            index,
            settings.real_poles,
        )));
    }
    for index in 0..settings.conjugate_pairs {
        let frequency = geometric_spacing(low, high, index, settings.conjugate_pairs);
        terms.push(Term::Pair(frequency / 100.0, frequency));
    }
    terms
}

fn sort_terms(terms: &mut [Term]) {
    terms.sort_by(|a, b| match (a, b) {
        (Term::Real(x), Term::Real(y)) => y.total_cmp(x),
        (Term::Pair(ax, bx), Term::Pair(ay, by)) => ay.total_cmp(ax).then_with(|| bx.total_cmp(by)),
        (Term::Real(_), Term::Pair(_, _)) => std::cmp::Ordering::Less,
        (Term::Pair(_, _), Term::Real(_)) => std::cmp::Ordering::Greater,
    });
}

fn terms_from_poles(poles: &[Complex<f64>]) -> Vec<Term> {
    let mut terms = Vec::with_capacity(poles.len());
    for &pole in poles {
        if pole.im == 0.0 {
            terms.push(Term::Real(-pole.re));
        } else if pole.im > 0.0 {
            terms.push(Term::Pair(-pole.re, pole.im));
        }
    }
    sort_terms(&mut terms);
    terms
}

/// The samples as the fitter uses them: one response per fitted entry.
struct Prepared {
    s: Vec<Complex<f64>>,
    samples: Vec<ComplexMatrix>,
    /// The fitted entries; the upper triangle including the diagonal of a
    /// symmetric fit, every entry otherwise.
    entries: Vec<(usize, usize)>,
    /// Whether an entry also stands for its mirror.
    symmetric: bool,
    /// Whether the model has the `s·E` term.
    proportional: bool,
    values: Vec<Vec<Complex<f64>>>,
    weights: Vec<f64>,
    peak: f64,
    band: (f64, f64),
}

impl Prepared {
    /// Unknowns of one response in a solve, without those of `σ`.
    fn per_response(&self, width: usize) -> usize {
        width + 1 + usize::from(self.proportional)
    }
}

/// What the fitted model and its input look like.
#[derive(Clone, Copy)]
struct Form {
    /// The tolerated asymmetry of a symmetric fit; `None` fits every entry.
    symmetry: Option<f64>,
    proportional: bool,
    /// Smallest response peak used for weighting, relative to the largest.
    weight_floor: f64,
}

fn band_of(frequencies: &[f64]) -> (f64, f64) {
    let angular = |frequency: f64| 2.0 * std::f64::consts::PI * frequency;
    let low = frequencies
        .iter()
        .filter(|&&frequency| frequency > 0.0)
        .map(|&frequency| angular(frequency))
        .fold(f64::INFINITY, f64::min);
    let high = frequencies
        .iter()
        .map(|&frequency| angular(frequency))
        .fold(0.0, f64::max);
    (low, high)
}

impl Prepared {
    fn new(frequencies: &[f64], samples: &[ComplexMatrix], form: Form) -> Result<Self, FitError> {
        let ports = samples[0].nrows();
        let symmetric = form.symmetry.is_some();
        let entries: Vec<(usize, usize)> = (0..ports)
            .flat_map(|row| {
                let first = if symmetric { row } else { 0 };
                (first..ports).map(move |column| (row, column))
            })
            .collect();
        let peak = samples
            .iter()
            .flat_map(|matrix| matrix.iter().map(|value| value.norm()))
            .fold(0.0, f64::max);
        let mut values = vec![Vec::with_capacity(samples.len()); entries.len()];
        for (sample, matrix) in samples.iter().enumerate() {
            for (response, &(row, column)) in entries.iter().enumerate() {
                let value = matrix[(row, column)];
                let Some(tolerance) = form.symmetry else {
                    values[response].push(value);
                    continue;
                };
                let mirrored = matrix[(column, row)];
                let asymmetry = (value - mirrored).norm();
                if asymmetry > tolerance * peak {
                    return Err(FitError::NonReciprocal {
                        sample,
                        row,
                        column,
                        asymmetry: asymmetry / peak,
                        tolerance,
                    });
                }
                values[response].push((value + mirrored) * 0.5);
            }
        }
        let weights = values
            .iter()
            .map(|response| {
                let response_peak = response
                    .iter()
                    .map(|value| value.norm())
                    .fold(0.0, f64::max)
                    .max(form.weight_floor * peak);
                if response_peak > 0.0 {
                    response_peak.recip()
                } else {
                    1.0
                }
            })
            .collect();
        let band = band_of(frequencies);
        if band.1 == 0.0 {
            return Err(FitError::DegenerateBand {
                samples: samples.len(),
            });
        }
        let s = frequencies
            .iter()
            .map(|&frequency| Complex::new(0.0, 2.0 * std::f64::consts::PI * frequency))
            .collect();
        Ok(Self {
            s,
            samples: samples.to_vec(),
            entries,
            symmetric,
            proportional: form.proportional,
            values,
            weights,
            peak,
            band,
        })
    }
}

/// Singular directions below this fraction of the largest singular value are
/// treated as dependent by the least-squares solve.
const RANK_TOLERANCE: f64 = 1e-10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SolveFailure {
    Diverged,
    NonFinite,
}

impl SolveFailure {
    fn at(self, step: FitStep, iteration: usize) -> FitError {
        match self {
            Self::Diverged => FitError::SolveFailed { step, iteration },
            Self::NonFinite => FitError::NonFinite { step, iteration },
        }
    }
}

/// The smallest solution of `A·x ≈ b` by singular value decomposition, with
/// a basis of the dependent directions it was chosen in when requested. The
/// singular values at or below [`RANK_TOLERANCE`] times the largest are
/// dropped.
fn truncated_solve(
    matrix: DMatrix<f64>,
    rhs: &DVector<f64>,
    keep_null_basis: bool,
) -> Option<(DVector<f64>, Option<DMatrix<f64>>)> {
    let iterations = 1000 + 100 * matrix.ncols();
    let svd = Factors::new(&matrix, 5.0 * f64::EPSILON, iterations, RANK_TOLERANCE)?;
    let size = svd.singular_values.len();
    let largest = svd.singular_values[0];
    if !largest.is_finite() {
        return None;
    }
    let rank = svd
        .singular_values
        .iter()
        .filter(|&&singular| singular > RANK_TOLERANCE * largest)
        .count();
    let mut coordinates = svd.u.transpose() * rhs;
    for (value, &singular) in coordinates.iter_mut().zip(svd.singular_values.iter()) {
        *value = if singular > RANK_TOLERANCE * largest {
            *value / singular
        } else {
            0.0
        };
    }
    let solution = svd.v_t.transpose() * coordinates;
    let null_basis =
        keep_null_basis.then(|| svd.v_t.rows_range(rank..size).transpose().into_owned());
    Some((solution, null_basis))
}

/// Least squares `min ‖A·x − b‖` with at least as many rows as columns, by a
/// Householder QR and a truncated singular value decomposition of the
/// triangular factor. Every column is
/// equilibrated first, so the smallest solution means the smallest relative
/// contribution of each unknown. Directions with a singular value at or below
/// [`RANK_TOLERANCE`] times the largest are dependent and are dropped: a basis
/// with more poles than the samples support, or with coincident poles, has
/// such directions and keeps a unique solution. Among the solutions that fit
/// equally well, the coefficients of the columns in `preferred` are made as
/// small as possible first, which keeps poles that the samples do not move in
/// place.
fn least_squares(
    mut matrix: DMatrix<f64>,
    rhs: DVector<f64>,
    preferred: Option<std::ops::Range<usize>>,
) -> Result<DVector<f64>, SolveFailure> {
    let columns = matrix.ncols();
    let mut scales = vec![1.0; columns];
    for (column, scale) in scales.iter_mut().enumerate() {
        let peak = matrix
            .column(column)
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max);
        if peak > 0.0 && peak.is_finite() {
            *scale = peak.recip();
            let scale = *scale;
            matrix.column_mut(column).apply(|value| *value *= scale);
        }
    }
    if matrix
        .iter()
        .chain(rhs.iter())
        .any(|value| !value.is_finite())
    {
        return Err(SolveFailure::NonFinite);
    }
    let qr = QR::new(matrix);
    let upper = qr.r();
    let mut projected = rhs;
    qr.q_tr_mul(&mut projected);
    let (mut solution, null_basis) = truncated_solve(
        upper,
        &projected.rows(0, columns).into_owned(),
        preferred.is_some(),
    )
    .ok_or(SolveFailure::Diverged)?;
    if let (Some(range), Some(null_basis)) = (preferred, null_basis) {
        if null_basis.ncols() > 0 {
            // Move within the dependent directions until the preferred
            // coefficients are as small as they can be.
            let target = null_basis.rows_range(range.clone()).into_owned();
            let offset = -solution.rows_range(range).into_owned();
            let (shift, _) =
                truncated_solve(target, &offset, false).ok_or(SolveFailure::Diverged)?;
            solution += null_basis * shift;
        }
    }
    for (value, &scale) in solution.iter_mut().zip(&scales) {
        *value *= scale;
    }
    if solution.iter().any(|value| !value.is_finite()) {
        Err(SolveFailure::NonFinite)
    } else {
        Ok(solution)
    }
}

/// The overdetermined system of one solve in its unknowns: per response the
/// basis residues, then `D` and, if the model has it, `E`; with `σ`, its
/// coefficients last. Each
/// row pair is the real and the imaginary part of one sampled equation,
/// scaled by the response weight.
fn assemble(
    terms: &[Term],
    prepared: &Prepared,
    with_sigma: bool,
) -> (DMatrix<f64>, DVector<f64>, Option<std::ops::Range<usize>>) {
    let width = basis_width(terms);
    let per_response = prepared.per_response(width);
    let responses = prepared.entries.len();
    let sigma_offset = responses * per_response;
    let columns = sigma_offset + if with_sigma { width } else { 0 };
    let rows = 2 * prepared.s.len() * responses;
    let mut design = vec![0.0; rows * columns];
    let mut rhs = vec![0.0; rows];
    let mut basis = vec![Complex::from(0.0); width];
    for (sample, &s) in prepared.s.iter().enumerate() {
        fill_basis(terms, s, &mut basis);
        for response in 0..responses {
            let value = prepared.values[response][sample];
            let weight = prepared.weights[response];
            let real = 2 * (sample * responses + response);
            let offset = response * per_response;
            for (column, &g) in basis.iter().enumerate() {
                design[real * columns + offset + column] = g.re * weight;
                design[(real + 1) * columns + offset + column] = g.im * weight;
                if with_sigma {
                    let h = g * (-value);
                    design[real * columns + sigma_offset + column] = h.re * weight;
                    design[(real + 1) * columns + sigma_offset + column] = h.im * weight;
                }
            }
            design[real * columns + offset + width] = weight;
            if prepared.proportional {
                design[real * columns + offset + width + 1] = s.re * weight;
                design[(real + 1) * columns + offset + width + 1] = s.im * weight;
            }
            rhs[real] = value.re * weight;
            rhs[real + 1] = value.im * weight;
        }
    }
    let preferred = with_sigma.then(|| sigma_offset..sigma_offset + width);
    (
        DMatrix::from_row_slice(rows, columns, &design),
        DVector::from_column_slice(&rhs),
        preferred,
    )
}

/// The real state matrix of `σ(s) = 1 + cᵀ(sI − A)⁻¹b` with the poles of the
/// terms, and its eigenvalues, the zeros of `σ`.
fn sigma_zeros(terms: &[Term], sigma: &[f64]) -> Option<Vec<Complex<f64>>> {
    let size = basis_width(terms);
    let mut state = DMatrix::zeros(size, size);
    let mut input = DVector::zeros(size);
    let mut output = DVector::zeros(size);
    let mut row = 0;
    for term in terms {
        match *term {
            Term::Real(decay) => {
                state[(row, row)] = -decay;
                input[row] = 1.0;
                output[row] = sigma[row];
                row += 1;
            }
            Term::Pair(decay, frequency) => {
                state[(row, row)] = -decay;
                state[(row, row + 1)] = frequency;
                state[(row + 1, row)] = -frequency;
                state[(row + 1, row + 1)] = -decay;
                input[row] = 2.0;
                output[row] = sigma[row];
                output[row + 1] = sigma[row + 1];
                row += 2;
            }
        }
    }
    let zeros_matrix = state - input * output.transpose();
    let iterations = 50 * size * size;
    let (_, upper) = Schur::try_new(zeros_matrix, f64::EPSILON, iterations)?.unpack();
    Some(quasi_diagonal(&upper))
}

/// The eigenvalues of a real upper quasitriangular matrix: its diagonal
/// entries and the eigenvalues of its `2×2` blocks, as exact conjugate pairs.
fn quasi_diagonal(upper: &DMatrix<f64>) -> Vec<Complex<f64>> {
    let size = upper.nrows();
    let mut values = Vec::with_capacity(size);
    let mut row = 0;
    while row < size {
        if row + 1 < size && upper[(row + 1, row)] != 0.0 {
            let (a, b, c, d) = (
                upper[(row, row)],
                upper[(row, row + 1)],
                upper[(row + 1, row)],
                upper[(row + 1, row + 1)],
            );
            let half_trace = 0.5 * (a + d);
            let determinant = a * d - b * c;
            let discriminant = half_trace * half_trace - determinant;
            if discriminant >= 0.0 {
                let root = discriminant.sqrt();
                let first = if half_trace >= 0.0 {
                    half_trace + root
                } else {
                    half_trace - root
                };
                let second = if first == 0.0 {
                    0.0
                } else {
                    determinant / first
                };
                values.push(Complex::from(first));
                values.push(Complex::from(second));
            } else {
                let root = (-discriminant).sqrt();
                values.push(Complex::new(half_trace, root));
                values.push(Complex::new(half_trace, -root));
            }
            row += 2;
        } else {
            values.push(Complex::from(upper[(row, row)]));
            row += 1;
        }
    }
    values
}

/// The relocated poles with a positive real part reflected into the open left
/// half-plane. A non-finite pole or one on the imaginary axis is an error.
fn stabilize(poles: Vec<Complex<f64>>, iteration: usize) -> Result<Vec<Complex<f64>>, FitError> {
    let mut stable = Vec::with_capacity(poles.len());
    for mut pole in poles {
        if !pole.is_finite() {
            return Err(FitError::NonFinite {
                step: FitStep::PoleRelocation,
                iteration,
            });
        }
        if pole.re > 0.0 {
            pole.re = -pole.re;
        }
        if pole.re == 0.0 {
            return Err(FitError::UnstablePole { iteration, pole });
        }
        stable.push(pole);
    }
    Ok(stable)
}

/// The largest distance from a pole of either set to the nearest pole of the
/// other set, relative to the largest pole magnitude.
fn pole_shift(old: &[Complex<f64>], new: &[Complex<f64>]) -> f64 {
    let scale = old
        .iter()
        .chain(new)
        .map(|pole| pole.norm())
        .fold(0.0, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    let reach = |from: &[Complex<f64>], to: &[Complex<f64>]| {
        from.iter()
            .map(|pole| {
                to.iter()
                    .map(|other| (*pole - *other).norm())
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max)
    };
    reach(new, old).max(reach(old, new)) / scale
}

/// Runs the pole relocation until the shift is at most the tolerance.
fn relocate(
    mut terms: Vec<Term>,
    prepared: &Prepared,
    settings: &FitSettings,
) -> Result<(Vec<Term>, usize, f64), FitError> {
    let responses = prepared.entries.len();
    let mut iteration = 0;
    loop {
        iteration += 1;
        let (design, rhs, preferred) = assemble(&terms, prepared, true);
        let solution = least_squares(design, rhs, preferred)
            .map_err(|failure| failure.at(FitStep::PoleRelocation, iteration))?;
        let width = basis_width(&terms);
        let sigma = &solution.as_slice()[responses * prepared.per_response(width)..];
        let zeros =
            sigma_zeros(&terms, sigma).ok_or(FitError::PoleRelocationFailed { iteration })?;
        let new_poles = stabilize(zeros, iteration)?;
        let shift = pole_shift(&flat_poles(&terms), &new_poles);
        terms = terms_from_poles(&new_poles);
        if shift <= settings.tolerance {
            return Ok((terms, iteration, shift));
        }
        if iteration >= settings.max_iterations {
            return Err(FitError::NoConvergence {
                iterations: iteration,
                shift,
                tolerance: settings.tolerance,
            });
        }
    }
}

/// The poles, residues, `D` and `E` of a solution; `E` is zero if the model
/// has none.
struct Parts {
    poles: Vec<Complex<f64>>,
    residues: Vec<ComplexMatrix>,
    direct: RealMatrix,
    proportional: RealMatrix,
}

fn unpack(terms: &[Term], solution: &DVector<f64>, prepared: &Prepared) -> Parts {
    let ports = prepared.samples[0].nrows();
    let width = basis_width(terms);
    let per_response = prepared.per_response(width);
    let mut direct = RealMatrix::zeros(ports, ports);
    let mut proportional = RealMatrix::zeros(ports, ports);
    let mut residues: Vec<ComplexMatrix> = terms
        .iter()
        .map(|_| ComplexMatrix::zeros(ports, ports))
        .collect();
    for (response, &(row, column)) in prepared.entries.iter().enumerate() {
        let values = &solution.as_slice()[response * per_response..(response + 1) * per_response];
        let mirror = prepared.symmetric.then_some((column, row));
        for target in [Some((row, column)), mirror].into_iter().flatten() {
            direct[target] = values[width];
            if prepared.proportional {
                proportional[target] = values[width + 1];
            }
            let mut index = 0;
            for (term, residue) in terms.iter().zip(&mut residues) {
                residue[target] = match *term {
                    Term::Real(_) => Complex::from(values[index]),
                    Term::Pair(_, _) => Complex::new(values[index], values[index + 1]),
                };
                index += term.width();
            }
        }
    }
    let mut poles = Vec::with_capacity(terms.len());
    let mut all_residues = Vec::with_capacity(terms.len());
    for (term, residue) in terms.iter().zip(residues) {
        match *term {
            Term::Real(decay) => {
                poles.push(Complex::new(-decay, 0.0));
                all_residues.push(residue);
            }
            Term::Pair(decay, frequency) => {
                poles.push(Complex::new(-decay, frequency));
                poles.push(Complex::new(-decay, -frequency));
                all_residues.push(residue.clone());
                all_residues.push(residue.map(|value| value.conj()));
            }
        }
    }
    Parts {
        poles,
        residues: all_residues,
        direct,
        proportional,
    }
}

fn relative_rms_error(
    evaluate: impl Fn(Complex<f64>) -> ComplexMatrix,
    prepared: &Prepared,
) -> f64 {
    let ports = prepared.samples[0].nrows();
    let mut sum = 0.0;
    for (&s, sample) in prepared.s.iter().zip(&prepared.samples) {
        let fitted = evaluate(s);
        for row in 0..ports {
            for column in 0..ports {
                sum += (fitted[(row, column)] - sample[(row, column)]).norm_sqr();
            }
        }
    }
    if prepared.peak == 0.0 {
        return 0.0;
    }
    (sum / (prepared.s.len() * ports * ports) as f64).sqrt() / prepared.peak
}

/// The part of a fit that is common to every model: the sample count check,
/// the pole relocation and the residue identification.
fn identify(prepared: &Prepared, settings: &FitSettings) -> Result<(Parts, usize, f64), FitError> {
    let order = settings
        .conjugate_pairs
        .checked_mul(2)
        .and_then(|paired| settings.real_poles.checked_add(paired))
        .ok_or(FitError::Dimensions)?;
    let per_response = order
        .checked_add(1 + usize::from(prepared.proportional))
        .ok_or(FitError::Dimensions)?;
    let responses = prepared.entries.len();
    let unknowns = responses
        .checked_mul(per_response)
        .and_then(|residues| residues.checked_add(order))
        .ok_or(FitError::Dimensions)?;
    let equations_per_sample = responses.checked_mul(2).ok_or(FitError::Dimensions)?;
    let required = unknowns / equations_per_sample + 1;
    let count = prepared.s.len();
    if count < required {
        return Err(FitError::TooFewSamples {
            samples: count,
            required,
        });
    }
    // Relocation allocates this design matrix; residue identification has
    // the same row count and fewer columns.
    count
        .checked_mul(equations_per_sample)
        .and_then(|rows| rows.checked_mul(unknowns))
        .filter(|&elements| elements <= isize::MAX as usize / size_of::<f64>())
        .ok_or(FitError::Dimensions)?;
    let (terms, iterations, pole_shift) =
        relocate(initial_terms(prepared.band, settings), prepared, settings)?;
    let (design, rhs, _) = assemble(&terms, prepared, false);
    let solution = least_squares(design, rhs, None)
        .map_err(|failure| failure.at(FitStep::ResidueIdentification, iterations))?;
    Ok((unpack(&terms, &solution, prepared), iterations, pole_shift))
}

/// Identifies a stable reciprocal rational admittance from admittance samples;
/// see the module documentation for the algorithm, the settings and the input
/// policy. The result is a deterministic function of the samples and the
/// settings.
///
/// # Examples
///
/// A series RLC one-port, `Y = 1/(R + sL + 1/(sC))`, has one conjugate pole
/// pair:
///
/// ```
/// use sparam::network::{Complex, ComplexMatrix, YParameters};
/// use sparam::vecfit::{fit_admittance, FitSettings};
///
/// let (r, l, c) = (10.0, 10.0e-9, 1.0e-12);
/// let frequencies: Vec<f64> = (0..60)
///     .map(|i| 1.0e8 * 10.0_f64.powf(i as f64 / 20.0))
///     .collect();
/// let matrices = frequencies
///     .iter()
///     .map(|&f| {
///         let s = Complex::new(0.0, 2.0 * std::f64::consts::PI * f);
///         ComplexMatrix::from_element(1, 1, 1.0 / (r + s * l + 1.0 / (s * c)))
///     })
///     .collect();
/// let samples = YParameters::new(frequencies, matrices).unwrap();
/// let settings = FitSettings {
///     real_poles: 0,
///     conjugate_pairs: 1,
///     max_iterations: 30,
///     tolerance: 1.0e-6,
///     reciprocity_tolerance: 1.0e-9,
/// };
///
/// let fit = fit_admittance(&samples, &settings).unwrap();
///
/// assert!(fit.model().is_stable());
/// assert_eq!(fit.model().poles().len(), 2);
/// assert!(fit.rms_error() < 1.0e-9);
/// ```
pub fn fit_admittance(
    samples: &YParameters,
    settings: &FitSettings,
) -> Result<FitResult, FitError> {
    validate_settings(settings)?;
    let form = Form {
        symmetry: Some(settings.reciprocity_tolerance),
        proportional: true,
        weight_floor: 0.0,
    };
    let prepared = Prepared::new(samples.frequencies(), samples.matrices(), form)?;
    let (parts, iterations, pole_shift) = identify(&prepared, settings)?;
    let model = RationalAdmittance::new(
        parts.poles,
        parts.residues,
        parts.direct,
        parts.proportional,
    )
    .map_err(|_| FitError::NonFinite {
        step: FitStep::ResidueIdentification,
        iteration: iterations,
    })?;
    let rms_error = relative_rms_error(|s| model.evaluate_at(s), &prepared);
    Ok(FitResult {
        model,
        iterations,
        pole_shift,
        rms_error,
    })
}

/// Identifies a model from the admittance samples of a network, the same port
/// order as [`Network::matrices`]. The port references stay with the caller:
/// `fit.model().to_admittance(frequencies)?.to_scattering(references)`
/// converts the fit back to scattering parameters.
///
/// Despite its name this fits `Y`, so the network must have an admittance
/// matrix and be reciprocal; [`fit_scattering_direct`] fits `S` itself.
pub fn fit_scattering(network: &Network, settings: &FitSettings) -> Result<FitResult, FitError> {
    let samples = network.to_admittance().map_err(FitError::Network)?;
    fit_admittance(&samples, settings)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex<f64> {
        Complex::new(re, im)
    }

    #[test]
    fn canonical_order_moves_residue_buffers_in_stable_order() {
        let poles = [c(-2.0, -3.0), c(-1.0, 0.0), c(-2.0, 3.0), c(-1.0, 0.0)];
        let residues = poles.map(|pole| ComplexMatrix::from_element(1, 1, pole));
        let expected = [1, 3, 2, 0].map(|index| residues[index].as_ptr());

        let (_, ordered) = canonical_order(&poles, residues.into()).unwrap();
        let buffers: Vec<_> = ordered.iter().map(|residue| residue.as_ptr()).collect();
        assert_eq!(buffers, expected);
    }

    #[test]
    fn least_squares_solves_an_overdetermined_system() {
        let design = DMatrix::from_row_slice(4, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0]);
        let rhs = DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0]);
        let solution = least_squares(design, rhs, None).unwrap();
        // Rows: x = 1, y = 2, x + y = 3, 2x + y = 4: exact.
        assert!((solution[0] - 1.0).abs() < 1e-12);
        assert!((solution[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn least_squares_equilibrates_wide_column_scales() {
        let design = DMatrix::from_row_slice(
            4,
            2,
            &[1.0e-9, 0.0, 0.0, 1.0e11, 1.0e-9, 1.0e11, 2.0e-9, 1.0e11],
        );
        let rhs = DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0]);
        let solution = least_squares(design, rhs, None).unwrap();
        assert!((solution[0] - 1.0e9).abs() < 1e-3);
        assert!((solution[1] - 2.0e-11).abs() < 1e-22);
    }

    #[test]
    fn least_squares_returns_the_smallest_solution_of_a_dependent_system() {
        // x + 2·y1 + 2·y2 = 5, z = 1, 2x + 4·y1 + 4·y2 = 10, z = 1: the three
        // first unknowns are not determined individually.
        let design = DMatrix::from_row_slice(
            4,
            4,
            &[
                1.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        );
        let rhs = DVector::from_column_slice(&[5.0, 1.0, 10.0, 1.0]);
        let solution = least_squares(design.clone(), rhs.clone(), None).unwrap();
        // Equilibrated, the three columns coincide and each takes a third;
        // back in column units that is 5/3, 5/6, 5/6.
        let expected = [5.0 / 3.0, 5.0 / 6.0, 5.0 / 6.0, 1.0];
        for (value, &want) in solution.iter().zip(&expected) {
            assert!((value - want).abs() < 1e-12, "{solution}");
        }

        // Preferring y1 and y2 leaves x to carry the whole equation.
        let solution = least_squares(design, rhs, Some(1..3)).unwrap();
        let expected = [5.0, 0.0, 0.0, 1.0];
        for (value, &want) in solution.iter().zip(&expected) {
            assert!((value - want).abs() < 1e-12, "{solution}");
        }
    }

    #[test]
    fn least_squares_is_right_where_the_unchecked_decomposition_is_not() {
        // Columns 0 and 3 are equal, so the design has rank 3. Every column
        // has peak 1, so the triangular factor the solve decomposes is that
        // of the Householder QR, and nalgebra 0.35.0 decomposes it wrongly.
        // A fixed release makes the first assertion fail; the solve below then
        // takes the checked nalgebra path instead of the fallback.
        #[rustfmt::skip]
        let design = DMatrix::from_row_slice(6, 4, &[
            0.0, -0.5, -0.75, 0.0,
            1.0, 0.5, 1.0, 1.0,
            -0.5, -0.5, 0.5, -0.5,
            -0.75, -0.75, 0.0, -0.75,
            0.25, -1.0, 1.0, 0.25,
            -0.75, 1.0, 0.75, -0.75,
        ]);
        let upper = QR::new(design.clone()).r();
        let error = crate::svd::unchecked_error(&upper, 5.0 * f64::EPSILON, 1400);
        assert!(error > 1e-9, "reconstruction error {error}");
        // A consistent right-hand side whose smallest solution is known.
        let smallest = DVector::from_column_slice(&[1.0, 2.0, 3.0, 1.0]);
        let rhs = &design * &smallest;
        let solution = least_squares(design.clone(), rhs.clone(), None).unwrap();
        assert!((&design * &solution - &rhs).amax() < 1e-13, "{solution}");
        assert!((&solution - &smallest).amax() < 1e-13, "{solution}");
        // Preferring column 3 moves its share to column 0, through the
        // re-solve on the basis of the dependent direction.
        let solution = least_squares(design.clone(), rhs.clone(), Some(3..4)).unwrap();
        let expected = DVector::from_column_slice(&[2.0, 2.0, 3.0, 0.0]);
        assert!((&solution - &expected).amax() < 1e-13, "{solution}");
    }

    #[test]
    fn least_squares_rejects_non_finite_input() {
        let design = DMatrix::from_row_slice(2, 1, &[1.0, f64::INFINITY]);
        let rhs = DVector::from_column_slice(&[1.0, 2.0]);
        assert_eq!(
            least_squares(design, rhs, None),
            Err(SolveFailure::NonFinite)
        );
    }

    #[test]
    fn sigma_zeros_are_the_zeros_of_the_numerator() {
        // σ(s) = 1 + 0.5/(s + 3) vanishes at −3.5.
        assert_eq!(
            sigma_zeros(&[Term::Real(3.0)], &[0.5]).unwrap(),
            vec![c(-3.5, 0.0)]
        );
        // σ(s) = 1 + (0.5 ± j0)/(s + 1 ∓ j2) = 1 + (s + 1)/((s + 1)² + 4) vanishes
        // where (s + 1)² + (s + 1) + 4 = 0.
        let pair = sigma_zeros(&[Term::Pair(1.0, 2.0)], &[0.5, 0.0]).unwrap();
        let root = 3.75_f64.sqrt();
        assert_eq!(pair.len(), 2);
        assert!((pair[0] - c(-1.5, root)).norm() < 1e-14);
        assert!((pair[1] - c(-1.5, -root)).norm() < 1e-14);

        // With both terms and an imaginary σ residue, every zero solves σ = 0.
        let terms = [Term::Real(3.0), Term::Pair(1.0, 2.0)];
        let zeros = sigma_zeros(&terms, &[0.5, 2.0, 1.0]).unwrap();
        assert_eq!(zeros.len(), 3);
        for &zero in &zeros {
            let value = Complex::from(1.0)
                + Complex::from(0.5) / (zero + 3.0)
                + c(2.0, 1.0) / (zero - c(-1.0, 2.0))
                + c(2.0, -1.0) / (zero - c(-1.0, -2.0));
            assert!(value.norm() < 1e-12, "{zero}: {value}");
            assert!(zeros.contains(&zero.conj()), "{zero} has no partner");
        }
    }

    #[test]
    fn stabilize_reflects_and_rejects_the_axis() {
        let reflected = stabilize(vec![c(1.0, 2.0), c(1.0, -2.0), c(-1.0, 0.0)], 1).unwrap();
        assert_eq!(reflected, vec![c(-1.0, 2.0), c(-1.0, -2.0), c(-1.0, 0.0)]);
        assert_eq!(
            stabilize(vec![c(0.0, 1.0)], 2),
            Err(FitError::UnstablePole {
                iteration: 2,
                pole: c(0.0, 1.0)
            })
        );
        assert_eq!(
            stabilize(vec![c(f64::NAN, 0.0)], 3),
            Err(FitError::NonFinite {
                step: FitStep::PoleRelocation,
                iteration: 3
            })
        );
    }

    #[test]
    fn pole_shift_is_relative_and_order_free() {
        let old = vec![c(-1.0, 0.0), c(-2.0, 5.0), c(-2.0, -5.0)];
        let same_shuffled = vec![c(-2.0, -5.0), c(-1.0, 0.0), c(-2.0, 5.0)];
        assert_eq!(pole_shift(&old, &same_shuffled), 0.0);
        let moved = vec![c(-1.0, 0.0), c(-2.0, 5.2), c(-2.0, -5.2)];
        assert!((pole_shift(&old, &moved) - 0.2 / (31.04_f64).sqrt()).abs() < 1e-15);
        assert_eq!(pole_shift(&[], &[]), 0.0);
    }

    #[test]
    fn initial_terms_are_log_spaced_on_the_band() {
        let settings = FitSettings {
            real_poles: 2,
            conjugate_pairs: 2,
            max_iterations: 5,
            tolerance: 1.0,
            reciprocity_tolerance: 0.0,
        };
        let terms = initial_terms((1.0, 100.0), &settings);
        assert_eq!(
            terms,
            vec![
                Term::Real(geometric_spacing(1.0, 100.0, 0, 2)),
                Term::Real(geometric_spacing(1.0, 100.0, 1, 2)),
                Term::Pair(3.1622776601683795 / 100.0, 3.1622776601683795),
                Term::Pair(31.622776601683792 / 100.0, 31.622776601683792),
            ]
        );
        let (low, high) = band_of(&[0.0, 1.0, 10.0, 10.0]);
        let angular = 2.0 * std::f64::consts::PI;
        assert!((low - angular).abs() < 1e-12);
        assert!((high - 10.0 * angular).abs() < 1e-12);
    }

    #[test]
    fn basis_matches_the_partial_fractions() {
        let terms = [Term::Real(3.0), Term::Pair(1.0, 2.0)];
        let s = c(0.0, 7.0);
        let mut basis = vec![c(0.0, 0.0); 3];
        fill_basis(&terms, s, &mut basis);
        let (u, v) = (0.7, -0.4);
        let direct = Complex::from(0.9) / (s + 3.0)
            + c(u, v) / (s - c(-1.0, 2.0))
            + c(u, -v) / (s - c(-1.0, -2.0));
        let via_basis = basis[0] * 0.9 + basis[1] * u + basis[2] * v;
        assert!((direct - via_basis).norm() < 1e-15);
    }

    #[test]
    fn quasi_diagonal_splits_real_blocks_and_pairs() {
        let upper = DMatrix::from_row_slice(
            4,
            4,
            &[
                -3.5, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0, 0.0, 0.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        );
        let values = quasi_diagonal(&upper);
        assert_eq!(values.len(), 4);
        assert!(values.contains(&c(-3.5, 0.0)));
        assert!(values.contains(&c(0.0, 0.0)));
        assert!(values.contains(&c(-1.0, 2.0)));
        assert!(values.contains(&c(-1.0, -2.0)));
    }
}
