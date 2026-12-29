//! Passivity enforcement by a constrained least-squares perturbation of the
//! residues of a [`RationalAdmittance`].
//!
//! [`enforce_passivity`] repairs a fitted model that
//! [`super::verify_passivity`] reports as [`Verdict::Violating`]. Only the
//! residues change. The poles, the direct term `D` and the proportional term
//! `E` are kept, so a stable model stays stable, and the new residues are
//! built symmetric, real on real poles and in conjugate pairs on complex
//! poles, so the model stays reciprocal and real. A violation of the fixed
//! terms is reported, not repaired: an `E` that is not positive semidefinite,
//! or a `D` that is not, which is a violation of `Re Y(jω)` at infinity.
//!
//! # Method
//!
//! The unknowns are the entries of the upper triangles of the residues: one
//! real number per entry for a real pole, the real and the imaginary part
//! for a conjugate pair. With `x` the perturbation of these unknowns from the
//! input, `Y(·; x)` the model with the perturbed residues and `S(f; x)` its
//! scattering matrix at a sample frequency `f` for the references of the
//! samples, the enforcement looks for the smallest change of the sampled
//! response,
//!
//! ```text
//! Σ_f Σ_ij |S_ij(f; x) − S_ij(f; 0)|²  →  min,
//! ```
//!
//! subject to `Re Y(jω; x)` positive semidefinite at every frequency. Both
//! are replaced by first-order approximations, which makes the problem a
//! quadratic program:
//!
//! * The objective is formed once, at the input. The conversion to
//!   scattering parameters is `S = (I − A)(I + A)⁻¹` with
//!   `A = Z₀^{½} Y Z₀^{½}`, whose differential is
//!   `dS = −2 W Z₀^{½} dY Z₀^{½} W` with `W = (I + A)⁻¹`, and `dY` is
//!   linear in `x`. The normal matrix `Jᵀ J` of `dS` is equilibrated to a
//!   unit diagonal.
//! * Every eigenvector `v` of `Re Y(jω; xₖ)` at the current residues `xₖ`
//!   gives the constraint `vᵀ Re Y(jω; x) v ≥ 0`, a linear form in `x`.
//!
//! The program is solved by the dual active-set method of Goldfarb and
//! Idnani, which starts from the unperturbed residues and adds the
//! constraints as it finds them violated; see [`solve_qp`]. The perturbed
//! model is verified, and while the verdict is still [`Verdict::Violating`]
//! the constraints are linearized again at the new residues and the program
//! is solved again, as in the enforcement of Gustavsen and Semlyen (2001).
//! The frozen eigenvectors are why more than one solve can be needed: the
//! constraint is exact for the direction `v`, not for the smallest
//! eigenvalue, whose eigenvector moves with the residues. From the second
//! solve on, the objective carries the curvature of the constraints that
//! were binding, the Hessian of the Lagrangian as in sequential quadratic
//! programming (Boggs and Tolle, 1995): to second order the smallest
//! eigenvalue moves by `Σⱼ (wⱼᵀ ΔG v)²/(λ − λⱼ)`, a negative quadratic
//! form in the perturbation, and adding its negative to the objective makes
//! the solve anticipate it. The fixed point is the same, since the term
//! vanishes at the solution.
//!
//! # Size limit
//!
//! The program is dense: with `n` unknowns and `m` constraints it holds
//! `m·n` row entries and several `n × n` matrices. Their size is estimated
//! before they are allocated, and a repair that would need more than
//! [`MAX_WORKING_SET_BYTES`] is [`EnforcementError::TooLarge`]. This is
//! narrower than the [`MAX_STATES`] of the verification: many ports make many
//! unknowns and constraints per state.
//!
//! # Constraint frequencies
//!
//! Constraints are placed at the frequencies of the diagnostic sweep of the
//! verification ([`SWEEP_POINTS`] points from 0 Hz to ten times the largest
//! sample frequency) and, inside every violation interval the verification
//! reports, at its ends, at its worst frequency, at [`INTERVAL_SAMPLES`]
//! interior points and at a geometric sequence of points around the worst
//! frequency. An interval that is open at infinity also gets
//! [`OPEN_INTERVAL_DOUBLINGS`] doublings beyond the sweep. Every eigenvector
//! at every one of these frequencies gives a constraint, so that a
//! perturbation repairing one violation cannot create another where
//! `Re Y` is merely small.
//!
//! # Target and stopping
//!
//! The constraints aim at the boundary `λ = 0` itself, because the
//! semidefinite boundary is passive (see the module documentation of
//! [`super`]); the corrected model may touch it. Every iteration ends with a
//! verification of the perturbed model. [`Verdict::Passive`] is the success:
//! the result carries that [`PassivityReport`], the root mean square of the
//! complex S-parameter deviation from the samples before and after the
//! correction, and the model. [`Verdict::Violating`] continues;
//! [`EnforcementError::NoConvergence`] reports a model that still violates
//! after [`EnforcementSettings::max_iterations`] solves, or a solve that no
//! longer moves the residues. Any other verdict is an error, so an unstable,
//! inconclusive or unsupported verification is never a success.
//!
//! # References
//!
//! * B. Gustavsen and A. Semlyen, "Enforcing passivity for admittance
//!   matrices approximated by rational functions," *IEEE Trans. Power Syst.*,
//!   vol. 16, no. 1, pp. 97–104, 2001.
//! * D. Goldfarb and A. Idnani, "A numerically stable dual method for
//!   solving strictly convex quadratic programs," *Math. Program.*, vol. 27,
//!   no. 1, pp. 1–33, 1983.
//! * P. T. Boggs and J. W. Tolle, "Sequential quadratic programming," *Acta
//!   Numer.*, vol. 4, pp. 1–51, 1995.

use std::fmt;

use nalgebra::{DMatrix, DVector};

use super::{
    min_eigenvalue, rounding_bound, verify_passivity, PassivityError, PassivityReport, Unresolved,
    Verdict, MAX_STATES, SWEEP_POINTS,
};
use crate::network::{y_to_s, ComplexMatrix, Network, NetworkError};
use crate::svd::Factors;
use crate::vecfit::{Complex, ModelError, RationalAdmittance, RealMatrix};

const TAU: f64 = 2.0 * std::f64::consts::PI;
/// Largest estimated size, in bytes, of the dense matrices of a repair.
pub const MAX_WORKING_SET_BYTES: u64 = 1 << 30;
/// Dense `unknowns × unknowns` matrices alive at once, an upper estimate over
/// the normal matrix, the objective, its curvature and factorizations, and
/// the active set of the solve.
const SQUARE_MATRICES: u64 = 12;
/// Tikhonov term added to the unit diagonal of the equilibrated normal
/// matrix, which keeps it positive definite when the unknowns are dependent.
const REGULARIZATION: f64 = 1e-10;
/// Fraction of the bound and the value of a constraint below which it counts
/// as met.
const CONSTRAINT_TOLERANCE: f64 = 1e-12;
/// Fraction of the curvature of the unconstrained direction below which a
/// constraint counts as dependent on the active set.
const DEPENDENCY_TOLERANCE: f64 = 1e-10;
/// Fraction of the largest singular value below which a direction of the
/// Schur complement counts as dependent.
const RANK_TOLERANCE: f64 = 1e-10;
/// Change of the scaled unknowns, relative to their size, below which a
/// solve counts as making no progress.
const STALL_TOLERANCE: f64 = 1e-14;
/// Fraction of the largest eigenvalue magnitude below which an eigenvalue gap
/// is too small for the curvature term of that pair of eigenvectors.
const CURVATURE_GAP: f64 = 1e-6;
/// Interior constraint frequencies per violation interval.
const INTERVAL_SAMPLES: usize = 8;
/// Doublings of the sweep end for a violation interval open at infinity.
const OPEN_INTERVAL_DOUBLINGS: usize = 20;

/// Settings of a passivity enforcement; see the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnforcementSettings {
    /// Maximum number of constrained least-squares solves, at least one.
    pub max_iterations: usize,
}

/// The outcome of a successful enforcement.
#[derive(Debug, Clone, PartialEq)]
pub struct EnforcementResult {
    model: RationalAdmittance,
    iterations: usize,
    original_error: f64,
    corrected_error: f64,
    report: PassivityReport,
}

impl EnforcementResult {
    /// The corrected model, [`Verdict::Passive`] under [`Self::report`].
    /// It has the poles, `D` and `E` of the input.
    pub fn model(&self) -> &RationalAdmittance {
        &self.model
    }

    /// Constrained least-squares solves performed; zero for an input that
    /// was already passive.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Root mean square of `|S_model − S_sample|` of the input model over
    /// all samples and matrix entries, for the references of the samples;
    /// dimensionless.
    pub fn original_rms_error(&self) -> f64 {
        self.original_error
    }

    /// The same error of the corrected model.
    pub fn corrected_rms_error(&self) -> f64 {
        self.corrected_error
    }

    /// The verification of the corrected model; its verdict is
    /// [`Verdict::Passive`].
    pub fn report(&self) -> &PassivityReport {
        &self.report
    }
}

/// Everything that can go wrong while enforcing passivity; see the module
/// documentation for the method and the stopping rule. No variant carries a
/// corrected model.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum EnforcementError {
    /// The verification could not be started; see [`super::verify_passivity`].
    Passivity(PassivityError),
    /// The model has no scattering parameters at some sample frequency; see
    /// [`Network::reference_impedances`] and [`super::super::network::y_to_s`].
    Scattering(NetworkError),
    /// A pole has a non-negative real part.
    Unstable,
    /// Passivity of the input or of a perturbed model could not be decided.
    Inconclusive(Unresolved),
    /// The state dimension, ports times poles, exceeds [`MAX_STATES`].
    Unsupported,
    /// The direct term `D` is not positive semidefinite, so `Re Y(jω)`
    /// violates at infinity and no residue change can repair it.
    DirectTerm {
        /// `λ_min(D)` in siemens.
        min_eigenvalue: f64,
    },
    /// The proportional term `E` is not positive semidefinite; no residue
    /// change can repair it.
    ProportionalTerm {
        /// `λ_min(E)` in farad.
        min_eigenvalue: f64,
    },
    /// The repair needs more than [`MAX_WORKING_SET_BYTES`] of memory.
    TooLarge {
        /// Residue unknowns.
        unknowns: usize,
        /// Linearized constraints, frequencies times ports.
        constraints: usize,
    },
    /// The S-parameter error against the samples is outside the finite `f64`
    /// range.
    ErrorOutOfRange,
    /// `max_iterations` is zero.
    IterationLimit {
        /// The offending limit.
        limit: usize,
    },
    /// The linearized constraints of an iteration contradict each other.
    Infeasible {
        /// 1-based iteration.
        iteration: usize,
    },
    /// The constrained least-squares solve of an iteration did not converge.
    SolveFailed {
        /// 1-based iteration.
        iteration: usize,
    },
    /// A solve produced a value outside the finite `f64` range.
    NonFinite {
        /// 1-based iteration.
        iteration: usize,
    },
    /// The model still violates passivity after the iteration limit, or a
    /// solve no longer moves the residues.
    NoConvergence {
        /// Constrained solves performed.
        iterations: usize,
    },
}

impl fmt::Display for EnforcementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Passivity(error) => write!(f, "the verification could not start: {error}"),
            Self::Scattering(error) => write!(
                f,
                "the model has no scattering parameters at some sample: {error}"
            ),
            Self::Unstable => write!(
                f,
                "the model has a pole with a non-negative real part; only a stable model can be repaired"
            ),
            Self::Inconclusive(reason) => write!(
                f,
                "passivity could not be decided numerically: {}",
                describe(reason)
            ),
            Self::Unsupported => write!(
                f,
                "the model has more than {MAX_STATES} states (ports times poles); the continuous passivity test does not support it"
            ),
            Self::DirectTerm { min_eigenvalue } => write!(
                f,
                "the direct term D is not positive semidefinite (λ_min = {min_eigenvalue:e} S); a residue perturbation cannot repair it"
            ),
            Self::ProportionalTerm { min_eigenvalue } => write!(
                f,
                "the proportional term E is not positive semidefinite (λ_min = {min_eigenvalue:e} F); a residue perturbation cannot repair it"
            ),
            Self::TooLarge {
                unknowns,
                constraints,
            } => write!(
                f,
                "a repair with {unknowns} unknowns and {constraints} constraints needs more than the {MAX_WORKING_SET_BYTES} bytes that enforcement supports"
            ),
            Self::ErrorOutOfRange => write!(
                f,
                "the S-parameter error against the samples is outside the finite f64 range"
            ),
            Self::IterationLimit { limit } => {
                write!(f, "max_iterations must be at least one, got {limit}")
            }
            Self::Infeasible { iteration } => write!(
                f,
                "the linearized passivity constraints of iteration {iteration} contradict each other"
            ),
            Self::SolveFailed { iteration } => write!(
                f,
                "the constrained least-squares solve of iteration {iteration} did not converge"
            ),
            Self::NonFinite { iteration } => write!(
                f,
                "the constrained least-squares solve of iteration {iteration} produced a value outside the finite f64 range"
            ),
            Self::NoConvergence { iterations } => write!(
                f,
                "the model still violates passivity after {iterations} constrained least-squares solve(s)"
            ),
        }
    }
}

impl std::error::Error for EnforcementError {}

fn describe(reason: &Unresolved) -> &'static str {
    match reason {
        Unresolved::Rounding => "the rounding error of the conductance can exceed the tolerance",
        Unresolved::PoleSpread => "the pole magnitudes spread over more than the supported range",
        Unresolved::Eigenvalues => "the eigenvalue computation of the crossover test failed",
    }
}

/// One real unknown: an entry of the residue of a real pole, or the real
/// (`quadrature` clear) or the imaginary part (`quadrature` set) of an entry
/// of the residue at the pole of a conjugate pair that has the positive
/// imaginary part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Unknown {
    pole: usize,
    row: usize,
    column: usize,
    quadrature: bool,
}

/// The residue unknowns of a model and their basis values.
#[derive(Debug, Clone, PartialEq)]
struct Basis {
    poles: Vec<Complex<f64>>,
    unknowns: Vec<Unknown>,
}

impl Basis {
    fn new(model: &RationalAdmittance) -> Self {
        let poles = model.poles().to_vec();
        let ports = model.ports();
        let mut unknowns = Vec::new();
        for (pole, value) in poles.iter().enumerate() {
            if value.im < 0.0 {
                continue;
            }
            for row in 0..ports {
                for column in row..ports {
                    unknowns.push(Unknown {
                        pole,
                        row,
                        column,
                        quadrature: false,
                    });
                    if value.im > 0.0 {
                        unknowns.push(Unknown {
                            pole,
                            row,
                            column,
                            quadrature: true,
                        });
                    }
                }
            }
        }
        Self { poles, unknowns }
    }

    /// What a unit of the unknown adds to its admittance entry at `jω`.
    fn admittance(&self, index: usize, omega: f64) -> Complex<f64> {
        let unknown = &self.unknowns[index];
        let axis = Complex::new(0.0, omega);
        let up = axis - self.poles[unknown.pole];
        if self.poles[unknown.pole].im == 0.0 {
            return up.inv();
        }
        let down = axis - self.poles[unknown.pole + 1];
        if unknown.quadrature {
            Complex::new(0.0, 1.0) * (up.inv() - down.inv())
        } else {
            up.inv() + down.inv()
        }
    }

    /// The model with `perturbation` added to its residues: the new residues
    /// are symmetric, and a conjugate pair carries conjugate residues.
    fn apply(
        &self,
        model: &RationalAdmittance,
        perturbation: &[f64],
    ) -> Result<RationalAdmittance, ModelError> {
        let mut residues = model.residues().to_vec();
        for (unknown, &delta) in self.unknowns.iter().zip(perturbation) {
            let value = if unknown.quadrature {
                Complex::new(0.0, delta)
            } else {
                Complex::from(delta)
            };
            let residue = &mut residues[unknown.pole];
            residue[(unknown.row, unknown.column)] += value;
            if unknown.row != unknown.column {
                residue[(unknown.column, unknown.row)] += value;
            }
        }
        for (pole, value) in self.poles.iter().enumerate() {
            if value.im > 0.0 {
                residues[pole + 1] = residues[pole].map(|entry| entry.conj());
            }
        }
        RationalAdmittance::new(
            self.poles.clone(),
            residues,
            model.direct().clone(),
            model.proportional().clone(),
        )
    }
}

/// Root mean square of the complex deviation of the scattering parameters of
/// `model` from the samples, over all samples and matrix entries.
fn rms_scattering_error(
    model: &RationalAdmittance,
    samples: &Network,
) -> Result<f64, EnforcementError> {
    let scattering = model
        .to_admittance(samples.frequencies())
        .and_then(|admittance| admittance.to_scattering(samples.reference_impedances()))
        .map_err(EnforcementError::Scattering)?;
    let deviations: Vec<f64> = scattering
        .matrices()
        .iter()
        .zip(samples.matrices())
        .flat_map(|(fitted, sample)| fitted.iter().zip(sample.iter()))
        .map(|(a, b)| (a - b).norm())
        .collect();
    root_mean_square(&deviations).ok_or(EnforcementError::ErrorOutOfRange)
}

/// The root mean square of non-negative values, scaled by the largest so that
/// no square overflows or underflows; `None` when it is not finite.
fn root_mean_square(values: &[f64]) -> Option<f64> {
    if !values.iter().all(|value| value.is_finite()) {
        return None;
    }
    let largest = values.iter().copied().fold(0.0, f64::max);
    if largest == 0.0 {
        return Some(0.0);
    }
    let sum: f64 = values.iter().map(|value| (value / largest).powi(2)).sum();
    Some(largest * (sum / values.len() as f64).sqrt())
}

/// Rejects a repair whose dense matrices would exceed
/// [`MAX_WORKING_SET_BYTES`], for `frequencies` constraint frequencies.
fn check_working_set(
    unknowns: usize,
    ports: usize,
    frequencies: usize,
) -> Result<(), EnforcementError> {
    let constraints = frequencies.saturating_mul(ports);
    let (n, p, m) = (unknowns as u64, ports as u64, constraints as u64);
    // The rows of the constraints, their eigenvectors and those coupled to
    // the smallest one, the square matrices and the Jacobian of a sample.
    let bytes = m
        .saturating_mul(n.saturating_add(p.saturating_mul(2)))
        .saturating_add(SQUARE_MATRICES.saturating_mul(n.saturating_mul(n)))
        .saturating_add(p.saturating_mul(p).saturating_mul(n).saturating_mul(2))
        .saturating_mul(8);
    if bytes > MAX_WORKING_SET_BYTES {
        return Err(EnforcementError::TooLarge {
            unknowns,
            constraints,
        });
    }
    Ok(())
}

/// The normal matrix `Jᵀ J` of the differential of the scattering parameters
/// with respect to the unknowns, over the samples: the Hessian of the
/// linearized squared change `Σ |dS|²`.
fn normal_matrix(
    basis: &Basis,
    model: &RationalAdmittance,
    samples: &Network,
) -> Result<RealMatrix, NetworkError> {
    let ports = model.ports();
    let references = samples.reference_impedances();
    let count = basis.unknowns.len();
    let roots: Vec<f64> = references
        .iter()
        .map(|reference| reference.sqrt())
        .collect();
    let identity = ComplexMatrix::identity(ports, ports);
    let mut normal = RealMatrix::zeros(count, count);
    let mut jacobian = RealMatrix::zeros(2 * ports * ports, count);
    for &frequency in samples.frequencies() {
        let admittance = model.evaluate(frequency);
        // S = 2·W − I with W = (I + Z₀^{½} Y Z₀^{½})⁻¹.
        let scattering = y_to_s(&admittance, references)?;
        let w = (&scattering + &identity).map(|value| value * 0.5);
        let omega = TAU * frequency;
        for (index, unknown) in basis.unknowns.iter().enumerate() {
            let factor = -2.0
                * basis.admittance(index, omega)
                * (roots[unknown.row] * roots[unknown.column]);
            let (r, c) = (unknown.row, unknown.column);
            // W E_rc W = w_c w_rᵀ; the mirror entry adds w_r w_cᵀ.
            let change = ComplexMatrix::from_fn(ports, ports, |i, j| {
                if r == c {
                    factor * w[(i, c)] * w[(r, j)]
                } else {
                    factor * (w[(i, c)] * w[(r, j)] + w[(i, r)] * w[(c, j)])
                }
            });
            for i in 0..ports {
                for j in 0..ports {
                    let row = 2 * (i * ports + j);
                    jacobian[(row, index)] = change[(i, j)].re;
                    jacobian[(row + 1, index)] = change[(i, j)].im;
                }
            }
        }
        normal += jacobian.tr_mul(&jacobian);
    }
    Ok(normal)
}

/// The constraint frequencies: the diagnostic sweep and samples inside every
/// violation interval, ascending and without duplicates.
fn constraint_frequencies(report: &PassivityReport, stop_hz: f64) -> Vec<f64> {
    let mut frequencies: Vec<f64> = (0..SWEEP_POINTS)
        .map(|k| stop_hz * (k as f64 / (SWEEP_POINTS - 1) as f64))
        .collect();
    for violation in &report.violations {
        let start = violation.start_hz;
        frequencies.push(start);
        if let Some(worst) = violation.worst_hz {
            frequencies.push(worst);
        }
        match violation.end_hz {
            Some(end) => {
                frequencies.push(end);
                for k in 1..INTERVAL_SAMPLES {
                    frequencies.push(start + (end - start) * (k as f64 / INTERVAL_SAMPLES as f64));
                }
                // Clustered on both sides of the worst frequency, where the
                // next dip of a perturbed model is to be expected.
                if let Some(worst) = violation.worst_hz {
                    for k in 2..=12 {
                        let reach = (end - start).max(1.0) * 2.0_f64.powi(-k);
                        frequencies.push((worst - reach).max(start));
                        frequencies.push((worst + reach).min(end));
                    }
                }
            }
            None => {
                let base = start.max(stop_hz);
                frequencies
                    .extend((1..=OPEN_INTERVAL_DOUBLINGS).map(|k| base * 2.0_f64.powi(k as i32)));
            }
        }
    }
    frequencies.retain(|frequency| frequency.is_finite());
    frequencies.sort_by(f64::total_cmp);
    frequencies.dedup();
    frequencies
}

/// One linearized passivity constraint: the eigenvector `v` of the smallest
/// eigenvalue of `Re Y(jω)` at `frequency` when the constraint was formed,
/// with the other eigenpairs of that matrix.
#[derive(Debug, Clone, PartialEq)]
struct Constraint {
    frequency: f64,
    eigenvalue: f64,
    vector: DVector<f64>,
    others: Vec<(f64, DVector<f64>)>,
    /// Norm of the row before it was normalized, in the scaled unknowns.
    norm: f64,
}

/// The linearized passivity constraints at `point`: one per eigenvector `v`
/// at every constraint frequency, with rows `a` and bounds `b` in the
/// equilibrated unknowns such that `aᵀ point ≥ b` means
/// `vᵀ Re Y(jω; x) v ≥ 0` to first order. Rows have unit norm.
fn linearize(
    basis: &Basis,
    model: &RationalAdmittance,
    report: &PassivityReport,
    stop_hz: f64,
    point: &DVector<f64>,
    scales: &[f64],
) -> (Vec<Constraint>, Vec<DVector<f64>>, Vec<f64>) {
    let count = basis.unknowns.len();
    let mut constraints = Vec::new();
    let mut rows = Vec::new();
    let mut bounds = Vec::new();
    let mut conductances = vec![0.0; count];
    for frequency in constraint_frequencies(report, stop_hz) {
        let omega = TAU * frequency;
        for (index, conductance) in conductances.iter_mut().enumerate() {
            *conductance = basis.admittance(index, omega).re;
        }
        let eigen = model
            .evaluate(frequency)
            .map(|value| value.re)
            .symmetric_eigen();
        let order = sorted_positions(eigen.eigenvalues.as_slice());
        for &position in &order {
            let eigenvalue = eigen.eigenvalues[position];
            let vector = eigen.eigenvectors.column(position).into_owned();
            let mut row = DVector::zeros(count);
            for index in 0..count {
                let weight = pair_weight(basis, index, &vector, &vector);
                row[index] = conductances[index] * weight * scales[index];
            }
            let norm = row.norm();
            if norm <= 0.0 || !norm.is_finite() {
                continue;
            }
            row /= norm;
            bounds.push(row.dot(point) - eigenvalue / norm);
            rows.push(row);
            // Only the smallest eigenvector couples to the others in the
            // curvature of the eigenvalue; the rest are far from binding.
            let others = if position == order[0] {
                order[1..]
                    .iter()
                    .map(|&other| {
                        (
                            eigen.eigenvalues[other],
                            eigen.eigenvectors.column(other).into_owned(),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };
            constraints.push(Constraint {
                frequency,
                eigenvalue,
                vector,
                others,
                norm,
            });
        }
    }
    (constraints, rows, bounds)
}

/// Positions of the values in ascending order.
fn sorted_positions(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    order
}

/// `vᵀ (E_rc + E_cr) w` for the entry of unknown `index`: what a unit of the
/// unknown adds to `vᵀ Re Y w` per unit of its real basis value.
fn pair_weight(basis: &Basis, index: usize, v: &DVector<f64>, w: &DVector<f64>) -> f64 {
    let unknown = basis.unknowns[index];
    if unknown.row == unknown.column {
        v[unknown.row] * w[unknown.row]
    } else {
        v[unknown.row] * w[unknown.column] + v[unknown.column] * w[unknown.row]
    }
}

/// The curvature that the active constraints add to the objective: minus the
/// Hessian of the smallest eigenvalue, weighted by the multipliers of the
/// solve. The first-order change of the eigenvalue along the eigenvector `v`
/// is exact, but the eigenvalue also moves by `Σ (wⱼᵀ ΔG v)²/(λ − λⱼ)` to
/// second order, with `wⱼ` the other eigenvectors; subtracting this
/// quadratic form from the objective, as the Hessian of the Lagrangian of
/// the program, makes the next solve anticipate it. Eigenvalues closer than
/// [`CURVATURE_GAP`] times the largest to the smallest are left out: their
/// eigenvectors turn too fast for the form to mean much.
fn lagrangian_curvature(
    basis: &Basis,
    constraints: &[Constraint],
    active: &[(usize, f64)],
    scales: &[f64],
) -> RealMatrix {
    let count = basis.unknowns.len();
    let mut curvature = RealMatrix::zeros(count, count);
    for &(index, multiplier) in active {
        let constraint = &constraints[index];
        let Some(largest) = constraint
            .others
            .iter()
            .map(|(eigenvalue, _)| *eigenvalue)
            .chain([constraint.eigenvalue])
            .max_by(f64::total_cmp)
        else {
            continue;
        };
        let omega = TAU * constraint.frequency;
        let conductances: Vec<f64> = (0..count)
            .map(|k| basis.admittance(k, omega).re * scales[k])
            .collect();
        for (other, vector) in &constraint.others {
            let gap = other - constraint.eigenvalue;
            if gap <= CURVATURE_GAP * largest.abs().max(constraint.eigenvalue.abs()) {
                continue;
            }
            let coupling = DVector::from_fn(count, |k, _| {
                conductances[k] * pair_weight(basis, k, vector, &constraint.vector)
            });
            let weight = 2.0 * multiplier / constraint.norm / gap;
            curvature += (&coupling * coupling.transpose()).scale(weight);
        }
    }
    curvature
}

/// The minimizer `d₀` of the objective with the curvature `K` of the previous
/// solve at `point`: `½ uᵀ H u + ½ (u − point)ᵀ K (u − point)` is
/// `½ (u − d₀)ᵀ (H + K) (u − d₀)` up to a constant, with
/// `(H + K) d₀ = K·point`. `program` is `H + K`; the quadratic program is
/// solved for `u − d₀`. `None` when `program` has no Cholesky factor.
fn objective_center(
    program: &RealMatrix,
    curvature: &RealMatrix,
    point: &DVector<f64>,
) -> Option<DVector<f64>> {
    if curvature.abs().max() == 0.0 {
        return Some(DVector::zeros(point.len()));
    }
    Some(program.clone().cholesky()?.solve(&(curvature * point)))
}

/// Why a quadratic program could not be solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QpFailure {
    /// The constraints have no feasible point.
    Infeasible,
    /// A decomposition failed or the step limit was reached.
    Diverged,
    /// A value left the finite `f64` range.
    NonFinite,
}

/// The smallest-norm solution of `matrix · x = rhs` in the range of
/// `matrix`, whose singular values below [`RANK_TOLERANCE`] times the
/// largest count as zero.
fn range_solve(matrix: &RealMatrix, rhs: &DVector<f64>) -> Result<DVector<f64>, QpFailure> {
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(QpFailure::NonFinite);
    }
    let iterations = 1000 + 100 * matrix.nrows();
    let svd = Factors::new(matrix, f64::EPSILON, iterations, RANK_TOLERANCE)
        .ok_or(QpFailure::Diverged)?;
    let largest = svd.singular_values[0];
    if !largest.is_finite() || largest == 0.0 {
        return Err(QpFailure::NonFinite);
    }
    let mut coordinates = svd.u.tr_mul(rhs);
    for (value, &singular) in coordinates.iter_mut().zip(svd.singular_values.iter()) {
        *value = if singular > largest * RANK_TOLERANCE {
            *value / singular
        } else {
            0.0
        };
    }
    Ok(svd.v_t.tr_mul(&coordinates))
}

/// How far constraint `index` is from being met at `point`, beyond the
/// tolerance: positive when violated.
fn shortcoming(rows: &[DVector<f64>], bounds: &[f64], index: usize, point: &DVector<f64>) -> f64 {
    let value = rows[index].dot(point);
    bounds[index] - value - CONSTRAINT_TOLERANCE * (bounds[index].abs() + value.abs())
}

/// The solution of a program: the point, and the multipliers of the
/// constraints that bind with the indices of their rows.
#[derive(Debug, Clone, PartialEq)]
struct QpSolution {
    point: DVector<f64>,
    active: Vec<(usize, f64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// The target constraint became tight.
    Full,
    /// An active constraint's multiplier reached zero.
    Drop(usize),
    /// An inactive constraint became tight.
    Add(usize),
}

/// Minimizes `½ uᵀ H u` subject to `rows[i]ᵀ u ≥ bounds[i]`, with `H`
/// symmetric positive definite, and returns the point with the multipliers
/// of the constraints that are tight and carry a multiplier.
///
/// This is the dual active-set method of Goldfarb and Idnani (1983): the
/// point starts at the unconstrained minimizer, which here is the origin,
/// and each step moves it along the direction that makes the most violated
/// constraint tight while keeping the active constraints tight, until a
/// multiplier would turn negative (that constraint leaves the active set),
/// another constraint becomes tight (it joins), or the target is reached
/// (it joins with its multiplier). Every step increases the dual objective,
/// so the method stops; a target that cannot be made tight on the current
/// face either drops the constraint that blocks it or shows the program
/// infeasible. The KKT systems are solved through the Schur complement of
/// `H`, with a range solve that tolerates dependent active constraints.
fn solve_qp(
    hessian: &RealMatrix,
    rows: &[DVector<f64>],
    bounds: &[f64],
) -> Result<QpSolution, QpFailure> {
    let unknowns = hessian.nrows();
    let cholesky = hessian.clone().cholesky().ok_or(QpFailure::Diverged)?;
    let mut point = DVector::zeros(unknowns);
    let mut active: Vec<usize> = Vec::new();
    let mut multipliers: Vec<f64> = Vec::new();
    let mut is_active = vec![false; rows.len()];
    let max_steps = 20 * (unknowns + 1);
    let mut steps = 0;
    loop {
        let target = (0..rows.len())
            .filter(|&index| !is_active[index] && shortcoming(rows, bounds, index, &point) > 0.0)
            .max_by(|&a, &b| {
                shortcoming(rows, bounds, a, &point)
                    .total_cmp(&shortcoming(rows, bounds, b, &point))
            });
        let Some(target) = target else {
            return Ok(QpSolution {
                point,
                active: active.iter().copied().zip(multipliers).collect(),
            });
        };
        // The dual step taken towards the target so far; it becomes the
        // multiplier of the target when the target joins.
        let mut target_multiplier = 0.0;
        while shortcoming(rows, bounds, target, &point) > 0.0 {
            steps += 1;
            if steps > max_steps {
                return Err(QpFailure::Diverged);
            }
            let free = cholesky.solve(&rows[target]);
            let free_curvature = rows[target].dot(&free);
            let (direction, dual) = if active.is_empty() {
                (free, DVector::zeros(0))
            } else {
                let face = DMatrix::from_fn(active.len(), unknowns, |position, k| {
                    rows[active[position]][k]
                });
                let inverse_face = cholesky.solve(&face.transpose());
                let dual = range_solve(&(&face * &inverse_face), &(&face * &free).map(|v| -v))?;
                (&free + inverse_face * &dual, dual)
            };
            let curvature = rows[target].dot(&direction);
            if curvature <= DEPENDENCY_TOLERANCE * free_curvature {
                // The target is a combination of the active constraints, so
                // no direction keeps the face. The dual variables move along
                // `dual` without moving the point until a multiplier reaches
                // zero, and that constraint leaves the face; if none would,
                // the constraints have no feasible point.
                let mut first = None;
                for (position, &change) in dual.iter().enumerate() {
                    if change < -DEPENDENCY_TOLERANCE * dual.amax() {
                        let limit = multipliers[position].max(0.0) / -change;
                        if first.is_none_or(|(_, best)| limit < best) {
                            first = Some((position, limit));
                        }
                    }
                }
                let Some((position, limit)) = first else {
                    return Err(QpFailure::Infeasible);
                };
                target_multiplier += limit;
                for (multiplier, &change) in multipliers.iter_mut().zip(&dual) {
                    *multiplier = (*multiplier + limit * change).max(0.0);
                }
                is_active[active[position]] = false;
                active.remove(position);
                multipliers.remove(position);
                continue;
            }
            let violation = bounds[target] - rows[target].dot(&point);
            let full_step = violation / curvature;
            let mut dual_blocking: Option<(usize, f64)> = None;
            for (position, &change) in dual.iter().enumerate() {
                if change < 0.0 {
                    let limit = multipliers[position].max(0.0) / -change;
                    if dual_blocking.is_none_or(|(_, best)| limit < best) {
                        dual_blocking = Some((position, limit));
                    }
                }
            }
            let mut primal_blocking: Option<(usize, f64)> = None;
            for index in 0..rows.len() {
                if is_active[index] {
                    continue;
                }
                let value = rows[index].dot(&point);
                let slope = rows[index].dot(&direction);
                let slack = value - bounds[index];
                if slope < 0.0
                    && slack >= -CONSTRAINT_TOLERANCE * (bounds[index].abs() + value.abs())
                {
                    let limit = slack.max(0.0) / -slope;
                    if primal_blocking.is_none_or(|(_, best)| limit < best) {
                        primal_blocking = Some((index, limit));
                    }
                }
            }
            let dual_limit = dual_blocking.map_or(f64::INFINITY, |(_, limit)| limit);
            let primal_limit = primal_blocking.map_or(f64::INFINITY, |(_, limit)| limit);
            let step = full_step.min(dual_limit).min(primal_limit);
            if !step.is_finite() {
                return Err(QpFailure::NonFinite);
            }
            point.axpy(step, &direction, 1.0);
            target_multiplier += step;
            for (multiplier, &change) in multipliers.iter_mut().zip(&dual) {
                *multiplier += step * change;
            }
            // On a tie the target joins first: it then carries its
            // multiplier, and the others stay tight with theirs.
            let event = if full_step == step {
                Some(Step::Full)
            } else if primal_limit == step {
                primal_blocking.map(|(index, _)| Step::Add(index))
            } else if dual_limit == step {
                dual_blocking.map(|(position, _)| Step::Drop(position))
            } else {
                // A step short of the target is always limited by something.
                None
            };
            let Some(event) = event else {
                return Err(QpFailure::NonFinite);
            };
            match event {
                Step::Full => {
                    is_active[target] = true;
                    active.push(target);
                    multipliers.push(target_multiplier);
                }
                Step::Drop(position) => {
                    is_active[active[position]] = false;
                    active.remove(position);
                    multipliers.remove(position);
                }
                Step::Add(index) => {
                    is_active[index] = true;
                    active.push(index);
                    multipliers.push(0.0);
                }
            }
        }
    }
}

/// Why the enforcement cannot continue with `report` and `model`.
fn fixed_term(
    report: &PassivityReport,
    model: &RationalAdmittance,
) -> Result<(), EnforcementError> {
    match report.verdict {
        Verdict::Unstable => return Err(EnforcementError::Unstable),
        Verdict::Inconclusive(reason) => return Err(EnforcementError::Inconclusive(reason)),
        Verdict::Unsupported => return Err(EnforcementError::Unsupported),
        Verdict::Passive | Verdict::Violating => {}
    }
    let direct = min_eigenvalue(model.direct());
    if direct < -(report.tolerance + rounding_bound(model.direct().norm())) {
        return Err(EnforcementError::DirectTerm {
            min_eigenvalue: direct,
        });
    }
    if !report.proportional_is_psd {
        return Err(EnforcementError::ProportionalTerm {
            min_eigenvalue: report.proportional_min_eigenvalue,
        });
    }
    Ok(())
}

/// Repairs the passivity violations of a stable fitted `model` by perturbing
/// its residues; see the module documentation for the method, the constraint
/// frequencies and the stopping rule. `samples` are the original samples the
/// model was fitted to: their frequencies bound the verification and their
/// per-port references define the scattering parameters whose change is
/// minimized and whose deviation from the samples is reported. The result is
/// a deterministic function of the model, the samples and the settings.
///
/// A model that is already passive is returned unchanged, with zero
/// iterations. A model whose violation comes from a fixed term, `D` or `E`,
/// whose verification is not conclusive, whose repair exceeds
/// [`MAX_WORKING_SET_BYTES`], or that is still violating after
/// [`EnforcementSettings::max_iterations`] solves, is an error and no
/// corrected model is returned.
///
/// # Examples
///
/// A one-port shunt conductor with a resonance whose fitted residue dips the
/// conductance slightly below zero; the samples come from the physical
/// network, whose dip is a little shallower:
///
/// ```
/// use sparam::network::{Complex, ComplexMatrix, YParameters};
/// use sparam::passivity::{enforce_passivity, verify_passivity, EnforcementSettings, Verdict};
/// use sparam::vecfit::{RationalAdmittance, RealMatrix};
///
/// const TAU: f64 = 2.0 * std::f64::consts::PI;
///
/// // One resonance `w·2σs/(s² + 2σs + ω₀²)` with `Re = w·u(ω)`, `u(ω₀) = 1`.
/// fn resonance(f0: f64, width: f64, weight: f64) -> (Complex<f64>, Complex<f64>) {
///     let (w0, sigma) = (TAU * f0, TAU * width);
///     let pole = Complex::new(-sigma, (w0 * w0 - sigma * sigma).sqrt());
///     (pole, weight * pole * 2.0 * sigma / (pole - pole.conj()))
/// }
///
/// fn one_port(weight: f64) -> RationalAdmittance {
///     let (pole, residue) = resonance(4.0e8, 2.0e7, weight);
///     RationalAdmittance::new(
///         vec![pole, pole.conj()],
///         vec![ComplexMatrix::from_element(1, 1, residue), ComplexMatrix::from_element(1, 1, residue.conj())],
///         RealMatrix::from_element(1, 1, 0.02),
///         RealMatrix::zeros(1, 1),
///     )
///     .unwrap()
/// }
///
/// let frequencies: Vec<f64> = (0..80)
///     .map(|k| 1.0e7 * 1000.0_f64.powf(k as f64 / 79.0))
///     .collect();
/// let physical = one_port(-0.0195);
/// let admittances: Vec<_> = frequencies.iter().map(|&f| physical.evaluate(f)).collect();
/// let samples = YParameters::new(frequencies, admittances)
///     .unwrap()
///     .to_scattering(&[50.0])
///     .unwrap();
///
/// let fitted = one_port(-0.0205);
/// assert_eq!(verify_passivity(&fitted, 1.0e10).unwrap().verdict, Verdict::Violating);
///
/// let result = enforce_passivity(
///     &fitted,
///     &samples,
///     &EnforcementSettings { max_iterations: 20 },
/// )
/// .unwrap();
///
/// assert_eq!(result.report().verdict, Verdict::Passive);
/// assert_eq!(result.iterations(), 1);
/// assert!(result.corrected_rms_error() <= 0.01);
/// ```
pub fn enforce_passivity(
    model: &RationalAdmittance,
    samples: &Network,
    settings: &EnforcementSettings,
) -> Result<EnforcementResult, EnforcementError> {
    if settings.max_iterations == 0 {
        return Err(EnforcementError::IterationLimit {
            limit: settings.max_iterations,
        });
    }
    let max_frequency = samples
        .frequencies()
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut report = verify_passivity(model, max_frequency).map_err(EnforcementError::Passivity)?;
    // Terminal verdicts come before any scoring or solver allocation.
    fixed_term(&report, model)?;
    let basis = Basis::new(model);
    let stop_hz = 10.0 * max_frequency;
    let size_check = |report: &PassivityReport| {
        let frequencies = constraint_frequencies(report, stop_hz).len();
        check_working_set(basis.unknowns.len(), model.ports(), frequencies)
    };
    if report.verdict == Verdict::Violating {
        size_check(&report)?;
    }
    let original_error = rms_scattering_error(model, samples)?;
    let mut current = model.clone();
    let mut iterations = 0;
    if report.verdict == Verdict::Violating {
        let normal = normal_matrix(&basis, model, samples).map_err(EnforcementError::Scattering)?;
        let scales: Vec<f64> = (0..basis.unknowns.len())
            .map(|k| {
                let diagonal = normal[(k, k)];
                if diagonal > 0.0 && diagonal.is_finite() {
                    diagonal.sqrt().recip()
                } else {
                    1.0
                }
            })
            .collect();
        let mut hessian =
            RealMatrix::from_fn(basis.unknowns.len(), basis.unknowns.len(), |k, l| {
                normal[(k, l)] * scales[k] * scales[l]
            });
        for k in 0..basis.unknowns.len() {
            hessian[(k, k)] += REGULARIZATION;
        }
        let mut point = DVector::zeros(basis.unknowns.len());
        let mut curvature = RealMatrix::zeros(basis.unknowns.len(), basis.unknowns.len());
        while report.verdict == Verdict::Violating {
            fixed_term(&report, &current)?;
            iterations += 1;
            if iterations > settings.max_iterations {
                return Err(EnforcementError::NoConvergence {
                    iterations: settings.max_iterations,
                });
            }
            size_check(&report)?;
            let (constraints, rows, bounds) =
                linearize(&basis, &current, &report, stop_hz, &point, &scales);
            let program = &hessian + &curvature;
            let shift = objective_center(&program, &curvature, &point).ok_or(
                EnforcementError::SolveFailed {
                    iteration: iterations,
                },
            )?;
            let shifted: Vec<f64> = rows
                .iter()
                .zip(&bounds)
                .map(|(row, &bound)| bound - row.dot(&shift))
                .collect();
            let QpSolution {
                point: solution,
                active,
            } = solve_qp(&program, &rows, &shifted).map_err(|failure| match failure {
                QpFailure::Infeasible => EnforcementError::Infeasible {
                    iteration: iterations,
                },
                QpFailure::Diverged => EnforcementError::SolveFailed {
                    iteration: iterations,
                },
                QpFailure::NonFinite => EnforcementError::NonFinite {
                    iteration: iterations,
                },
            })?;
            curvature = lagrangian_curvature(&basis, &constraints, &active, &scales);
            let next = solution + shift;
            let change = (&next - &point).abs().max();
            let size = point.abs().max().max(next.abs().max());
            if change <= STALL_TOLERANCE * size {
                return Err(EnforcementError::NoConvergence { iterations });
            }
            point = next;
            let perturbation: Vec<f64> = point.iter().zip(&scales).map(|(u, s)| u * s).collect();
            current =
                basis
                    .apply(model, &perturbation)
                    .map_err(|_| EnforcementError::NonFinite {
                        iteration: iterations,
                    })?;
            report =
                verify_passivity(&current, max_frequency).map_err(EnforcementError::Passivity)?;
        }
        fixed_term(&report, &current)?;
    }
    let corrected_error = if iterations == 0 {
        original_error
    } else {
        rms_scattering_error(&current, samples)?
    };
    Ok(EnforcementResult {
        model: current,
        iterations,
        original_error,
        corrected_error,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passivity::Violation;

    fn c(re: f64, im: f64) -> Complex<f64> {
        Complex::new(re, im)
    }

    fn unit(values: &[f64]) -> DVector<f64> {
        DVector::from_column_slice(values)
    }

    fn kkt_residual(
        hessian: &RealMatrix,
        rows: &[DVector<f64>],
        point: &DVector<f64>,
        active: &[(usize, f64)],
    ) -> f64 {
        let stationarity = hessian * point
            - active
                .iter()
                .map(|&(index, multiplier)| &rows[index] * multiplier)
                .sum::<DVector<f64>>();
        stationarity.abs().max()
    }

    #[test]
    fn qp_solves_small_programs_with_their_multipliers() {
        // Unconstrained minimum at the origin, which is feasible.
        let hessian = DMatrix::from_row_slice(2, 2, &[2.0, 0.5, 0.5, 1.0]);
        let rows = vec![unit(&[1.0, 0.0]), unit(&[1.0, 1.0])];
        let QpSolution { point, active } = solve_qp(&hessian, &rows, &[-0.1, -0.3]).unwrap();
        assert_eq!(point, unit(&[0.0, 0.0]));
        assert!(active.is_empty());

        // u₀ = 0.1 and u₀ + u₁ = 0.3 bind: u = (0.1, 0.2), H·u = 0.05·a₀ + 0.25·a₁.
        let QpSolution { point, active } = solve_qp(&hessian, &rows, &[0.1, 0.3]).unwrap();
        assert!((point[0] - 0.1).abs() < 1e-14 && (point[1] - 0.2).abs() < 1e-14);
        let mut sorted = active.clone();
        sorted.sort_by_key(|&(index, _)| index);
        assert_eq!(sorted.len(), 2);
        assert_eq!((sorted[0].0, sorted[1].0), (0, 1));
        assert!((sorted[0].1 - 0.05).abs() < 1e-12 && (sorted[1].1 - 0.25).abs() < 1e-12);
        assert!(kkt_residual(&hessian, &rows, &point, &active) < 1e-14);

        // Only u₀ + u₁ ≥ 0.3 binds: the minimum of ½uᵀHu on the line is
        // u = 0.2625·H⁻¹a₁ = (0.075, 0.225).
        let QpSolution { point, active } = solve_qp(&hessian, &rows, &[-5.0, 0.3]).unwrap();
        let (a, b) = (0.075, 0.225);
        assert!(
            (point[0] - a).abs() < 1e-14 && (point[1] - b).abs() < 1e-14,
            "{point}"
        );
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].0, 1);
        assert!(kkt_residual(&hessian, &rows, &point, &active) < 1e-14);

        // A single unknown, a single constraint.
        let QpSolution { point, active } = solve_qp(
            &DMatrix::from_row_slice(1, 1, &[1.0]),
            &[unit(&[1.0])],
            &[0.001],
        )
        .unwrap();
        assert!((point[0] - 0.001).abs() < 1e-15);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].0, 0);
        assert!((active[0].1 - 0.001).abs() < 1e-15);
    }

    #[test]
    fn range_solve_is_right_where_the_unchecked_decomposition_is_not() {
        // The input is one that nalgebra 0.35.0 decomposes wrongly. A fixed
        // release makes the first assertion fail; the solve below then takes
        // the checked nalgebra path instead of the fallback.
        let matrix = crate::svd::defective_input();
        let error = crate::svd::unchecked_error(&matrix, f64::EPSILON, 1600);
        assert!(error > 1e-9, "reconstruction error {error}");
        // A right-hand side in the range, with its smallest preimage known:
        // the multiple of (2, 1, 1) in each block.
        let smallest = unit(&[2.0, 1.0, 1.0, -4.0, -2.0, -2.0]);
        let rhs = &matrix * &smallest;
        let solution = range_solve(&matrix, &rhs).unwrap();
        assert!((&matrix * &solution - &rhs).amax() < 1e-13, "{solution}");
        assert!(
            (&solution - &smallest).amax() < 1e-13,
            "smallest solution {solution}"
        );
    }

    #[test]
    fn objective_center_is_stationary_for_the_curved_objective() {
        let hessian = DMatrix::from_row_slice(2, 2, &[2.0, 0.5, 0.5, 1.0]);
        let curvature = DMatrix::from_row_slice(2, 2, &[3.0, 1.0, 1.0, 0.5]);
        let point = unit(&[0.7, -0.4]);
        let program = &hessian + &curvature;
        let center = objective_center(&program, &curvature, &point).unwrap();
        // Gradient of ½uᵀHu + ½(u − point)ᵀK(u − point).
        let gradient = &hessian * &center + &curvature * (&center - &point);
        assert!(gradient.abs().max() < 1e-14, "{gradient}");
        let zero = RealMatrix::zeros(2, 2);
        assert_eq!(
            objective_center(&hessian, &zero, &point),
            Some(unit(&[0.0, 0.0]))
        );
    }

    #[test]
    fn working_set_limit_rejects_large_repairs() {
        // 64 ports and eight real poles are within the verifier's limit.
        assert_eq!(
            check_working_set(16_640, 64, SWEEP_POINTS),
            Err(EnforcementError::TooLarge {
                unknowns: 16_640,
                constraints: 64 * SWEEP_POINTS
            })
        );
        assert_eq!(check_working_set(400, 4, SWEEP_POINTS + 64 * 34), Ok(()));
        assert!(check_working_set(usize::MAX, usize::MAX, usize::MAX).is_err());
    }

    #[test]
    fn qp_reports_infeasible_programs() {
        let hessian = DMatrix::from_row_slice(1, 1, &[1.0]);
        let rows = vec![unit(&[1.0]), unit(&[-1.0])];
        assert_eq!(
            solve_qp(&hessian, &rows, &[1.0, 1.0]),
            Err(QpFailure::Infeasible)
        );
        // A constraint no unknown can move.
        let rows = vec![unit(&[0.0])];
        assert_eq!(
            solve_qp(&hessian, &rows, &[1.0]),
            Err(QpFailure::Infeasible)
        );
        // The same row with a bound that is met is skipped.
        let QpSolution { point, active } = solve_qp(&hessian, &rows, &[-1.0]).unwrap();
        assert_eq!(point, unit(&[0.0]));
        assert!(active.is_empty());
    }

    #[test]
    fn qp_solutions_of_random_programs_satisfy_the_kkt_conditions() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..40 {
            let unknowns = 1 + (uniform() * 4.0) as usize;
            // A positive definite matrix with a moderate condition number.
            let root = RealMatrix::from_fn(unknowns, unknowns, |_, _| uniform() - 0.5);
            let hessian = &root * root.transpose() + RealMatrix::identity(unknowns, unknowns);
            // Constraints around a feasible point, plus one the origin
            // violates, so that the origin is not the solution.
            let feasible = DVector::from_element(unknowns, 0.5);
            let mut rows = vec![DVector::from_element(
                unknowns,
                1.0 / (unknowns as f64).sqrt(),
            )];
            let mut bounds = vec![0.2];
            for _ in 0..3 * unknowns {
                let row = DVector::from_fn(unknowns, |_, _| uniform() - 0.5);
                if row.norm() < 0.1 {
                    continue;
                }
                bounds.push(row.dot(&feasible) - 0.3 * uniform());
                rows.push(row);
            }
            let QpSolution { point, active } = match solve_qp(&hessian, &rows, &bounds) {
                Ok(solution) => solution,
                Err(failure) => {
                    eprintln!(
                        "unknowns {unknowns} failure {failure:?} feasible {:?} hessian {hessian:?}",
                        feasible
                    );
                    for (index, (row, &bound)) in rows.iter().zip(&bounds).enumerate() {
                        eprintln!(
                            "  row {index}: {row:?} bound {bound} at feasible {}",
                            row.dot(&feasible)
                        );
                    }
                    panic!("solver failed on a feasible program");
                }
            };
            assert!(point.abs().max() > 0.0);
            for (index, (row, &bound)) in rows.iter().zip(&bounds).enumerate() {
                let value = row.dot(&point);
                assert!(
                    value >= bound - 1e-9 * (bound.abs() + value.abs()),
                    "constraint {index} of {point:?} is violated"
                );
                if let Some(&(_, multiplier)) = active.iter().find(|&&(i, _)| i == index) {
                    assert!(multiplier >= -1e-12);
                    assert!((value - bound).abs() <= 1e-9 * (bound.abs() + value.abs()));
                }
            }
            let residual = kkt_residual(&hessian, &rows, &point, &active);
            assert!(residual < 1e-9, "stationarity residual {residual}");
            // No feasible point nearby has a smaller objective.
            let objective = |point: &DVector<f64>| point.dot(&(&hessian * point));
            for _ in 0..200 {
                let direction = DVector::from_fn(unknowns, |_, _| uniform() - 0.5);
                for scale in [1e-3, 1e-2, 1.0] {
                    let other = &point + direction.scale(scale);
                    let feasible = rows
                        .iter()
                        .zip(&bounds)
                        .all(|(row, &bound)| row.dot(&other) >= bound - 1e-12);
                    if feasible {
                        assert!(
                            objective(&other) >= objective(&point) - 1e-12,
                            "a feasible neighbour beats {point:?} by {}",
                            objective(&point) - objective(&other)
                        );
                    }
                }
            }
        }
    }

    /// A two-port with a real pole and a conjugate pair, and its basis.
    fn two_port() -> (RationalAdmittance, Basis) {
        let tau = std::f64::consts::TAU;
        let decay = tau * 1.0e8;
        let sigma = tau * 2.0e7;
        let centre = tau * 4.0e8;
        let pole = c(-sigma, (centre * centre - sigma * sigma).sqrt());
        let factor = pole * (2.0 * sigma) / (pole - pole.conj());
        let weights = ComplexMatrix::from_row_slice(
            2,
            2,
            &[c(0.004, 0.0), c(0.03, 0.0), c(0.03, 0.0), c(-0.006, 0.0)],
        );
        let model = RationalAdmittance::new(
            vec![c(-decay, 0.0), pole, pole.conj()],
            vec![
                ComplexMatrix::from_row_slice(
                    2,
                    2,
                    &[c(0.03, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(0.02, 0.0)],
                ) * Complex::from(decay),
                weights.map(|value| factor * value),
                weights.map(|value| factor.conj() * value.conj()),
            ],
            RealMatrix::from_row_slice(2, 2, &[0.02, 0.0, 0.0, 0.03]),
            RealMatrix::from_row_slice(2, 2, &[1e-13, 0.0, 0.0, 2e-13]),
        )
        .unwrap();
        let basis = Basis::new(&model);
        assert_eq!(
            basis.unknowns,
            vec![
                Unknown {
                    pole: 0,
                    row: 0,
                    column: 0,
                    quadrature: false
                },
                Unknown {
                    pole: 0,
                    row: 0,
                    column: 1,
                    quadrature: false
                },
                Unknown {
                    pole: 0,
                    row: 1,
                    column: 1,
                    quadrature: false
                },
                Unknown {
                    pole: 1,
                    row: 0,
                    column: 0,
                    quadrature: false
                },
                Unknown {
                    pole: 1,
                    row: 0,
                    column: 0,
                    quadrature: true
                },
                Unknown {
                    pole: 1,
                    row: 0,
                    column: 1,
                    quadrature: false
                },
                Unknown {
                    pole: 1,
                    row: 0,
                    column: 1,
                    quadrature: true
                },
                Unknown {
                    pole: 1,
                    row: 1,
                    column: 1,
                    quadrature: false
                },
                Unknown {
                    pole: 1,
                    row: 1,
                    column: 1,
                    quadrature: true
                },
            ]
        );
        (model, basis)
    }

    fn sample_frequencies() -> Vec<f64> {
        (0..40)
            .map(|k| 1.0e7 * 1000.0_f64.powf(k as f64 / 39.0))
            .collect()
    }

    #[test]
    fn basis_reproduces_the_perturbed_admittance_and_keeps_the_structure() {
        let (model, basis) = two_port();
        let perturbation = vec![
            3.0e7, -2.0e6, 5.0e6, 1.5e6, -3.0e5, 2.0e6, 7.0e5, -4.0e5, 9.0e4,
        ];
        let perturbed = basis.apply(&model, &perturbation).unwrap();
        assert_eq!(perturbed.poles(), model.poles());
        assert_eq!(perturbed.direct(), model.direct());
        assert_eq!(perturbed.proportional(), model.proportional());
        for (residue, original) in perturbed.residues().iter().zip(model.residues()) {
            assert_eq!(residue, &residue.transpose());
            assert_eq!(residue[(0, 1)], residue[(1, 0)]);
            assert!(residue[(0, 1)].re != original[(0, 1)].re);
        }
        assert_eq!(perturbed.residues()[0][(0, 0)].im, 0.0);
        assert_eq!(
            perturbed.residues()[2],
            perturbed.residues()[1].map(|value| value.conj())
        );
        for &frequency in sample_frequencies().iter().step_by(7) {
            let omega = std::f64::consts::TAU * frequency;
            let predicted = model.evaluate(frequency)
                + perturbation
                    .iter()
                    .enumerate()
                    .map(|(index, &delta)| {
                        let unknown = basis.unknowns[index];
                        let mut matrix = ComplexMatrix::zeros(2, 2);
                        let value = basis.admittance(index, omega) * delta;
                        matrix[(unknown.row, unknown.column)] = value;
                        if unknown.row != unknown.column {
                            matrix[(unknown.column, unknown.row)] += value;
                        }
                        matrix
                    })
                    .sum::<ComplexMatrix>();
            let actual = perturbed.evaluate(frequency);
            assert!(
                (&actual - &predicted)
                    .iter()
                    .map(|value| value.norm())
                    .fold(0.0, f64::max)
                    < 1e-9 * actual.iter().map(|value| value.norm()).fold(0.0, f64::max),
                "{frequency} Hz: {actual:?} vs {predicted:?}"
            );
        }
    }

    #[test]
    fn normal_matrix_matches_finite_differences() {
        let (model, basis) = two_port();
        let frequencies = sample_frequencies();
        let references = [50.0, 75.0];
        let samples = model
            .to_admittance(&frequencies)
            .unwrap()
            .to_scattering(&references)
            .unwrap();
        let normal = normal_matrix(&basis, &model, &samples).unwrap();
        let count = basis.unknowns.len();
        // Central differences of the conversion of the crate.
        let delta = 1.0e2;
        let mut jacobian = RealMatrix::zeros(8 * frequencies.len(), count);
        for index in 0..count {
            let derivative = |sign: f64| {
                let mut perturbation = vec![0.0; count];
                perturbation[index] = sign * delta;
                let perturbed = basis.apply(&model, &perturbation).unwrap();
                perturbed
                    .to_admittance(&frequencies)
                    .unwrap()
                    .to_scattering(&references)
                    .unwrap()
            };
            let (plus, minus) = (derivative(1.0), derivative(-1.0));
            for (sample, (a, b)) in plus.matrices().iter().zip(minus.matrices()).enumerate() {
                for (position, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    jacobian[(8 * sample + 2 * position, index)] = (x.re - y.re) / (2.0 * delta);
                    jacobian[(8 * sample + 2 * position + 1, index)] =
                        (x.im - y.im) / (2.0 * delta);
                }
            }
        }
        let expected = jacobian.tr_mul(&jacobian);
        let difference = (&normal - &expected)
            .zip_map(&expected, |value, reference| {
                value.abs() / reference.abs().max(1e-30)
            })
            .max();
        assert!(difference < 1e-6, "{difference}");
    }

    #[test]
    fn linearized_constraints_reproduce_the_conductance_change() {
        let (model, basis) = two_port();
        let frequencies = sample_frequencies();
        let samples = model
            .to_admittance(&frequencies)
            .unwrap()
            .to_scattering(&[50.0, 50.0])
            .unwrap();
        let normal = normal_matrix(&basis, &model, &samples).unwrap();
        let scales: Vec<f64> = (0..basis.unknowns.len())
            .map(|k| normal[(k, k)].sqrt().recip())
            .collect();
        let f_max = frequencies[frequencies.len() - 1];
        let report = verify_passivity(&model, f_max).unwrap();
        assert_eq!(report.verdict, Verdict::Violating);
        let origin = DVector::zeros(basis.unknowns.len());
        let (constraints, rows, bounds) =
            linearize(&basis, &model, &report, 10.0 * f_max, &origin, &scales);
        assert_eq!(constraints.len(), rows.len());
        // The violated constraints are those inside the reported interval.
        let violated = bounds.iter().filter(|&&bound| bound > 0.0).count();
        assert!(violated >= INTERVAL_SAMPLES + 3, "{violated}");
        assert!(rows.iter().all(|row| (row.norm() - 1.0).abs() < 1e-12));
        // Only the smallest eigenvector of a frequency carries the others.
        for constraint in &constraints {
            if constraint.others.is_empty() {
                assert!(constraints
                    .iter()
                    .any(|other| other.frequency == constraint.frequency
                        && other.eigenvalue < constraint.eigenvalue));
            } else {
                assert_eq!(constraint.others.len(), 1);
                assert!(constraint.others[0].0 > constraint.eigenvalue);
            }
        }
        assert!(constraints
            .iter()
            .filter(|constraint| !constraint.others.is_empty())
            .any(|constraint| constraint.others[0].0 - constraint.eigenvalue > 0.04));
        // The curvature of a solve is positive semidefinite and grows with
        // the multipliers.
        let curved = constraints
            .iter()
            .position(|constraint| {
                !constraint.others.is_empty()
                    && constraint.others[0].0 - constraint.eigenvalue > 0.01
            })
            .unwrap();
        let active = vec![(curved, 1.0), (rows.len() - 1, 2.0)];
        let curvature = lagrangian_curvature(&basis, &constraints, &active, &scales);
        assert!(curvature.abs().max() > 0.0);
        let eigen = curvature.symmetric_eigen();
        assert!(eigen.eigenvalues.min() >= -1e-12 * eigen.eigenvalues.abs().max());
        assert!(
            lagrangian_curvature(&basis, &constraints, &[], &scales)
                .abs()
                .max()
                == 0.0
        );

        // A perturbation changes vᵀ·G·v by the linear form, exactly.
        let point = DVector::from_fn(basis.unknowns.len(), |k, _| 0.3 * (k as f64 + 1.0));
        let perturbation: Vec<f64> = point.iter().zip(&scales).map(|(u, s)| u * s).collect();
        let perturbed = basis.apply(&model, &perturbation).unwrap();
        for frequency in constraint_frequencies(&report, 10.0 * f_max)
            .into_iter()
            .step_by(97)
        {
            let before = model.evaluate(frequency).map(|value| value.re);
            let after = perturbed.evaluate(frequency).map(|value| value.re);
            let eigen = before.symmetric_eigen();
            for (position, &eigenvalue) in eigen.eigenvalues.iter().enumerate() {
                let vector = eigen.eigenvectors.column(position);
                let conductances: Vec<f64> = (0..basis.unknowns.len())
                    .map(|index| {
                        let unknown = basis.unknowns[index];
                        let twice = if unknown.row == unknown.column {
                            1.0
                        } else {
                            2.0
                        };
                        basis
                            .admittance(index, std::f64::consts::TAU * frequency)
                            .re
                            * twice
                            * vector[unknown.row]
                            * vector[unknown.column]
                    })
                    .collect();
                let predicted: f64 = conductances
                    .iter()
                    .zip(&perturbation)
                    .map(|(g, x)| g * x)
                    .sum();
                let actual = vector.dot(&(&after * vector)) - eigenvalue;
                assert!(
                    (actual - predicted).abs() <= 1e-12 * (eigenvalue.abs() + actual.abs()),
                    "{frequency} Hz: {actual} vs {predicted}"
                );
            }
        }
    }

    #[test]
    fn constraint_frequencies_extend_the_sweep_into_the_intervals() {
        let tau = std::f64::consts::TAU;
        let (sigma, centre) = (tau * 2.0e6, tau * 4.0e8);
        let pole = c(-sigma, (centre * centre - sigma * sigma).sqrt());
        let factor = pole * (2.0 * sigma) / (pole - pole.conj());
        let model = RationalAdmittance::new(
            vec![pole, pole.conj()],
            vec![
                ComplexMatrix::from_element(1, 1, -0.03 * factor),
                ComplexMatrix::from_element(1, 1, (-0.03 * factor).conj()),
            ],
            RealMatrix::from_element(1, 1, 0.02),
            RealMatrix::zeros(1, 1),
        )
        .unwrap();
        let f_max = 1.0e9;
        let report = verify_passivity(&model, f_max).unwrap();
        assert_eq!(report.verdict, Verdict::Violating);
        assert_eq!(report.violation_count, 1);
        let violation = report.violations[0];
        let stop = 10.0 * f_max;
        let frequencies = constraint_frequencies(&report, stop);
        // Ends, worst frequency and 8 interior points, plus 11 on each side
        // of the worst frequency; none coincides with a sweep point.
        assert_eq!(frequencies.len(), SWEEP_POINTS + 10 + 22);
        assert!(frequencies.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(frequencies[0], 0.0);
        assert_eq!(frequencies.last(), Some(&stop));
        assert!((0..SWEEP_POINTS)
            .all(|k| frequencies.contains(&(stop * (k as f64 / (SWEEP_POINTS - 1) as f64)))));
        assert!(frequencies.contains(&violation.start_hz));
        assert!(frequencies.contains(&violation.end_hz.unwrap()));
        assert!(frequencies.contains(&violation.worst_hz.unwrap()));
        let interior = frequencies
            .iter()
            .filter(|&&f| f > violation.start_hz && f < violation.end_hz.unwrap())
            .count();
        assert_eq!(interior, INTERVAL_SAMPLES + 1 + 22);

        // A violation open at infinity gets doublings beyond the sweep.
        let open = PassivityReport {
            violations: vec![Violation {
                start_hz: 2.0 * stop,
                end_hz: None,
                min_eigenvalue: -1.0,
                worst_hz: None,
            }],
            violation_count: 1,
            ..report.clone()
        };
        let frequencies = constraint_frequencies(&open, stop);
        let beyond: Vec<f64> = frequencies
            .iter()
            .copied()
            .filter(|&f| f > 2.0 * stop)
            .collect();
        assert_eq!(beyond.len(), OPEN_INTERVAL_DOUBLINGS);
        assert!(beyond.windows(2).all(|pair| pair[1] / pair[0] == 2.0));
        assert_eq!(beyond[0], 4.0 * stop);
    }
}
