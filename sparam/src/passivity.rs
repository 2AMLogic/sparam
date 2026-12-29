//! Continuous-frequency passivity verification of fitted models.
//! [`scattering`] checks rational scattering matrices. The criterion below
//! applies to [`RationalAdmittance`].
//!
//! This checks the fitted *model* at every frequency. It is not a check of
//! sampled network data.
//!
//! # Criterion
//!
//! A stable model `Y(s) = D + s·E + Σ R_m/(s − p_m)` with symmetric matrices
//! is passive (positive real) when both
//!
//! * `G(ω) = Re Y(jω)`, the Hermitian part of `Y(jω)`, is positive
//!   semidefinite for every `ω ∈ [0, ∞]`, with `G(∞) = D`; and
//! * `E` is positive semidefinite. `s·E` is purely imaginary on the axis, so
//!   no test of `G` can see this condition.
//!
//! # Crossover test
//!
//! With a real state-space realization `(A, B, C)` of the pole terms,
//! `G(x) = D − C·A·(x·I + A²)⁻¹·B` in `x = ω²`, so the frequencies at which
//! `G + τI` is singular are the square roots of the real non-negative
//! eigenvalues of a matrix of the state dimension. This is the form that the
//! Hamiltonian imaginary-axis test takes for reciprocal models (Semlyen and
//! Gustavsen, "A half-size singularity test matrix for fast and reliable
//! passivity assessment of rational models," *IEEE Trans. Power Deliv.*,
//! vol. 24, no. 1, 2009; Grivet-Talocia, "Passivity enforcement via
//! perturbation of Hamiltonian matrices," *IEEE Trans. Circuits Syst. I*,
//! vol. 51, no. 9, 2004).
//!
//! The textbook matrix inverts the value at infinity, `D`, which is singular
//! for ordinary passive models. Here the variable is changed to
//! `z = 1/(x − x₀)`, which moves that inverse to `(G(x₀) + τI)⁻¹` at a finite
//! point `x₀` chosen for its conditioning. Two points are used and their
//! eigenvalues pooled.
//!
//! The eigenvalues only *place probes*. `λ_min(G)` is evaluated at every
//! candidate crossover (including the real part of eigenvalues that rounding
//! pushed off the axis, as happens to the repeated eigenvalue of a tangential
//! contact), between neighbouring candidates, near every pole, and at `0` and
//! `∞`. A violation is reported only where a direct evaluation confirms it,
//! and its interval ends are found by bisection on `λ_min`.
//!
//! # Tolerances
//!
//! * `τ` ([`PassivityReport::tolerance`], siemens) is
//!   [`RELATIVE_TOLERANCE`] times the largest Frobenius norm of
//!   `Y(jω) − jω·E` over `0`, `∞` and the pole frequencies (1 S if that is
//!   zero). A violation is `λ_min(G) < −τ`, beyond the rounding bound of the
//!   evaluation. **The semidefinite boundary is passive:** a model whose `G`
//!   only touches zero, or is identically singular (a lossless port, a
//!   floating series branch), is [`Verdict::Passive`]; so is one that dips
//!   below zero by less than `τ`. Interval ends are the crossings of `−τ`.
//! * `E` violates when `λ_min(E) < −`[`RELATIVE_TOLERANCE`]`·max(‖E‖, s/Ω)`,
//!   where `s` is the scale that defines `τ` and `Ω` the largest pole
//!   magnitude (`2π` times the supplied maximum frequency without poles).
//!
//! # Limits
//!
//! The verdict is computed in double precision and is not a proof. A model is
//! [`Verdict::Inconclusive`] when the rounding bound of `G` exceeds `τ`
//! (cancelling residues), when the pole magnitudes spread over more than
//! [`MAX_POLE_SPREAD`], or when the eigenvalue computation fails. A state
//! dimension (ports times poles) above [`MAX_STATES`] is
//! [`Verdict::Unsupported`]. A confirmed violation takes precedence over an
//! inconclusive result.
//!
//! # Diagnostic sweep
//!
//! [`SweepDiagnostic`] is the minimum of `λ_min(G)` over [`SWEEP_POINTS`]
//! uniformly spaced frequencies from 0 Hz to ten times the supplied maximum
//! sample frequency, both included: a spacing of `f_max/200`. It can miss
//! narrow violations and never by itself gives a positive verdict.
//!
//! # Enforcement
//!
//! [`enforce_passivity`] repairs a rational admittance model by perturbing
//! its residues. [`enforce_scattering_passivity`] scales the residues and
//! direct term of a rational scattering model.

pub mod enforcement;
pub mod scattering;
pub mod scattering_enforcement;
pub use enforcement::{
    enforce_passivity, EnforcementError, EnforcementResult, EnforcementSettings,
    MAX_WORKING_SET_BYTES,
};
pub use scattering::{verify_scattering_passivity, ScatteringPassivityReport};
pub use scattering_enforcement::{
    enforce_scattering_passivity, ScatteringEnforcementError, ScatteringEnforcementResult,
    MAX_SCATTERING_REPAIR_ITERATIONS,
};

use std::fmt;

use nalgebra::{DMatrix, Schur};

use crate::vecfit::{Complex, RationalAdmittance, RealMatrix};

/// Relative tolerance of the semidefiniteness tests.
pub const RELATIVE_TOLERANCE: f64 = 1e-9;
/// Number of frequencies of the diagnostic sweep.
pub const SWEEP_POINTS: usize = 2001;
/// Largest number of violation intervals a report lists.
pub const MAX_VIOLATIONS: usize = 64;
/// Largest supported crossover dimension. For admittance this is ports times
/// poles. For scattering see [`scattering`].
pub const MAX_STATES: usize = 600;
/// Largest supported ratio of the largest to the smallest pole magnitude.
pub const MAX_POLE_SPREAD: f64 = 1e7;

const TAU: f64 = 2.0 * std::f64::consts::PI;

/// The outcome of a verification. Only [`Verdict::Passive`] is a success.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Passive at every frequency under the documented tolerances.
    Passive,
    /// A direct evaluation confirmed a violation of the model’s passivity criterion.
    Violating,
    /// A pole has a non-negative real part; the continuous test was not run.
    Unstable,
    /// Passivity could not be decided numerically.
    Inconclusive(Unresolved),
    /// The model exceeds the verifier's documented size limit.
    Unsupported,
}

/// Why a verification is [`Verdict::Inconclusive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unresolved {
    /// Numerical precision is insufficient to resolve the passivity threshold.
    Rounding,
    /// The pole magnitudes spread over more than [`MAX_POLE_SPREAD`].
    PoleSpread,
    /// The eigenvalue computation of the crossover test failed.
    Eigenvalues,
}

/// A frequency interval on which `λ_min(Re Y(jω)) < −τ`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Violation {
    /// Lower end in hertz; `0.0` for a violation that includes DC.
    pub start_hz: f64,
    /// Upper end in hertz; `None` for a violation that extends to infinity.
    pub end_hz: Option<f64>,
    /// Smallest eigenvalue found in the interval, in siemens. This is the
    /// smallest of a finite search, not a certified minimum.
    pub min_eigenvalue: f64,
    /// Where it was found, in hertz; `None` for the limit at infinity.
    pub worst_hz: Option<f64>,
}

/// Minimum of `λ_min(Re Y(jω))` over the diagnostic sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepDiagnostic {
    /// Upper end of the sweep in hertz, ten times the supplied maximum.
    pub stop_hz: f64,
    /// Number of frequencies, [`SWEEP_POINTS`].
    pub points: usize,
    /// Smallest eigenvalue over the sweep, in siemens.
    pub min_eigenvalue: f64,
    /// First frequency that attains it, in hertz.
    pub frequency_hz: f64,
}

/// The result of [`verify_passivity`].
#[derive(Debug, Clone, PartialEq)]
pub struct PassivityReport {
    /// The verdict.
    pub verdict: Verdict,
    /// The conductance tolerance `τ` in siemens.
    pub tolerance: f64,
    /// `λ_min(Re Y(0))` in siemens.
    pub dc_min_eigenvalue: f64,
    /// `λ_min(D)`, the limit of `λ_min(Re Y(jω))` at infinity, in siemens.
    pub asymptotic_min_eigenvalue: f64,
    /// `λ_min(E)` in farad.
    pub proportional_min_eigenvalue: f64,
    /// Whether `E` is positive semidefinite within tolerance.
    pub proportional_is_psd: bool,
    /// The diagnostic sweep.
    pub sweep: SweepDiagnostic,
    /// Violation intervals in ascending order, at most [`MAX_VIOLATIONS`].
    /// Empty for `Unstable` and `Unsupported` models, whose continuous test
    /// is not run.
    pub violations: Vec<Violation>,
    /// Number of intervals found.
    pub violation_count: usize,
    /// Whether `violations` omits some of the `violation_count` intervals.
    pub violations_truncated: bool,
}

/// Why a verification could not be started.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PassivityError {
    /// The maximum sample frequency is not finite and positive, or ten times
    /// it overflows.
    MaxFrequency(f64),
}

impl fmt::Display for PassivityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MaxFrequency(value) => write!(
                f,
                "the maximum sample frequency must be finite and positive, got {value}"
            ),
        }
    }
}

impl std::error::Error for PassivityError {}

fn min_eigenvalue(matrix: &RealMatrix) -> f64 {
    matrix.clone().symmetric_eigenvalues().min()
}

/// Bound on the rounding error of a matrix of Frobenius norm `magnitude`.
fn rounding_bound(magnitude: f64) -> f64 {
    64.0 * f64::EPSILON * magnitude
}

/// A real realization `(A, B, C)` of the pole terms.
fn realization(
    poles: &[Complex<f64>],
    residues: &[DMatrix<Complex<f64>>],
    ports: usize,
    unit: f64,
) -> (RealMatrix, RealMatrix, RealMatrix) {
    let states = ports * poles.len();
    let mut a = RealMatrix::zeros(states, states);
    let mut b = RealMatrix::zeros(states, ports);
    let mut c = RealMatrix::zeros(ports, states);
    let mut index = 0;
    while index < poles.len() {
        let pole = poles[index] / unit;
        let residue = &residues[index];
        let at = index * ports;
        let pair = pole.im != 0.0;
        for k in 0..ports {
            a[(at + k, at + k)] = pole.re;
            b[(at + k, k)] = if pair { 2.0 } else { 1.0 };
            for row in 0..ports {
                c[(row, at + k)] = residue[(row, k)].re / unit;
            }
            if pair {
                let other = at + ports + k;
                a[(other, other)] = pole.re;
                a[(at + k, other)] = pole.im;
                a[(other, at + k)] = -pole.im;
                for row in 0..ports {
                    c[(row, other)] = residue[(row, k)].im / unit;
                }
            }
        }
        // The canonical order puts the conjugate right after its partner.
        index += if pair { 2 } else { 1 };
    }
    (a, b, c)
}

/// The model in the frequency unit `unit` (rad/s), split into real and
/// imaginary parts where that is needed.
struct Scaled<'a> {
    model: &'a RationalAdmittance,
    unit: f64,
}

impl Scaled<'_> {
    fn pole(&self, index: usize) -> Complex<f64> {
        self.model.poles()[index] / self.unit
    }

    /// `Y(jω) − jω·E` with `ω` in units of `unit`.
    fn pole_part(&self, omega: f64) -> DMatrix<Complex<f64>> {
        let mut sum = self.model.direct().map(Complex::from);
        for (index, residue) in self.model.residues().iter().enumerate() {
            let denominator = Complex::new(0.0, omega) - self.pole(index);
            sum += residue.map(|r| r / self.unit / denominator);
        }
        sum
    }

    fn conductance(&self, omega: f64) -> RealMatrix {
        if omega.is_infinite() {
            return self.model.direct().clone();
        }
        self.pole_part(omega).map(|value| value.re)
    }

    fn min_eigenvalue(&self, omega: f64) -> f64 {
        min_eigenvalue(&self.conductance(omega))
    }

    /// Bound on the rounding error of `G(ω)`.
    fn noise(&self, omega: f64) -> f64 {
        let mut magnitude = self.model.direct().norm();
        if omega.is_finite() {
            for (index, residue) in self.model.residues().iter().enumerate() {
                let distance = (Complex::new(0.0, omega) - self.pole(index)).norm();
                magnitude += residue.norm() / self.unit / distance;
            }
        }
        rounding_bound(magnitude)
    }

    fn violates(&self, omega: f64, tolerance: f64) -> bool {
        self.min_eigenvalue(omega) < -tolerance - self.noise(omega)
    }

    /// Candidate crossover frequencies of `λ(G) = −τ`, or `None` when the
    /// eigenvalues cannot be computed.
    fn crossover_candidates(&self, tolerance: f64, base: &[f64]) -> Option<Vec<f64>> {
        if self.model.poles().is_empty() {
            return Some(Vec::new());
        }
        let ports = self.model.ports();
        let shift = RealMatrix::identity(ports, ports) * tolerance;
        // Expansion points, best conditioned first.
        let mut points: Vec<(f64, f64)> = base
            .iter()
            .filter(|&&omega| omega > 0.0)
            .map(|&omega| {
                let size = (self.conductance(omega) + &shift)
                    .symmetric_eigenvalues()
                    .map(f64::abs);
                let condition = if size.max() > 0.0 {
                    size.min() / size.max()
                } else {
                    0.0
                };
                (condition, omega)
            })
            .collect();
        points.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.total_cmp(&b.1)));

        let (a, b, c) = realization(self.model.poles(), self.model.residues(), ports, self.unit);
        let states = a.nrows();
        let square = &a * &a;
        let c_tilde = -(&c * &a);
        let mut candidates = Vec::new();
        let mut solved = 0;
        for &(_, omega) in &points {
            if solved == 2 {
                break;
            }
            let x0 = omega * omega;
            let Some(inverse) =
                (-(&square + RealMatrix::identity(states, states) * x0)).try_inverse()
            else {
                continue;
            };
            let Some(feedthrough) = (self.conductance(omega) + &shift).try_inverse() else {
                continue;
            };
            let test = &inverse + (&inverse * &b) * feedthrough * (&c_tilde * &inverse);
            if test.iter().any(|value| !value.is_finite()) {
                continue;
            }
            let Some(schur) = Schur::try_new(test, f64::EPSILON, 100 * states) else {
                continue;
            };
            solved += 1;
            for z in schur.complex_eigenvalues().iter() {
                if z.norm() == 0.0 {
                    continue;
                }
                let x = Complex::from(x0) + z.inv();
                for value in [x.re, x.re - x.im.abs(), x.re + x.im.abs(), x.norm()] {
                    if value.is_finite() && value > 0.0 && x.re > -x.im.abs() {
                        candidates.push(value.sqrt());
                    }
                }
            }
        }
        (solved > 0).then_some(candidates)
    }

    /// The crossing between a passing and a violating frequency.
    fn bisect(&self, mut passing: f64, mut violating: f64, tolerance: f64) -> f64 {
        for _ in 0..200 {
            let middle = 0.5 * (passing + violating);
            if middle == passing || middle == violating {
                break;
            }
            if self.violates(middle, tolerance) {
                violating = middle;
            } else {
                passing = middle;
            }
        }
        0.5 * (passing + violating)
    }

    /// Violation intervals from ascending finite probes starting at 0.
    fn violations(&self, probes: &[f64], tolerance: f64) -> Vec<Violation> {
        let mut all: Vec<(f64, bool)> = probes
            .iter()
            .map(|&omega| (omega, self.violates(omega, tolerance)))
            .collect();
        let at_infinity = self.violates(f64::INFINITY, tolerance);
        // Walk outwards until the last finite probe agrees with the limit.
        let mut omega = all.last().map_or(1.0, |&(omega, _)| omega).max(1.0);
        for _ in 0..200 {
            if all.last().is_some_and(|&(_, bad)| bad == at_infinity) {
                break;
            }
            omega *= 2.0;
            all.push((omega, self.violates(omega, tolerance)));
        }

        let mut found = Vec::new();
        let mut first = 0;
        while first < all.len() {
            if !all[first].1 {
                first += 1;
                continue;
            }
            let mut last = first;
            while last + 1 < all.len() && all[last + 1].1 {
                last += 1;
            }
            let start = if first == 0 {
                0.0
            } else {
                self.bisect(all[first - 1].0, all[first].0, tolerance)
            };
            let open = last + 1 == all.len() && at_infinity;
            let end = (!open).then(|| match all.get(last + 1) {
                Some(&(passing, _)) => self.bisect(passing, all[last].0, tolerance),
                None => all[last].0,
            });
            let inside = all[first..=last].iter().map(|&(omega, _)| omega);
            found.push(self.describe(start, end, inside));
            first = last + 1;
        }
        // A violation only in the limit, beyond the reach of the walk.
        if at_infinity && all.last().is_some_and(|&(_, bad)| !bad) {
            found.push(self.describe(omega, None, std::iter::empty()));
        }
        found
    }

    fn describe(
        &self,
        start: f64,
        end: Option<f64>,
        probes: impl Iterator<Item = f64>,
    ) -> Violation {
        let stop = end.unwrap_or_else(|| (2.0 * start).max(1.0));
        let mut samples: Vec<f64> = probes
            .chain((0..=32).map(|k| start + (stop - start) * f64::from(k) / 32.0))
            .collect();
        samples.sort_by(f64::total_cmp);
        let mut best = (f64::INFINITY, start, 0);
        for (index, &omega) in samples.iter().enumerate() {
            let value = self.min_eigenvalue(omega);
            if value < best.0 {
                best = (value, omega, index);
            }
        }
        // Ternary search between the neighbours of the best sample.
        let mut low = samples[best.2.saturating_sub(1)];
        let mut high = samples[(best.2 + 1).min(samples.len() - 1)];
        for _ in 0..100 {
            let third = (high - low) / 3.0;
            let (left, right) = (low + third, high - third);
            let (at_left, at_right) = (self.min_eigenvalue(left), self.min_eigenvalue(right));
            if at_left < best.0 {
                best = (at_left, left, best.2);
            }
            if at_right < best.0 {
                best = (at_right, right, best.2);
            }
            if at_left < at_right {
                high = right;
            } else {
                low = left;
            }
        }
        let mut worst = Some(best.1);
        if end.is_none() {
            let limit = self.min_eigenvalue(f64::INFINITY);
            if limit <= best.0 {
                best.0 = limit;
                worst = None;
            }
        }
        let hertz = |omega: f64| omega * self.unit / TAU;
        Violation {
            start_hz: hertz(start),
            end_hz: end.map(hertz),
            min_eigenvalue: best.0,
            worst_hz: worst.map(hertz),
        }
    }
}

/// Verifies the passivity of `model` over all frequencies.
///
/// `max_sample_frequency_hz` is the largest frequency of the data the model
/// describes; it sets the range of the diagnostic sweep. See the module
/// documentation for the criterion, the tolerances and the limits.
///
/// # Examples
///
/// ```
/// use sparam::passivity::{verify_passivity, Verdict};
/// use sparam::vecfit::{RationalAdmittance, RealMatrix};
///
/// let negative_resistor = RationalAdmittance::new(
///     Vec::new(),
///     Vec::new(),
///     RealMatrix::from_element(1, 1, -1.0e-3),
///     RealMatrix::zeros(1, 1),
/// )
/// .unwrap();
/// let report = verify_passivity(&negative_resistor, 1.0e9).unwrap();
/// assert_eq!(report.verdict, Verdict::Violating);
/// assert_eq!(report.violations[0].end_hz, None);
/// ```
pub fn verify_passivity(
    model: &RationalAdmittance,
    max_sample_frequency_hz: f64,
) -> Result<PassivityReport, PassivityError> {
    let stop_hz = 10.0 * max_sample_frequency_hz;
    if !(max_sample_frequency_hz > 0.0 && (TAU * stop_hz).is_finite()) {
        return Err(PassivityError::MaxFrequency(max_sample_frequency_hz));
    }

    let magnitudes = model.poles().iter().map(|pole| pole.norm());
    let largest = magnitudes.clone().fold(0.0, f64::max);
    let smallest = magnitudes.fold(f64::INFINITY, f64::min);
    let unit = if largest > 0.0 && smallest > 0.0 {
        largest.sqrt() * smallest.sqrt()
    } else {
        TAU * max_sample_frequency_hz
    };
    let scaled = Scaled { model, unit };

    // Frequencies around the poles, in units of `unit`.
    let mut base = vec![0.0, 1.0];
    for index in 0..model.poles().len() {
        let pole = scaled.pole(index);
        let (width, centre) = (pole.re.abs(), pole.im.abs());
        base.extend([pole.norm(), centre, (centre - width).abs(), centre + width]);
    }
    base.sort_by(f64::total_cmp);
    base.dedup();

    let mut scale = model.direct().norm();
    for &omega in &base {
        let norm = scaled.pole_part(omega).norm();
        if norm.is_finite() {
            scale = scale.max(norm);
        }
    }
    if scale == 0.0 {
        scale = 1.0;
    }
    let tolerance = RELATIVE_TOLERANCE * scale;

    let proportional = model.proportional();
    let proportional_min_eigenvalue = min_eigenvalue(proportional);
    let band = if largest > 0.0 {
        largest
    } else {
        TAU * max_sample_frequency_hz
    };
    let proportional_is_psd =
        proportional_min_eigenvalue >= -RELATIVE_TOLERANCE * proportional.norm().max(scale / band);

    let mut sweep = SweepDiagnostic {
        stop_hz,
        points: SWEEP_POINTS,
        min_eigenvalue: f64::INFINITY,
        frequency_hz: 0.0,
    };
    let mut sweep_violations = Vec::new();
    for k in 0..SWEEP_POINTS {
        let frequency = stop_hz * (k as f64 / (SWEEP_POINTS - 1) as f64);
        let omega = TAU * frequency / unit;
        let value = scaled.min_eigenvalue(omega);
        if value < sweep.min_eigenvalue {
            sweep.min_eigenvalue = value;
            sweep.frequency_hz = frequency;
        }
        if value < -tolerance {
            sweep_violations.push(omega);
        }
    }

    let mut violations = Vec::new();
    let mut unresolved = None;
    let verdict_without_test = if !model.is_stable() {
        Some(Verdict::Unstable)
    } else if model.ports().saturating_mul(model.poles().len()) > MAX_STATES {
        Some(Verdict::Unsupported)
    } else {
        None
    };
    if verdict_without_test.is_none() {
        let mut probes = base.clone();
        probes.extend(sweep_violations);
        match scaled.crossover_candidates(tolerance, &base) {
            Some(candidates) => probes.extend(candidates),
            None => unresolved = Some(Unresolved::Eigenvalues),
        }
        probes.retain(|omega| omega.is_finite());
        probes.sort_by(f64::total_cmp);
        probes.dedup();
        let middles: Vec<f64> = probes.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
        probes.extend(middles);
        probes.sort_by(f64::total_cmp);
        probes.dedup();

        if largest > MAX_POLE_SPREAD * smallest {
            unresolved = Some(Unresolved::PoleSpread);
        }
        if probes.iter().any(|&omega| scaled.noise(omega) > tolerance) {
            unresolved = Some(Unresolved::Rounding);
        }
        violations = scaled.violations(&probes, tolerance);
    }

    let verdict = match verdict_without_test {
        Some(verdict) => verdict,
        None if !violations.is_empty() || !proportional_is_psd => Verdict::Violating,
        None => unresolved.map_or(Verdict::Passive, Verdict::Inconclusive),
    };
    let violation_count = violations.len();
    violations.truncate(MAX_VIOLATIONS);
    Ok(PassivityReport {
        verdict,
        tolerance,
        dc_min_eigenvalue: scaled.min_eigenvalue(0.0),
        asymptotic_min_eigenvalue: min_eigenvalue(model.direct()),
        proportional_min_eigenvalue,
        proportional_is_psd,
        sweep,
        violations_truncated: violation_count > violations.len(),
        violation_count,
        violations,
    })
}
