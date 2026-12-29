//! Physicality checks and two-port figures of **sampled** scattering data.
//!
//! Everything here is evaluated sample by sample. It says nothing about the
//! network between two samples or outside the sweep; for a statement at every
//! frequency, fit a model and use [`passivity`](crate::passivity).
//!
//! # Passivity
//!
//! With real, positive references, `|a|² − |b|²` is the power absorbed
//! (see [`network`](crate::network)), so a sample is passive iff no excitation
//! returns more power than it delivers: `σmax(S) ≤ 1` (Pozar §4.3). The check
//! is `σmax(S) ≤ 1 + tol`. The singular values of `S = X + jY` are those of
//! the real matrix `[[X, −Y], [Y, X]]`, each appearing twice, and it is that
//! matrix whose Gram matrix `MᵀM` is diagonalized (its eigenvalues are `σ²`;
//! nalgebra's `SVD` returns wrong factors for some rank-deficient matrices). A
//! sample whose decomposition does not converge, does not reproduce the
//! Gram matrix, or gives an excitation that misses the reported gain is
//! *undetermined*: it is counted apart and the data is not reported as passive.
//! Near the decision threshold the check uses the exact Gram matrix of the
//! stored scattering entries. It reports the least `f64` upper bound on
//! `σmax` there, so the reported value preserves the strict comparison. A
//! reported excitation at the boundary is checked against the exact limit.
//!
//! # Reciprocity
//!
//! `max |S − Sᵀ| ≤ tol`. With real references `S` is symmetric exactly when
//! `Z` is, even if the references differ from port to port.
//! Near the tolerance, the comparison uses the exact squared difference.
//!
//! # Two-port figures
//!
//! With `Δ = S11·S22 − S12·S21`, `P = |S12·S21|` and
//! `B = 1 − |S11|² − |S22|² + |Δ|²`:
//!
//! ```text
//! K   = B / 2P                                            (Rollett)
//! μ   = (1 − |S11|²) / (|S22 − Δ·S11*| + P)               (Edwards, Sinsky)
//! μ′  = (1 − |S22|²) / (|S11 − Δ·S22*| + P)
//! MSG = |S21| / |S12|
//! MAG = 2|S21|² / (B + √(B² − 4P²)) = MSG·(K − √(K² − 1))
//! U   = |S21 − S12|² / (B − 2·Re(S21·S12*))               (Mason)
//! ```
//!
//! The two-port is unconditionally stable iff `μ > 1`. Near the boundary the
//! comparison uses the exact binary inputs. A strictly stable value that
//! would round to one is reported as the next representable value above one.
//! Gains are linear power
//! ratios, not dB. `MAG` is defined only when unconditionally stable; otherwise
//! it is `None` and `MSG` is the usual figure of merit. The forms of `MAG` and
//! `U` above stay finite for a unilateral device (`S12 = 0`), where both equal
//! `|S21|² / ((1 − |S11|²)(1 − |S22|²))`. A quotient with a zero denominator is
//! `±∞`, and `0/0` is NaN.
//!
//! # References
//!
//! * J. M. Rollett, "Stability and power-gain invariants of linear twoports,"
//!   *IRE Trans. Circuit Theory*, vol. 9, no. 1, pp. 29–32, 1962.
//! * M. L. Edwards and J. H. Sinsky, "A new criterion for linear 2-port
//!   stability using a single geometrically derived parameter," *IEEE Trans.
//!   Microw. Theory Techn.*, vol. 40, no. 12, pp. 2303–2311, 1992.
//! * S. J. Mason, "Power gain in feedback amplifiers," *Trans. IRE Prof. Group
//!   Circuit Theory*, vol. 1, no. 2, pp. 20–25, 1954.
//! * D. M. Pozar, *Microwave Engineering*, 4th ed. Wiley, 2012, §4.3, ch. 12.

use std::cmp::Ordering;

use libm::{frexp, scalbn};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::network::{
    exact_complex, exact_matrix, rational, rounded_complex, Complex, ComplexMatrix, ExactComplex,
    ExactMatrix, Network, NetworkError,
};

/// Default tolerance on `σmax(S) ≤ 1`.
pub const DEFAULT_PASSIVITY_TOLERANCE: f64 = 1e-8;

/// Default tolerance on `max |S − Sᵀ|`.
pub const DEFAULT_RECIPROCITY_TOLERANCE: f64 = 1e-6;

/// Default maximum number of intervals or violating samples retained per check.
pub const DEFAULT_MAX_VIOLATIONS: usize = 20;

/// A check tolerance must be finite and nonnegative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InvalidTolerance(pub f64);

impl std::fmt::Display for InvalidTolerance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "expected a finite nonnegative tolerance, got {}", self.0)
    }
}

impl std::error::Error for InvalidTolerance {}

fn validate_tolerance(tolerance: f64) -> Result<(), InvalidTolerance> {
    if tolerance.is_finite() && tolerance >= 0.0 {
        Ok(())
    } else {
        Err(InvalidTolerance(tolerance))
    }
}

/// The largest singular value of a matrix and one pair of its singular vectors,
/// `S·input = sigma·output`.
#[derive(Debug, Clone, PartialEq)]
pub struct Dominant {
    /// `σmax`.
    pub sigma: f64,
    /// Unit right singular vector: the incident waves, one per port.
    pub input: Vec<Complex<f64>>,
    /// Unit left singular vector: the outgoing waves, one per port. All zero if
    /// `sigma` is zero.
    pub output: Vec<Complex<f64>>,
}

/// The largest singular value of a square, finite matrix, or `None` if the
/// decomposition fails.
///
/// Singular vectors are defined only up to a phase, and up to a basis when
/// `σmax` is repeated. The choice made here depends only on the subspace of
/// right singular vectors: `input` is the normalized projection onto it of the
/// port excitation that lies closest to it (the lowest such port on a tie), so
/// that port's entry is real and positive.
pub fn dominant_singular(matrix: &ComplexMatrix) -> Option<Dominant> {
    dominant_with_error(matrix).map(|(dominant, _)| dominant)
}

fn dominant_with_error(matrix: &ComplexMatrix) -> Option<(Dominant, f64)> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return None;
    }
    let real = DMatrix::from_fn(2 * n, 2 * n, |i, j| {
        let value = matrix[(i % n, j % n)];
        match (i < n, j < n) {
            (true, true) | (false, false) => value.re,
            (true, false) => -value.im,
            (false, true) => value.im,
        }
    });
    // Scale by a power of two to avoid introducing a gap between equal
    // singular values. The Gram eigenvalues are σ²/scale².
    let scale = match real.amax() {
        0.0 => 1.0,
        peak => scalbn(1.0, frexp(peak).1 - 1),
    };
    let scaled = real / scale;
    let gram = scaled.transpose() * &scaled;
    let eigen = SymmetricEigen::try_new(gram.clone(), f64::EPSILON, 200 * n)?;
    let vectors = &eigen.eigenvectors;
    let rebuilt = vectors * DMatrix::from_diagonal(&eigen.eigenvalues) * vectors.transpose();
    let square = eigen.eigenvalues.iter().copied().fold(0.0, f64::max);
    let scaled_sigma = square.sqrt();
    let sigma = scaled_sigma * scale;
    let residual = rebuilt - &gram;
    if !sigma.is_finite() || residual.amax() > 1e-10 * gram.amax() {
        return None;
    }

    // Allow for the reconstruction error of both eigenvalues and rounding
    // in the Gram matrix itself.
    let reconstruction_error = residual.norm();
    let gap = 2.0 * reconstruction_error + f64::EPSILON * square;
    // The projector onto the dominant right singular subspace. Each complex
    // dimension appears twice in the real matrix, hence the half.
    let mut projector = ComplexMatrix::zeros(n, n);
    for (k, &value) in eigen.eigenvalues.iter().enumerate() {
        if square - value <= gap {
            let w: Vec<_> = (0..n)
                .map(|i| Complex::new(vectors[(i, k)], vectors[(i + n, k)]))
                .collect();
            for j in 0..n {
                for i in 0..n {
                    projector[(i, j)] += w[i] * w[j].conj() * 0.5;
                }
            }
        }
    }
    let largest = (0..n).map(|i| projector[(i, i)].re).fold(0.0, f64::max);
    let roundoff = 8.0 * n as f64 * f64::EPSILON;
    let port = (0..n).find(|&i| projector[(i, i)].re >= largest - roundoff)?;
    let mut input = projector.column(port).into_owned();
    input[port].im = 0.0;
    let norm = input.norm();
    input.unscale_mut(norm);
    let mut output = matrix.unscale(scale) * &input;
    let gain = output.norm();
    if (gain - scaled_sigma).abs() > roundoff * scaled_sigma {
        return None;
    }
    if gain > 0.0 {
        output.unscale_mut(gain);
    }
    // Convert the Gram reconstruction residual to singular-value units.
    // Dot products of length 2n incur O(n ε) componentwise error, with up
    // to another factor n for the Gram matrix norm and the eigensystem.
    let sigma_error = if scaled_sigma > 0.0 {
        (reconstruction_error / scaled_sigma + roundoff * n as f64 * scaled_sigma) * scale
    } else {
        0.0
    };
    Some((
        Dominant {
            sigma,
            input: input.iter().copied().collect(),
            output: output.iter().copied().collect(),
        },
        sigma_error,
    ))
}

enum GramFactor {
    PositiveDefinite,
    Singular,
    Negative {
        column: usize,
        coupled_row: Option<usize>,
    },
}

fn shifted_gram(gram: &ExactMatrix, bound: f64) -> ExactMatrix {
    let mut h = -gram;
    let square = rational(bound).pow(2);
    for i in 0..h.nrows() {
        h[(i, i)].re += &square;
    }
    h
}

/// Factor the lower triangle of bound²I − SᴴS in place. Retain the
/// eliminated columns so a direction from the Schur complement can be lifted
/// back to the original coordinates.
///
/// A positive pivot leaves a Hermitian Schur complement. A zero pivot is
/// allowed only if its remaining column is zero (every 2×2 principal minor
/// of a positive semidefinite matrix must be nonnegative).
fn factor_shifted_gram(h: &mut ExactMatrix) -> GramFactor {
    let n = h.nrows();
    let mut factor = GramFactor::PositiveDefinite;
    for k in 0..n {
        let pivot = h[(k, k)].re.clone();
        if pivot.is_negative() {
            return GramFactor::Negative {
                column: k,
                coupled_row: None,
            };
        }
        if pivot.is_zero() {
            if let Some(i) = (k + 1..n).find(|&i| !h[(i, k)].is_zero()) {
                return GramFactor::Negative {
                    column: k,
                    coupled_row: Some(i),
                };
            }
            factor = GramFactor::Singular;
            continue;
        }
        for j in k + 1..n {
            if h[(j, k)].is_zero() {
                continue;
            }
            let multiplier = h[(j, k)].conj() / &pivot;
            for i in j..n {
                let correction = &h[(i, k)] * &multiplier;
                h[(i, j)] -= correction;
            }
        }
    }
    factor
}

fn exact_gram(s: &ExactMatrix) -> ExactMatrix {
    // Each scattering row contributes an outer product. The semidefinite
    // test uses only its lower triangle, including for sparse ideal networks.
    let n = s.nrows();
    let mut gram = DMatrix::zeros(n, n);
    for row in s.row_iter() {
        for i in 0..n {
            if row[i].is_zero() {
                continue;
            }
            let left = row[i].conj();
            for j in 0..=i {
                if !row[j].is_zero() {
                    gram[(i, j)] += &left * &row[j];
                }
            }
        }
    }
    gram
}

/// Find the least representable upper bound. Try the estimate and its error
/// interval first, then bisect representable values. The exact comparisons
/// keep the bracket valid even if the initial interval was too narrow.
fn resolved_sigma(gram: &ExactMatrix, estimate: f64, error: f64, threshold: f64) -> f64 {
    // Nonnegative f64 bit patterns are ordered by value.
    let mut low = 0u64;
    let mut high = f64::INFINITY.to_bits();
    let guesses = [
        threshold,
        estimate,
        estimate.next_down().max(0.0),
        estimate.next_up(),
        (estimate - error).max(0.0),
        estimate + error,
    ];
    let mut guesses = guesses.into_iter().map(f64::to_bits);
    while high - low > 1 {
        let probe = guesses
            .find(|&bits| low < bits && bits < high)
            .unwrap_or_else(|| low + (high - low) / 2);
        let value = f64::from_bits(probe);
        match factor_shifted_gram(&mut shifted_gram(gram, value)) {
            GramFactor::Negative { .. } => low = probe,
            GramFactor::Singular => return value,
            GramFactor::PositiveDefinite => high = probe,
        }
    }
    f64::from_bits(high)
}

/// Recover an excitation with gain above the bound from the same factorization
/// that proves the violation.
fn excitation_above(gram: &ExactMatrix, bound: f64) -> Option<DVector<Complex<f64>>> {
    let mut h = shifted_gram(gram, bound);
    let GramFactor::Negative {
        column: k,
        coupled_row,
    } = factor_shifted_gram(&mut h)
    else {
        return None;
    };
    let mut input = DVector::from_element(h.nrows(), ExactComplex::zero());
    input[k].re = rational(1.0);
    if let Some(i) = coupled_row {
        // The diagonal at k is zero. Choose the phase opposite to Hᵢₖ and
        // cap the step so the cross term outweighs the diagonal at i.
        let coupling = &h[(i, k)];
        let scale = h[(i, i)].re.abs() + coupling.re.abs() + coupling.im.abs();
        input[i] = -coupling / scale;
    }
    // Cancel the contributions of the earlier positive pivots by solving
    // the corresponding rows of Lᴴ x = y backwards.
    for j in (0..k).rev() {
        let diagonal = &h[(j, j)].re;
        if diagonal.is_positive() {
            let sum = (j + 1..input.len())
                .map(|i| h[(i, j)].conj() * &input[i])
                .sum::<ExactComplex>();
            input[j] = -sum / diagonal;
        }
    }
    // Fix the phase and scale by a largest entry before rounding.
    let reference = input.iter().rev().max_by_key(|entry| entry.norm_sqr())?;
    let mut rounded = input.map(|entry| rounded_complex(&(entry / reference)));
    let norm = rounded.norm();
    rounded.unscale_mut(norm);
    Some(rounded)
}

fn resolved_witness(
    s: &ExactMatrix,
    gram: &ExactMatrix,
    mut dominant: Dominant,
    threshold: f64,
) -> Option<Dominant> {
    let floor = dominant.sigma.next_down();
    let bounds = std::iter::once(floor).chain((floor > threshold).then_some(threshold));
    let original = DVector::from_iterator(dominant.input.len(), dominant.input.iter().copied());
    for bound in bounds {
        let square = rational(bound).pow(2);
        let verify = |input: &DVector<Complex<f64>>| {
            let input = input.map(exact_complex);
            let output = s * &input;
            let power = |waves: &DVector<ExactComplex>| {
                waves.iter().map(Complex::norm_sqr).sum::<BigRational>()
            };
            (power(&output) > &square * power(&input)).then_some(output)
        };
        if verify(&original).is_some() {
            return Some(dominant);
        }
        if let Some(input) = excitation_above(gram, bound) {
            if let Some(output) = verify(&input) {
                // Scale before rounding to keep the outgoing direction finite.
                let scale = rational(bound);
                let mut output = output.map(|entry| rounded_complex(&(entry / &scale)));
                let norm = output.norm();
                output.unscale_mut(norm);
                dominant.input = input.as_slice().to_vec();
                dominant.output = output.as_slice().to_vec();
                return Some(dominant);
            }
        }
    }
    None
}

/// A run of consecutive violating samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    /// Frequency of the first violating sample of the run.
    pub start_hz: f64,
    /// Frequency of the last violating sample of the run.
    pub stop_hz: f64,
    /// Number of samples in the run.
    pub samples: usize,
    /// Largest `σmax` in the run.
    pub max_sigma: f64,
    /// Frequency of that sample.
    pub max_sigma_hz: f64,
}

/// Result of [`passivity`].
#[derive(Debug, Clone, PartialEq)]
pub struct Passivity {
    /// Every sample was decided and satisfies `σmax ≤ 1 + tol`.
    pub passive: bool,
    /// Largest `σmax` of all decided samples, and its frequency. The first such
    /// sample on a tie. `None` if no sample was decided.
    pub max_sigma: Option<(f64, f64)>,
    /// Number of violating samples.
    pub violating_samples: usize,
    /// Number of samples whose singular values could not be computed.
    pub undetermined_samples: usize,
    /// Frequency and singular vectors of the violating sample with the largest
    /// `σmax`. Near the threshold the reported input is a verified violating
    /// excitation. This field is `None` if no sample violates or the excitation
    /// could not be represented with enough precision to verify it.
    pub worst: Option<(f64, Dominant)>,
    /// Total number of violating runs, including omitted runs.
    pub total_intervals: usize,
    /// First violating runs in sample order, up to the requested limit.
    pub intervals: Vec<Interval>,
}

impl Passivity {
    /// Whether any violating runs were left out of [`Self::intervals`].
    pub fn intervals_truncated(&self) -> bool {
        self.intervals.len() < self.total_intervals
    }
}

/// Whether `σmax ≤ threshold`, decided as [`passivity`] decides it: exactly when
/// the estimate is within its error of the threshold. An undetermined matrix is
/// not within the limit.
pub(crate) fn within_passivity_limit(matrix: &ComplexMatrix, threshold: f64) -> bool {
    dominant_with_error(matrix).is_some_and(|(dominant, error)| {
        let sigma = if (dominant.sigma - threshold).abs() <= error {
            let gram = exact_gram(&exact_matrix(matrix));
            resolved_sigma(&gram, dominant.sigma, error, threshold)
        } else {
            dominant.sigma
        };
        sigma <= threshold
    })
}

/// Checks `σmax(S) ≤ 1 + tolerance` at every sample.
/// Retains at most [`DEFAULT_MAX_VIOLATIONS`] violating runs.
/// Returns [`InvalidTolerance`] for a negative or nonfinite tolerance.
pub fn passivity(network: &Network, tolerance: f64) -> Result<Passivity, InvalidTolerance> {
    passivity_with_limit(network, tolerance, DEFAULT_MAX_VIOLATIONS)
}

/// As [`passivity`], with an explicit limit on the number of stored intervals.
/// Counts, extrema and the worst excitation cover the entire sweep at any limit.
pub fn passivity_with_limit(
    network: &Network,
    tolerance: f64,
    max_intervals: usize,
) -> Result<Passivity, InvalidTolerance> {
    validate_tolerance(tolerance)?;
    let mut report = Passivity {
        passive: true,
        max_sigma: None,
        violating_samples: 0,
        undetermined_samples: 0,
        worst: None,
        total_intervals: 0,
        intervals: Vec::new(),
    };
    let mut in_run = false;
    let threshold = 1.0 + tolerance;
    for (&hertz, matrix) in network.frequencies().iter().zip(network.matrices()) {
        let Some((mut dominant, error)) = dominant_with_error(matrix) else {
            report.undetermined_samples += 1;
            report.passive = false;
            in_run = false;
            continue;
        };
        let exact = ((dominant.sigma - threshold).abs() <= error).then(|| {
            let s = exact_matrix(matrix);
            let gram = exact_gram(&s);
            (s, gram)
        });
        if let Some((_, gram)) = &exact {
            dominant.sigma = resolved_sigma(gram, dominant.sigma, error, threshold);
        }
        let sigma = dominant.sigma;
        let new_max = report.max_sigma.is_none_or(|(max, _)| sigma > max);
        if new_max {
            report.max_sigma = Some((sigma, hertz));
        }
        if sigma <= threshold {
            in_run = false;
            continue;
        }
        report.passive = false;
        report.violating_samples += 1;
        if !in_run {
            report.total_intervals += 1;
            if report.intervals.len() < max_intervals {
                report.intervals.push(Interval {
                    start_hz: hertz,
                    stop_hz: hertz,
                    samples: 1,
                    max_sigma: sigma,
                    max_sigma_hz: hertz,
                });
            }
        } else if let Some(run) = report.intervals.get_mut(report.total_intervals - 1) {
            run.stop_hz = hertz;
            run.samples += 1;
            if sigma > run.max_sigma {
                run.max_sigma = sigma;
                run.max_sigma_hz = hertz;
            }
        }
        in_run = true;
        if new_max {
            let witness = match &exact {
                Some((s, gram)) => resolved_witness(s, gram, dominant, threshold),
                None => Some(dominant),
            };
            report.worst = witness.map(|witness| (hertz, witness));
        }
    }
    Ok(report)
}

/// The most asymmetric port pair of one sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Asymmetry {
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// `|S[(i, j)] − S[(j, i)]|`, rounded to preserve comparison with the tolerance.
    pub magnitude: f64,
    /// The 0-based ports `(i, j)`, `i < j`.
    pub ports: (usize, usize),
}

/// Result of [`reciprocity`].
#[derive(Debug, Clone, PartialEq)]
pub struct Reciprocity {
    /// Every sample satisfies `max |S − Sᵀ| ≤ tol`.
    pub reciprocal: bool,
    /// The largest asymmetry of the sweep; `None` for a one-port.
    pub worst: Option<Asymmetry>,
    /// Total number of violating samples, including omitted samples.
    pub violating_samples: usize,
    /// First violating samples, in sample order, up to the requested limit.
    pub violations: Vec<Asymmetry>,
}

impl Reciprocity {
    /// Whether any violating samples were left out of [`Self::violations`].
    pub fn violations_truncated(&self) -> bool {
        self.violations.len() < self.violating_samples
    }
}

/// Checks `max |S − Sᵀ| ≤ tolerance` at every sample.
/// Retains at most [`DEFAULT_MAX_VIOLATIONS`] violating samples.
/// Returns [`InvalidTolerance`] for a negative or nonfinite tolerance.
pub fn reciprocity(network: &Network, tolerance: f64) -> Result<Reciprocity, InvalidTolerance> {
    reciprocity_with_limit(network, tolerance, DEFAULT_MAX_VIOLATIONS)
}

fn asymmetry_magnitude(forward: Complex<f64>, reverse: Complex<f64>, tolerance: f64) -> f64 {
    let magnitude = (forward - reverse).norm();
    // Account for the subtraction, hypot and subnormal rounding. Identical
    // entries need no exact calculation, even at a tolerance of zero.
    let error = 4.0 * f64::EPSILON * magnitude + 4.0 * f64::from_bits(1);
    if forward == reverse || !magnitude.is_finite() || (magnitude - tolerance).abs() > error {
        return magnitude;
    }
    let square = (exact_complex(forward) - exact_complex(reverse)).norm_sqr();
    match square.cmp(&rational(tolerance).pow(2)) {
        Ordering::Less => magnitude.min(tolerance.next_down()),
        Ordering::Equal => tolerance,
        Ordering::Greater => magnitude.max(tolerance.next_up()),
    }
}

/// As [`reciprocity`], with an explicit limit on the number of stored samples.
/// The total and the worst asymmetry cover the entire sweep at any limit.
pub fn reciprocity_with_limit(
    network: &Network,
    tolerance: f64,
    max_violations: usize,
) -> Result<Reciprocity, InvalidTolerance> {
    validate_tolerance(tolerance)?;
    let mut worst: Option<Asymmetry> = None;
    let mut violations = Vec::new();
    let mut violating_samples = 0;
    for (&frequency_hz, s) in network.frequencies().iter().zip(network.matrices()) {
        let mut sample: Option<Asymmetry> = None;
        for i in 0..s.nrows() {
            for j in i + 1..s.ncols() {
                let magnitude = asymmetry_magnitude(s[(i, j)], s[(j, i)], tolerance);
                if sample.is_none_or(|a| magnitude > a.magnitude) {
                    sample = Some(Asymmetry {
                        frequency_hz,
                        magnitude,
                        ports: (i, j),
                    });
                }
            }
        }
        let Some(sample) = sample else { continue };
        if sample.magnitude > tolerance {
            violating_samples += 1;
            if violations.len() < max_violations {
                violations.push(sample);
            }
        }
        if worst.is_none_or(|a| sample.magnitude > a.magnitude) {
            worst = Some(sample);
        }
    }
    Ok(Reciprocity {
        reciprocal: violating_samples == 0,
        worst,
        violating_samples,
        violations,
    })
}

/// Stability and gain figures of one two-port sample; see the module
/// documentation for the definitions. Infinite values are `±∞` and undefined
/// ones NaN. All gains are linear power ratios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoPortFigures {
    /// Rollett stability factor `K`.
    pub k: f64,
    /// `|Δ|`.
    pub delta_magnitude: f64,
    /// Edwards-Sinsky `μ` (load plane).
    pub mu: f64,
    /// Edwards-Sinsky `μ′` (source plane).
    pub mu_prime: f64,
    /// `μ > 1`.
    pub unconditionally_stable: bool,
    /// Maximum stable gain.
    pub msg: f64,
    /// Maximum available gain; `None` unless unconditionally stable.
    pub mag: Option<f64>,
    /// Mason's unilateral gain.
    pub u: f64,
}

/// Compare a with |c| + |p| before rounding the two square roots. For
/// positive a, squaring twice gives a strict inequality exactly when
/// a² − |c|² − |p|² is positive and its square exceeds 4|c|²|p|².
fn exact_mu(a: &BigRational, c: &Complex<BigRational>, p: &Complex<BigRational>) -> f64 {
    let mu =
        a.to_f64().unwrap_or(f64::NAN) / (rounded_complex(c).norm() + rounded_complex(p).norm());
    if !a.is_positive() || !mu.is_finite() {
        return mu;
    }
    let c2 = c.norm_sqr();
    let p2 = p.norm_sqr();
    let difference = a * a - &c2 - &p2;
    if difference.is_negative() {
        return mu.min(1.0);
    }
    let margin = difference.pow(2) - rational(4.0) * c2 * p2;
    if margin.is_positive() {
        mu.max(1.0_f64.next_up())
    } else if margin.is_zero() {
        1.0
    } else {
        mu.min(1.0)
    }
}

/// The figures of one 2×2 scattering matrix with real references.
pub fn two_port_figures(s: &ComplexMatrix) -> Result<TwoPortFigures, NetworkError> {
    if s.nrows() != 2 || s.ncols() != 2 {
        return Err(NetworkError::PortCount {
            expected: 2,
            actual: if s.nrows() == 2 { s.ncols() } else { s.nrows() },
        });
    }
    let (s11, s12, s21, s22) = (s[(0, 0)], s[(0, 1)], s[(1, 0)], s[(1, 1)]);
    let transmission = s12 * s21;
    let reflections = s11 * s22;
    let delta = reflections - transmission;
    let p = transmission.norm();
    let a = 1.0 - s11.norm_sqr();
    let d = 1.0 - s22.norm_sqr();
    let b = a - s22.norm_sqr() + delta.norm_sqr();
    let load = (s22 - delta * s11.conj()).norm() + p;
    let source = (s11 - delta * s22.conj()).norm() + p;
    let u_denominator = b - 2.0 * (s21 * s12.conj()).re;

    // Near cancellation, retain the exact binary input values through the
    // differences that determine stability, K, MAG and Mason's U.
    let loss = f64::EPSILON.sqrt();
    // Bound the determinant by the sizes of both products before subtraction.
    let determinant_scale = reflections.norm() + p;
    let scale = 1.0 + s11.norm_sqr() + s22.norm_sqr() + determinant_scale.powi(2) + 2.0 * p;
    let u_numerator = (s21 - s12).norm_sqr();
    let forward_power = s21.norm_sqr();
    let sensitive = !scale.is_finite()
        || !u_numerator.is_finite()
        || (!forward_power.is_normal() && !s21.is_zero())
        || delta.norm() < loss * determinant_scale
        || a.abs() <= loss
        || d.abs() <= loss
        || (a - load).abs() <= loss * scale
        || (d - source).abs() <= loss * scale
        || (b - 2.0 * p).abs() <= loss * scale
        || u_denominator.abs() <= loss * scale;
    let (mu, mu_prime, delta_magnitude, b, mag, u) = if sensitive && s.iter().all(|v| v.is_finite())
    {
        let exact = exact_matrix(s);
        let (x, y, z, w) = (
            &exact[(0, 0)],
            &exact[(0, 1)],
            &exact[(1, 0)],
            &exact[(1, 1)],
        );
        let product = y * z;
        let determinant = x * w - &product;
        let a = rational(1.0) - x.norm_sqr();
        let d = rational(1.0) - w.norm_sqr();
        let b = &a + &d - rational(1.0) + determinant.norm_sqr();
        let u_denominator = &b - rational(2.0) * (z * y.conj()).re;
        let u_numerator = (z - y).norm_sqr();
        let u = if u_denominator.is_zero() {
            if u_numerator.is_zero() {
                f64::NAN
            } else {
                f64::INFINITY
            }
        } else {
            (u_numerator / u_denominator).to_f64().unwrap()
        };
        let mu = exact_mu(&a, &(w - &determinant * x.conj()), &product);
        let mag = (mu > 1.0).then(|| {
            let square = b.pow(2);
            let discriminant = &square - rational(4.0) * product.norm_sqr();
            if !b.is_positive() || discriminant.is_negative() {
                return f64::NAN;
            }
            // The normalized square root is in [0, 1]. Keep the forward
            // power and B exact until after the division.
            let root = (discriminant / square).to_f64().unwrap().sqrt();
            let denominator = &b * rational(0.5 * (1.0 + root));
            (z.norm_sqr() / denominator).to_f64().unwrap()
        });
        (
            mu,
            exact_mu(&d, &(x - &determinant * w.conj()), &product),
            rounded_complex(&determinant).norm(),
            b.to_f64().unwrap_or(f64::NAN),
            mag,
            u,
        )
    } else {
        let mu = a / load;
        let mag = (mu > 1.0).then(|| {
            // Normalize the discriminant by B² before taking the root.
            // The factor on B stays in [1/2, 1] for a stable device.
            let twice_p = 2.0 * p;
            let root = (((b - twice_p) / b) * (1.0 + twice_p / b)).sqrt();
            forward_power / (b * (0.5 * (1.0 + root)))
        });
        (
            mu,
            d / source,
            delta.norm(),
            b,
            mag,
            u_numerator / u_denominator,
        )
    };
    let unconditionally_stable = mu > 1.0;
    Ok(TwoPortFigures {
        k: b / (2.0 * p),
        delta_magnitude,
        mu,
        mu_prime,
        unconditionally_stable,
        msg: s21.norm() / s12.norm(),
        mag,
        u,
    })
}
