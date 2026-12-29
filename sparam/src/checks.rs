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
//!
//! # Reciprocity
//!
//! `max |S − Sᵀ| ≤ tol`. With real references `S` is symmetric exactly when
//! `Z` is, even if the references differ from port to port.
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

use libm::{frexp, scalbn};
use nalgebra::{DMatrix, SymmetricEigen};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::network::{
    exact_matrix, rational, rounded_complex, Complex, ComplexMatrix, Network, NetworkError,
};

/// Default tolerance on `σmax(S) ≤ 1`.
pub const DEFAULT_PASSIVITY_TOLERANCE: f64 = 1e-8;

/// Default tolerance on `max |S − Sᵀ|`.
pub const DEFAULT_RECIPROCITY_TOLERANCE: f64 = 1e-6;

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
    let gap = 2.0 * residual.norm() + f64::EPSILON * square;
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
    Some(Dominant {
        sigma,
        input: input.iter().copied().collect(),
        output: output.iter().copied().collect(),
    })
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
    /// `σmax`.
    pub worst: Option<(f64, Dominant)>,
    /// Violating runs in sample order.
    pub intervals: Vec<Interval>,
}

/// Checks `σmax(S) ≤ 1 + tolerance` at every sample.
/// Returns [`InvalidTolerance`] for a negative or nonfinite tolerance.
pub fn passivity(network: &Network, tolerance: f64) -> Result<Passivity, InvalidTolerance> {
    validate_tolerance(tolerance)?;
    let mut report = Passivity {
        passive: true,
        max_sigma: None,
        violating_samples: 0,
        undetermined_samples: 0,
        worst: None,
        intervals: Vec::new(),
    };
    let mut in_run = false;
    for (&hertz, matrix) in network.frequencies().iter().zip(network.matrices()) {
        let Some(dominant) = dominant_singular(matrix) else {
            report.undetermined_samples += 1;
            report.passive = false;
            in_run = false;
            continue;
        };
        let sigma = dominant.sigma;
        if report.max_sigma.is_none_or(|(max, _)| sigma > max) {
            report.max_sigma = Some((sigma, hertz));
        }
        if sigma <= 1.0 + tolerance {
            in_run = false;
            continue;
        }
        report.passive = false;
        report.violating_samples += 1;
        match report.intervals.last_mut() {
            Some(run) if in_run => {
                run.stop_hz = hertz;
                run.samples += 1;
                if sigma > run.max_sigma {
                    run.max_sigma = sigma;
                    run.max_sigma_hz = hertz;
                }
            }
            _ => report.intervals.push(Interval {
                start_hz: hertz,
                stop_hz: hertz,
                samples: 1,
                max_sigma: sigma,
                max_sigma_hz: hertz,
            }),
        }
        in_run = true;
        if report
            .worst
            .as_ref()
            .is_none_or(|(_, worst)| sigma > worst.sigma)
        {
            report.worst = Some((hertz, dominant));
        }
    }
    Ok(report)
}

/// The most asymmetric port pair of one sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Asymmetry {
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// `|S[(i, j)] − S[(j, i)]|`.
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
    /// Each violating sample, in sample order.
    pub violations: Vec<Asymmetry>,
}

/// Checks `max |S − Sᵀ| ≤ tolerance` at every sample.
/// Returns [`InvalidTolerance`] for a negative or nonfinite tolerance.
pub fn reciprocity(network: &Network, tolerance: f64) -> Result<Reciprocity, InvalidTolerance> {
    validate_tolerance(tolerance)?;
    let mut worst: Option<Asymmetry> = None;
    let mut violations = Vec::new();
    for (&frequency_hz, s) in network.frequencies().iter().zip(network.matrices()) {
        let mut sample: Option<Asymmetry> = None;
        for i in 0..s.nrows() {
            for j in i + 1..s.ncols() {
                let magnitude = (s[(i, j)] - s[(j, i)]).norm();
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
            violations.push(sample);
        }
        if worst.is_none_or(|a| sample.magnitude > a.magnitude) {
            worst = Some(sample);
        }
    }
    Ok(Reciprocity {
        reciprocal: violations.is_empty(),
        worst,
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
    let delta = s11 * s22 - transmission;
    let p = transmission.norm();
    let a = 1.0 - s11.norm_sqr();
    let d = 1.0 - s22.norm_sqr();
    // Factor the reflection terms so a unilateral device has B = a·d.
    let b = a * d + transmission.norm_sqr() - 2.0 * (s11 * s22 * transmission.conj()).re;
    let load = (s22 - delta * s11.conj()).norm() + p;
    let source = (s11 - delta * s22.conj()).norm() + p;
    let u_denominator = b - 2.0 * (s21 * s12.conj()).re;

    // Near cancellation, retain the exact binary input values through the
    // differences that determine stability, K, MAG and Mason's U.
    let loss = f64::EPSILON.sqrt();
    let scale = 1.0 + s11.norm_sqr() + s22.norm_sqr() + delta.norm_sqr() + 2.0 * p;
    let sensitive = a.abs() <= loss
        || d.abs() <= loss
        || (a - load).abs() <= loss * scale
        || (d - source).abs() <= loss * scale
        || (b - 2.0 * p).abs() <= loss * scale
        || u_denominator.abs() <= loss * scale;
    let (mu, mu_prime, b, discriminant, u_denominator) =
        if sensitive && s.iter().all(|v| v.is_finite()) {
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
            let discriminant = b.pow(2) - rational(4.0) * product.norm_sqr();
            let u_denominator = &b - rational(2.0) * (z * y.conj()).re;
            (
                exact_mu(&a, &(w - &determinant * x.conj()), &product),
                exact_mu(&d, &(x - &determinant * w.conj()), &product),
                b.to_f64().unwrap_or(f64::NAN),
                discriminant.to_f64().unwrap_or(f64::NAN),
                u_denominator.to_f64().unwrap_or(f64::NAN),
            )
        } else {
            (
                a / load,
                d / source,
                b,
                (b - 2.0 * p) * (b + 2.0 * p),
                u_denominator,
            )
        };
    let unconditionally_stable = mu > 1.0;
    let mag = unconditionally_stable.then(|| 2.0 * s21.norm_sqr() / (b + discriminant.sqrt()));
    Ok(TwoPortFigures {
        k: b / (2.0 * p),
        delta_magnitude: delta.norm(),
        mu,
        mu_prime,
        unconditionally_stable,
        msg: s21.norm() / s12.norm(),
        mag,
        u: (s21 - s12).norm_sqr() / u_denominator,
    })
}
