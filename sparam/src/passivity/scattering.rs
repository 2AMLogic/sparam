//! Bounded-real verification of rational scattering matrices in their real
//! power-wave references. A stable model is passive within tolerance when
//! its largest singular value stays below or equal to [`GAIN_THRESHOLD`]
//! from DC through its feedthrough limit at infinity.
//!
//! # Crossovers
//!
//! We use the scattering Hamiltonian test of S. Grivet-Talocia, "Passivity
//! enforcement via perturbation of Hamiltonian matrices," *IEEE Transactions
//! on Circuits and Systems I*, vol. 51, no. 9, 2004. For a real realization
//! `S(s) = D + C(sI − A)⁻¹B`, an imaginary-axis crossover at gain `g`
//! satisfies `S(s)v = g w` and `S(−s)ᵀw = g v`. Keeping both port vectors
//! gives a linear matrix pencil. We solve it at a finite real
//! shift instead of eliminating the ports using an inverse at infinity.
//! Thus unit gain in `D` requires no special inverse. A constant lossless
//! through is passive. A dynamic model with the same limit still needs the
//! finite-frequency test.
//!
//! Eigenvalues locate possible crossings of *any* singular value. Direct
//! evaluations of the largest singular value between them determine the
//! violating bands. DC and `D` are evaluated explicitly. Band edges are
//! refined between evaluations on opposite sides of the threshold. We also
//! bound the response between probes using the linear interpolation error of
//! each pole term: from above where it passes, and from below where it
//! violates. This guards against a narrow peak or gap being lost in the
//! eigensolve. A passive verdict or a complete band list requires every
//! interval to be resolved, apart from very narrow brackets of a crossing.
//!
//! # Numerical and size limits
//!
//! All calculations use double precision. The dense pencil order
//! `2 · ports · (poles + 1)` (just the port count for a constant) is limited
//! to [`MAX_STATES`]. A pole magnitude ratio above [`MAX_POLE_SPREAD`],
//! pole damping too small to resolve in double precision, an ill-conditioned
//! solve, or an interval still uncertain after 4096 subdivisions yields
//! [`Verdict::Inconclusive`], including for some dynamic lossless models.
//! A reliable gain above threshold takes precedence even when the complete
//! band list cannot be determined.

use nalgebra::{DVector, Schur, SymmetricEigen};

use super::{realization, Unresolved, Verdict, MAX_POLE_SPREAD, MAX_STATES, MAX_VIOLATIONS, TAU};
use crate::network::{Complex, ComplexMatrix};
use crate::vecfit::{RationalScattering, RealMatrix};

/// Absolute tolerance on the largest power-wave singular value.
pub const GAIN_TOLERANCE: f64 = 1.0e-9;
/// Dimensionless singular-value threshold, including the gain tolerance.
pub const GAIN_THRESHOLD: f64 = 1.0 + GAIN_TOLERANCE;

const MAX_SUBDIVISIONS: usize = 4096;
// Relative width in `t` below which a crossing bracket is not subdivided.
const BRACKET_WIDTH: f64 = 1.0e-10;

fn narrow(a: f64, b: f64, width: f64) -> bool {
    b - a <= width * b.min(1.0 - a)
}

/// Endpoints of a band where the largest singular value exceeds [`GAIN_THRESHOLD`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatteringViolation {
    /// Lower crossing in hertz, or zero for a band starting at DC.
    pub start_hz: f64,
    /// Upper crossing in hertz, or `None` for a band extending to infinity.
    pub end_hz: Option<f64>,
}

/// A direct evaluation that establishes a violation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GainWitness {
    /// Frequency in hertz, or `None` for the feedthrough limit.
    pub frequency_hz: Option<f64>,
    /// Dimensionless largest singular value at this frequency.
    pub gain: f64,
}

/// Result of [`verify_scattering_passivity`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScatteringPassivityReport {
    /// Only [`Verdict::Passive`] establishes passivity within tolerance.
    pub verdict: Verdict,
    /// A confirmed violation, also available if the crossover solve failed.
    /// A sample is omitted if its finite frequency is out of range in hertz,
    /// or if the gain at the rounded frequency no longer shows a violation.
    pub witness: Option<GainWitness>,
    /// Estimated violation bands in ascending frequency, limited to the first [`MAX_VIOLATIONS`].
    pub violations: Vec<ScatteringViolation>,
    /// False for truncated or numerically incomplete output, including edges
    /// that are no longer distinct when rounded to hertz. In an incomplete
    /// test the list contains estimates from the available brackets. Additional
    /// crossings can split or add bands, and an unlocated band may have only a
    /// witness.
    pub bands_complete: bool,
}

#[derive(Clone, Copy)]
struct Sample {
    t: f64,
    gain: f64,
    error: f64,
}

impl Sample {
    fn passes(self) -> bool {
        self.gain + self.error <= GAIN_THRESHOLD
    }

    fn violates(self) -> bool {
        self.gain - self.error > GAIN_THRESHOLD
    }
}

// Compute the spectral norm via the Hermitian Gram matrix. Scaling keeps the
// product in range. Only its largest eigenvalue matters, including at rank loss.
fn gain(s: &ComplexMatrix) -> Option<f64> {
    if !s.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale = s.iter().map(|v| v.norm()).fold(0.0, f64::max);
    if scale == 0.0 || s.nrows() == 1 {
        return scale.is_finite().then_some(scale);
    }
    let normalized = s.map(|v| v / scale);
    let gram = normalized.adjoint() * normalized;
    let eigen = SymmetricEigen::try_new(gram, f64::EPSILON, 100 * s.nrows())?;
    if !eigen.eigenvalues.iter().all(|v| v.is_finite()) {
        return None;
    }
    let result = eigen.eigenvalues.max().sqrt() * scale;
    result.is_finite().then_some(result)
}

// Right singular vector of the largest singular value.
fn leading_vector(s: &ComplexMatrix) -> Option<DVector<Complex<f64>>> {
    let scale = s.iter().map(|v| v.norm()).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let normalized = s.map(|v| v / scale);
    let gram = normalized.adjoint() * normalized;
    let eigen = SymmetricEigen::try_new(gram, f64::EPSILON, 100 * s.nrows())?;
    let index = eigen.eigenvalues.imax();
    Some(eigen.eigenvectors.column(index).into_owned())
}

// Hypot preserves very small normalized residues of lightly damped poles.
pub(super) fn frobenius(matrix: &ComplexMatrix) -> f64 {
    matrix.iter().fold(0.0, |norm, v| norm.hypot(v.norm()))
}

struct Term {
    pole: Complex<f64>,
    residue: ComplexMatrix,
    norm: f64,
}

impl Term {
    // t = ω/(unit + ω) maps the entire axis to [0, 1]. In these coordinates
    // the scaled pole term is R (1−t) / z(t).
    fn z(&self, t: f64) -> Complex<f64> {
        Complex::new(-self.pole.re * (1.0 - t), t - self.pole.im * (1.0 - t))
    }

    // Exact two-point divided difference of (1−t)/z(t), times (t−a)(t−b).
    // The perpendicular distance to the line z(t) lower-bounds |z(t)|.
    fn interpolation_error(&self, a: f64, b: f64) -> f64 {
        let slope = (self.pole + Complex::i()).norm();
        let za = self.z(a).norm();
        let zb = self.z(b).norm();
        let width = b - a;
        let distance = (-self.pole.re / slope).max(za.max(zb) - width * slope);
        self.norm / za * (width / zb) * (width / distance) * slope * 0.25
    }
}

struct Response {
    direct: ComplexMatrix,
    direct_norm: f64,
    terms: Vec<Term>,
    unit: f64,
}

impl Response {
    fn new(model: &RationalScattering, unit: f64) -> Self {
        let direct = model.direct().map(Complex::from);
        let terms = model
            .poles()
            .iter()
            .zip(model.residues())
            .map(|(&p, r)| {
                let residue = r.map(|v| v / unit);
                Term {
                    pole: p / unit,
                    norm: frobenius(&residue),
                    residue,
                }
            })
            .collect();
        Self {
            direct_norm: frobenius(&direct),
            direct,
            terms,
            unit,
        }
    }

    // The response at `t` and the magnitude that scales its rounding error.
    fn matrix(&self, t: f64) -> (ComplexMatrix, f64) {
        let mut s = self.direct.clone();
        let mut magnitude = self.direct_norm;
        if t != 1.0 {
            for term in &self.terms {
                let z = term.z(t);
                let distance = z.norm();
                let weight = (1.0 - t) / distance;
                let phase = z.conj() / distance;
                s += term.residue.map(|r| (r * weight) * phase);
                // Include cancellation in z(t) near a lightly damped pole.
                magnitude += term.norm * weight * (1.0 + t / distance);
            }
        }
        (s, magnitude)
    }

    fn sample(&self, t: f64) -> Option<Sample> {
        let (s, magnitude) = self.matrix(t);
        let error = magnitude * (64.0 * f64::EPSILON) * (1 + s.nrows() + self.terms.len()) as f64;
        if !error.is_finite() {
            return None;
        }
        Some(Sample {
            t,
            gain: gain(&s)?,
            error,
        })
    }

    fn hertz(&self, t: f64) -> Option<f64> {
        let hz = (self.unit / TAU * t) / (1.0 - t);
        (hz.is_finite() && (t == 0.0 || hz > 0.0)).then_some(hz)
    }

    // A witness for `sample` at a frequency representable in hertz. Rounding
    // can move a finite frequency, so evaluate again where it actually lands.
    fn witness(&self, sample: Sample) -> Option<GainWitness> {
        if sample.t == 1.0 {
            return Some(GainWitness {
                frequency_hz: None,
                gain: sample.gain,
            });
        }
        let hz = self.hertz(sample.t)?;
        let omega = (hz / self.unit) * TAU;
        let landed = self.sample(omega / (1.0 + omega))?;
        landed.violates().then_some(GainWitness {
            frequency_hz: Some(hz),
            gain: landed.gain,
        })
    }

    // Bound on the distance of the response from its chord over [a, b].
    fn remainder(&self, a: f64, b: f64) -> f64 {
        self.terms
            .iter()
            .map(|term| term.interpolation_error(a, b))
            .sum()
    }

    // Whether the response between two samples is linear to within rounding.
    fn flat(&self, a: Sample, b: Sample) -> bool {
        self.remainder(a.t, b.t) <= a.error + b.error
    }

    // For unit vectors u and v, Re u*Sv never exceeds the largest singular
    // value and is linear along the chord between endpoint matrices. Taking
    // the leading singular pair at the midpoint bounds the gain from below.
    fn violates_throughout(&self, a: Sample, b: Sample, remainder: f64) -> bool {
        let (middle, _) = self.matrix(a.t.midpoint(b.t));
        let Some(v) = leading_vector(&middle) else {
            return false;
        };
        let u = &middle * &v;
        let length = u.norm();
        if !length.is_finite() || length == 0.0 {
            return false;
        }
        [a, b].iter().all(|end| {
            let projected = u.dotc(&(self.matrix(end.t).0 * &v)).re / length;
            projected - end.error - remainder > GAIN_THRESHOLD
        })
    }

    // Subdivide until each interval is certified passive or violating. The
    // spectral norm is convex on the straight chord between endpoint matrices,
    // so a uniform bound on the distance of the response from it bounds the
    // gain from above. Narrow brackets of a crossing, and stretches lost in
    // rounding error, are left to `bands()`.
    // Returns false if an interval that could hide a band or gap remains.
    // New midpoints are added to `samples`.
    fn resolve_interiors(&self, samples: &mut Vec<Sample>) -> bool {
        let mut pending: Vec<_> = samples.windows(2).map(|w| (w[0], w[1])).collect();
        let mut added = Vec::new();
        let mut resolved = true;
        let mut subdivisions = 0;
        while let Some((a, b)) = pending.pop() {
            let remainder = self.remainder(a.t, b.t);
            let chord = (a.gain + a.error).max(b.gain + b.error);
            if chord + remainder <= GAIN_THRESHOLD
                || (a.violates() && b.violates() && self.violates_throughout(a, b, remainder))
            {
                continue;
            }
            let t = a.t.midpoint(b.t);
            let same_side = (a.passes() && b.passes()) || (a.violates() && b.violates());
            if narrow(a.t, b.t, BRACKET_WIDTH) || t == a.t || t == b.t {
                resolved &= !same_side || self.flat(a, b);
                continue;
            }
            if subdivisions == MAX_SUBDIVISIONS {
                resolved = false;
                continue;
            }
            let Some(m) = self.sample(t) else {
                resolved = false;
                continue;
            };
            // Bisection cannot help once the response is linear to within
            // rounding and no sign is known at either end or between them.
            let uncertain = |s: Sample| !s.passes() && !s.violates();
            added.push(m);
            if uncertain(a) && uncertain(m) && uncertain(b) && self.flat(a, b) {
                continue;
            }
            pending.extend([(a, m), (m, b)]);
            subdivisions += 1;
        }
        samples.extend(added);
        samples.sort_by(|a, b| a.t.total_cmp(&b.t));
        resolved
    }

    fn edge(&self, mut a: Sample, mut b: Sample) -> Option<f64> {
        // Keep opposite, reliable signs. At the rounding floor, interpolate
        // the nominal crossing inside the surviving bracket.
        loop {
            let middle = a.t.midpoint(b.t);
            let mut advanced = false;
            for t in [middle, a.t.midpoint(middle), middle.midpoint(b.t)] {
                if t == a.t || t == b.t {
                    continue;
                }
                let m = self.sample(t)?;
                if m.violates() || m.passes() {
                    if m.violates() == a.violates() {
                        a = m;
                    } else {
                        b = m;
                    }
                    advanced = true;
                    break;
                }
            }
            if !advanced {
                let fraction = (GAIN_THRESHOLD - a.gain) / (b.gain - a.gain);
                return self.hertz(a.t + fraction * (b.t - a.t));
            }
        }
    }
}

// With E = diag(I, I, 0, 0), assemble K = shift E − M for the equations
// (sI−A)x = Bv, (sI+Aᵀ)y = −Cᵀw, g v = Bᵀy + Dᵀw, g w = Cx + Dv.
// The nonzero eigenvalues of K⁻¹ E are exactly those of the leading state
// block of K⁻¹ and equal 1/(shift − s).
fn crossovers(model: &RationalScattering, unit: f64) -> Option<Vec<f64>> {
    let ports = model.ports();
    let (a, b, c) = realization(model.poles(), model.residues(), ports, unit);
    let n = a.nrows();
    let states = 2 * n;
    let last = states + ports;
    let size = last + ports;
    let mut k = RealMatrix::zeros(size, size);
    k.view_mut((0, 0), (n, n)).copy_from(&(-&a));
    k.view_mut((n, n), (n, n)).copy_from(&a.transpose());
    k.view_mut((0, states), (n, ports)).copy_from(&(-&b));
    k.view_mut((n, last), (n, ports)).copy_from(&c.transpose());
    k.view_mut((states, n), (ports, n))
        .copy_from(&(-b.transpose()));
    k.view_mut((last, 0), (ports, n)).copy_from(&(-c));
    k.view_mut((states, last), (ports, ports))
        .copy_from(&(-model.direct().transpose()));
    k.view_mut((last, states), (ports, ports))
        .copy_from(&(-model.direct()));
    for i in states..size {
        k[(i, i)] = GAIN_THRESHOLD;
    }
    if !k.iter().all(|v| v.is_finite()) {
        return None;
    }
    for shift in [0.0, 0.5, 2.0] {
        let mut shifted = k.clone();
        for i in 0..states {
            shifted[(i, i)] += shift;
        }
        let norm = shifted.norm();
        let Some(inverse) = shifted.full_piv_lu().try_inverse() else {
            continue;
        };
        let condition = norm * inverse.norm();
        if !condition.is_finite() || condition >= 1.0 / (128.0 * size as f64 * f64::EPSILON) {
            continue;
        }
        let test = inverse.view((0, 0), (states, states)).into_owned();
        let floor = 64.0 * f64::EPSILON * test.norm();
        let Some(schur) = Schur::try_new(test, f64::EPSILON, 100 * states) else {
            continue;
        };
        let mut probes = Vec::new();
        for &z in schur.complex_eigenvalues().iter() {
            let length = z.norm();
            if !length.is_finite() || length <= floor {
                break;
            }
            // Project off-axis eigenvalues too, since a repeated imaginary
            // root can split to either side. Direct gains decide the sign.
            let omega = (z.im / length).abs() / length;
            probes.push(omega / (1.0 + omega));
        }
        if probes.len() == states && probes.iter().all(|&t| (0.0..1.0).contains(&t)) {
            return Some(probes);
        }
    }
    None
}

impl ScatteringPassivityReport {
    fn empty(verdict: Verdict) -> Self {
        Self {
            verdict,
            witness: None,
            violations: Vec::new(),
            bands_complete: false,
        }
    }

    fn observe(&mut self, response: &Response, sample: Sample) {
        if !sample.violates() {
            return;
        }
        self.verdict = Verdict::Violating;
        if self.witness.is_none_or(|w| sample.gain > w.gain) {
            if let Some(found) = response.witness(sample) {
                if self.witness.is_none_or(|w| found.gain > w.gain) {
                    self.witness = Some(found);
                }
            }
        }
    }

    // Retain every band for which both ends have usable brackets, including
    // when a different interval or the global crossover test is unresolved.
    fn bands(&mut self, response: &Response, samples: &[Sample]) -> bool {
        let mut signed = samples
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, s)| s.passes() || s.violates());
        let Some((mut index, mut previous)) = signed.next() else {
            return false;
        };
        let mut complete = previous.t == 0.0;
        let mut start = (complete && previous.violates()).then_some(0.0);
        for (next, current) in signed {
            // Uncertain samples between equal signs may hide a band or gap,
            // unless they are only rounding noise next to a crossing.
            complete &= current.violates() != previous.violates()
                || next == index + 1
                || (narrow(previous.t, current.t, 100.0 * BRACKET_WIDTH)
                    && response.flat(previous, current));
            index = next;
            if current.violates() != previous.violates() {
                let edge = response.edge(previous, current);
                complete &= edge.is_some();
                if current.violates() {
                    start = edge;
                } else if let (Some(start_hz), Some(end)) = (start.take(), edge) {
                    self.violations.push(ScatteringViolation {
                        start_hz,
                        end_hz: Some(end),
                    });
                }
            }
            previous = current;
        }
        if previous.t == 1.0 {
            if let Some(start_hz) = start {
                self.violations.push(ScatteringViolation {
                    start_hz,
                    end_hz: None,
                });
            }
        }
        // Rounding to hertz must keep every band and gap distinct.
        let edges: Vec<_> = self
            .violations
            .iter()
            .flat_map(|v| [Some(v.start_hz), v.end_hz])
            .flatten()
            .collect();
        complete &= edges.windows(2).all(|w| w[0] < w[1]);
        complete && previous.t == 1.0
    }
}

/// Verifies a stable [`RationalScattering`] directly from DC to infinity.
/// The test uses the fit's real power-wave references and covers frequencies
/// outside the original samples. See [`crate::passivity::scattering`] for the
/// numerical limits and the interpretation of an incomplete interval list.
///
/// ```
/// use sparam::passivity::{verify_scattering_passivity, Verdict};
/// use sparam::vecfit::{RationalScattering, RealMatrix};
///
/// let through = RationalScattering::new(vec![], vec![],
///     RealMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]), vec![50.0; 2])?;
/// assert_eq!(verify_scattering_passivity(&through).verdict, Verdict::Passive);
/// # Ok::<(), sparam::vecfit::ModelError>(())
/// ```
pub fn verify_scattering_passivity(model: &RationalScattering) -> ScatteringPassivityReport {
    if !model.is_stable() {
        return ScatteringPassivityReport::empty(Verdict::Unstable);
    }
    let n = model.poles().len();
    let size = if n == 0 {
        model.ports()
    } else {
        model.ports().saturating_mul(n + 1).saturating_mul(2)
    };
    if size > MAX_STATES {
        return ScatteringPassivityReport::empty(Verdict::Unsupported);
    }
    let magnitudes = model.poles().iter().map(|p| p.norm());
    let smallest = magnitudes.clone().fold(f64::INFINITY, f64::min);
    let unit = if n == 0 {
        1.0
    } else {
        magnitudes.fold(0.0, f64::max)
    };
    let response = Response::new(model, unit);
    let mut probes = vec![0.0, 1.0];
    let mut unresolved = None;
    if n > 0 {
        for term in &response.terms {
            for omega in [term.pole.norm(), term.pole.im.abs()] {
                let t = omega / (1.0 + omega);
                if t.is_finite() {
                    probes.push(t);
                }
            }
        }
        if !unit.is_finite() || unit / smallest > MAX_POLE_SPREAD {
            unresolved = Some(Unresolved::PoleSpread);
        } else if response
            .terms
            .iter()
            .any(|term| -term.pole.re <= 64.0 * f64::EPSILON * term.pole.norm())
        {
            unresolved = Some(Unresolved::Rounding);
        } else if let Some(candidates) = crossovers(model, unit) {
            probes.extend(candidates);
        } else {
            unresolved = Some(Unresolved::Eigenvalues);
        }
    }
    probes.sort_by(f64::total_cmp);
    probes.dedup();
    let middles: Vec<_> = probes.windows(2).map(|w| w[0].midpoint(w[1])).collect();
    probes.extend(middles);
    probes.sort_by(f64::total_cmp);
    probes.dedup();

    let mut samples = Vec::new();
    for t in probes {
        if let Some(s) = response.sample(t) {
            if !s.passes() && !s.violates() && s.error > GAIN_THRESHOLD - 1.0 {
                unresolved = Some(Unresolved::Rounding);
            }
            samples.push(s);
        } else {
            unresolved = Some(Unresolved::Rounding);
        }
    }
    let mut resolved = false;
    if unresolved.is_none() {
        resolved = response.resolve_interiors(&mut samples);
        if !samples.iter().any(|s| s.violates())
            && !(resolved && samples.iter().all(|s| s.passes()))
        {
            unresolved = Some(Unresolved::Rounding);
        }
    }
    let mut report = ScatteringPassivityReport::empty(
        unresolved.map_or(Verdict::Passive, Verdict::Inconclusive),
    );
    for &sample in &samples {
        report.observe(&response, sample);
    }
    let bracketed = report.verdict != Verdict::Violating || report.bands(&response, &samples);
    report.bands_complete = resolved && bracketed && report.violations.len() <= MAX_VIOLATIONS;
    report.violations.truncate(MAX_VIOLATIONS);
    report
}
