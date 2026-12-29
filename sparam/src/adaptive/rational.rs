//! Set-valued AAA approximation: one barycentric denominator shared by every
//! matrix entry.
//!
//! ```text
//! r_e(x) = Σ_k w_k·F_ke/(x − x_k)  /  Σ_k w_k/(x − x_k)
//! ```
//!
//! Support points are chosen greedily at the worst-fitted sample and the
//! weights minimize the linearized residual, the smallest right singular
//! vector of the stacked Loewner matrix (Y. Nakatsukasa, O. Sète and
//! L. N. Trefethen, "The AAA algorithm for rational approximation", *SIAM J.
//! Sci. Comput.*, vol. 40, no. 3, pp. A1494–A1522, 2018). The singular vector
//! comes from a one-sided Jacobi iteration (Hestenes, 1958; see the `svd`
//! module), which needs no orthogonality assumption about a rank-deficient
//! input. Poles are the zeros of the denominator, found by the Aberth–Ehrlich
//! simultaneous iteration (O. Aberth, *Math. Comp.* 27, 1973).

use nalgebra::{Complex, DMatrix};

type C = Complex<f64>;

/// Relative residual at which the greedy iteration stops.
const FIT_TOLERANCE: f64 = 1e-11;
/// Most support points in one model, which bounds the cost of a fit.
const MAX_SUPPORT: usize = 40;
/// Weights below this fraction of the largest are dropped.
const NEGLIGIBLE_WEIGHT: f64 = 1e-12;
const JACOBI_SWEEPS: usize = 60;
const ABERTH_ITERATIONS: usize = 200;

/// A barycentric rational model of a vector-valued function of a real
/// variable.
pub(super) struct Barycentric {
    nodes: Vec<f64>,
    values: Vec<Vec<C>>,
    weights: Vec<C>,
}

impl Barycentric {
    /// Fits the samples `(x[i], f[i])`. `x` is distinct and non-empty, and
    /// errors are measured relative to `max(|f|, floor)`.
    pub(super) fn fit(x: &[f64], f: &[&[C]], floor: f64) -> Self {
        let count = x.len();
        // At least one Loewner row per weight but one, so the weights are
        // determined by the data.
        let limit = count.div_ceil(2).clamp(1, MAX_SUPPORT);
        let entries = f[0].len();
        let mut support: Vec<usize> = Vec::new();
        let mut error: Vec<f64> = (0..count)
            .map(|i| {
                (0..entries)
                    .map(|e| {
                        let mean = f.iter().map(|row| row[e]).sum::<C>() / count as f64;
                        (f[i][e] - mean).norm() / f[i][e].norm().max(floor)
                    })
                    .fold(0.0, f64::max)
            })
            .collect();
        let mut best: Option<(f64, Self)> = None;
        while support.len() < limit {
            let mut next = None;
            for i in (0..count).filter(|i| !support.contains(i)) {
                if next.is_none_or(|n: usize| error[i] > error[n]) {
                    next = Some(i);
                }
            }
            let Some(next) = next else { break };
            support.push(next);
            let rest: Vec<usize> = (0..count).filter(|i| !support.contains(i)).collect();
            let loewner = DMatrix::from_fn(rest.len() * entries, support.len(), |row, k| {
                let (i, e) = (rest[row / entries], row % entries);
                let j = support[k];
                (f[i][e] - f[j][e]) / ((x[i] - x[j]) * f[i][e].norm().max(floor))
            });
            // A node with a negligible weight does not interpolate, yet would
            // still return its own sample when evaluated exactly there, hiding
            // that the model misses it. Leave such nodes out.
            let weights = smallest_right_vector(loewner);
            let largest = weights.iter().map(|w| w.norm()).fold(0.0, f64::max);
            let used = support
                .iter()
                .zip(weights)
                .filter(|(_, w)| w.norm() > NEGLIGIBLE_WEIGHT * largest);
            let model = Self {
                nodes: used.clone().map(|(&j, _)| x[j]).collect(),
                values: used.clone().map(|(&j, _)| f[j].to_vec()).collect(),
                weights: used.map(|(_, w)| w).collect(),
            };
            let mut worst = 0.0_f64;
            for i in (0..count).filter(|&i| !model.nodes.contains(&x[i])) {
                let value = model.evaluate(x[i]);
                error[i] = value
                    .iter()
                    .zip(f[i])
                    .map(|(r, s)| (r - s).norm() / s.norm().max(floor))
                    .fold(0.0, f64::max);
                if !value.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
                    error[i] = f64::INFINITY;
                }
                worst = worst.max(error[i]);
            }
            if best.as_ref().is_none_or(|(e, _)| worst < *e) {
                best = Some((worst, model));
            }
            if worst <= FIT_TOLERANCE {
                break;
            }
        }
        best.expect("at least one support point").1
    }

    /// The model at `x`. Entries may be non-finite at a pole.
    pub(super) fn evaluate(&self, x: f64) -> Vec<C> {
        if let Some(k) = self.nodes.iter().position(|&node| node == x) {
            return self.values[k].clone();
        }
        let mut denominator = C::new(0.0, 0.0);
        let mut numerator = vec![C::new(0.0, 0.0); self.values[0].len()];
        for ((&node, &weight), values) in self.nodes.iter().zip(&self.weights).zip(&self.values) {
            let term = weight / (x - node);
            denominator += term;
            for (sum, value) in numerator.iter_mut().zip(values) {
                *sum += term * value;
            }
        }
        numerator.iter().map(|n| n / denominator).collect()
    }

    /// The finite poles, each with the largest residue magnitude over the
    /// entries. Roots that do not converge are omitted.
    pub(super) fn poles(&self) -> Vec<(C, f64)> {
        let degree = self.nodes.len().saturating_sub(1);
        if degree == 0 {
            return Vec::new();
        }
        let centre = self.nodes.iter().sum::<f64>() / self.nodes.len() as f64;
        let mut roots: Vec<C> = (0..degree)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * i as f64 / degree as f64 + 0.4;
                centre + C::from_polar(0.6, angle)
            })
            .collect();
        let terms = |z: C| {
            self.nodes
                .iter()
                .zip(&self.weights)
                .map(move |(&n, &w)| (n, w, z - n))
        };
        for _ in 0..ABERTH_ITERATIONS {
            let mut largest = 0.0_f64;
            for i in 0..degree {
                let z = roots[i];
                let d: C = terms(z).map(|(_, w, t)| w / t).sum();
                let slope: C = terms(z).map(|(_, w, t)| -w / (t * t)).sum();
                let poles: C = terms(z).map(|(_, _, t)| t.inv()).sum();
                // p(z) = d(z)·Π(z − x_k) is the polynomial whose roots we want.
                let newton = (slope / d + poles).inv();
                let repulsion: C = (0..degree)
                    .filter(|&j| j != i)
                    .map(|j| (z - roots[j]).inv())
                    .sum();
                let step = newton / (C::new(1.0, 0.0) - newton * repulsion);
                if step.re.is_finite() && step.im.is_finite() {
                    roots[i] -= step;
                    largest = largest.max(step.norm());
                }
            }
            if largest < 1e-13 {
                break;
            }
        }
        roots
            .into_iter()
            .filter_map(|p| {
                let d: C = terms(p).map(|(_, w, t)| w / t).sum();
                let size: f64 = terms(p).map(|(_, w, t)| (w / t).norm()).sum();
                // `<=` also rejects a NaN.
                let is_root = d.norm() <= 1e-6 * size;
                if !is_root {
                    return None;
                }
                let slope: C = terms(p).map(|(_, w, t)| -w / (t * t)).sum();
                let residue = (0..self.values[0].len())
                    .map(|e| {
                        let n: C = terms(p)
                            .zip(&self.values)
                            .map(|((_, w, t), v)| w * v[e] / t)
                            .sum();
                        (n / slope).norm()
                    })
                    .fold(0.0, f64::max);
                Some((p, residue))
            })
            .collect()
    }
}

/// The right singular vector of the smallest singular value of `a`, by
/// one-sided Jacobi rotations of its columns.
fn smallest_right_vector(mut a: DMatrix<C>) -> Vec<C> {
    let n = a.ncols();
    let mut v = DMatrix::<C>::identity(n, n);
    for _ in 0..JACOBI_SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let alpha: f64 = a.column(p).iter().map(C::norm_sqr).sum();
                let beta: f64 = a.column(q).iter().map(C::norm_sqr).sum();
                let gamma: C = a
                    .column(p)
                    .iter()
                    .zip(a.column(q).iter())
                    .map(|(x, y)| x.conj() * y)
                    .sum();
                let size = gamma.norm();
                // False for a NaN too.
                let coupled = size > 1e-15 * (alpha.sqrt() * beta.sqrt());
                if !coupled {
                    continue;
                }
                rotated = true;
                // Remove the phase of γ, then rotate as in the real case.
                let phase = (gamma / size).conj();
                let zeta = (beta - alpha) / (2.0 * size);
                let t = zeta.signum() / (zeta.abs() + 1.0_f64.hypot(zeta));
                let c = 1.0 / 1.0_f64.hypot(t);
                let s = c * t;
                for matrix in [&mut a, &mut v] {
                    for row in 0..matrix.nrows() {
                        let x = matrix[(row, p)];
                        let y = matrix[(row, q)] * phase;
                        matrix[(row, p)] = x * c - y * s;
                        matrix[(row, q)] = x * s + y * c;
                    }
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut smallest = (0, f64::INFINITY);
    for j in 0..n {
        let norm: f64 = a.column(j).iter().map(C::norm_sqr).sum();
        if norm < smallest.1 {
            smallest = (j, norm);
        }
    }
    v.column(smallest.0).iter().copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_a_rational_function_and_its_poles() {
        let poles = [C::new(0.3, 0.02), C::new(0.7, 0.05)];
        let residues = [C::new(0.01, 0.0), C::new(0.0, 0.03)];
        let exact = |x: f64| {
            vec![residues[0] / (x - poles[0]) + residues[1] / (x - poles[1]) + C::new(0.2, 0.1)]
        };
        let x: Vec<f64> = (0..9).map(|i| i as f64 / 8.0).collect();
        let f: Vec<Vec<C>> = x.iter().map(|&x| exact(x)).collect();
        let rows: Vec<&[C]> = f.iter().map(Vec::as_slice).collect();
        let model = Barycentric::fit(&x, &rows, 1e-2);
        for i in 0..=100 {
            let at = i as f64 / 100.0;
            assert!((model.evaluate(at)[0] - exact(at)[0]).norm() < 1e-9);
        }
        let found = model.poles();
        for (pole, residue) in poles.iter().zip(residues) {
            assert!(found
                .iter()
                .any(|(p, r)| (p - pole).norm() < 1e-8 && (r - residue.norm()).abs() < 1e-8));
        }
    }
}
