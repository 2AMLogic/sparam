//! A thin singular value decomposition `A = U·Σ·Vᵀ` whose factors are
//! checked before use.
//!
//! nalgebra 0.35.0 can report success and return factors that do not
//! reproduce a rank-deficient input (dimforge/nalgebra#1650), so a
//! rank-truncated solve built on them is wrong without any error.
//! [`Factors::new`] verifies what such a solve relies on and, when nalgebra's
//! factors fail, computes them again by the one-sided Jacobi method
//! (M. R. Hestenes, "Inversion of matrices by biorthogonalization and related
//! results", J. SIAM 6, 1958; J. Demmel and K. Veselić, "Jacobi's method is
//! more accurate than QR", SIAM J. Matrix Anal. Appl. 13, 1992). Jacobi is
//! not the first choice only because it costs several times as much on large
//! matrices.

use nalgebra::{DMatrix, DVector, SVD};

/// Largest error accepted in the factors: of `U·Σ·Vᵀ` against `A`, relative
/// to the largest element of `A`, and of the Gram matrices of the retained
/// singular vectors against the identity. It is a decade below the relative
/// rank cutoff of the solves.
const FACTOR_TOLERANCE: f64 = 1e-11;

/// Sweeps after which the Jacobi iteration is abandoned. It converges
/// quadratically and needs about ten.
const MAX_SWEEPS: usize = 60;

/// A thin decomposition of an `m × n` matrix with `k = min(m, n)`.
#[derive(Debug, Clone)]
pub(crate) struct Factors {
    /// `m × k`. The columns of singular values that are negligible against
    /// the largest need not be orthonormal.
    pub(crate) u: DMatrix<f64>,
    /// `k` values, non-negative, in descending order.
    pub(crate) singular_values: DVector<f64>,
    /// `k × n`, with orthonormal rows.
    pub(crate) v_t: DMatrix<f64>,
}

impl Factors {
    /// Decomposes a finite, non-empty `matrix`. `epsilon` and `iterations`
    /// control nalgebra's iteration, and `cutoff` is the fraction of the
    /// largest singular value above which the caller keeps a direction.
    /// `None` when neither method gives factors that pass the check.
    pub(crate) fn new(
        matrix: &DMatrix<f64>,
        epsilon: f64,
        iterations: usize,
        cutoff: f64,
    ) -> Option<Self> {
        if matrix.iter().any(|value| !value.is_finite()) {
            return None;
        }
        SVD::try_new(matrix.clone(), true, true, epsilon, iterations)
            .and_then(|svd| {
                Some(Self {
                    u: svd.u?,
                    singular_values: svd.singular_values,
                    v_t: svd.v_t?,
                })
            })
            .filter(|factors| factors.reproduces(matrix, cutoff))
            .or_else(|| Self::jacobi(matrix).filter(|factors| factors.reproduces(matrix, cutoff)))
    }

    /// Whether the factors reproduce `matrix`, with orthonormal right
    /// singular vectors, orthonormal retained left ones, and the singular
    /// values in descending order, so that the retained directions are a
    /// prefix of the columns and of the rows.
    fn reproduces(&self, matrix: &DMatrix<f64>, cutoff: f64) -> bool {
        // `<=` is false for a NaN, which `amax` could pass over.
        let within = |error: DMatrix<f64>, limit: f64| error.iter().all(|e| e.abs() <= limit);
        if !self
            .singular_values
            .as_slice()
            .windows(2)
            .all(|pair| pair[0] >= pair[1] && pair[1] >= 0.0)
        {
            return false;
        }
        let mut scaled = self.u.clone();
        for (mut column, &value) in scaled.column_iter_mut().zip(self.singular_values.iter()) {
            column *= value;
        }
        if !within(
            scaled * &self.v_t - matrix,
            FACTOR_TOLERANCE * matrix.amax(),
        ) {
            return false;
        }
        let size = self.singular_values.len();
        let rank = self
            .singular_values
            .iter()
            .filter(|&&value| value > cutoff * self.singular_values[0])
            .count();
        let left = self.u.columns(0, rank);
        within(
            left.tr_mul(&left) - DMatrix::identity(rank, rank),
            FACTOR_TOLERANCE,
        ) && within(
            &self.v_t * self.v_t.transpose() - DMatrix::identity(size, size),
            FACTOR_TOLERANCE,
        )
    }

    /// One-sided Jacobi: plane rotations of pairs of columns until all are
    /// orthogonal. Their norms are then the singular values.
    fn jacobi(matrix: &DMatrix<f64>) -> Option<Self> {
        if matrix.nrows() < matrix.ncols() {
            let transposed = Self::jacobi(&matrix.transpose())?;
            return Some(Self {
                u: transposed.v_t.transpose(),
                singular_values: transposed.singular_values,
                v_t: transposed.u.transpose(),
            });
        }
        let size = matrix.ncols();
        // Unit scale keeps the sums of squares in range.
        let peak = matrix.amax();
        let mut work = if peak > 0.0 {
            matrix / peak
        } else {
            matrix.clone()
        };
        let mut right = DMatrix::<f64>::identity(size, size);
        let tolerance = matrix.nrows() as f64 * f64::EPSILON;
        // Columns this small are rounding noise; rotating them among
        // themselves need not converge.
        let negligible = (f64::EPSILON * work.norm()).powi(2);
        let mut converged = false;
        for _ in 0..MAX_SWEEPS {
            converged = true;
            for p in 0..size {
                for q in p + 1..size {
                    let alpha = work.column(p).norm_squared();
                    let beta = work.column(q).norm_squared();
                    let gamma = work.column(p).dot(&work.column(q));
                    if alpha <= negligible
                        || beta <= negligible
                        || gamma.abs() <= tolerance * alpha.sqrt() * beta.sqrt()
                    {
                        continue;
                    }
                    converged = false;
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let tangent = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                    let cosine = tangent.hypot(1.0).recip();
                    let sine = cosine * tangent;
                    rotate(&mut work, p, q, cosine, sine);
                    rotate(&mut right, p, q, cosine, sine);
                }
            }
            if converged {
                break;
            }
        }
        if !converged {
            return None;
        }
        let norms: Vec<f64> = work.column_iter().map(|column| column.norm()).collect();
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|&a, &b| norms[b].total_cmp(&norms[a]));
        let mut u = DMatrix::zeros(matrix.nrows(), size);
        for (column, &from) in order.iter().enumerate() {
            // Negligible columns are last, and have no direction of their
            // own; the factors of a wide matrix still need one from them.
            let direction = if norms[from].powi(2) > negligible {
                work.column(from) / norms[from]
            } else {
                complement(&u, column)
            };
            u.set_column(column, &direction);
        }
        Some(Self {
            u,
            singular_values: DVector::from_fn(size, |k, _| norms[order[k]] * peak),
            v_t: DMatrix::from_fn(size, size, |row, column| right[(column, order[row])]),
        })
    }
}

/// A unit vector orthogonal to the first `count` columns of `basis`, which
/// are orthonormal and fewer than its rows: the coordinate vector farthest
/// from their span, projected off it twice against cancellation.
fn complement(basis: &DMatrix<f64>, count: usize) -> DVector<f64> {
    let taken = basis.columns(0, count);
    let farthest = (0..basis.nrows())
        .min_by(|&a, &b| {
            taken
                .row(a)
                .norm_squared()
                .total_cmp(&taken.row(b).norm_squared())
        })
        .unwrap_or(0);
    let mut vector = DVector::zeros(basis.nrows());
    vector[farthest] = 1.0;
    for _ in 0..2 {
        let overlap = taken.tr_mul(&vector);
        vector -= taken * overlap;
    }
    vector.normalize()
}

/// Rotates columns `p` and `q` of `matrix` in their plane.
fn rotate(matrix: &mut DMatrix<f64>, p: usize, q: usize, cosine: f64, sine: f64) {
    for row in 0..matrix.nrows() {
        let (a, b) = (matrix[(row, p)], matrix[(row, q)]);
        matrix[(row, p)] = cosine * a - sine * b;
        matrix[(row, q)] = sine * a + cosine * b;
    }
}

/// A rank-deficient input that nalgebra 0.35.0 gets wrong: two copies of
/// `a·aᵀ` with `a = (2, 1, 1)` on the diagonal. Its rank is 2.
#[cfg(test)]
pub(crate) fn defective_input() -> DMatrix<f64> {
    let a = [2.0, 1.0, 1.0];
    DMatrix::from_fn(6, 6, |i, j| {
        if i / 3 == j / 3 {
            a[i % 3] * a[j % 3]
        } else {
            0.0
        }
    })
}

/// The relative error of `U·Σ·Vᵀ` against `matrix` in the factors nalgebra
/// returns for it unchecked, with the arguments a caller passes to
/// [`Factors::new`].
#[cfg(test)]
pub(crate) fn unchecked_error(matrix: &DMatrix<f64>, epsilon: f64, iterations: usize) -> f64 {
    let svd = SVD::try_new(matrix.clone(), true, true, epsilon, iterations).unwrap();
    (svd.recompose().unwrap() - matrix).amax() / matrix.amax()
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUTOFF: f64 = 1e-10;

    /// Asserts the upstream defect itself (dimforge/nalgebra#1650). A failure
    /// here after a nalgebra upgrade most likely means the release fixed it:
    /// the other tests of this input then no longer exercise the fallback.
    #[test]
    fn nalgebra_0_35_returns_wrong_factors_for_a_rank_deficient_input() {
        let error = unchecked_error(&defective_input(), f64::EPSILON, 1600);
        assert!(error > 1e-9, "reconstruction error {error}");
    }

    #[test]
    fn wrong_factors_are_replaced() {
        let matrix = defective_input();
        let factors = Factors::new(&matrix, f64::EPSILON, 1600, CUTOFF).unwrap();
        assert!(factors.reproduces(&matrix, CUTOFF));
        // Each block a·aᵀ has the one singular value |a|² = 6.
        for (k, &value) in factors.singular_values.iter().enumerate() {
            let expected = if k < 2 { 6.0 } else { 0.0 };
            assert!((value - expected).abs() < 1e-13, "{k}: {value}");
        }
    }

    #[test]
    fn jacobi_decomposes_tall_wide_zero_and_extreme_matrices() {
        let tall = DMatrix::from_fn(7, 4, |i, j| ((i * 3 + j * j) % 5) as f64 - 2.0);
        // Two equal columns make it rank deficient.
        let mut deficient = tall.clone();
        deficient.set_column(3, &tall.column(0));
        for matrix in [
            tall.transpose(),
            tall.clone(),
            &tall * 1e200,
            &tall * 1e-200,
            deficient,
            DMatrix::zeros(3, 2),
        ] {
            let factors = Factors::jacobi(&matrix).unwrap();
            assert!(factors.reproduces(&matrix, CUTOFF), "{matrix}");
            let values = factors.singular_values.as_slice();
            assert!(values.windows(2).all(|pair| pair[0] >= pair[1]));
        }
    }

    #[test]
    fn non_finite_input_is_rejected() {
        let matrix = DMatrix::from_row_slice(2, 2, &[1.0, f64::NAN, 0.0, 1.0]);
        assert!(Factors::new(&matrix, f64::EPSILON, 100, CUTOFF).is_none());
    }

    /// The Jacobi factors of seeded full-rank, dependent and zero-column
    /// matrices of several shapes reproduce the input; where nalgebra's own
    /// factors also reproduce it, they are an independent reference for the
    /// singular values.
    #[test]
    fn jacobi_singular_values_match_nalgebra_on_seeded_matrices() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut compared = 0;
        for _ in 0..200 {
            let rows = 1 + (uniform() * 9.0) as usize;
            let columns = 1 + (uniform() * 6.0) as usize;
            let mut matrix = DMatrix::from_fn(rows, columns, |_, _| uniform() - 0.5);
            match (uniform() * 4.0) as usize {
                0 => {}
                1 => {
                    let first = (uniform() * columns as f64) as usize;
                    let second = (uniform() * columns as f64) as usize;
                    if first != second {
                        let repeat = matrix.column(second).into_owned();
                        matrix.set_column(first, &repeat);
                    }
                }
                2 => {
                    let zero = (uniform() * columns as f64) as usize;
                    matrix.set_column(zero, &DVector::zeros(rows));
                }
                _ if columns >= 3 => {
                    let combination = matrix.column(0) + matrix.column(1);
                    matrix.set_column(2, &combination);
                }
                _ => {}
            }
            let factors = Factors::jacobi(&matrix).unwrap();
            assert!(factors.reproduces(&matrix, CUTOFF), "{matrix}");
            let reference = SVD::try_new(matrix.clone(), true, true, f64::EPSILON, 1000).unwrap();
            let (Some(left), Some(right)) = (reference.u, reference.v_t) else {
                continue;
            };
            let mut scaled = left.clone();
            for (mut column, &value) in scaled
                .column_iter_mut()
                .zip(reference.singular_values.iter())
            {
                column *= value;
            }
            let peak = reference.singular_values[0];
            if (scaled * &right - &matrix).amax() <= 1e-13 * matrix.amax() {
                for (k, (&value, &expected)) in factors
                    .singular_values
                    .iter()
                    .zip(reference.singular_values.iter())
                    .enumerate()
                {
                    assert!(
                        (value - expected).abs() <= 1e-12 * peak,
                        "{k}: {value} against {expected} of {matrix}"
                    );
                }
                compared += 1;
            }
        }
        assert!(compared >= 100, "compared {compared}");
    }
}
