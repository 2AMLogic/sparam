//! Termination of ports of an N-port, which reduces it to the remaining ports.
//!
//! # Definition
//!
//! A [`Load`] on port `i` fixes `a_i = Γ_i·b_i`, with the waves of the
//! [`network`](super) module and `Γ_i` the reflection coefficient of the load
//! against the reference `Z_i` of that port. For a load impedance `Z_L`,
//! `Γ = (Z_L − Z_i)/(Z_L + Z_i)`. The load sits across the port: `V_i = −Z_L·I_i`.
//!
//! With `k` the ports kept, `t` the ports terminated and `Γ = diag(Γ_i)`
//! (Pozar §4.5 gives the same result by signal flow graphs):
//!
//! ```text
//! S′ = S_kk + S_kt·Γ·(I − S_tt·Γ)⁻¹·S_tk
//! ```
//!
//! All loads are applied at once. [`Load::Matched`] on every terminated port
//! therefore just deletes their rows and columns.
//!
//! **Port order:** the remaining ports keep their ascending original order and
//! their references. Terminating ports 0 and 2 of a 4-port gives a 2-port whose
//! ports 0 and 1 are the original 1 and 3.
//!
//! `I − S_tt·Γ` is only inverted over the terminated ports that lie on a path
//! from a kept port back to a kept port. A resonance elsewhere, such as an open
//! load on a port that is already an isolated open, does not affect the result
//! and is not an error.

use nalgebra::DMatrix;

use super::twoport::{finite, quotient};
use super::{
    right_solve, scale_pow2, validate_matrix, Complex, ComplexMatrix, ConversionStep, Network,
    NetworkError, ZERO,
};

/// A frequency-independent load on one port. For a frequency-dependent load,
/// apply [`terminate_s`] sample by sample.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Load {
    /// The reference impedance of the port, `Γ = 0`.
    Matched,
    /// An open circuit, `Γ = 1`.
    Open,
    /// A short circuit, `Γ = −1`.
    Short,
    /// An impedance in ohms.
    Impedance(Complex<f64>),
    /// A reflection coefficient against the reference of the port.
    Reflection(Complex<f64>),
}

impl Load {
    /// `Γ` of this load against `reference` ohms; `port` only labels errors.
    fn reflection(self, port: usize, reference: f64) -> Result<Complex<f64>, NetworkError> {
        let step = ConversionStep::LoadReflection;
        let gamma = match self {
            Self::Matched => ZERO,
            Self::Open => Complex::new(1.0, 0.0),
            Self::Short => Complex::new(-1.0, 0.0),
            Self::Reflection(gamma) if gamma.is_finite() => gamma,
            Self::Impedance(load) if load.is_finite() => {
                // Halve both so that neither sum nor difference overflows.
                let load = scale_pow2(load, -1);
                let reference = Complex::new(reference * 0.5, 0.0);
                if load + reference == ZERO {
                    return Err(NetworkError::Singular { step, sample: None });
                }
                quotient(load - reference, load + reference)
            }
            _ => return Err(NetworkError::LoadValue { port }),
        };
        if gamma.is_finite() {
            Ok(gamma)
        } else {
            Err(NetworkError::NonFiniteResult { step, sample: None })
        }
    }
}

/// The ports not listed in `terminated`, after checking that list.
pub(super) fn unused_ports(
    ports: usize,
    terminated: impl Iterator<Item = usize>,
) -> Result<Vec<usize>, NetworkError> {
    let mut kept = vec![true; ports];
    for port in terminated {
        match kept.get_mut(port) {
            None => {
                return Err(NetworkError::PortIndex {
                    port,
                    port_count: ports,
                })
            }
            Some(false) => return Err(NetworkError::DuplicatePort { port }),
            Some(keep) => *keep = false,
        }
    }
    Ok((0..ports).filter(|&port| kept[port]).collect())
}

pub(super) fn remaining_ports(
    ports: usize,
    terminated: impl Iterator<Item = usize>,
) -> Result<Vec<usize>, NetworkError> {
    let kept = unused_ports(ports, terminated)?;
    if kept.is_empty() {
        Err(NetworkError::NoPorts)
    } else {
        Ok(kept)
    }
}

/// Marks every node reachable from the marked ones along `edge`.
fn spread(marked: &mut [bool], edge: impl Fn(usize, usize) -> bool) {
    let mut pending: Vec<_> = (0..marked.len()).filter(|&i| marked[i]).collect();
    while let Some(from) = pending.pop() {
        for (to, mark) in marked.iter_mut().enumerate() {
            if !*mark && edge(from, to) {
                *mark = true;
                pending.push(to);
            }
        }
    }
}

/// Closes the ports `joined` of `scattering` with `a_t = Γ·b_t`, leaving the
/// ports `kept`: `S_kk + S_kt·Γ·(I − S_tt·Γ)⁻¹·S_tk`.
pub(super) fn connect(
    scattering: &ComplexMatrix,
    kept: &[usize],
    joined: &[usize],
    gamma: &ComplexMatrix,
    step: ConversionStep,
) -> Result<ComplexMatrix, NetworkError> {
    feedback(
        scattering,
        kept,
        joined,
        gamma,
        |m| finite(m, step),
        |n, d| {
            right_solve(n, d, step, |_, _, value, exponent| {
                scale_pow2(value, exponent)
            })
        },
    )
}

/// Reduce the same feedback equations in floating-point power waves or
/// rational voltage waves. In either basis, prune ports outside a return path.
pub(super) fn feedback<T: nalgebra::Scalar + num_traits::NumAssign>(
    scattering: &DMatrix<T>,
    kept: &[usize],
    joined: &[usize],
    gamma: &DMatrix<T>,
    check: impl Fn(DMatrix<T>) -> Result<DMatrix<T>, NetworkError>,
    solve: impl FnOnce(DMatrix<T>, DMatrix<T>) -> Result<DMatrix<T>, NetworkError>,
) -> Result<DMatrix<T>, NetworkError> {
    let block = |rows: &[usize], columns: &[usize]| {
        DMatrix::from_fn(rows.len(), columns.len(), |i, j| {
            scattering[(rows[i], columns[j])].clone()
        })
    };
    let direct = block(kept, kept);
    let back = check(block(kept, joined) * gamma)?;
    let around = check(block(joined, joined) * gamma)?;
    let into = block(joined, kept);

    // Only ports that a kept excitation reaches and that reach a kept response
    // contribute. The system is block triangular with respect to the rest.
    let count = joined.len();
    let mut reached: Vec<_> = (0..count)
        .map(|i| into.row(i).iter().any(|v| !v.is_zero()))
        .collect();
    spread(&mut reached, |from, to| !around[(to, from)].is_zero());
    let mut returns: Vec<_> = (0..count)
        .map(|i| back.column(i).iter().any(|v| !v.is_zero()))
        .collect();
    spread(&mut returns, |to, from| !around[(to, from)].is_zero());
    let active: Vec<_> = (0..count).filter(|&i| reached[i] && returns[i]).collect();
    if active.is_empty() {
        return Ok(direct);
    }

    let n = active.len();
    let denominator = DMatrix::identity(n, n)
        - DMatrix::from_fn(n, n, |i, j| around[(active[i], active[j])].clone());
    let numerator = DMatrix::from_fn(kept.len(), n, |i, j| back[(i, active[j])].clone());
    // X·(I − S_tt·Γ) = S_kt·Γ
    let weights = solve(numerator, denominator)?;
    let into = DMatrix::from_fn(n, kept.len(), |i, j| into[(active[i], j)].clone());
    check(direct + weights * into)
}

/// Terminates ports of one scattering matrix with reflection coefficients,
/// given as `(port, Γ)` pairs, and returns the matrix of the remaining ports in
/// ascending order. See the [module documentation](self).
///
/// Fails with [`NetworkError::NoPorts`] if no port would remain and with
/// [`NetworkError::Singular`] when the loads leave the waves indeterminate.
pub fn terminate_s(
    scattering: &ComplexMatrix,
    loads: &[(usize, Complex<f64>)],
) -> Result<ComplexMatrix, NetworkError> {
    let ports = validate_matrix(scattering)?;
    let kept = remaining_ports(ports, loads.iter().map(|&(port, _)| port))?;
    if let Some(&(port, _)) = loads.iter().find(|(_, gamma)| !gamma.is_finite()) {
        return Err(NetworkError::LoadValue { port });
    }
    let joined: Vec<_> = loads.iter().map(|&(port, _)| port).collect();
    let gamma = ComplexMatrix::from_fn(loads.len(), loads.len(), |i, j| {
        if i == j {
            loads[i].1
        } else {
            ZERO
        }
    });
    connect(
        scattering,
        &kept,
        &joined,
        &gamma,
        ConversionStep::Termination,
    )
}

impl Network {
    /// Terminates the listed ports and returns the network of the others, in
    /// ascending original order with their references. An empty list returns
    /// the network unchanged. See the [module documentation](self).
    pub fn terminate(&self, loads: &[(usize, Load)]) -> Result<Network, NetworkError> {
        let kept = remaining_ports(self.port_count(), loads.iter().map(|&(port, _)| port))?;
        let reflections = loads
            .iter()
            .map(|&(port, load)| Ok((port, load.reflection(port, self.references[port])?)))
            .collect::<Result<Vec<_>, NetworkError>>()?;
        let samples = self.samples.convert(|scattering, sample| {
            terminate_s(scattering, &reflections).map_err(|error| error.at_sample(sample))
        })?;
        Ok(Network {
            samples,
            references: kept.iter().map(|&port| self.references[port]).collect(),
        })
    }
}
